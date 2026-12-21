"""Asks a model for an answer that must fit a Pydantic model (a typed decision), with one counted repair attempt.

Course method reused: Pydantic models as the typed output of each agent, as in the course's deep_research planner and
sidekick evaluator (there via output_type / with_structured_output; here done over plain HTTP so the budget sees every call)."""

import json
import re
from typing import Annotated, TypeVar

from pydantic import BaseModel, BeforeValidator, ValidationError

from deskguard.model_client import ModelClient

T = TypeVar("T", bound=BaseModel)


def note(limit: int):
    """A text field for an explanation meant for people. A note that is too long is cut at the limit instead of failing the whole
    answer: a real run failed on a reason 20 characters over its limit, even after a repair attempt."""
    return Annotated[str, BeforeValidator(lambda value: value[:limit].rstrip() if isinstance(value, str) else value)]


class StructuredOutputFailed(Exception):
    """The model's answer did not fit the schema, even after one repair attempt."""


def _extract_json(text: str) -> str:
    """Take the JSON object out of an answer that may be wrapped in a code fence or surrounded by words."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start, end = candidate.find("{"), candidate.rfind("}")
    return candidate[start:end + 1] if start != -1 and end > start else candidate


def _parse(schema: type[T], text: str) -> T:
    return schema.model_validate(json.loads(_extract_json(text)))


def _instruction(schema: type[BaseModel]) -> str:
    return ("Reply with ONLY a JSON object that follows this JSON schema, with no other text:\n"
            + json.dumps(schema.model_json_schema()))


async def ask_structured(model_client: ModelClient, agent: str, messages: list[dict], schema: type[T], max_tokens: int | None = None) -> T:
    """One call, plus at most one repair call if the answer is not valid. Both are counted against the budget."""
    conversation = messages + [{"role": "system", "content": _instruction(schema)}]
    first = await model_client.chat(agent, conversation, max_tokens=max_tokens)
    try:
        return _parse(schema, first.text)
    except (ValueError, ValidationError) as problem:
        repair = conversation + [
            {"role": "assistant", "content": first.text},
            {"role": "user", "content": f"That answer was not valid ({_short(problem)}). "
                                        + ("It was cut off by the output limit: make it shorter. " if first.finish_reason == "length" else "")
                                        + "Reply again with ONLY the corrected JSON object."}]
    second = await model_client.chat(agent, repair, max_tokens=max_tokens)
    try:
        return _parse(schema, second.text)
    except (ValueError, ValidationError) as problem:
        raise StructuredOutputFailed(f"{agent}: the answer did not fit {schema.__name__} after a repair attempt: {_short(problem)}"
                                     + (" (the answer was cut off by the output limit)" if second.finish_reason == "length" else "")) from problem


def _short(problem: Exception) -> str:
    return str(problem).replace("\n", " ")[:200]
