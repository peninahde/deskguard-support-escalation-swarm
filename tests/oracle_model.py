"""A fake model for end-to-end tests: it answers every agent's prompt using the scenario's answer key, like a perfect model.
It lets the whole swarm run offline and shows that the wiring, budget and task check work together. It says nothing about how
a real model would do; only a real run shows that."""

import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


class OracleModel(httpx.AsyncBaseTransport):
    def __init__(self, scenario):
        self.key = json.loads((ROOT / "evaluation" / "answer_keys" / f"{scenario}.json").read_text(encoding="utf-8"))
        self.requests = 0
        self.tool_steps = 0

    async def handle_async_request(self, request):
        self.requests += 1
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        user = next(m["content"] for m in body["messages"] if m["role"] == "user")
        if "tools" in body:
            message = self._analyst_tool_choice()
        else:
            message = {"content": json.dumps(self._answer(system, user))}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": {"prompt_tokens": 100, "completion_tokens": 40, "cost": 0.0001}})

    def _payload(self, user):
        return json.loads(user.split("(JSON):\n", 1)[1])

    def _answer(self, system, user):
        key, incident = self.key, self.key["incident"]
        if "Triage agent" in system:
            tickets = json.loads(user.split("Tickets (JSON):\n", 1)[1])
            return {"decisions": [{"ticket_id": t["ticket_id"], "category": key["expected_categories"][t["ticket_id"]], "urgency": "normal",
                                   "needs_human": t["ticket_id"] in key["needs_human_ticket_ids"], "reason": "per answer key"} for t in tickets]}
        if "Knowledge Responder" in system:
            results = []
            for t in self._payload(user):
                tid, first = t["ticket_id"], t["candidate_articles"][0]["id"]
                coverage = "none" if tid in key["not_covered_ticket_ids"] else "partial" if tid in key["partially_covered_ticket_ids"] else "full"
                results.append({"ticket_id": tid, "coverage": coverage, "kb_id": None if coverage == "none" else key["expected_kb"].get(tid, first),
                                "answer_notes": "" if coverage == "none" else "Use the steps in the article", "missing": ""})
            return {"results": [{**r, "kb_id": r["kb_id"] if r["kb_id"] in [a["id"] for x in self._payload(user) if x["ticket_id"] == r["ticket_id"]
                                                                            for a in x["candidate_articles"]] or r["kb_id"] is None
                                 else next(x["candidate_articles"][0]["id"] for x in self._payload(user) if x["ticket_id"] == r["ticket_id"])}
                                for r in results]}
        if "confirmed an incident" in system:
            shown = json.loads(user.split("Tickets that arrived during the incident (JSON):\n", 1)[1])
            affected = set(incident["affected_ticket_ids"]) if incident else set()
            return {"same_failure_ticket_ids": [t["ticket_id"] for t in shown if t["ticket_id"] in affected], "reason": "oracle"}
        if "Pattern Detector" in system:
            affected = set(incident["affected_ticket_ids"]) if incident else set()
            incidents, rejected = [], []
            for burst in json.loads(user.split("Bursts (JSON):\n", 1)[1]):
                ids = [t["ticket_id"] for t in burst["tickets"] if t["ticket_id"] in affected]
                if len(ids) >= 3:
                    incidents.append({"cluster_ids": [burst["cluster_id"]], "affected_ticket_ids": ids, "symptom": "Customers see errors", "reason": "oracle"})
                else:
                    rejected.append({"cluster_id": burst["cluster_id"], "reason": "routine"})
            return {"incidents": incidents, "rejected": rejected}
        if "Incident Analyst" in system or "incident finding" in system:
            return {"root_cause_service": incident["root_cause_service"], "root_cause_code": incident["root_cause_code"],
                    "root_cause_log_id": incident["root_cause_log_id"], "first_error_time": incident["first_error_time"],
                    "causal_deploy_id": incident["causal_deploy_id"], "cited_log_ids": [incident["root_cause_log_id"]],
                    "explanation": "The first error and the deploy before it point to this service."}
        if "Drafter" in system:
            drafts = []
            for t in self._payload(user):
                if t["mode"] == "escalation_note":
                    text = "A person should handle this ticket: " + t["why_a_human"]
                elif t["mode"] == "incident_apology":
                    text = f"Hello, we are sorry for the trouble. {t['symptom']}. Our team is working on it and we will update you here. Ticket {t['ticket_id']}."
                else:
                    text = f"Hello, here is the answer: {t['knowledge']['answer_notes']}. Ticket {t['ticket_id']}."
                drafts.append({"ticket_id": t["ticket_id"], "text": text})
            return {"drafts": drafts}
        return {"reviews": [{"ticket_id": t["ticket_id"], "ok": True, "problem": ""} for t in self._payload(user)]}

    def _analyst_tool_choice(self):
        self.tool_steps += 1
        incident = self.key["incident"]
        calls = [("search_service_logs", {"service": incident["root_cause_service"], "code": incident["root_cause_code"], "limit": 3}),
                 ("list_service_deploys", {"service": incident["root_cause_service"]})]
        if self.tool_steps > len(calls) or not incident:
            return {"content": "done"}
        name, arguments = calls[self.tool_steps - 1]
        return {"content": None, "tool_calls": [{"id": f"call{self.tool_steps}", "function": {"name": name, "arguments": json.dumps(arguments)}}]}
