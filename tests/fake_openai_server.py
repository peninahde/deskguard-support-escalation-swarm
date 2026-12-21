"""A tiny local imitation of an OpenAI-compatible chat endpoint (127.0.0.1 only, so tests stay offline and free).
CrewAI builds its own HTTP stack, so unlike the other tests it cannot be given an in-memory transport; it talks to this server.
It answers like a perfect model, from the scenario's answer key: it says what the Finder should discover, then chooses the log
tools, then writes the finding from the ids the tools returned."""

import http.server
import json
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class FakeOpenAIServer:
    def __init__(self, scenario, fail_with_status=None):
        self.key = json.loads((ROOT / "evaluation" / "answer_keys" / f"{scenario}.json").read_text(encoding="utf-8"))
        self.tickets = {t["id"]: t for t in json.loads((ROOT / "data" / "scenarios" / scenario / "tickets.json").read_text(encoding="utf-8"))}
        self.requests, self.fail_with_status, outer = [], fail_with_status, self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append(body)
                if outer.fail_with_status:
                    return self._send(outer.fail_with_status, {"error": {"message": "overloaded"}})
                self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                                 "choices": [{"index": 0, "message": outer.answer(body), "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140, "cost": 0.0001}})

            def _send(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def close(self):
        self._server.shutdown()

    def answer(self, body):
        incident = self.key["incident"]
        messages = body["messages"]
        if "You are Investigator" not in messages[0]["content"]:  # the Finder
            ids = incident["affected_ticket_ids"] if incident else []
            times = sorted(self.tickets[i]["created_at"] for i in ids)
            found = {"incident_found": bool(ids), "symptom": "Customers see errors", "ticket_ids": ids,
                     "first_ticket_at": times[0] if ids else "", "last_ticket_at": times[-1] if ids else "", "reason": "oracle"}
            return {"role": "assistant", "content": json.dumps(found)}
        # CrewAI 1.6 shows tools to the model as text and expects "Action:" / "Action Input:" lines, then "Final Answer:"
        used = sum(m["role"] == "assistant" and "Action:" in (m["content"] or "") for m in messages)
        steps = [("search_service_logs", {"service": incident["root_cause_service"], "code": incident["root_cause_code"], "limit": 3}),
                 ("list_service_deploys", {"service": incident["root_cause_service"]})]
        if used < len(steps):
            name, arguments = steps[used]
            return {"role": "assistant", "content": f"Thought: I need evidence from the logs\nAction: {name}\nAction Input: {json.dumps(arguments)}"}
        finding = {"root_cause_service": incident["root_cause_service"], "root_cause_code": incident["root_cause_code"],
                   "root_cause_log_id": incident["root_cause_log_id"], "first_error_time": incident["first_error_time"],
                   "causal_deploy_id": incident["causal_deploy_id"], "cited_log_ids": [incident["root_cause_log_id"]],
                   "explanation": "The first error and the deploy before it point to this service."}
        return {"role": "assistant", "content": "Thought: I now know the final answer\nFinal Answer: " + json.dumps(finding)}
