"""Checks that the synthetic scenarios are internally consistent, so later measurements can be trusted."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCENARIO_NAMES = ["payment_outage", "login_outage", "invoice_outage", "control_no_outage"]
TICKET_FIELDS = {"id", "created_at", "customer", "customer_id", "plan", "channel", "subject", "body"}


def load(name):
    folder = ROOT / "data" / "scenarios" / name
    tickets = json.loads((folder / "tickets.json").read_text(encoding="utf-8"))
    deploys = json.loads((folder / "deploys.json").read_text(encoding="utf-8"))
    logs = [json.loads(line) for line in (folder / "logs.jsonl").read_text(encoding="utf-8").splitlines()]
    key = json.loads((ROOT / "evaluation" / "answer_keys" / f"{name}.json").read_text(encoding="utf-8"))
    return tickets, logs, deploys, key


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_tickets_have_unique_ids_arrive_in_time_order_and_carry_no_answer_labels(name):
    tickets, _, _, _ = load(name)

    assert len({ticket["id"] for ticket in tickets}) == len(tickets)
    assert [t["created_at"] for t in tickets] == sorted(t["created_at"] for t in tickets)
    assert all(set(ticket) == TICKET_FIELDS for ticket in tickets)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_log_lines_have_unique_sequential_ids_in_time_order(name):
    _, logs, _, _ = load(name)

    assert [line["id"] for line in logs] == [f"L-{number:06d}" for number in range(1, len(logs) + 1)]
    assert [line["ts"] for line in logs] == sorted(line["ts"] for line in logs)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_answer_key_points_only_at_tickets_that_exist_and_covers_each_ticket_once(name):
    tickets, _, _, key = load(name)
    ticket_ids = {ticket["id"] for ticket in tickets}
    planted = (key["incident"]["affected_ticket_ids"] if key["incident"] else []) + key["decoy_ticket_ids"] \
        + key["not_covered_ticket_ids"] + key["partially_covered_ticket_ids"]

    assert set(planted) <= ticket_ids
    assert set(key["needs_human_ticket_ids"]) <= ticket_ids
    assert set(key["expected_categories"]) == ticket_ids


@pytest.mark.parametrize("name", ["payment_outage", "login_outage", "invoice_outage"])
def test_planted_incident_is_consistent_between_tickets_logs_and_deploys(name):
    tickets, logs, deploys, key = load(name)
    incident = key["incident"]
    created = {ticket["id"]: ticket["created_at"] for ticket in tickets}
    root_line = next(line for line in logs if line["id"] == incident["root_cause_log_id"])
    first_with_code = next(line for line in logs if line["code"] == incident["root_cause_code"])
    causal = next(d for d in deploys if d["id"] == incident["causal_deploy_id"])

    assert key["has_incident"] is True
    assert root_line["service"] == incident["root_cause_service"] == causal["service"]
    assert root_line["id"] == first_with_code["id"], "the key must name the FIRST line with the root error code"
    assert causal["ts"] < root_line["ts"] < incident["fix_time"]
    assert all(root_line["ts"] <= created[tid] <= incident["fix_time"] for tid in incident["affected_ticket_ids"])
    assert set(incident["red_herring_deploy_ids"]) <= {d["id"] for d in deploys}


@pytest.mark.parametrize("name", ["payment_outage", "login_outage", "invoice_outage"])
def test_a_downstream_service_logs_more_errors_than_the_real_root_cause_so_the_loudest_service_is_not_the_answer(name):
    _, logs, _, key = load(name)
    incident = key["incident"]

    def error_count(service):
        return sum(1 for line in logs if line["service"] == service and line["level"] in ("ERROR", "WARN") and line["code"] != "CARD_DECLINED")

    assert max(error_count(s) for s in incident["symptom_services"]) > error_count(incident["root_cause_service"])


def test_control_scenario_has_no_incident_and_no_error_burst_in_the_logs():
    _, logs, _, key = load("control_no_outage")
    errors_per_code = {}
    for line in logs:
        if line["level"] == "ERROR":
            errors_per_code[line["code"]] = errors_per_code.get(line["code"], 0) + 1

    assert key["has_incident"] is False and key["incident"] is None
    assert max(errors_per_code.values()) <= 2
