"""Behaviour of the two functions behind the MCP tools: search_logs and list_deploys. Inline data, nothing else."""

import pytest

from deskguard.log_tools import list_deploys, search_logs


def line(number, clock, service, level, code, message):
    return {"id": f"L-{number:06d}", "ts": f"2026-03-12T{clock}Z", "service": service, "level": level, "code": code,
            "message": message, "region": "eu-west-1"}


LOGS = [
    line(1, "06:02:00", "auth-service", "INFO", "REQUEST_OK", "POST /v1/login 200 41ms"),
    line(2, "09:14:50", "checkout-service", "WARN", "CARD_DECLINED", "card declined by issuer"),
    line(3, "09:15:02", "checkout-service", "ERROR", "PAYMENT_GATEWAY_TIMEOUT", "gateway request timed out after 3000ms"),
    line(4, "09:15:10", "web-gateway", "ERROR", "UPSTREAM_TIMEOUT", "504 from checkout-service on POST /v1/payments"),
    line(5, "09:15:20", "web-gateway", "ERROR", "UPSTREAM_TIMEOUT", "504 from checkout-service on POST /v1/payments"),
    line(6, "09:15:30", "web-gateway", "ERROR", "UPSTREAM_TIMEOUT", "504 from checkout-service on POST /v1/payments"),
    line(7, "09:16:05", "checkout-service", "ERROR", "PAYMENT_GATEWAY_TIMEOUT", "gateway request timed out after 3000ms"),
    line(8, "10:52:00", "checkout-service", "INFO", "REQUEST_OK", "POST /v1/payments 200 38ms"),
]
DEPLOYS = [
    {"id": "d-1", "ts": "2026-03-12T07:50:00Z", "service": "notifications-service", "version": "v2.4.1", "change_summary": "Faster retries"},
    {"id": "d-2", "ts": "2026-03-12T09:14:00Z", "service": "checkout-service", "version": "v3.8.0", "change_summary": "Timeout 30s to 3s"},
    {"id": "d-3", "ts": "2026-03-12T10:52:00Z", "service": "checkout-service", "version": "v3.8.1", "change_summary": "Restore timeout"},
]


def ids(result):
    return [match["id"] for match in result["matches"]]


def test_with_no_filters_every_line_comes_back_in_time_order_with_the_total_and_nothing_cut_off():
    result = search_logs(LOGS)

    assert ids(result) == [f"L-{number:06d}" for number in range(1, 9)]
    assert result["total_matches"] == 8 and result["truncated"] is False


@pytest.mark.parametrize("filters, expected", [
    ({"service": "web-gateway"}, ["L-000004", "L-000005", "L-000006"]),
    ({"level": "warn"}, ["L-000002"]),
    ({"code": "PAYMENT_GATEWAY_TIMEOUT"}, ["L-000003", "L-000007"]),
    ({"text": "TIMED OUT"}, ["L-000003", "L-000007"]),
])
def test_each_filter_narrows_the_lines_and_text_and_level_ignore_letter_case(filters, expected):
    assert ids(search_logs(LOGS, **filters)) == expected


def test_filters_combine_and_the_start_time_is_included_while_the_end_time_is_excluded():
    result = search_logs(LOGS, service="web-gateway", level="ERROR", start="2026-03-12T09:15:10Z", end="2026-03-12T09:15:30Z")

    assert ids(result) == ["L-000004", "L-000005"]


def test_a_limit_returns_the_earliest_lines_but_the_total_still_counts_every_match():
    result = search_logs(LOGS, level="ERROR", limit=2)

    assert ids(result) == ["L-000003", "L-000004"]
    assert result["total_matches"] == 5 and result["truncated"] is True


def test_the_summary_groups_matches_by_service_and_code_ordered_by_first_appearance_so_the_earliest_error_comes_first():
    summary = search_logs(LOGS, level="ERROR")["summary"]

    assert [(group["service"], group["code"], group["count"], group["first_seen"]) for group in summary] == [
        ("checkout-service", "PAYMENT_GATEWAY_TIMEOUT", 2, "2026-03-12T09:15:02Z"),
        ("web-gateway", "UPSTREAM_TIMEOUT", 3, "2026-03-12T09:15:10Z"),
    ]


def test_a_search_with_no_matches_returns_an_empty_result_and_not_an_error():
    result = search_logs(LOGS, service="no-such-service")

    assert result["matches"] == [] and result["total_matches"] == 0 and result["truncated"] is False
    assert result["summary"] == []


@pytest.mark.parametrize("bad_arguments, mentioned", [
    ({"limit": 0}, "limit"),
    ({"limit": 51}, "limit"),
    ({"level": "FATAL"}, "level"),
    ({"start": "last tuesday"}, "start"),
    ({"start": "2026-03-12T10:00:00Z", "end": "2026-03-12T09:00:00Z"}, "start"),
])
def test_invalid_arguments_are_rejected_with_a_message_that_names_the_problem_so_the_agent_can_correct_itself(
        bad_arguments, mentioned):
    with pytest.raises(ValueError, match=mentioned):
        search_logs(LOGS, **bad_arguments)


def test_deploys_can_be_listed_for_a_time_window_or_for_one_service_in_time_order():
    assert [d["id"] for d in list_deploys(DEPLOYS, start="2026-03-12T09:00:00Z", end="2026-03-12T10:00:00Z")] == ["d-2"]
    assert [d["id"] for d in list_deploys(DEPLOYS, service="checkout-service")] == ["d-2", "d-3"]
    assert [d["id"] for d in list_deploys(DEPLOYS)] == ["d-1", "d-2", "d-3"]


def test_an_unreadable_deploy_time_is_rejected_with_a_message_that_names_the_argument():
    with pytest.raises(ValueError, match="end"):
        list_deploys(DEPLOYS, end="tomorrow")
