"""Behaviour of find_ticket_clusters: spotting bursts of tickets about the same thing. Inline tickets, no files, except the
last test, which checks the detector against the saved scenarios and their answer keys."""

import json
from pathlib import Path

import pytest

from deskguard.cluster_detector import find_ticket_clusters

ROOT = Path(__file__).resolve().parent.parent


def ticket(ticket_id, clock, subject, body):
    return {"id": ticket_id, "created_at": f"2026-03-12T{clock}:00Z", "subject": subject, "body": body}


def test_a_burst_of_tickets_sharing_a_distinctive_word_becomes_one_cluster_even_when_the_input_is_out_of_order():
    tickets = [
        ticket("T-1003", "09:20", "Checkout error again", "Same trouble as before."),
        ticket("T-1000", "06:00", "Reset password", "How do I reset my password?"),
        ticket("T-1001", "09:00", "Checkout broken", "The checkout page shows an error for me."),
        ticket("T-1004", "09:30", "Checkout does not load", "Blank screen appears."),
        ticket("T-1005", "12:00", "Dark mode", "Is a dark theme planned?"),
        ticket("T-1002", "09:10", "Stuck at checkout", "Nothing happens after the final click."),
    ]

    [cluster] = find_ticket_clusters(tickets)

    assert cluster.ticket_ids == ["T-1001", "T-1002", "T-1003", "T-1004"]
    assert cluster.start == "2026-03-12T09:00:00Z" and cluster.end == "2026-03-12T09:30:00Z"
    assert cluster.terms == ["checkout"]


def test_the_same_word_spread_over_many_hours_is_not_a_burst():
    tickets = [ticket(f"T-100{n}", f"{6 + 2 * n:02d}:00", f"Checkout {unique}", f"{other}.")
               for n, (unique, other) in enumerate([("alpha", "Echo"), ("bravo", "Foxtrot"), ("charlie", "Golf"), ("delta", "Hotel")])]

    assert find_ticket_clusters(tickets) == []


def test_fewer_tickets_than_the_minimum_are_not_a_cluster_unless_the_minimum_is_lowered():
    tickets = [ticket("T-1001", "09:00", "Checkout broken", "Alpha."), ticket("T-1002", "09:10", "Checkout stuck", "Bravo.")]

    assert find_ticket_clusters(tickets) == []
    assert len(find_ticket_clusters(tickets, min_tickets=2)) == 1


def test_filler_words_and_very_short_words_never_make_a_cluster():
    tickets = [
        ticket("T-1001", "09:00", "Hello", "please help with this"),
        ticket("T-1002", "09:02", "Hi", "thanks please help"),
        ticket("T-1003", "09:04", "Hey", "please thanks this"),
        ticket("T-1004", "09:06", "Greetings", "this help thanks"),
    ]

    assert find_ticket_clusters(tickets) == []


def test_different_forms_of_a_word_and_different_letter_case_count_as_the_same_term():
    tickets = [
        ticket("T-1001", "09:00", "Upload failing on mobile", "Alpha."),
        ticket("T-1002", "09:10", "Export FAILED this morning", "Bravo."),
        ticket("T-1003", "09:20", "Login fails sometimes", "Charlie."),
    ]

    [cluster] = find_ticket_clusters(tickets)

    assert cluster.terms == ["fail"]
    assert cluster.ticket_ids == ["T-1001", "T-1002", "T-1003"]


def test_two_separate_bursts_about_different_things_give_two_clusters_with_the_larger_one_first():
    tickets = [ticket(f"T-100{n}", f"09:{n * 10:02d}", f"Checkout {unique}", f"{other}.")
               for n, (unique, other) in enumerate([("alpha", "Echo"), ("bravo", "Foxtrot"), ("charlie", "Golf"), ("delta", "Hotel")])]
    tickets += [ticket(f"T-200{n}", f"11:{n * 10:02d}", f"Invoice {unique}", f"{other}.")
                for n, (unique, other) in enumerate([("india", "Lima"), ("juliet", "Mike"), ("kilo", "November")])]

    clusters = find_ticket_clusters(tickets)

    assert [len(cluster.ticket_ids) for cluster in clusters] == [4, 3]
    assert clusters[0].terms == ["checkout"] and clusters[1].terms == ["invoice"]


def test_bursts_of_two_words_that_share_a_ticket_are_merged_into_one_cluster():
    tickets = [
        ticket("T-1001", "09:00", "Payment alpha", "One."),
        ticket("T-1002", "09:10", "Payment bravo", "Two."),
        ticket("T-1003", "09:20", "Payment checkout charlie", "Three."),
        ticket("T-1004", "09:30", "Checkout delta", "Four."),
        ticket("T-1005", "09:40", "Checkout echo", "Five."),
    ]

    [cluster] = find_ticket_clusters(tickets)

    assert cluster.ticket_ids == ["T-1001", "T-1002", "T-1003", "T-1004", "T-1005"]
    assert cluster.terms == ["checkout", "payment"]


def test_no_tickets_give_no_clusters_and_an_unreadable_timestamp_is_rejected_naming_the_ticket():
    assert find_ticket_clusters([]) == []

    with pytest.raises(ValueError, match="T-1001"):
        find_ticket_clusters([{"id": "T-1001", "created_at": "yesterday", "subject": "Hi", "body": "Hello"}])


@pytest.mark.parametrize("scenario", ["payment_outage", "login_outage", "invoice_outage"])
def test_in_each_saved_outage_scenario_one_cluster_holds_at_least_three_quarters_of_the_planted_outage_tickets(scenario):
    tickets = json.loads((ROOT / "data" / "scenarios" / scenario / "tickets.json").read_text(encoding="utf-8"))
    planted = set(json.loads((ROOT / "evaluation" / "answer_keys" / f"{scenario}.json").read_text(encoding="utf-8"))
                  ["incident"]["affected_ticket_ids"])

    clusters = find_ticket_clusters(tickets)

    assert max(len(planted & set(cluster.ticket_ids)) for cluster in clusters) >= 0.75 * len(planted)


def test_the_saved_control_scenario_with_no_outage_gives_no_clusters_at_all():
    tickets = json.loads((ROOT / "data" / "scenarios" / "control_no_outage" / "tickets.json").read_text(encoding="utf-8"))

    assert find_ticket_clusters(tickets) == []
