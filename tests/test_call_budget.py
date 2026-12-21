"""Behaviour of CallBudget: one model-call allowance shared by every agent, safe for parallel agents."""

import threading

import pytest

from deskguard.call_budget import BudgetExhausted, CallBudget


def test_each_reservation_uses_one_call_until_the_limit_is_reached():
    budget = CallBudget(limit=3)

    budget.reserve()
    budget.reserve()

    assert budget.used == 2
    assert budget.remaining == 1
    assert budget.exhausted is False

    budget.reserve()

    assert budget.used == 3 and budget.remaining == 0 and budget.exhausted is True


def test_reserving_beyond_the_limit_is_refused_with_a_stop_reason_and_uses_nothing():
    budget = CallBudget(limit=2)
    budget.reserve()
    budget.reserve()

    with pytest.raises(BudgetExhausted) as refusal:
        budget.reserve()

    assert str(refusal.value) == "model-call limit of 2 reached"
    assert budget.used == 2


def test_a_limit_of_zero_refuses_the_very_first_call_and_a_negative_limit_is_rejected():
    with pytest.raises(BudgetExhausted):
        CallBudget(limit=0).reserve()

    with pytest.raises(ValueError):
        CallBudget(limit=-1)


def test_fifty_agents_reserving_at_the_same_moment_can_never_use_more_than_the_limit():
    budget = CallBudget(limit=20)
    outcomes = []
    start_together = threading.Barrier(50)

    def attempt():
        start_together.wait()
        try:
            budget.reserve()
            outcomes.append("reserved")
        except BudgetExhausted:
            outcomes.append("refused")

    threads = [threading.Thread(target=attempt) for _ in range(50)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert outcomes.count("reserved") == 20
    assert outcomes.count("refused") == 30
    assert budget.used == 20
