"""One model-call allowance shared by every agent."""


class BudgetExhausted(Exception):
    """Raised when no model call is left; its message is the stop reason."""


class CallBudget:
    def __init__(self, limit: int) -> None:
        raise NotImplementedError
