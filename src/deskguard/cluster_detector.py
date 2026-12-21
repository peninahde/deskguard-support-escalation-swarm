"""Spots bursts of support tickets about the same thing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TicketCluster:
    ticket_ids: list[str]  # in the order the tickets arrived
    start: str  # when the first ticket arrived
    end: str  # when the last ticket arrived
    terms: list[str]  # the words that burst together


def find_ticket_clusters(tickets: list[dict], window_minutes: int = 60, min_tickets: int = 3) -> list[TicketCluster]:
    raise NotImplementedError
