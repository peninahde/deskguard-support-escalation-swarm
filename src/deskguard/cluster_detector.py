"""Spots bursts of support tickets about the same thing."""

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

STOPWORDS = set(
    "the and for you your that this with have has had not but are was were can could would should will just from they them "
    "their there what when where which who how why its our out any all get got been being into over than then too very also "
    "still again please thanks thank hello help need want does did cannot cant wont isnt dont".split())
MIN_WORD_LENGTH = 4


@dataclass(frozen=True)
class TicketCluster:
    ticket_ids: list[str]  # in the order the tickets arrived
    start: str  # when the first ticket arrived
    end: str  # when the last ticket arrived
    terms: list[str]  # the words that burst together


def _stem(word: str) -> str:
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 4:
        return word[:-1]
    return word


def _terms(ticket: dict) -> set[str]:
    words = re.findall(r"[a-z]+", f"{ticket['subject']} {ticket['body']}".lower())
    return {_stem(word) for word in words if len(word) >= MIN_WORD_LENGTH and word not in STOPWORDS}


def _arrival(ticket: dict) -> datetime:
    try:
        return datetime.fromisoformat(ticket["created_at"])
    except ValueError as problem:
        raise ValueError(f"Ticket {ticket['id']} has an unreadable created_at: {ticket['created_at']!r}") from problem


def find_ticket_clusters(tickets: list[dict], window_minutes: int = 60, min_tickets: int = 3) -> list[TicketCluster]:
    """A word that appears in at least `min_tickets` tickets arriving within `window_minutes` is a burst.
    Bursts that share a ticket are merged into one cluster; the largest cluster comes first."""
    arrivals = {ticket["id"]: _arrival(ticket) for ticket in tickets}
    raw_times = {ticket["id"]: ticket["created_at"] for ticket in tickets}
    tickets_by_term: dict[str, list[tuple[datetime, str]]] = {}
    for ticket in tickets:
        for term in _terms(ticket):
            tickets_by_term.setdefault(term, []).append((arrivals[ticket["id"]], ticket["id"]))

    bursts = []  # (term, ticket ids)
    for term, hits in tickets_by_term.items():
        hits.sort()
        for first in range(len(hits)):
            in_window = [h for h in hits[first:] if (h[0] - hits[first][0]).total_seconds() <= window_minutes * 60]
            if len(in_window) >= min_tickets:
                bursts.append((term, [ticket_id for _, ticket_id in in_window]))

    parent = {}

    def root(ticket_id):
        parent.setdefault(ticket_id, ticket_id)
        while parent[ticket_id] != ticket_id:
            parent[ticket_id] = parent[parent[ticket_id]]
            ticket_id = parent[ticket_id]
        return ticket_id

    for _, ids in bursts:
        for other in ids[1:]:
            parent[root(other)] = root(ids[0])
    members, terms = {}, {}
    for term, ids in bursts:
        for ticket_id in ids:
            members.setdefault(root(ticket_id), set()).add(ticket_id)
        terms.setdefault(root(ids[0]), set()).add(term)

    clusters = []
    for cluster_root, ids in members.items():
        ordered = sorted(ids, key=lambda i: (arrivals[i], i))
        clusters.append(TicketCluster(ordered, raw_times[ordered[0]], raw_times[ordered[-1]], sorted(terms[cluster_root])))
    return sorted(clusters, key=lambda c: (-len(c.ticket_ids), c.start))
