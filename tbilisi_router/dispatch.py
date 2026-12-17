"""Ambulance dispatch, ported from src/core/dispatch.js. M[k][station] is the A* Route from
a station to emergency k. Better = more emergencies reached, then less total time."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Plan:
    pick: list[int | None]  # station sent to each emergency, None if unanswered
    served: int
    total: float


def _better(a: Plan, b: Plan | None) -> bool:
    return b is None or a.served > b.served or (a.served == b.served and a.total < b.total - 1e-9)


def score(pick: list[int | None], M) -> Plan:
    served, total = 0, 0.0
    for k, st in enumerate(pick):
        if st is not None:
            served += 1
            total += M[k][st].min
    return Plan(list(pick), served, total)


def greedy_plan(M, stations: list[int]) -> Plan:
    """Answer emergencies in click order, each with the fastest station still free."""
    used: set[int] = set()
    pick: list[int | None] = []
    for row in M:
        b = None
        for st in stations:
            if st not in used and row[st].ok and (b is None or row[st].min < row[b].min):
                b = st
        if b is not None:
            used.add(b)
        pick.append(b)
    return score(pick, M)


def optimal_plan(M, stations: list[int]) -> Plan:
    """Try every assignment of stations to emergencies (leaving some unanswered too)."""
    best: Plan | None = None
    cur: list[int | None] = []
    used: set[int] = set()

    def go(k: int) -> None:
        nonlocal best
        if k == len(M):
            c = score(cur, M)
            if _better(c, best):
                best = c
            return
        for st in stations:
            if st in used or not M[k][st].ok:
                continue
            used.add(st)
            cur.append(st)
            go(k + 1)
            cur.pop()
            used.discard(st)
        cur.append(None)
        go(k + 1)
        cur.pop()

    go(0)
    assert best is not None
    return best
