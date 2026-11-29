"""Rotating evaluation windows, and what reusing them costs.

The gate compares a delta against the base on a set of evaluation windows. If
those windows are the same every round, the comparison is not a measurement of
the delta, it is a measurement of the delta *on those windows*: a candidate that
happens to be lucky there keeps winning, round after round, while its true gain
stays wherever it started. The gate then reports steady progress that the
network does not make.

That is not a hypothetical. ``gate.judge_delta`` is called with whatever windows
the caller assembled, and nothing in v2 requires them to change between rounds.
This module makes the choice explicit and measurable:

* ``window_schedule`` returns the window indices each round uses, either frozen
  (``rotate=False``) or a stride through the full pool (``rotate=True``);
* ``simulate`` runs a pool of candidates against those windows and reports the
  two numbers that matter — the gain the gate *believes* it selected, and the
  gain that is *real* — so the gap is visible instead of assumed.

The model is deliberately simple and is not a training run: candidates have a
true gain, evaluation on a window set adds a per-set error, and the gate picks
the largest estimate. The point is the decision rule, not the model. What it
shows is structural: with a frozen window set the realised gain does not improve
with more rounds, because selection is tracking a fixed artifact; with rotation
it does, because each round's noise is independent of the last.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Sequence

__all__ = ["Candidate", "SimulationReport", "simulate", "window_schedule"]


def window_schedule(windows: int, per_round: int, rounds: int, *,
                    rotate: bool = True) -> list:
    """The evaluation windows each round compares on.

    ``rotate=False`` returns the same first ``per_round`` windows every round —
    the behaviour a simple implementation has by default. ``rotate=True``
    strides through the pool, so consecutive rounds share as few windows as the
    arithmetic allows while every window is used over a full pass.
    """
    if windows <= 0 or per_round <= 0 or rounds <= 0:
        raise ValueError("windows, per_round and rounds must be positive")
    if per_round > windows:
        raise ValueError("per_round cannot exceed the window pool")
    if not rotate:
        return [list(range(per_round)) for _ in range(rounds)]
    out = []
    for round_no in range(rounds):
        start = (round_no * per_round) % windows
        out.append([(start + i) % windows for i in range(per_round)])
    return out


@dataclass(frozen=True)
class Candidate:
    """One submitted delta: what it is worth, and how it will be judged."""

    name: str
    true_gain: float
    # A per-window-set bias shared by everyone who looks at that set. This is
    # the thing that makes a frozen window set dangerous: it does not average
    # out, because it is the same set every time.
    biases: Optional[Sequence[float]] = None


@dataclass(frozen=True)
class SimulationReport:
    """What the gate believed, and what actually happened."""

    rotate: bool
    rounds: int
    candidates: int
    windows: int
    perRound: int
    reported: float          # sum over rounds of the selected estimate
    realized: float          # sum over rounds of the selected true gain
    reportedMean: float
    realizedMean: float
    inflation: float         # reported - realized
    winners: tuple           # selected candidate name per round
    distinctWinners: int

    def as_dict(self) -> dict:
        return {
            "rotate": self.rotate, "rounds": self.rounds,
            "candidates": self.candidates, "windows": self.windows,
            "perRound": self.perRound,
            "reported": round(self.reported, 6),
            "realized": round(self.realized, 6),
            "reportedMean": round(self.reportedMean, 6),
            "realizedMean": round(self.realizedMean, 6),
            "inflation": round(self.inflation, 6),
            "winners": list(self.winners),
            "distinctWinners": self.distinctWinners,
        }


def _set_bias(candidate: Candidate, indices: Sequence[int], noise: float,
              rng: random.Random) -> float:
    if candidate.biases is None:
        return rng.gauss(0.0, noise)
    values = [candidate.biases[i % len(candidate.biases)] for i in indices]
    return sum(values) / len(values)


def simulate(*, rounds: int = 20, candidates: int = 8, windows: int = 8,
             per_round: int = 4, rotate: bool = True, candidate_sd: float = 0.02,
             noise_sd: float = 0.02, seed: int = 7) -> SimulationReport:
    """Play ``rounds`` of "submit, judge, select" against a fixed candidate pool.

    The pool is frozen on purpose: if candidates came and went, a lucky pick
    could not keep winning, and the effect under study is precisely that it
    does. Every candidate's true gain is drawn once; the noise of judging it is
    drawn per window set.
    """
    if candidates < 1:
        raise ValueError("candidates must be at least 1")
    rng = random.Random(seed)
    pool = [
        Candidate(
            name=f"delta-{index}",
            true_gain=rng.gauss(0.0, candidate_sd),
            biases=[rng.gauss(0.0, noise_sd) for _ in range(windows)],
        )
        for index in range(candidates)
    ]
    schedule = window_schedule(windows, per_round, rounds, rotate=rotate)
    reported = 0.0
    realized = 0.0
    winners = []
    for indices in schedule:
        best = None
        best_estimate = float("-inf")
        for candidate in pool:
            estimate = candidate.true_gain + _set_bias(
                candidate, indices, noise_sd, rng)
            if estimate > best_estimate:
                best, best_estimate = candidate, estimate
        reported += best_estimate
        realized += best.true_gain
        winners.append(best.name)
    return SimulationReport(
        rotate=rotate, rounds=rounds, candidates=candidates, windows=windows,
        perRound=per_round, reported=reported, realized=realized,
        reportedMean=reported / rounds, realizedMean=realized / rounds,
        inflation=reported - realized, winners=tuple(winners),
        distinctWinners=len(set(winners)),
    )
