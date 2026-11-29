"""Fixed evaluation windows versus rotated ones, over a run of rounds.

The question is not whether repeated selection on the same windows inflates the
reported gain — it does, by construction — but whether the network gets the
gain the gate claims. The realised column is the answer.
"""
from __future__ import annotations

from v2.eval_rotation import simulate, window_schedule

ROUNDS = 20
CANDIDATES = 8
WINDOWS = 8


def main() -> None:
    print(f"candidates={CANDIDATES} windows={WINDOWS} rounds={ROUNDS} "
          f"candidate sd=0.02 per-window error sd=0.02")
    print("  windows/round  policy     reported/round  realized/round  inflation  "
          "distinct winners")
    for per_round in (1, 2, 4, 8):
        for rotate in (False, True):
            report = simulate(rounds=ROUNDS, candidates=CANDIDATES,
                              windows=WINDOWS, per_round=per_round,
                              rotate=rotate)
            policy = "rotating" if rotate else "frozen  "
            print(f"  {per_round:^13}  {policy}   "
                  f"{report.reportedMean:+14.5f}  {report.realizedMean:+14.5f}  "
                  f"{report.inflation:+9.5f}  {report.distinctWinners:^14}")
    frozen = simulate(rounds=ROUNDS, candidates=CANDIDATES, windows=WINDOWS,
                      per_round=4, rotate=False)
    rotated = simulate(rounds=ROUNDS, candidates=CANDIDATES, windows=WINDOWS,
                       per_round=4, rotate=True)
    print(f"first four winners, frozen:   {frozen.winners[:4]}")
    print(f"first four winners, rotating: {rotated.winners[:4]}")
    print(f"schedule overlap (per_round=2, windows=8): "
          f"{window_schedule(8, 2, 4, rotate=True)}")
    print("EVAL_ROTATION_DONE")


if __name__ == "__main__":
    main()
