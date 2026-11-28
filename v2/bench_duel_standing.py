"""Cost of the standing ledger, and what expiry buys in blocked deltas.

Two questions, measured rather than argued:

1. Is the policy cheap enough to run per report? It is a dict lookup plus a
   deque prune, but "should be fast" is not a measurement.
2. How many blocked-delta-rounds does `expire_pending` actually release when
   arbiters are scarce?

Run: python -m v2.bench_duel_standing
"""
import random
import time

from .duel_registry import DuelRegistry, DuelState
from .duel_standing import StandingLedger

REPORTS = 100_000


def ledger_cost():
    ledger = StandingLedger(max_open=8, min_sample=4, dismiss_ratio=0.5,
                            window_seconds=6 * 3600.0)
    t0 = time.perf_counter()
    for i in range(REPORTS):
        reporter = f"peer{i % 50}"
        duel = f"d{i}"
        ledger.record_open(reporter, duel)
        if i % 3:
            ledger.record_upheld(reporter, duel)
        else:
            ledger.record_dismissed(reporter, duel)
    seconds = time.perf_counter() - t0
    print(f"ledger: {REPORTS:,} reports in {seconds:.3f}s "
          f"= {REPORTS / seconds:,.0f}/s, {1e6 * seconds / REPORTS:.1f} us each")


def blocked_rounds(rounds=2_000, peers=20, arbiter_available=0.35,
                   timeout_s=900.0, seed=7):
    """Blocked-delta-rounds with and without a deadline on unresolved duels.

    One round per simulated minute. 10% of pairs diverge; of those, a share gets
    an arbiter verdict in the same round and the rest stay unresolved. Without a
    deadline every unresolved duel blocks both deltas for the rest of the run;
    with one it blocks them for `timeout_s` and then releases them to the gate.
    The counter is delta-rounds, so a duel that lingers costs more than one that
    is resolved immediately.
    """
    rng = random.Random(seed)
    reg = DuelRegistry()
    live = []                      # (case, release_at or None)
    lost_without = lost_with = 0
    t = 0.0
    for r in range(1, rounds + 1):
        t += 60.0
        for pair in range(peers // 2):
            if rng.random() > 0.10:
                continue
            case = reg.open(round_no=r, base_revision=f"rev{r}",
                            delta_a=f"r{r}d{2 * pair}", delta_b=f"r{r}d{2 * pair + 1}",
                            author_a=f"p{2 * pair}", author_b=f"p{2 * pair + 1}",
                            eval_hash=f"eh{r}", reason="gate disagreement")
            case.created_at = t            # align the registry clock with the sim
            if rng.random() <= arbiter_available:
                case.state = DuelState.RESOLVED
            else:
                live.append((case, t + timeout_s))
        lost_without += 2 * sum(1 for c, _ in live if c.state is not DuelState.RESOLVED)
        lost_with += 2 * sum(1 for c, release_at in live
                             if c.state is not DuelState.RESOLVED and t < release_at)
    print(f"pairs simulated: {rounds} rounds, {peers} peers, "
          f"{int(arbiter_available * 100)}% arbiter availability, "
          f"{int(timeout_s)}s deadline")
    print(f"blocked delta-rounds without expiry: {lost_without:,}")
    print(f"blocked delta-rounds with expiry:    {lost_with:,} "
          f"({100.0 * lost_with / max(1, lost_without):.1f}% of the no-expiry figure)")
    return lost_without, lost_with


if __name__ == "__main__":
    ledger_cost()
    blocked_rounds()
