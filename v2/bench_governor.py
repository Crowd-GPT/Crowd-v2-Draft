"""Probe cost, policy behaviour, and the wall-clock price of being polite.

Three questions, in the order an operator asks them:

1. What does looking cost? A probe that takes 20 ms per call cannot run every
   100 ms, and on a box where a vendor tool is slow that would be the whole
   overhead of the feature.
2. Does the policy adapt? The trace below drives a scripted day — idle, a game
   starts, the game stops, another compute process appears — and prints the
   tier and duty the governor chose.
3. What does yielding actually cost? A throttled loop must take about
   1/duty times as long, and produce exactly the same answer.

The live section uses whatever probe fits this host, so the same command run on
an NVIDIA box and on a ROCm box reports the signals each platform really has.
"""
from __future__ import annotations

import hashlib
import time

from v2.governor import ForeignProcess, Governor, NullProbe, Sample
from v2.platform_gpu import host_probe


def _best(fn, repeats: int = 5) -> float:
    fn()                                    # warm up: first call pays imports
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


class SimClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.now += seconds


class Schedule:
    """Replays a scripted day of foreign load, one entry per sample."""

    name = "schedule"
    busy_trust_idle_s = 0.3

    def __init__(self, script) -> None:
        self.script = list(script)
        self.step = 0

    def available(self) -> bool:
        return True

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        # Keyed by simulated time, not by call count: the scripted world has a
        # clock, and a throttled worker taking more samples must still see the
        # same world at the same moment.
        item = self.script[min(int(now), len(self.script) - 1)]
        return Sample(at=now, probe=self.name,
                      attributed=attributed, **item)


def day() -> list:
    """One entry per simulated second: idle, a game, quiet, then a rival job."""
    script = [{} for _ in range(10)]
    script += [{"gpu_busy_pct": 92.0} for _ in range(15)]          # game running
    script += [{"gpu_busy_pct": 2.0} for _ in range(10)]           # game closed
    script += [{"foreign": (ForeignProcess(4242, "infer", sm_pct=65.0),)}
               for _ in range(15)]                                 # rival job
    script += [{} for _ in range(10)]
    return script


def trace() -> None:
    clock = SimClock()
    gov = Governor(Schedule(day()), clock=clock, sleep=clock.sleep,
                   sample_interval_s=1.0, listen_interval_s=5.0,
                   listen_window_s=0.25, deep_listen_interval_s=0,
                   max_sleep_s=10.0)
    print("simulated day (idle 0-9s, game 10-24s, quiet 25-34s, "
          "rival job 35-49s), one second of work per unit:")
    print("   t   tier  duty   reason")
    last = None
    while clock.now < 60.0:
        gov.begin()
        clock.now += 1.0
        gov.end()
        key = (gov.tier, round(gov.duty, 2))
        if key != last:
            print(f"  {clock.now:5.1f}   {gov.tier}    {gov.duty:4.2f}   {gov.reason}")
            last = key
    print(f"  work {gov.work_s:.1f}s, slept {gov.slept_s:.1f}s, "
          f"units {gov.units}, samples {gov.samples}")


def live() -> None:
    probe = host_probe()
    print(f"host probe: {probe.name} (trusts busy after "
          f"{probe.busy_trust_idle_s:g}s idle)")
    cost = _best(lambda: probe.sample(now=time.monotonic()), repeats=5)
    print(f"  probe cost: {cost * 1e3:.1f} ms per sample")
    sample = probe.sample(now=time.monotonic(), attributed=True)
    print(f"  gpu busy {sample.gpu_busy_pct}, "
          f"foreign {len(sample.foreign)} process(es), "
          f"vram {sample.foreign_mem_frac if sample.foreign_mem_frac is None else round(sample.foreign_mem_frac, 3)}, "
          f"cpu {sample.cpu_load_per_core if sample.cpu_load_per_core is None else round(sample.cpu_load_per_core, 2)}/core")
    for proc in sample.foreign[:3]:
        print(f"    pid {proc.pid} {proc.name!r} sm={proc.sm_pct} "
              f"mem={(proc.mem_bytes or 0) / 2**20:.0f} MiB")
    if sample.errors:
        print(f"  could not read: {sample.errors}")
    gov = Governor(probe, sample_interval_s=1.0, listen_interval_s=0)
    gov.begin()
    gov.end()
    print(f"  decision: tier {gov.tier} ({gov.stats()['tierName']}), "
          f"duty {gov.duty:.2f} - {gov.reason}")


def overhead() -> None:
    gov = Governor(NullProbe(), sample_interval_s=1e9)
    cost = _best(lambda: (gov.begin(), gov.end()), repeats=200)
    print(f"pacing a unit with no probe: {cost * 1e6:.1f} us "
          f"(begin+end+stats bookkeeping)")


def price() -> None:
    """The same work at full speed and at the floor: same answer, longer wait."""

    class RealClock:
        """Real elapsed time; sleeps are planned but not taken."""

        def __init__(self) -> None:
            self.sleeps: list = []

        def __call__(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            self.sleeps.append(seconds)

    def work(gov: Governor, units: int) -> str:
        digest = hashlib.sha256()
        state = 0.0
        for index in range(units):
            with gov.pace():
                # Fixed work, so the two runs are comparable: a wall-clock
                # deadline would change the arithmetic and prove nothing.
                for _ in range(60_000):
                    state = (state * 1.0000001 + index * 1e-9) % 1.0
                digest.update(f"{state!r}".encode())
        return digest.hexdigest()

    units = 20
    start = time.perf_counter()
    free_hash = work(Governor(NullProbe(), mode="off"), units)
    free = time.perf_counter() - start

    clock = RealClock()
    throttled = Governor(NullProbe(), clock=clock, sleep=clock.sleep,
                         sample_interval_s=1e9, listen_interval_s=0,
                         deep_listen_interval_s=0)
    throttled.duty = throttled.duty_min
    slow_hash = work(throttled, units)

    planned = sum(clock.sleeps)
    print(f"  {units} fixed units: ungoverned {free * 1e3:.0f} ms wall "
          f"({free / units * 1e3:.1f} ms each), identical result "
          f"{free_hash == slow_hash}")
    print(f"  at duty {throttled.duty:.2f}: work {throttled.work_s * 1e3:.0f} ms, "
          f"planned sleep {planned * 1e3:.0f} ms -> "
          f"{(throttled.work_s + planned) / throttled.work_s:.1f}x slower, "
          f"{len(clock.sleeps)} sleeps over {throttled.units} units")


def main() -> None:
    print("== probe cost ==")
    live()
    print("== pacing overhead ==")
    overhead()
    print("== policy trace ==")
    trace()
    print("== what yielding costs ==")
    price()
    print("GOVERNOR_DONE")


if __name__ == "__main__":
    main()
