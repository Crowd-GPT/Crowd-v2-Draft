"""How fast is the canonical merge, and does bf16 state lose updates?

Run: python -m v2.bench_merge [n]
"""
import sys
import time

from v2 import determinism as D


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    import random
    rng = random.Random(0)
    base = D.quantize([rng.uniform(-2, 2) for _ in range(n)])
    delta = D.quantize([rng.uniform(-1, 1) / 1000.0 for _ in range(n)])

    t0 = time.perf_counter(); D.apply_delta(base[:20000], delta[:20000]); ref_small = time.perf_counter() - t0
    per_elem = ref_small / min(n, 20000)
    print(f"reference  {per_elem*1e6:.3f} us/element  -> {per_elem*657_787_392/60:.1f} min at 657.8 M")

    if not D.HAS_NUMPY:
        print("numpy not available; vector path skipped")
        return
    import numpy as np
    b = np.asarray(base, dtype=np.uint16)
    d = np.asarray(delta, dtype=np.uint16)
    t0 = time.perf_counter(); out = D.apply_delta_array(b, d); vec = time.perf_counter() - t0
    print(f"vector     {vec:.3f} s for {n:,}  -> {vec*657_787_392/n:.1f} s at 657.8 M")
    print(f"speedup    {per_elem*n/vec:.0f}x")

    t0 = time.perf_counter(); nb, res = D.merge_with_residual(b, d); mr = time.perf_counter() - t0
    print(f"merge+residual {mr:.3f} s for {n:,}  -> {mr*657_787_392/n:.1f} s at 657.8 M")

    same = [int(x) for x in out[:5000]] == list(D.apply_delta(base[:5000], delta[:5000]))
    print(f"vector == reference on 5,000 samples: {same}")
    print(f"state hash {D.hash_bits(out[:200000])[:16]} (first 200k)")


if __name__ == "__main__":
    main()
