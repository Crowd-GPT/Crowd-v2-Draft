"""The loss-parity harness, and the merge behaviour it depends on.

Two kinds of test. The first checks the four merge regimes against arithmetic
rather than against each other: with a delta that is exactly representable in
bf16 but smaller than the spacing of the bf16 grid at the base value, a plain
ratchet *cannot* accumulate it while an fp32 accumulator must. That is the
mechanism behind the measured result, so it is pinned directly rather than
inferred from a training run.

The second kind runs the harness itself, gated on torch, to make sure the report
has the shape the CLI and the PR quote, and that a fixed seed reproduces.
"""
from __future__ import annotations

import contextlib
import io
import unittest

from v2 import determinism as D
from v2.loss_parity import MergeState, REGIMES

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:  # pragma: no cover - v2 requires numpy in practice
    np = None
    HAS_NUMPY = False

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:  # pragma: no cover - the ROCm host has torch, CI may not
    HAS_TORCH = False

# 2**-8 is exactly representable in bf16 but is a quarter of the 2**-7 spacing
# at 1.0, so eight of them sum to 2**-5 while a grid-rounded ratchet disagrees.
SMALL = 2.0 ** -8


@unittest.skipUnless(HAS_NUMPY, "numpy is required")
class MergeStateTest(unittest.TestCase):
    def state(self, regime: str, value: float = 1.0, count: int = 4) -> MergeState:
        base = np.asarray([D.float_to_bf16_bits(value)] * count, dtype=np.uint16)
        return MergeState(base, regime=regime)

    def small_delta(self, count: int = 4) -> np.ndarray:
        return np.asarray([D.float_to_bf16_bits(SMALL)] * count, dtype=np.uint16)

    def test_an_unknown_regime_is_refused(self):
        with self.assertRaises(ValueError):
            self.state("bf16-sometimes")

    def test_every_regime_starts_from_the_published_state(self):
        for regime in REGIMES:
            with self.subTest(regime=regime):
                floats = self.state(regime).floats()
                self.assertAlmostEqual(float(floats[0]), 1.0, places=6)

    def test_a_ratchet_cannot_accumulate_a_quarter_ulp_each_round(self):
        # The mechanism the loss run measures: bf16 state + bf16 delta rounds
        # back to where it started, so repeated small updates freeze the weight.
        exact = self.state("exact")
        ratchet = self.state("ratchet")
        for _ in range(8):
            exact.apply(self.small_delta())
            ratchet.apply(self.small_delta())
        self.assertAlmostEqual(float(exact.floats()[0]), 1.0 + 8 * SMALL, places=6)
        self.assertLess(float(ratchet.floats()[0]), float(exact.floats()[0]))

    def test_residual_and_master_keep_what_the_ratchet_drops(self):
        states = {name: self.state(name)
                  for name in ("exact", "residual", "master", "ratchet")}
        for _ in range(8):
            for state in states.values():
                state.apply(self.small_delta())
        target = float(states["exact"].floats()[0])
        self.assertAlmostEqual(float(states["master"].floats()[0]), target,
                               places=6)
        # residual publishes bf16 too, so it lands on the grid next to target
        self.assertAlmostEqual(float(states["residual"].floats()[0]), target,
                               delta=2.0 ** -7)
        self.assertLess(float(states["ratchet"].floats()[0]), target)

    def test_the_published_state_stays_bf16(self):
        state = self.state("exact")
        state.apply(self.small_delta())
        self.assertEqual(state.bits.dtype, np.uint16)
        self.assertAlmostEqual(float(D.dequantize(state.bits[:1])[0]),
                               float(state.floats()[0]), delta=2.0 ** -7)

    def test_a_delta_of_the_wrong_shape_is_refused(self):
        with self.assertRaises(ValueError):
            self.state("ratchet").apply(self.small_delta(count=3))

    def test_rounds_are_counted(self):
        state = self.state("residual")
        for _ in range(3):
            state.apply(self.small_delta())
        self.assertEqual(state.stats(), {"regime": "residual", "rounds": 3})


@unittest.skipUnless(HAS_NUMPY and HAS_TORCH, "the harness needs numpy and torch")
class TrainingTest(unittest.TestCase):
    def run_small(self, **kwargs) -> dict:
        from v2.loss_parity import run
        options = dict(regimes=("exact", "ratchet"), seeds=(0,), rounds=2,
                       peers=2, inner_steps=1, batch=4, eval_batches=1)
        options.update(kwargs)
        return run(**options)

    def test_the_report_has_the_shape_the_cli_prints(self):
        report = self.run_small()
        self.assertEqual(report["rounds"], 2)
        self.assertEqual(list(report["seeds"]), [0])
        self.assertEqual(set(report["regimes"]), {"exact", "ratchet"})
        # rounds * peers * inner_steps * batch * (seq - 1)
        self.assertEqual(report["tokensPerRegime"], 2 * 2 * 1 * 4 * 15)
        self.assertIn("paired", report)
        # _paired compares everything against exact, so exact has no entry of its own.
        self.assertNotIn("exact", report["paired"])

    def test_a_fixed_seed_reproduces_the_loss(self):
        first = self.run_small()
        second = self.run_small()
        self.assertEqual(first["regimes"]["exact"]["loss"],
                         second["regimes"]["exact"]["loss"])

    def test_the_paired_comparison_uses_one_difference_per_seed(self):
        report = self.run_small(seeds=(0, 1))
        self.assertEqual(len(report["paired"]["ratchet"]["diffs"]), 2)
        self.assertGreaterEqual(report["paired"]["ratchet"]["spread"], 0.0)


@unittest.skipUnless(HAS_NUMPY and HAS_TORCH, "the harness needs numpy and torch")
class CliTest(unittest.TestCase):
    def test_one_round_prints_a_table_and_the_sentinel(self):
        from v2.loss_parity import main
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["--rounds", "1", "--seeds", "1",
                         "--regime", "exact", "--regime", "ratchet"])
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("LOSS_PARITY_DONE", text)
        self.assertIn("ratchet", text)


if __name__ == "__main__":
    unittest.main()
