"""Tests for priced divergence reports and for a duel that stops blocking."""

import unittest

from .duel import DuelError
from .duel_registry import DuelRegistry, DuelState
from .duel_standing import DuelRefused, StandingLedger


def _open(reg, round_no=1, a="da", b="db", **kw):
    return reg.open(round_no=round_no, base_revision="rev", delta_a=a, delta_b=b,
                    author_a="alice", author_b="bob", eval_hash="eh",
                    reason="gate disagreement", **kw)


class StandingTest(unittest.TestCase):
    def test_a_new_reporter_may_report(self):
        ledger = StandingLedger()
        allowed, why = ledger.can_report("mallory")
        self.assertTrue(allowed)
        self.assertEqual(why, "")

    def test_the_open_cap_refuses_a_third_unresolved_report(self):
        ledger = StandingLedger(max_open=2)
        ledger.record_open("m", "d1")
        ledger.record_open("m", "d2")
        allowed, why = ledger.can_report("m")
        self.assertFalse(allowed)
        self.assertIn("cap 2", why)
        self.assertEqual(ledger.standing("m")["open"], 2)

    def test_an_upheld_report_returns_the_slot(self):
        ledger = StandingLedger(max_open=1)
        ledger.record_open("m", "d1")
        self.assertFalse(ledger.can_report("m")[0])
        ledger.record_upheld("m", "d1")
        self.assertTrue(ledger.can_report("m")[0])
        self.assertEqual(ledger.standing("m")["upheld"], 1)

    def test_mostly_dismissed_reports_stop_being_accepted(self):
        ledger = StandingLedger(max_open=1, min_sample=4, dismiss_ratio=0.5)
        for i in range(4):
            ledger.record_open("spammer", f"d{i}")
            ledger.record_dismissed("spammer", f"d{i}")
        allowed, why = ledger.can_report("spammer")
        self.assertFalse(allowed)
        self.assertIn("100% of 4 decided", why)

    def test_a_good_record_keeps_reporting(self):
        ledger = StandingLedger(max_open=1, min_sample=4, dismiss_ratio=0.5)
        for i in range(6):
            ledger.record_open("honest", f"d{i}")
            ledger.record_upheld("honest", f"d{i}")
        self.assertTrue(ledger.can_report("honest")[0])

    def test_the_window_forgets_old_reports(self):
        ledger = StandingLedger(max_open=1, min_sample=2, dismiss_ratio=0.5,
                                window_seconds=600.0)
        ledger.record_open("m", "d1", now=1_000.0)
        ledger.record_dismissed("m", "d1", now=1_000.0)
        ledger.record_open("m", "d2", now=1_001.0)
        ledger.record_dismissed("m", "d2", now=1_001.0)
        self.assertFalse(ledger.can_report("m", now=1_002.0)[0])
        # 700 s later both outcomes are outside the window
        self.assertTrue(ledger.can_report("m", now=1_701.0)[0])

    def test_record_open_refuses_when_the_ledger_says_no(self):
        ledger = StandingLedger(max_open=1)
        ledger.record_open("m", "d1")
        with self.assertRaises(DuelRefused):
            ledger.record_open("m", "d2")

    def test_the_registry_charges_the_report_to_the_reporter(self):
        reg, ledger = DuelRegistry(), StandingLedger(max_open=1)
        _open(reg, reporter="mallory", standing=ledger)
        self.assertEqual(ledger.standing("mallory")["open"], 1)
        with self.assertRaises(DuelRefused):
            _open(reg, a="dc", b="dd", reporter="mallory", standing=ledger)
        # the refused report must not create a case
        self.assertEqual(len(reg.cases()), 1)

    def test_an_existing_pair_does_not_double_charge(self):
        reg, ledger = DuelRegistry(), StandingLedger(max_open=5)
        _open(reg, reporter="m", standing=ledger)
        _open(reg, reporter="m", standing=ledger)
        self.assertEqual(ledger.standing("m")["open"], 1)


class ExpiryTest(unittest.TestCase):
    def test_a_duel_nobody_arbitrated_stops_blocking(self):
        reg = DuelRegistry()
        case = _open(reg)
        self.assertEqual(reg.blocked_delta_hashes(), {"da", "db"})
        released = reg.expire_pending(timeout_s=60.0, now=case.created_at + 120.0)
        self.assertEqual(released, [case.duel_id])
        self.assertEqual(reg.blocked_delta_hashes(), set())
        self.assertIn("expired", reg.get(case.duel_id).note)

    def test_a_fresh_duel_keeps_blocking(self):
        reg = DuelRegistry()
        case = _open(reg)
        self.assertEqual(reg.expire_pending(timeout_s=60.0, now=case.created_at + 10.0), [])
        self.assertEqual(reg.blocked_delta_hashes(), {"da", "db"})

    def test_a_resolved_duel_is_never_expired(self):
        reg = DuelRegistry()
        case = _open(reg)
        case.state = DuelState.RESOLVED
        self.assertEqual(reg.expire_pending(timeout_s=1.0, now=case.created_at + 999.0), [])

    def test_zero_timeout_releases_nothing(self):
        reg = DuelRegistry()
        _open(reg)
        self.assertEqual(reg.expire_pending(timeout_s=0.0), [])

    def test_the_blocked_set_survives_a_round_filter(self):
        reg = DuelRegistry()
        case = _open(reg, round_no=7)
        reg.expire_pending(timeout_s=30.0, now=case.created_at + 60.0)
        self.assertEqual(reg.blocked_delta_hashes(7), set())


if __name__ == "__main__":
    unittest.main()
