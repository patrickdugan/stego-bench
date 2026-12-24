"""Tests for PKNT III gauge invariance, negative metric results, and BPD transport."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from gauge_audit import GAUGE_SPECS, run_pknt_gauge_audit

HERE = Path(__file__).resolve().parent


class PKNTGaugeAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = run_pknt_gauge_audit()

    def test_all_admissible_gauges_preserve_scores_decisions_and_conflicts(self) -> None:
        expected_conflicts = [
            "s0:cache:cut2:++-",
            "s0:cache:cut2:-+-",
            "s3:both:cut1:-++",
            "s3:both:cut2:+++",
            "s3:cache:cut3:--+",
        ]
        for spec in GAUGE_SPECS:
            name = spec["name"]
            g = self.data["gauges"][name]
            with self.subTest(gauge=name):
                # Interval arithmetic enclosures match to within a few 2^-72 ticks (0 gap for exact B_6/O(2))
                self.assertLessEqual(g["max_center_score_gap_ticks"], 4)
                self.assertEqual(g["withdrawal_disagree_pairs"], 0)
                self.assertEqual(g["aligned_cue_disagree_pairs"], 0)
                self.assertEqual(g["opposite_cue_conflict_count"], 5)
                self.assertEqual(g["opposite_cue_conflict_keys"], expected_conflicts)
                self.assertEqual(g["prefix_rounding_equal_counts_k0_to_k7"], [5, 4, 4, 2, 2, 1, 0, 0])
                self.assertEqual(g["score_runs_matches"], "60/60")
                self.assertEqual(g["affine_status_matches"], "60/60")
                self.assertTrue(g["seed3_cache_pm_transported_strip_verified"])

    def test_bpd_readout_fiber_transport_vs_untransported_corruption(self) -> None:
        # Under unimodular shear (non-orthogonal GL_2), un-transported shift leaks readout,
        # while gauge-transported shift G*Delta has EXACT 0 readout leakage and exact next-score match!
        shear = self.data["gauges"]["gl2_unimodular_shear"]
        for row in shear["bpd_patch_transport_check"]:
            self.assertGreater(row["untransported_readout_leakage"], 0.0)
            self.assertEqual(row["transported_readout_leakage"], 0.0)
            self.assertLessEqual(row["transported_next_score_gap_ticks"], 4)
            self.assertGreater(row["untransported_next_score_gap_ticks"], 0)

    def test_bpd_gramian_rank_invariant_but_eigenvalues_change_under_shear(self) -> None:
        # Orthogonal O(2) preserves both rank and eigenvalue (ratio ~ 1.0)
        rot = self.data["gauges"]["o2_rotation_90"]
        for row in rot["bpd_gramian_check"]:
            self.assertTrue(row["rank_invariant"])
            self.assertAlmostEqual(row["eigenvalue_ratio"], 1.0, places=5)

        # Unimodular shear preserves rank identically, yet strictly changes eigenvalues!
        shear = self.data["gauges"]["gl2_unimodular_shear"]
        for row in shear["bpd_gramian_check"]:
            self.assertTrue(row["rank_invariant"])
            self.assertNotAlmostEqual(row["eigenvalue_ratio"], 1.0, places=2)

    def test_attention_scaling_breaks_unnormalized_secant_prior_ratio(self) -> None:
        neg = self.data["secant_attention_scaling_negative_result"]
        self.assertEqual(neg["sweep"]["2^22"]["pairs_dropping_below_1_0_with_fixed_box_radius"], "38/64")
        self.assertEqual(neg["sweep"]["2^26"]["pairs_dropping_below_1_0_with_fixed_box_radius"], "59/64")
        self.assertEqual(neg["sweep"]["2^36"]["pairs_dropping_below_1_0_with_fixed_box_radius"], "64/64")
        self.assertLess(neg["sweep"]["2^36"]["min_budget_ppm"], 100)

    def test_inconsistent_visit_gauge_corrupts_scores_and_flips_signs(self) -> None:
        inc = self.data["inconsistent_visit_gauge_negative_control"]
        self.assertGreater(inc["sign_flips"], 0)
        self.assertGreater(inc["max_abs_score_error"], 1.0)

    def test_audit_separation_summary(self) -> None:
        sep = self.data["audit_separation_summary"]
        self.assertEqual(sep["separation_verdict"], "SEPARATED_EXACTLY")
        self.assertTrue(sep["surviving_all_4_admissible_gauges"])
        self.assertEqual(sep["harmless_coordinate_change_pairs_tested"], 16)
        self.assertEqual(sep["harmless_pairs_with_zero_behavioral_conflict"], 16)

    def test_committed_evidence_matches_fresh_replay(self) -> None:
        ev_path = HERE / "evidence.json"
        if ev_path.exists():
            saved = json.loads(ev_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, self.data)


if __name__ == "__main__":
    unittest.main()
