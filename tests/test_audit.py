from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from metricreplay.audit import run_audit
from metricreplay.cli import run
from metricreplay.data import Sample, load_study
from metricreplay.exact import exact_score
from metricreplay.metrics import ground_truth, partial_area, resize_score_map, threshold_curve
from metricreplay.protocol import Protocol
from metricreplay.report import render_report


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "joint_flip" / "study.json"


class MetricTests(unittest.TestCase):
    def test_resize_preserves_fractional_scores_for_integer_and_float16_inputs(self):
        for dtype in (np.int16, np.float16):
            with self.subTest(dtype=dtype):
                scores = np.array([[0, 1]], dtype=dtype)
                result = resize_score_map(scores, (1, 4), "bilinear")
                np.testing.assert_allclose(result, [[0., 0.25, 0.75, 1.]])

    def test_tied_scores_share_one_threshold_event(self):
        mask = np.array([[True, False]])
        curve = threshold_curve([np.array([[0.5, 0.5]])], [mask], ground_truth([mask], 4, "region"), "nearest")
        self.assertEqual(curve.fpr.tolist(), [0.0, 1.0])
        self.assertEqual(curve.pro.tolist(), [0.0, 1.0])
        linear, truncated = partial_area(curve, 0.30, "linear")
        step, _ = partial_area(curve, 0.30, "step")
        self.assertAlmostEqual(linear, 0.15)
        self.assertEqual(step, 0.0)
        self.assertEqual(truncated.fpr[-1], 0.30)

    def test_exact_area_handles_a_tied_background_and_foreground_threshold(self):
        mask = np.array([[True, False, False, True]])
        scores = np.array([[3, 3, 1, 2]])
        for limit, interpolation, expected in (
            (0.25, "linear", Fraction(1, 8)), (0.25, "step", Fraction(0)),
            (0.75, "linear", Fraction(1, 2)), (0.75, "step", Fraction(1, 3)),
        ):
            with self.subTest(limit=limit, interpolation=interpolation):
                protocol = Protocol("nearest", 4, "region", limit, interpolation)
                self.assertEqual(exact_score([scores], [mask], protocol), expected)

    def test_connectivity_can_interact_with_fpr_limit(self):
        mask = np.zeros((10, 11), dtype=bool)
        mask[1, 1:3] = True
        mask[2:4, 3:7] = True
        a, b = np.zeros(mask.shape), np.zeros(mask.shape)
        a[~mask] = b[~mask] = np.arange(1, 101)
        a[1, 1:3] = 101
        b[2:4, 3:7] = [[90.1, 90.2, 90.3, 90.4], [90.5, 90.6, 0., 0.]]

        for connectivity, expected in ((4, (0.5, 0.25)), (8, (0.2, 0.4))):
            with self.subTest(connectivity=connectivity):
                truth = ground_truth([mask], connectivity, "region")
                scores = [partial_area(threshold_curve([model], [mask], truth, "nearest"), 0.3, "linear")[0] for model in (a, b)]
                np.testing.assert_allclose(scores, expected, atol=1e-12)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.study = load_study(EXAMPLE)

    def test_joint_flip_has_expected_scores_and_unique_minimum(self):
        result = run_audit(self.study)
        rounds = {frozenset(row["changes"]): row for row in result["configurations"]}
        expected = {
            frozenset(): (0.8916666666666667, 0.5),
            frozenset(["fpr_limit"]): (0.6, 0.25),
            frozenset(["region_weighting"]): (0.8166666666666667, 2 / 3),
            frozenset(["fpr_limit", "region_weighting"]): (0.4, 0.5),
        }
        self.assertEqual(set(rounds), set(expected))
        for changes, scores in expected.items():
            np.testing.assert_allclose(list(rounds[changes]["scores"].values()), scores, atol=1e-12)
        self.assertEqual(result["outcome"], "flip")
        self.assertEqual(result["minimum_changes"], 2)
        self.assertEqual(result["witnesses"], [result["target_id"]])
        self.assertEqual(result["valid_combinations"], 4)

    def test_forbidden_mixed_config_is_reported_and_endpoints_are_required(self):
        result = run_audit(replace(self.study, forbidden=[{"fpr_limit": 0.05, "region_weighting": "region"}]))
        self.assertEqual(result["valid_combinations"], 3)
        excluded = [row for row in result["configurations"] if not row["valid"]]
        self.assertEqual(len(excluded), 1)
        self.assertIsNone(excluded[0]["category_results"])
        self.assertEqual(result["minimum_changes"], 2)
        with self.assertRaisesRegex(ValueError, "target protocol is excluded"):
            run_audit(replace(self.study, forbidden=[{"region_weighting": "image"}]))

    def test_reports_ties_and_no_flip_separately(self):
        tie = run_audit(replace(self.study, margin=0.5))
        self.assertEqual(tie["outcome"], "baseline_tie")
        same = run_audit(replace(self.study, target=self.study.baseline))
        self.assertEqual(same["outcome"], "no_flip")
        self.assertIsNone(same["minimum_changes"])

    def test_exact_gap_compares_strictly_to_the_requested_margin(self):
        for margin, expected in ((0.1, "no_flip"), (float(np.nextafter(0.1, 0)), "flip")):
            with self.subTest(margin=margin):
                result = run_audit(replace(self.study, margin=margin))
                target = result["configurations"][-1]
                self.assertEqual(target["gap"], -0.1)
                self.assertEqual(result["outcome"], expected)

    def test_manifest_margin_controls_the_receipt_and_html_category_ranking(self):
        manifest = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        manifest["models"] = {name: str(EXAMPLE.parent / path) for name, path in manifest["models"].items()}
        manifest["masks"] = str(EXAMPLE.parent / manifest["masks"])
        prefix = json.dumps(manifest).removesuffix("}")
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            study = Path(folder) / "study.json"
            receipt = Path(folder) / "report.json"
            report = Path(folder) / "report.html"
            for margin, outcome, winner, status in (
                ("0.099999999999999999", "flip", "Model B", ">Reversal</span>"),
                ("0.09999999999999999", "flip", "Model B", ">Reversal</span>"),
                ("0.1", "no_flip", None, ">Tie in at least one configuration</span>"),
            ):
                with self.subTest(margin=margin):
                    study.write_text(prefix + f', "margin": {margin}}}', encoding="utf-8")
                    self.assertEqual(run(["audit", str(study), "--json", str(receipt), "--html", str(report)]), 0)
                    self.assertEqual(run(["verify", str(study), str(receipt)]), 0)
                    result = json.loads(receipt.read_text(encoding="utf-8"))
                    target = result["configurations"][-1]
                    recorded_margin = result["study"].get("margin_decimal", result["study"]["margin"])
                    self.assertEqual(Decimal(str(recorded_margin)), Decimal(margin))
                    self.assertEqual(result["outcome"], outcome)
                    self.assertEqual(target["winner"], winner)
                    self.assertEqual(target["category_results"]["fixture"], {"gap": -0.1, "winner": winner})
                    source = report.read_text(encoding="utf-8")
                    self.assertIn(f"<dd>{margin}</dd>", source)
                    section = source.split('id="category-title"', 1)[1].split("</section>", 1)[0]
                    self.assertIn(status, section)

    def test_category_gap_is_refined_even_when_the_overall_gap_is_far_from_margin(self):
        mask = np.array([[True, False]])
        maps = np.array([[1., 0.]]), np.array([[0., 1.]])
        samples = (*self.study.samples, Sample("extra", "control", mask, maps))
        study = replace(self.study, samples=samples, margin=Decimal("0.099999999999999999"))

        result = run_audit(study)
        target = result["configurations"][-1]
        self.assertEqual(result["outcome"], "no_flip")
        self.assertEqual(target["winner"], "Model A")
        self.assertEqual(target["category_results"]["fixture"], {"gap": -0.1, "winner": "Model B"})
        section = render_report(result).split('id="category-title"', 1)[1].split("</section>", 1)[0]
        self.assertEqual(section.count(">Reversal</span>"), 1)

    def test_roundoff_does_not_turn_two_exact_ties_into_a_flip(self):
        mask = np.array([[True] * 3 + [False] * 10])
        background = list(range(20, 0, -2))
        maps = tuple(np.array([positive + background]) for positive in ([21, 17, 15], [19, 17, 17]))
        sample = Sample("tied", "fixture", mask, maps)
        baseline = {**self.study.baseline, "fpr_limit": 0.30}
        target = {**baseline, "fpr_limit": 0.70}
        receipt = run_audit(replace(self.study, samples=(sample,), baseline=baseline, target=target, margin=0))

        self.assertEqual(receipt["outcome"], "baseline_tie")
        self.assertEqual(receipt["witnesses"], [])
        for row, expected in zip(receipt["configurations"], (Fraction(4, 9), Fraction(16, 21))):
            self.assertEqual(row["gap"], 0.0)
            self.assertIsNone(row["winner"])
            self.assertEqual(list(row["scores"].values()), [float(expected), float(expected)])

    def test_exact_comparison_keeps_a_real_small_lead(self):
        mask = np.array([[True, False]])
        maps = np.array([[1.0, 1.0]]), np.array([[0.0, 1.0]])
        sample = Sample("small-lead", "fixture", mask, maps)
        protocol = {**self.study.baseline, "fpr_limit": 1e-18}
        study = replace(self.study, samples=(sample,), baseline=protocol, target=protocol, margin=0)

        baseline = run_audit(study)["configurations"][0]
        self.assertEqual(baseline["gap"], 5e-19)
        self.assertEqual(baseline["winner"], "Model A")
        tied = run_audit(replace(study, margin=5e-19))
        self.assertEqual(tied["outcome"], "baseline_tie")

    def test_finds_all_minima_even_when_target_keeps_the_original_order(self):
        def simulated_scores(study, rows, categories):
            for row in rows:
                wins = len(row["changes"]) == 1
                row["category_scores"] = {"fixture": {"Model A": 0.1 if wins else 0.9, "Model B": 0.5}}
            return []

        with patch("metricreplay.audit.score_protocols", side_effect=simulated_scores):
            result = run_audit(self.study)
        self.assertEqual(result["minimum_changes"], 1)
        self.assertEqual(len(result["witnesses"]), 2)
        self.assertFalse(result["configurations"][-1]["flip"])

    def test_cli_reports_replays_and_rejects_tampered_receipt(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            report = Path(folder) / "report.json"
            html = Path(folder) / "report.html"
            code = run(["audit", str(EXAMPLE), "--json", str(report), "--html", str(html), "--fail-on-flip"])
            self.assertEqual(code, 1)
            self.assertIn("Model A", html.read_text(encoding="utf-8"))
            self.assertEqual(run(["verify", str(EXAMPLE), str(report)]), 0)
            tampered = json.loads(report.read_text(encoding="utf-8"))
            report.write_text(json.dumps(tampered, sort_keys=True), encoding="utf-8")
            self.assertEqual(run(["verify", str(EXAMPLE), str(report)]), 0)
            tampered["minimum_changes"] = 1
            report.write_text(json.dumps(tampered), encoding="utf-8")
            self.assertEqual(run(["verify", str(EXAMPLE), str(report)]), 1)
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                run(["audit", str(EXAMPLE), "--html", str(EXAMPLE.parent / "masks.npz")])


if __name__ == "__main__":
    unittest.main()
