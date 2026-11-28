from decimal import Decimal
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import warnings
from zipfile import ZipFile

import numpy as np

from metricreplay.data import load_study, pack_study, read_strict_json


class DataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "study.json"
        self.config = {
            "schema_version": 1,
            "name": "Alignment study",
            "models": {"Zeta": "left.npz", "Alpha": "right.npz"},
            "masks": "masks.npz",
            "samples": {"bottle/z": "bottle", "bottle/a": "bottle"},
            "geometry": "full_frame",
            "baseline": {},
            "target": {},
        }
        self.mask = np.array([[0, 1], [0, 0]], dtype=np.uint8)
        self.persist_manifest()
        self.archive("masks", **{"bottle/z": self.mask, "bottle/a": self.mask})
        self.archive("left", **{"bottle/z": [[2.0]], "bottle/a": [[1.0]]})
        self.archive("right", **{"bottle/a": [[3.0]], "bottle/z": [[4.0]]})

    def persist_manifest(self):
        self.path.write_text(json.dumps(self.config), encoding="utf-8")

    def persist_manifest_with_margin(self, token):
        manifest = json.dumps({**self.config, "margin": None})
        self.path.write_text(manifest.replace('"margin": null', f'"margin": {token}'), encoding="utf-8")

    def archive(self, name, **arrays):
        np.savez_compressed(self.root / f"{name}.npz", **arrays)

    def test_aligns_shuffled_members_by_id_and_preserves_model_order(self):
        study = load_study(self.path)
        self.assertEqual(study.models, ("Zeta", "Alpha"))
        aligned = {sample.id: tuple(array.item() for array in sample.maps) for sample in study.samples}
        self.assertEqual(aligned, {"bottle/a": (1.0, 3.0), "bottle/z": (2.0, 4.0)})
        self.assertEqual(study.samples[0].mask.dtype, np.bool_)
        self.assertFalse(study.samples[0].mask.flags.writeable)
        self.assertEqual(study.source_files[0], self.path.resolve())
        self.assertEqual(
            study.inputs["models_sha256"]["Zeta"],
            hashlib.sha256((self.root / "left.npz").read_bytes()).hexdigest(),
        )

    def test_rejects_a_missing_id_and_an_extra_id(self):
        self.archive("right", **{"bottle/a": [[3.0]], "bottle/unexpected": [[4.0]]})
        with self.assertRaisesRegex(ValueError, r"missing .*bottle/z.*extra .*bottle/unexpected"):
            load_study(self.path)

    def test_rejects_duplicate_members_and_json_keys(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with ZipFile(self.root / "masks.npz", "a") as archive:
                archive.writestr("bottle/z.npy", b"duplicate")
        with self.assertRaisesRegex(ValueError, "duplicate entries"):
            load_study(self.path)
        self.path.write_text('{"samples":{"a":"first","a":"second"}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key 'a'"):
            load_study(self.path)

    def test_preserves_exact_margin_without_changing_protocol_number_types(self):
        self.config["baseline"] = {"fpr_limit": 0.3, "connectivity": 4}
        self.config["target"] = {"fpr_limit": 0.1}
        self.config["forbidden"] = [{"fpr_limit": 0.05}]
        token = "0.099999999999999999"
        self.persist_manifest_with_margin(token)

        study = load_study(self.path)
        self.assertIsInstance(study.margin, Decimal)
        self.assertEqual(study.margin, Decimal(token))
        for protocol, expected in ((study.baseline, 0.3), (study.target, 0.1), (study.forbidden[0], 0.05)):
            self.assertIs(type(protocol["fpr_limit"]), float)
            self.assertEqual(protocol["fpr_limit"], expected)
        self.assertIs(type(study.baseline["connectivity"]), int)
        self.assertIs(type(read_strict_json(self.path)["margin"]), float)

    def test_validates_margin_before_rounding_to_float64(self):
        self.assertEqual(load_study(self.path).margin, Decimal("1e-9"))
        for token in ("9007199254740993", "1e-10000"):
            with self.subTest(token=token):
                self.persist_manifest_with_margin(token)
                self.assertEqual(load_study(self.path).margin, Decimal(token))
        for token in ("true", '"0.1"', "null", "-1e-10000", "-0.1", "1e10000"):
            with self.subTest(token=token):
                self.persist_manifest_with_margin(token)
                with self.assertRaisesRegex(ValueError, "margin must be a finite nonnegative number"):
                    load_study(self.path)

    def test_rejects_invalid_arrays(self):
        for invalid in (np.array([[float("inf")]]), np.array([[1 + 2j]]), np.array([1.0]), np.empty((0, 2))):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                self.archive("left", **{"bottle/z": invalid, "bottle/a": [[1.0]]})
                with self.assertRaisesRegex(ValueError, "finite real scores|nonempty 2D array"):
                    load_study(self.path)
        self.archive("masks", **{"bottle/z": [[0, 255]], "bottle/a": self.mask})
        with self.assertRaisesRegex(ValueError, "boolean or 0/1"):
            load_study(self.path)
        self.archive("masks", **{"bottle/z": [[0]], "bottle/a": [[0]]})
        with self.assertRaisesRegex(ValueError, "at least one positive pixel"):
            load_study(self.path)

    def test_preserves_scores_representable_as_float64(self):
        for dtype in (np.float16, np.float64, np.longdouble):
            with self.subTest(dtype=dtype):
                scores = np.array([[0.25, 1.5]], dtype=dtype)
                self.archive("left", **{"bottle/z": scores, "bottle/a": [[1.0]]})
                study = load_study(self.path)
                restored = study.samples[1].maps[0]
                np.testing.assert_array_equal(restored, scores)
                self.assertEqual(restored.dtype, scores.dtype)

    def test_preserves_exact_wide_integer_scores_for_pack_and_load(self):
        signed = np.array([[-2 ** 63, -2 ** 54], [2 ** 54, 2 ** 63 - 2 ** 10]], dtype=np.int64)
        unsigned = np.array([[0, 2 ** 63], [2 ** 63 + 2 ** 11, 2 ** 64 - 2 ** 11]], dtype=np.uint64)
        np.save(self.root / "mask.npy", self.mask)
        np.save(self.root / "left.npy", signed)
        np.save(self.root / "right.npy", unsigned)
        manifest = self.root / "samples.csv"
        manifest.write_text(
            "id,category,mask,left,right\nbottle/001,bottle,mask.npy,left.npy,right.npy\n",
            encoding="utf-8",
        )

        with np.errstate(invalid="raise"):
            packed = pack_study(manifest, self.root / "packed", "Wide integer scores", "A", "B")
            study = load_study(packed)
        for restored, original in zip(study.samples[0].maps, (signed, unsigned)):
            np.testing.assert_array_equal(restored, original)
            self.assertEqual(restored.dtype, original.dtype)

    def test_rejects_lossy_float64_conversions_for_pack_and_load(self):
        wider = np.finfo(np.longdouble)
        binary64 = np.finfo(np.float64)
        cases = {
            "rounded signed integer": np.array([[2 ** 53 + 1]], dtype=np.int64),
            "rounded negative integer": np.array([[-2 ** 53 - 1]], dtype=np.int64),
            "rounded signed upper bound": np.array([[2 ** 63 - 1]], dtype=np.int64),
            "rounded unsigned upper bound": np.array([[2 ** 64 - 1]], dtype=np.uint64),
        }
        if wider.nmant > binary64.nmant:
            next_score = np.nextafter(np.longdouble(1), np.longdouble(2))
            cases["rounded"] = np.array([[np.longdouble(1), next_score]])
        if wider.maxexp > binary64.maxexp:
            cases["overflow"] = np.array([[wider.max]])
        if wider.minexp < binary64.minexp - binary64.nmant:
            cases["underflow"] = np.array([[wider.tiny]])
        np.save(self.root / "mask.npy", self.mask)
        np.save(self.root / "right.npy", np.array([[0.75]]))
        manifest = self.root / "samples.csv"
        manifest.write_text(
            "id,category,mask,left,right\nbottle/001,bottle,mask.npy,left.npy,right.npy\n",
            encoding="utf-8",
        )
        output = self.root / "packed"
        message = "not exactly representable as float64"
        for case, scores in cases.items():
            with self.subTest(case=case), np.errstate(over="raise", under="raise", invalid="raise"):
                self.archive("left", **{"bottle/z": scores, "bottle/a": [[1.0]]})
                with self.assertRaisesRegex(ValueError, message):
                    load_study(self.path)
                np.save(self.root / "left.npy", scores)
                with self.assertRaisesRegex(ValueError, message):
                    pack_study(manifest, output, "Imported", "A", "B")
                self.assertFalse(output.exists())

    def test_category_assignment_changes_input_evidence(self):
        original = load_study(self.path)
        self.config["samples"]["bottle/z"] = "different category"
        self.persist_manifest()
        regrouped = load_study(self.path)
        self.assertEqual(original.inputs["models_sha256"], regrouped.inputs["models_sha256"])
        self.assertNotEqual(original.inputs["samples_sha256"], regrouped.inputs["samples_sha256"])

    def test_packs_csv_with_relative_paths_and_preserves_existing_output(self):
        inputs = self.root / "inputs"
        inputs.mkdir()
        np.save(inputs / "m.npy", self.mask)
        np.save(inputs / "l.npy", np.array([[0.25]]))
        np.save(inputs / "r.npy", np.array([[0.75]]))
        manifest = self.root / "samples.csv"
        manifest.write_text(
            "id,category,mask,left,right\nbottle/001,bottle,inputs/m.npy,inputs/l.npy,inputs/r.npy\n",
            encoding="utf-8",
        )
        output = self.root / "packed"
        packed = pack_study(manifest, output, "Imported", "A", "B")
        study = load_study(packed)
        self.assertEqual(study.name, "Imported")
        self.assertEqual(study.samples[0].id, "bottle/001")
        np.testing.assert_array_equal(study.samples[0].mask, self.mask)
        self.assertEqual(tuple(array.item() for array in study.samples[0].maps), (0.25, 0.75))
        before = packed.read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            pack_study(manifest, output, "Overwrite", "A", "B")
        self.assertEqual(packed.read_bytes(), before)
