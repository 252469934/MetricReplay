import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import warnings
from zipfile import ZipFile

import numpy as np

from metricreplay.data import load_study, pack_study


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
