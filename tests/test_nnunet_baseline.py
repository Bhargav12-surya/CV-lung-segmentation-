"""Synthetic checks for the held-out-safe native-grid nnU-Net adapter."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

import lung_ct_segmentation as pipeline
from scripts import nnunet_baseline as bridge


class NativeDICOMTests(unittest.TestCase):
    def test_original_ct_export_orders_slices_and_never_opens_rtstruct(self):
        import pydicom

        with tempfile.TemporaryDirectory(prefix="nnunet-native-dicom-") as temporary:
            root = Path(temporary)
            # The project's existing CT+RTSTRUCT integration helper creates a
            # synthetic geometrically aligned reference, not a real patient.
            self.assertGreater(pipeline.dicom_self_test(root)["synthetic_roundtrip_dice"], .9)
            files = sorted((root / "dicom-fixture").glob("*.dcm"), reverse=True)
            series = str(pydicom.dcmread(files[0], stop_before_pixels=True).SeriesInstanceUID)
            identities = [pipeline.file_identity(p) for p in files + [root / "fixture-rt.dcm"]]
            record = {"case_id": "synthetic-dicom", "source_identity": series, "route": "raw"}
            metadata = {"sources": identities, "acquisition": {"series_uid": series},
                        "native_grid": {"size_xyz": [20, 20, 5], "spacing_xyz_mm": [1., 1., 3.],
                                        "origin_xyz_mm": [10., -20., 30.],
                                        "direction_xyz": [1., 0., 0., 0., 1., 0., 0., 0., 1.]}}
            # If CT-only validation export tried to read the actual RTSTRUCT,
            # this nonexistent sentinel would fail the export.
            metadata["sources"][-1] = {"path": str(root / "no-rtstruct-access.dcm")}
            with patch.object(pipeline, "read_raw_case", side_effect=AssertionError("Must read only CT")):
                native = bridge.native_ct(record, metadata)
            np.testing.assert_array_equal(sitk.GetArrayFromImage(native)[:, 0, 0], [0, 2, 4, 6, 8])


class NNUNetBaselineTests(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[1] / "outputs" / "verification"
        temporary_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="nnunet-baseline-", dir=temporary_root)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest_path = self.root / "manifest.json"
        self.split_path = self.root / "split.json"
        self.dataset = self.root / "Dataset501_SyntheticGTV"
        self.predictions = self.root / "predictions"
        self.predictions.mkdir()
        self.output = self.root / "validation"
        self.original_images = {}
        self.original_image_paths = {}
        self.reference = np.zeros((4, 5, 6), dtype=np.uint8)
        self.reference[1:3, 2:4, 1:4] = 1
        self.settings = {"cache_schema": pipeline.CACHE_SCHEMA, "target_roi": "GTV-1",
                         "source_hash": "sha256", "release": "synthetic",
                         "spacing_zyx_mm": [2.5, 1.0, 1.0],
                         "boundary_width_mm": 2.0, "crop": "none_full_volume"}
        records = [self.create_case("train-one", 0), self.create_case("val-one", 1)]
        # Test export must not check this non-existent cache or its raw source.
        records.append({"case_id": "test-one", "patient_id": "patient-test-one", "route": "paired",
                        "annotation_status": "positive", "source_identity": "test-source",
                        "cache_dir": "cases/non-existent", "fingerprint": "test-fingerprint"})
        self.manifest = {"schema": pipeline.CACHE_SCHEMA, "settings": self.settings, "records": records}
        self.manifest["fingerprint"] = pipeline.stable_hash({"settings": self.settings, "records": records})
        pipeline.atomic_json(self.manifest_path, self.manifest)
        self.split = {"version": 1, "seed": 42, "fold": 0, "folds": 1,
                      "manifest_fingerprint": self.manifest["fingerprint"], "partitions": {
                          "train": ["train-one"], "val": ["val-one"], "test": ["test-one"], "external": []}}
        self.save_split()

    def save_split(self):
        self.split["fingerprint"] = pipeline.stable_hash(
            {k: v for k, v in self.split.items() if k != "fingerprint"})
        pipeline.atomic_json(self.split_path, self.split)

    def create_case(self, case_id, offset):
        hu = np.arange(self.reference.size, dtype=np.float32).reshape(self.reference.shape) - 500 + offset
        image = sitk.GetImageFromArray(hu)
        image.SetSpacing((.8, 1.1, 3.2))
        image.SetOrigin((12., -31., 5. + offset))
        image.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
        image_path = self.root / f"{case_id}-source-ct.nii.gz"
        mask_path = self.root / f"{case_id}-source-mask.nii.gz"
        sitk.WriteImage(image, str(image_path))
        mask = sitk.GetImageFromArray(self.reference)
        mask.CopyInformation(image)
        sitk.WriteImage(mask, str(mask_path))
        image = sitk.ReadImage(str(image_path))
        self.original_images[case_id] = image
        self.original_image_paths[case_id] = image_path
        identities = [pipeline.file_identity(path) for path in (image_path, mask_path)]
        patient_id = f"patient-{case_id}"
        fingerprint = pipeline.stable_hash({"sources": identities, "settings": self.settings,
                                            "status": "positive", "case_id": case_id, "patient_id": patient_id})
        relative = Path("cases") / f"{case_id}-{fingerprint[:12]}"
        cache = self.root / relative
        cache.mkdir(parents=True)
        native_mask = cache / "native_mask.npy"
        np.save(native_mask, self.reference, allow_pickle=False)
        source_identity = identities[0]["sha256"]
        spacing = list(image.GetSpacing())[::-1]
        native_grid = pipeline.grid_dict(image)
        metadata = {"schema": pipeline.CACHE_SCHEMA, "fingerprint": fingerprint, "case_id": case_id,
                    "patient_id": patient_id, "annotation_status": "positive", "native_grid": native_grid,
                    "native_spacing_zyx_mm": spacing, "sources": identities,
                    "source_identity": source_identity, "settings": self.settings,
                    "native_reference_volume_ml": float(self.reference.sum() * np.prod(spacing) / 1000)}
        pipeline.atomic_json(cache / "metadata.json", metadata)
        pipeline.atomic_json(cache / "complete.json", {"fingerprint": fingerprint,
                            "files": {"native_mask.npy": native_mask.stat().st_size,
                                      "metadata.json": (cache / "metadata.json").stat().st_size}})
        return {"case_id": case_id, "patient_id": patient_id, "route": "paired",
                "annotation_status": "positive", "source_identity": source_identity,
                "cache_dir": relative.as_posix(), "fingerprint": fingerprint,
                "native_spacing_zyx_mm": spacing, "native_shape_zyx": list(self.reference.shape),
                "reference_volume_ml": metadata["native_reference_volume_ml"]}

    def export(self):
        return bridge.export_dataset(self.manifest_path, self.split_path, self.dataset)

    def score(self):
        return bridge.score_validation(self.manifest_path, self.split_path, self.dataset,
                                       self.predictions, self.output)

    def write_prediction(self, name="val-one", array=None, origin_shift=0.):
        image = sitk.GetImageFromArray(self.reference if array is None else array)
        image.CopyInformation(self.original_images["val-one"])
        x, y, z = image.GetOrigin()
        image.SetOrigin((x + origin_shift, y, z))
        sitk.WriteImage(image, str(self.predictions / f"{name}.nii.gz"))

    def test_native_export_preserves_ct_geometry_and_never_exposes_val_labels_or_test(self):
        self.export()
        self.assertEqual({p.name for p in (self.dataset / "imagesTr").glob("*.nii.gz")},
                         {"train-one_0000.nii.gz"})
        self.assertEqual({p.name for p in (self.dataset / "labelsTr").glob("*.nii.gz")}, {"train-one.nii.gz"})
        self.assertEqual({p.name for p in (self.dataset / "imagesTs").glob("*.nii.gz")}, {"val-one_0000.nii.gz"})
        self.assertFalse(list(self.dataset.rglob("test-one*")))
        self.assertFalse((self.dataset / "labelsTs").exists())
        for split_folder, cid in (("imagesTr", "train-one"), ("imagesTs", "val-one")):
            exported = sitk.ReadImage(str(self.dataset / split_folder / f"{cid}_0000.nii.gz"))
            original = self.original_images[cid]
            self.assertTrue(pipeline.grids_equal(original, exported))
            np.testing.assert_array_equal(sitk.GetArrayFromImage(exported), sitk.GetArrayFromImage(original))
        exported_mask = sitk.ReadImage(str(self.dataset / "labelsTr" / "train-one.nii.gz"))
        self.assertTrue(pipeline.grids_equal(self.original_images["train-one"], exported_mask))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(exported_mask), self.reference)
        dataset = pipeline.load_json(self.dataset / "dataset.json")
        self.assertEqual(dataset["channel_names"], {"0": "CT"})
        self.assertEqual(dataset["numTraining"], 1)
        self.assertEqual(dataset["file_ending"], ".nii.gz")
        self.assertEqual(set(dataset["labels"].values()), {0, 1})
        self.assertTrue((self.dataset / "baseline_export.json").is_file())

    def test_export_rejects_split_leakage(self):
        self.split["partitions"]["val"].append("train-one")
        self.save_split()
        with self.assertRaises(pipeline.UserError):
            self.export()
        self.assertFalse((self.dataset / "baseline_export.json").exists())

    def test_export_does_not_overwrite_existing_dataset(self):
        self.export()
        json_before = (self.dataset / "dataset.json").read_bytes()
        with self.assertRaises(pipeline.UserError):
            self.export()
        self.assertEqual((self.dataset / "dataset.json").read_bytes(), json_before)

    def test_export_rejects_changed_source(self):
        source = self.original_images["train-one"] + 1.0
        sitk.WriteImage(source, str(self.original_image_paths["train-one"]))
        with self.assertRaises(pipeline.UserError):
            self.export()
        self.assertFalse((self.dataset / "baseline_export.json").exists())

    def test_scoring_perfect_prediction_matches_native_reference(self):
        self.export()
        self.write_prediction()
        self.score()
        rows = pipeline.load_json(self.output / "patient_metrics.json")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["case_id"], "val-one")
        self.assertEqual(rows[0]["dice"], 1.)
        self.assertEqual(rows[0]["hd95_mm"], 0.)
        with self.assertRaises(pipeline.UserError):
            self.score()

    def test_scoring_rejects_missing_or_extra_predictions(self):
        self.export()
        with self.assertRaises(pipeline.UserError):
            self.score()
        self.assertFalse((self.output / "patient_metrics.json").exists())
        self.write_prediction()
        self.write_prediction("test-one")
        with self.assertRaises(pipeline.UserError):
            self.score()
        self.assertFalse((self.output / "patient_metrics.json").exists())

    def test_scoring_rejects_wrong_physical_grid(self):
        self.export()
        self.write_prediction(origin_shift=3.)
        with self.assertRaises(pipeline.UserError):
            self.score()
        self.assertFalse((self.output / "patient_metrics.json").exists())

    def test_scoring_rejects_nonbinary_prediction(self):
        self.export()
        self.write_prediction(array=self.reference * 2)
        with self.assertRaises(pipeline.UserError):
            self.score()
        self.assertFalse((self.output / "patient_metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
