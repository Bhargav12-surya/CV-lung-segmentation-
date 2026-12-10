"""Synthetic checks for the native-grid neighbouring-slice nnU-Net candidate."""

import copy
import shutil
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

import lung_ct_segmentation as pipeline
from scripts import nnunet_baseline as baseline
from scripts import nnunet_slice_context as context
from tests import test_nnunet_baseline as fixtures


def baseline_plan(dataset_name="Dataset501_SyntheticGTV"):
    return {
        "dataset_name": dataset_name,
        "plans_name": "nnUNetPlans",
        "image_reader_writer": "SimpleITKIO",
        "transpose_forward": [0, 1, 2],
        "transpose_backward": [0, 1, 2],
        "foreground_intensity_properties_per_channel": {
            "0": {
                "max": 1000.0, "mean": -262.0, "median": -300.0,
                "min": -1000.0, "percentile_00_5": -800.0,
                "percentile_99_5": 350.0, "std": 220.0,
            },
        },
        "configurations": {
            "2d": {
                "data_identifier": "nnUNetPlans_2d",
                "spacing": [1.0, 1.0],
                "patch_size": [16, 16],
                "batch_size": 2,
                "normalization_schemes": ["CTNormalization"],
                "use_mask_for_norm": [False],
                "architecture": {"arch_kwargs": {"features_per_stage": [32, 64]}},
            },
            "3d_fullres": {"data_identifier": "nnUNetPlans_3d_fullres"},
        },
    }


class SliceShiftTests(unittest.TestCase):
    def test_signed_half_slice_interpolation_replicates_both_boundaries(self):
        volume = np.arange(12, dtype=np.int16).reshape(3, 2, 2)
        old = volume.copy()
        plus = context.shift_native_slices(volume, 6., 3.)
        minus = context.shift_native_slices(volume, 6., -3.)
        self.assertEqual(plus.dtype, np.float32)
        self.assertEqual(minus.dtype, np.float32)
        np.testing.assert_array_equal(plus[:, 0, 0], [2., 6., 8.])
        np.testing.assert_array_equal(minus[:, 0, 0], [0., 2., 6.])
        np.testing.assert_array_equal(plus[-1], volume[-1])
        np.testing.assert_array_equal(minus[0], volume[0])
        np.testing.assert_array_equal(volume, old)

    def test_offsets_are_physical_across_different_slice_spacings(self):
        ramp = np.arange(5, dtype=np.float32)[:, None, None]
        # +3 mm addresses +1.5 slices for this CT, not just the next slice.
        plus = context.shift_native_slices(ramp, 2., 3.)
        minus = context.shift_native_slices(ramp, 2., -3.)
        np.testing.assert_allclose(plus.ravel(), [1.5, 2.5, 3.5, 4., 4.])
        np.testing.assert_allclose(minus.ravel(), [0., 0., 0.5, 1.5, 2.5])
        np.testing.assert_array_equal(context.shift_native_slices(ramp[:1], 2., 3.), ramp[:1])

    def test_invalid_shape_values_and_physical_offsets_are_rejected(self):
        volume = np.ones((2, 2, 2))
        invalid = (
            (volume[0], 2., 3.), (volume[:0], 2., 3.),
            (volume * np.nan, 2., 3.), (volume * np.inf, 2., 3.),
            (volume, 0., 3.), (volume, -1., 3.), (volume, float("inf"), 3.),
            (volume, float("nan"), 3.), (volume, 1., float("nan")),
            (volume, 1., float("inf")),
        )
        for image, spacing, offset in invalid:
            with self.subTest(shape=image.shape, spacing=spacing, offset=offset):
                with self.assertRaises(pipeline.UserError):
                    context.shift_native_slices(image, spacing, offset)


class ContextPlanTests(unittest.TestCase):
    def test_clone_retains_matched_2d_configuration_and_training_statistics(self):
        source = baseline_plan()
        original = copy.deepcopy(source)
        candidate = context.make_context_plan(source, source["dataset_name"], "Dataset502_Context")
        self.assertEqual(source, original)
        self.assertEqual(candidate["dataset_name"], "Dataset502_Context")
        self.assertEqual(set(candidate["configurations"]), {"2d"})
        config = candidate["configurations"]["2d"]
        baseline_config = source["configurations"]["2d"]
        for key in ("patch_size", "spacing", "batch_size", "architecture"):
            self.assertEqual(config[key], baseline_config[key])
        self.assertEqual(config["normalization_schemes"], ["CTNormalization"] * 3)
        self.assertEqual(config["use_mask_for_norm"], [False] * 3)
        stats = candidate["foreground_intensity_properties_per_channel"]
        original_stats = source["foreground_intensity_properties_per_channel"]["0"]
        self.assertEqual(stats, {str(i): original_stats for i in range(3)})
        stats["1"]["mean"] = 20.
        config["architecture"]["arch_kwargs"]["features_per_stage"].append(128)
        self.assertEqual(stats["0"], original_stats)
        self.assertEqual(source, original)

    def test_rejects_a_plan_for_another_dataset_or_normalizer(self):
        source = baseline_plan()
        with self.assertRaises(pipeline.UserError):
            context.make_context_plan(source, "Dataset503_Wrong", "Dataset502_Context")
        source["configurations"]["2d"]["normalization_schemes"] = ["ZScoreNormalization"]
        with self.assertRaises(pipeline.UserError):
            context.make_context_plan(source, source["dataset_name"], "Dataset502_Context")


class ContextExportTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.NNUNetBaselineTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.export()
        self.fixture = fixture
        self.source = fixture.dataset
        self.target = fixture.root / "Dataset502_SyntheticContext"
        self.preprocessed = fixture.root / "preprocessed"
        self.source_plan_path = self.preprocessed / self.source.name / "nnUNetPlans.json"
        base_plan = baseline_plan(self.source.name)
        pipeline.atomic_json(self.source_plan_path, base_plan)
        self.base_stats = base_plan["foreground_intensity_properties_per_channel"]["0"]
        self.source_fingerprint_path = self.source_plan_path.with_name("dataset_fingerprint.json")
        pipeline.atomic_json(self.source_fingerprint_path, {
            "spacings": [[3.2, 1.1, 0.8]], "shapes_after_crop": [[4, 5, 6]],
            "foreground_intensity_properties_per_channel": {"0": self.base_stats},
            "median_relative_size_after_cropping": 1.0,
        })

    def export(self):
        return context.export_context(
            self.fixture.manifest_path, self.fixture.split_path,
            self.source, self.target, self.preprocessed,
        )

    def test_matched_full_volume_export_keeps_geometry_and_test_isolation(self):
        original_plan = self.source_plan_path.read_bytes()
        original_fingerprint = self.source_fingerprint_path.read_bytes()
        original_export = (self.source / "baseline_export.json").read_bytes()
        original_label = (self.source / "labelsTr" / "train-one.nii.gz").read_bytes()
        with patch.object(baseline, "native_ct", side_effect=AssertionError("Already exported native CT")):
            self.export()
        self.assertEqual(self.source_plan_path.read_bytes(), original_plan)
        self.assertEqual(self.source_fingerprint_path.read_bytes(), original_fingerprint)
        self.assertEqual(pipeline.load_json(self.target / "baseline_export.json"),
                         pipeline.load_json(self.source / "baseline_export.json"))
        self.assertEqual((self.source / "baseline_export.json").read_bytes(), original_export)
        self.assertEqual({p.name for p in (self.target / "labelsTr").iterdir()}, {"train-one.nii.gz"})
        self.assertEqual((self.target / "labelsTr" / "train-one.nii.gz").read_bytes(), original_label)
        self.assertFalse((self.target / "labelsTs").exists())
        self.assertFalse(list(self.target.rglob("test-one*")))
        self.assertTrue((self.target / "context_export.json").is_file())
        spec = pipeline.load_json(self.target / "dataset.json")
        self.assertEqual(set(spec["channel_names"]), {"0", "1", "2"})
        self.assertEqual(spec["numTraining"], 1)
        self.assertEqual(spec["labels"], {"background": 0, "tumour": 1})
        for folder, cid in (("imagesTr", "train-one"), ("imagesTs", "val-one")):
            original = self.fixture.original_images[cid]
            native = sitk.GetArrayFromImage(original)
            self.assertEqual({p.name for p in (self.target / folder).iterdir()},
                             {f"{cid}_{i:04d}.nii.gz" for i in range(3)})
            for channel, delta in enumerate(([0.] * 4, [0., -28.125, -28.125, -28.125],
                                             [28.125, 28.125, 28.125, 0.])):
                image = sitk.ReadImage(str(self.target / folder / f"{cid}_{channel:04d}.nii.gz"))
                self.assertTrue(pipeline.grids_equal(original, image))
                np.testing.assert_allclose(sitk.GetArrayFromImage(image),
                                           native + np.asarray(delta)[:, None, None], atol=1e-5, rtol=0)
        preprocessed_target = self.preprocessed / self.target.name
        self.assertEqual(pipeline.load_json(preprocessed_target / "dataset.json"), spec)
        fingerprint = pipeline.load_json(preprocessed_target / "dataset_fingerprint.json")
        self.assertEqual(fingerprint["foreground_intensity_properties_per_channel"],
                         {str(i): self.base_stats for i in range(3)})
        derived_plans = [pipeline.load_json(path) for path in preprocessed_target.glob("*.json")]
        self.assertTrue(any(set(plan.get("configurations", {})) == {"2d"} for plan in derived_plans))

    def test_rejects_an_unexpected_test_ct_in_source_validation_folder(self):
        folder = self.source / "imagesTs"
        shutil.copy2(folder / "val-one_0000.nii.gz", folder / "test-one_0000.nii.gz")
        with self.assertRaises(pipeline.UserError):
            self.export()
        self.assertFalse((self.target / "context_export.json").exists())

    def test_rejects_source_ct_with_inconsistent_physical_grid(self):
        path = self.source / "imagesTr" / "train-one_0000.nii.gz"
        image = sitk.ReadImage(str(path))
        x, y, z = image.GetOrigin()
        image.SetOrigin((x, y, z + 1.0))
        sitk.WriteImage(image, str(path))
        with self.assertRaises(pipeline.UserError):
            self.export()
        self.assertFalse((self.target / "context_export.json").exists())


if __name__ == "__main__":
    unittest.main()
