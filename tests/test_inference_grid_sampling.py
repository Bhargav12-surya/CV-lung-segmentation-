"""Synthetic CPU checks for matching foreground crops to the inference grid."""

import itertools
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import lung_ct_segmentation as pipeline


class ForegroundGridGeometryTests(unittest.TestCase):
    def test_clips_to_last_window_and_handles_undersized_axes(self):
        shape, patch_shape = (3, 11, 18), (5, 6, 6)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[2, 10, 17] = 1
        start = pipeline.inference_aligned_foreground_start((2, 10, 17), shape, patch_shape, .5)
        self.assertEqual(tuple(start), (0, 5, 12))
        crop = pipeline.extract_patch(mask, start, patch_shape)
        self.assertEqual(crop.shape, patch_shape)
        self.assertEqual(crop[2, 5, 5], 1)
        self.assertEqual(crop.sum(), 1)
        self.assertEqual(tuple(pipeline.inference_aligned_foreground_start((0, 0, 0), shape, patch_shape, .5)),
                         (0, 0, 0))

    def test_tie_uses_lower_start(self):
        self.assertEqual(tuple(pipeline.inference_aligned_foreground_start((3, 3, 3), (11,) * 3, (5,) * 3, .5)),
                         (0, 0, 0))

    def test_every_anchor_has_closest_real_window_that_contains_it(self):
        shape, patch_shape = (7, 9, 11), (4, 5, 6)
        for overlap in (0., .4, .75):
            starts = [pipeline.window_starts(n, w, overlap) for n, w in zip(shape, patch_shape)]
            for anchor in itertools.product(*(range(n) for n in shape)):
                origin = pipeline.inference_aligned_foreground_start(anchor, shape, patch_shape, overlap)
                for point, start, width, axis_starts in zip(anchor, origin, patch_shape, starts):
                    self.assertIn(start, axis_starts)
                    self.assertLessEqual(start, point)
                    self.assertLess(point, start + width)
                    expected = min((abs(point - (s + (width - 1) / 2)), s)
                                   for s in axis_starts if s <= point < s + width)[1]
                    self.assertEqual(start, expected)

    def test_invalid_anchor_or_spatial_rank_rejected(self):
        for anchor in ((-1, 1, 1), (1, 1, 7), (1, 1)):
            with self.subTest(anchor=anchor), self.assertRaises(pipeline.UserError):
                pipeline.inference_aligned_foreground_start(anchor, (7, 7, 7), (4, 4, 4), .5)


class ForegroundGridDatasetTests(unittest.TestCase):
    def setUp(self):
        self.shape = (7, 11, 18)
        self.patch_shape = (5, 6, 6)
        self.anchor = (6, 10, 17)
        mask = np.zeros(self.shape, dtype=np.uint8)
        mask[self.anchor] = 1
        self.cache = {"hu": np.linspace(-900., 0., mask.size, dtype=np.float32).reshape(self.shape),
                      "mask": mask, "boundary": mask.copy(), "fg_indices": np.flatnonzero(mask)}
        self.records = [{"case_id": "synthetic", "patient_id": "patient", "reference_volume_ml": .002}]
        self.stats = {"mean2": [0.] * 9, "mean3": [0.] * 9, "std": [1.] * 9}
        metadata = {"native_spacing_zyx_mm": [2.5, 1., 1.], "target_spacing_zyx_mm": [2.5, 1., 1.],
                    "working_shape_zyx": list(self.shape)}
        self.enterContext(patch.object(pipeline, "cache_path", return_value=(Path("synthetic"), metadata)))
        self.enterContext(patch.object(pipeline.np, "load", side_effect=lambda name, **_: self.cache[Path(name).stem]))

    def dataset(self, **overrides):
        options = {"foreground_probability": 1., "augment": False}
        options.update(overrides)
        dataset = pipeline.PatchDataset(self.records, Path("unused"), self.stats, self.patch_shape,
                                        2, 64, 42, 3, **options)
        self.addCleanup(dataset.close)
        return dataset

    def assert_tensors_equal(self, a, b):
        for field in ("image", "mask", "boundary", "q"):
            np.testing.assert_array_equal(a[field].numpy(), b[field].numpy(), err_msg=field)

    def test_selected_foreground_crop_matches_inference_context_and_mask(self):
        baseline = self.dataset()[0]
        selected = self.dataset(foreground_grid_probability=1.)[0]
        self.assertFalse(baseline["foreground_grid_sample"])
        self.assertTrue(selected["foreground_grid_sample"])
        self.assertTrue(selected["contains_foreground"])
        self.assertEqual(selected["sampling_kind"], "foreground")
        origin = (2, 5, 12)
        mask = pipeline.extract_patch(self.cache["mask"], origin, self.patch_shape)
        hu = pipeline.extract_patch(self.cache["hu"], origin, self.patch_shape, -1024.)
        np.testing.assert_array_equal(selected["mask"].numpy()[0], mask)
        np.testing.assert_array_equal(selected["boundary"].numpy()[0], mask)
        np.testing.assert_array_equal(selected["image"].numpy(), pipeline.windows_from_hu(hu, 2))
        self.assertFalse(np.array_equal(baseline["mask"].numpy(), selected["mask"].numpy()))

    def test_disabled_never_looks_up_window_and_preserves_augmented_samples(self):
        default = self.dataset(augment=True, foreground_probability=.5)
        disabled = self.dataset(augment=True, foreground_probability=.5, foreground_grid_probability=0.)
        with patch.object(pipeline, "inference_aligned_foreground_start",
                          side_effect=AssertionError("Grid lookup while disabled")):
            for index in range(16):
                a, b = default[index], disabled[index]
                self.assertFalse(a["foreground_grid_sample"])
                self.assertFalse(b["foreground_grid_sample"])
                self.assertEqual(a["sampling_kind"], b["sampling_kind"])
                self.assert_tensors_equal(a, b)

    def test_partial_selection_is_deterministic_and_leaves_other_crops_unchanged(self):
        options = {"augment": True, "foreground_probability": .6}
        base = self.dataset(**options)
        mixed = self.dataset(**options, foreground_grid_probability=.5)
        replay = self.dataset(**options, foreground_grid_probability=.5)
        routes = set()
        for index in range(len(base)):
            a, b, c = base[index], mixed[index], replay[index]
            self.assertEqual(a["sampling_kind"], b["sampling_kind"])
            self.assertEqual(a["patient_id"], b["patient_id"])
            self.assertEqual(b["foreground_grid_sample"], c["foreground_grid_sample"])
            self.assert_tensors_equal(b, c)
            if b["foreground_grid_sample"]:
                self.assertEqual(b["sampling_kind"], "foreground")
            else:
                self.assert_tensors_equal(a, b)
            routes.add((b["sampling_kind"], b["foreground_grid_sample"]))
        self.assertEqual(routes, {("uniform", False), ("foreground", False), ("foreground", True)})


class ForegroundGridConfigurationTests(unittest.TestCase):
    def train_args(self, *flags):
        return pipeline.build_parser().parse_args(["train", "--manifest", "unused-manifest", "--splits",
                                                    "unused-split", "--run", "unused-run", *flags])

    def test_defaults_and_valid_overlap(self):
        args = self.train_args()
        self.assertEqual(args.foreground_grid_probability, 0.)
        self.assertEqual(args.overlap, .5)
        pipeline.validate_train_args(self.train_args("--foreground-grid-probability", "1", "--overlap", ".6"))

    def test_rejects_invalid_probability_or_incompatible_policies(self):
        flags = [("--foreground-grid-probability", value) for value in ("nan", "inf", "-.1", "1.1")]
        flags.extend(("--foreground-grid-probability", ".5", option, value)
                     for option, value in (("--foreground-probability", "0"), ("--foreground-jitter-fraction", ".1"),
                                           ("--overlap", "1"), ("--overlap", "nan")))
        for config in flags:
            with self.subTest(config=config), self.assertRaises(pipeline.UserError):
                pipeline.validate_train_args(self.train_args(*config))

    def test_legacy_checkpoint_cannot_enable_grid_sampling(self):
        args = self.train_args("--resume", "unused-checkpoint", "--foreground-grid-probability", ".5")
        args._provided = {"--resume", "--foreground-grid-probability"}
        manifest, split = {"fingerprint": "manifest"}, {"fingerprint": "split"}
        saved = {"manifest_fingerprint": "manifest", "split_fingerprint": "split",
                 "run_path": str(Path(args.run).resolve()), "train_args": {}}
        with patch.object(pipeline, "load_manifest", return_value=(manifest, Path("unused"))), \
                patch.object(pipeline, "load_json", return_value=split), \
                patch.object(pipeline, "validate_split", return_value=split), \
                patch.object(pipeline, "safe_load_checkpoint", return_value=saved), \
                patch.object(pipeline, "select_device", side_effect=AssertionError("Unexpected device init")):
            with self.assertRaisesRegex(pipeline.UserError, "Legacy resume cannot change --foreground-grid-probability"):
                pipeline.train_command(args)


if __name__ == "__main__":
    unittest.main()
