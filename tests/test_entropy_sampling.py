"""Synthetic checks for training-only, small-tumour CT entropy sampling."""
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import lung_ct_segmentation as pipeline


class LocalCTEntropyTests(unittest.TestCase):
    def test_balanced_two_bin_neighborhood_is_one_quarter(self):
        # H=1 bit for two equiprobable bins, divided by log2(16)=4 bits.
        hu = np.array([[[-900., 0.]]], dtype=np.float32)
        self.assertAlmostEqual(pipeline.local_ct_entropy(hu, (0, 0, 0), (1, 1, 1)), .25)

    def test_uniform_and_nonfinite_neighborhoods_have_zero_entropy(self):
        for values in ((-500., -500.), (np.nan, np.inf), (-500., np.nan)):
            with self.subTest(values=values):
                hu = np.asarray([[values]], dtype=np.float32)
                self.assertEqual(pipeline.local_ct_entropy(hu, (0, 0, 0), (1, 1, 1)), 0.)

    def test_values_outside_fixed_hu_range_are_clipped_not_dropped(self):
        hu = np.asarray([[[-1200., 600.]]], dtype=np.float32)
        self.assertAlmostEqual(pipeline.local_ct_entropy(hu, (0, 0, 1), (1, 1, 1)), .25)

    def test_candidate_scoring_is_bounded_even_with_many_foreground_anchors(self):
        hu = np.zeros((10, 10, 10), np.float32)
        rng = Mock()
        rng.integers.return_value = np.arange(1, 8)
        with patch.object(pipeline, "local_ct_entropy", side_effect=lambda _hu, c, _r: c[2] / 10.) as score:
            chosen = pipeline.prefer_entropy_center(hu, np.arange(1000), np.asarray([0, 0, 0]), (1, 1, 1), rng)
        self.assertLessEqual(score.call_count, 8)
        np.testing.assert_array_equal(chosen, [0, 0, 7])


class EntropySamplingTests(unittest.TestCase):
    def setUp(self):
        self.shape = (12, 20, 20)
        self.patch_shape = (6, 8, 8)
        self.small_centres = [(6, 10, 4), (6, 10, 15)]
        small_mask = np.zeros(self.shape, np.uint8)
        for centre in self.small_centres:
            small_mask[centre] = 1
        large_mask = np.ones(self.shape, np.uint8)
        self.records = []
        self.caches = {}
        for case, mask in (("small", small_mask), ("large", large_mask)):
            self.records.append({"case_id": case, "patient_id": f"patient-{case}",
                                 "reference_volume_ml": float(mask.sum() * 2.5 / 1000.)})
            self.caches[case] = {"hu": np.broadcast_to(np.linspace(-900., 0., self.shape[-1],
                                                                   dtype=np.float32), self.shape),
                                 "mask": mask, "boundary": mask.copy(),
                                 "fg_indices": np.flatnonzero(mask)}
        self.metadata = {"native_spacing_zyx_mm": [2.5, 1., 1.], "target_spacing_zyx_mm": [2.5, 1., 1.],
                         "working_shape_zyx": list(self.shape)}
        self.stats = {"mean2": [0.] * 9, "mean3": [0.] * 9, "std": [1.] * 9}

        def load_array(path, **_):
            path = Path(path)
            return self.caches[path.parent.name][path.stem]

        self.enterContext(patch.object(pipeline, "cache_path",
                          side_effect=lambda _base, record: (Path(record["case_id"]), self.metadata)))
        self.enterContext(patch.object(pipeline.np, "load", side_effect=load_array))

    def dataset(self, records=None, **overrides):
        options = {"foreground_probability": 1., "augment": False}
        options.update(overrides)
        dataset = pipeline.PatchDataset(self.records if records is None else records,
                                        Path("unused"), self.stats, self.patch_shape, 2,
                                        64, 42, 3, **options)
        self.addCleanup(dataset.close)
        return dataset

    def test_disabled_never_scores_entropy(self):
        dataset = self.dataset(self.records[:1], small_tumor_entropy_probability=0.)
        with patch.object(pipeline, "local_ct_entropy", side_effect=AssertionError("Unexpected entropy scoring")):
            sample = dataset[0]
        self.assertEqual(sample["sampling_kind"], "foreground")
        self.assertFalse(sample["entropy_guidance_attempted"])
        self.assertFalse(sample["entropy_guidance_changed"])

    def test_never_scores_background_or_large_patients(self):
        dataset = self.dataset(foreground_probability=.5, small_tumor_entropy_probability=1.)
        ordinary = self.dataset(foreground_probability=.5)
        excluded, attempted = set(), 0
        for index in range(len(dataset)):
            base = ordinary[index]
            with patch.object(pipeline, "local_ct_entropy", wraps=pipeline.local_ct_entropy) as score:
                item = dataset[index]
            self.assertEqual(item["sampling_kind"], base["sampling_kind"])
            self.assertEqual(item["patient_id"], base["patient_id"])
            if item["sampling_kind"] == "foreground" and item["patient_id"] == "patient-small":
                attempted += 1
                self.assertTrue(item["entropy_guidance_attempted"])
                self.assertGreater(score.call_count, 0)
            else:
                excluded.add("background" if item["sampling_kind"] != "foreground" else "large")
                self.assertFalse(item["entropy_guidance_attempted"])
                self.assertFalse(item["entropy_guidance_changed"])
                score.assert_not_called()
                np.testing.assert_array_equal(item["image"].numpy(), base["image"].numpy())
        self.assertEqual(excluded, {"background", "large"})
        self.assertGreater(attempted, 0)

    def test_strict_improvement_over_base_centre_and_no_loss_of_target(self):
        preferred = self.small_centres[1]
        preferred_image = pipeline.windows_from_hu(pipeline.extract_patch(
            self.caches["small"]["hu"], np.asarray(preferred) - np.asarray(self.patch_shape) // 2,
            self.patch_shape, -1024.), 2)
        dataset = self.dataset(self.records[:1], small_tumor_entropy_probability=1.)
        ordinary = self.dataset(self.records[:1])
        changes = 0
        with patch.object(pipeline, "local_ct_entropy",
                          side_effect=lambda _hu, centre, _radius: float(tuple(centre) == preferred)):
            for index in range(len(dataset)):
                base, item = ordinary[index], dataset[index]
                self.assertTrue(item["entropy_guidance_attempted"])
                self.assertTrue(item["contains_foreground"])
                if item["entropy_guidance_changed"]:
                    changes += 1
                    np.testing.assert_array_equal(item["image"].numpy(), preferred_image)
                    self.assertFalse(np.array_equal(base["image"].numpy(), preferred_image))
                else:
                    np.testing.assert_array_equal(item["image"].numpy(), base["image"].numpy())
        self.assertGreater(changes, 0)

    def test_deterministic_with_existing_foreground_jitter(self):
        options = {"small_tumor_entropy_probability": 1., "foreground_jitter_fraction": .25}
        left, right = (self.dataset(self.records[:1], **options) for _ in range(2))
        for index in (8, 0, 11, 5, 8):
            a, b = left[index], right[index]
            self.assertTrue(a["contains_foreground"])
            self.assertEqual(a["entropy_guidance_attempted"], b["entropy_guidance_attempted"])
            self.assertEqual(a["entropy_guidance_changed"], b["entropy_guidance_changed"])
            for name in ("image", "mask", "boundary", "q"):
                np.testing.assert_array_equal(a[name].numpy(), b[name].numpy())

    def test_real_texture_can_change_anchor_on_small_tumour(self):
        hu = np.full(self.shape, -650., dtype=np.float32)
        hu[:, :, 10::2] = -950.
        hu[:, :, 11::2] = 100.
        self.caches["small"]["hu"] = hu
        guided = self.dataset(self.records[:1], small_tumor_entropy_probability=1.)
        ordinary = self.dataset(self.records[:1])
        changed = 0
        for index in range(len(guided)):
            before, after = ordinary[index], guided[index]
            self.assertTrue(after["contains_foreground"])
            if after["entropy_guidance_changed"]:
                changed += 1
                # The synthetic flat side has no HU variation within a normal
                # crop; a crop anchored on the textured side does.
                self.assertEqual(float(before["image"][0].std()), 0.)
                self.assertGreater(float(after["image"][0].std()), 0.)
        self.assertGreater(changed, 0)

    def test_equal_entropy_keeps_baseline_crop_and_augmentation(self):
        options = {"foreground_jitter_fraction": .25, "augment": True}
        guided = self.dataset(self.records[:1], small_tumor_entropy_probability=1., **options)
        ordinary = self.dataset(self.records[:1], **options)
        with patch.object(pipeline, "local_ct_entropy", return_value=0.):
            for index in range(8):
                a, b = ordinary[index], guided[index]
                self.assertTrue(b["entropy_guidance_attempted"])
                self.assertFalse(b["entropy_guidance_changed"])
                for name in ("image", "mask", "boundary", "q"):
                    np.testing.assert_array_equal(a[name].numpy(), b[name].numpy())

    def test_requires_a_positive_small_training_patient(self):
        with self.assertRaises(pipeline.UserError):
            self.dataset(self.records[1:], small_tumor_entropy_probability=1.)


class EntropyConfigurationTests(unittest.TestCase):
    def train_args(self, flags=()):
        return pipeline.build_parser().parse_args(["train", "--manifest", "unused-manifest", "--splits",
                                                    "unused-split", "--run", "unused-run", *flags])

    def test_entropy_probability_cli_is_optional_and_validated(self):
        self.assertEqual(self.train_args().small_tumor_entropy_probability, 0.)
        pipeline.validate_train_args(self.train_args(("--small-tumor-entropy-probability", ".5")))
        for value in ("nan", "inf", "-.1", "1.1"):
            with self.subTest(value=value), self.assertRaises(pipeline.UserError):
                pipeline.validate_train_args(self.train_args(("--small-tumor-entropy-probability", value)))

    def test_entropy_requires_some_foreground_sampling(self):
        with self.assertRaises(pipeline.UserError):
            pipeline.validate_train_args(self.train_args(("--small-tumor-entropy-probability", ".5",
                                                          "--foreground-probability", "0")))

    def test_resume_rejects_enabling_entropy_on_legacy_checkpoint(self):
        args = self.train_args(("--resume", "unused-checkpoint", "--small-tumor-entropy-probability", ".5"))
        args._provided = {"--resume", "--small-tumor-entropy-probability"}
        manifest, split = {"fingerprint": "mock-manifest"}, {"fingerprint": "mock-split"}
        saved = {"manifest_fingerprint": manifest["fingerprint"], "split_fingerprint": split["fingerprint"],
                 "run_path": str(Path(args.run).resolve()), "train_args": {}}
        with patch.object(pipeline, "load_manifest", return_value=(manifest, Path("unused"))), \
                patch.object(pipeline, "load_json", return_value=split), \
                patch.object(pipeline, "validate_split", return_value=split), \
                patch.object(pipeline, "safe_load_checkpoint", return_value=saved), \
                patch.object(pipeline, "select_device", side_effect=AssertionError("Unexpected device init")):
            with self.assertRaisesRegex(pipeline.UserError, "Legacy resume cannot change --small-tumor-entropy"):
                pipeline.train_command(args)

    def test_resume_restores_saved_entropy_setting_before_loading_model(self):
        class StopBeforeModel(Exception):
            pass

        args = self.train_args(("--resume", "unused-checkpoint"))
        args._provided = {"--resume"}
        manifest, split = {"fingerprint": "mock-manifest"}, {"fingerprint": "mock-split"}
        saved = {"manifest_fingerprint": manifest["fingerprint"], "split_fingerprint": split["fingerprint"],
                 "run_path": str(Path(args.run).resolve()), "train_args": {"small_tumor_entropy_probability": .5}}
        with patch.object(pipeline, "load_manifest", return_value=(manifest, Path("unused"))), \
                patch.object(pipeline, "load_json", return_value=split), \
                patch.object(pipeline, "validate_split", return_value=split), \
                patch.object(pipeline, "safe_load_checkpoint", return_value=saved), \
                patch.object(pipeline, "select_device", side_effect=StopBeforeModel):
            with self.assertRaises(StopBeforeModel):
                pipeline.train_command(args)
        self.assertEqual(args.small_tumor_entropy_probability, .5)


if __name__ == "__main__":
    unittest.main()
