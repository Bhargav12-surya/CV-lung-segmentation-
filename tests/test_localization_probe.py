"""Synthetic checks for the validation-only missed-target probe."""

import unittest

import numpy as np

import lung_ct_segmentation as pipeline
from scripts import localization_probe as probe


class ProbabilityProfileTests(unittest.TestCase):
    def setUp(self):
        self.probability = np.array(
            [[[.75, .375, .125], [.875, .625, .0625]]], dtype=np.float32
        )
        self.reference = np.array([[[1, 1, 1], [0, 0, 0]]], dtype=np.uint8)

    def test_exact_native_scores_recall_dice_and_physical_false_positive_volume(self):
        result = probe.probability_profile(self.probability, self.reference, (2, 3, 4), [.125, .5])
        self.assertEqual(result["target_voxels"], 3)
        self.assertAlmostEqual(result["target_max_probability"], .75)
        self.assertAlmostEqual(result["target_median_probability"], .375)
        self.assertAlmostEqual(result["target_p90_probability"], .675)
        self.assertAlmostEqual(result["background_max_probability"], .875)
        self.assertAlmostEqual(result["background_volume_at_target_median_ml"], .048)

        by_threshold = {row["threshold"]: row for row in result["thresholds"]}
        # At .125 all three targets, including the voxel exactly at the cutoff,
        # and two background voxels are selected. At .5 only one target remains.
        self.assertAlmostEqual(by_threshold[.125]["dice"], .75)
        self.assertAlmostEqual(by_threshold[.125]["recall"], 1.)
        self.assertAlmostEqual(by_threshold[.5]["dice"], 1 / 3)
        self.assertAlmostEqual(by_threshold[.5]["recall"], 1 / 3)
        self.assertAlmostEqual(by_threshold[.5]["false_positive_volume_ml"], .048)

    def test_invalid_probability_grids_or_missing_target_are_rejected(self):
        for probability, reference in (
            (self.probability[..., :2], self.reference),
            (self.probability.copy(), np.zeros_like(self.reference)),
            (np.full_like(self.probability, np.nan), self.reference),
            (np.full_like(self.probability, 1.01), self.reference),
            (np.full_like(self.probability, -.01), self.reference),
        ):
            with self.subTest(grid=probability.shape, value=probability.flat[0]):
                with self.assertRaises(pipeline.UserError):
                    probe.probability_profile(probability, reference, (2, 3, 4), [.5])

    def test_replay_matches_original_up_to_small_numerical_differences(self):
        saved = {"threshold": .5, "postprocessing": "none", "dice": .26}
        result = {"thresholds": [{"threshold": .5, "dice": .26007}]}
        self.assertAlmostEqual(probe.replay_delta_at_half(result, saved), .00007)
        for change in ({"dice": .30}, {"dice": float("nan")},
                       {"threshold": .3}, {"postprocessing": "largest"}):
            with self.subTest(change=change):
                with self.assertRaises(pipeline.UserError):
                    probe.replay_delta_at_half(result, {**saved, **change})


def metric(case, volume, dice):
    return {
        "case_id": case,
        "patient_id": "patient_" + case,
        "reference_volume_ml": volume,
        "dice": dice,
        "recall": dice,
        "zero_overlap": int(dice == 0),
        "status": "success",
    }


class SentinelSelectionTests(unittest.TestCase):
    def setUp(self):
        cases = [
            ("shared_larger", 6., 0., 0.),
            ("shared_smallest", 2., 0., 0.),
            ("new_largest", 13., .2, 0.),
            ("new_median", 6., .2, 0.),
            ("new_smallest", 3., .2, 0.),
            ("new_large", 90., .2, 0.),
            ("first_only", 7., .95, .11),
            ("both_good", 8., .65, .7),
            ("large_both_good", 70., .99, .99),
        ]
        self.control = [metric(case, vol, a) for case, vol, a, _ in cases]
        self.changed = [metric(case, vol, b) for case, vol, _, b in reversed(cases)]

    def test_selection_is_paired_and_independent_of_input_order(self):
        selected = probe.select_sentinels(self.control, self.changed)
        self.assertEqual({case for case, _ in selected}, {"shared_smallest", "new_median", "both_good"})
        self.assertEqual(len(selected), 3)
        self.assertTrue(all(reason for _, reason in selected))
        self.assertEqual(selected, probe.select_sentinels(self.control[::-1], self.changed[::-1]))

    def test_absent_categories_do_not_pad_with_unrelated_cases(self):
        control = [metric("both_good", 8., .65)]
        changed = [metric("both_good", 8., .7)]
        self.assertEqual([case for case, _ in probe.select_sentinels(control, changed)], ["both_good"])

    def test_missing_duplicate_or_incompatible_comparison_is_rejected(self):
        for changed in (
            self.changed[:-1],
            [*self.changed, self.changed[0]],
            [{**self.changed[0], "patient_id": "different"}, *self.changed[1:]],
            [{**self.changed[0], "reference_volume_ml": 99.}, *self.changed[1:]],
            [{**self.changed[0], "status": "failed"}, *self.changed[1:]],
        ):
            with self.subTest(first_row=changed[0], count=len(changed)):
                with self.assertRaises(pipeline.UserError):
                    probe.select_sentinels(self.control, changed)


if __name__ == "__main__":
    unittest.main()
