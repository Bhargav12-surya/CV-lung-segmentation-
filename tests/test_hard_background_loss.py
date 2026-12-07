"""Synthetic checks for optional hard-background BCE supervision."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

import lung_ct_segmentation as pipeline


def volume(values, *, grad=False, dtype=torch.float32):
    tensor = torch.tensor(values, dtype=dtype)
    return tensor.reshape(-1, 1, 1, 1, tensor.shape[-1]).requires_grad_(grad)


class HardBackgroundBCETests(unittest.TestCase):
    def test_mixture_matches_hand_reduction_and_changes_only_bce(self):
        logits = volume([-0.5, -4., 0.75, 3.])
        target = volume([1., 0., 0., 0.])
        mix, fraction = 0.4, 0.34  # ceil(3 * .34) = 2 eligible negatives.
        base, base_dice, dense = pipeline.segmentation_loss(logits, target)
        obj, dice, actual_bce = pipeline.segmentation_loss(
            logits, target, hard_background_bce_mix=mix, hard_background_top_fraction=fraction)
        per_voxel = F.binary_cross_entropy_with_logits(logits, target, reduction="none").flatten()
        expected = (per_voxel[0] + (1 - mix) * per_voxel[1:].sum()
                    + mix * 3 * per_voxel[2:].mean()) / 4
        torch.testing.assert_close(actual_bce, expected)
        torch.testing.assert_close(dice, base_dice)
        torch.testing.assert_close(obj - base, expected - dense)

    def test_top_count_is_per_example_among_eligible_negatives(self):
        logits = volume([[2., -1., 1., 5., 9.], [7., 6., -5., -4., -3.]])
        target = volume([[1., 0., 0., 0., 0.], [0., 1., 1., 1., 1.]])
        _, _, actual = pipeline.segmentation_loss(
            logits, target, hard_background_bce_mix=1., hard_background_top_fraction=0.4)
        dense = F.binary_cross_entropy_with_logits(logits, target, reduction="none").reshape(2, 5)
        # First sample has four negatives and keeps the two hardest; second has
        # just one negative and must retain all four foreground BCE terms.
        first = (dense[0, 0] + 4 * dense[0, 3:].mean()) / 5
        second = dense[1].mean()
        torch.testing.assert_close(actual, (first + second) * .5)

    def test_foreground_and_boundary_band_gradient_weights_are_unchanged(self):
        values = [2., -2., 2., 3., 7.]
        target = volume([1., 0., 0., 0., 0.])
        excluded = volume([0., 0., 0., 0., 1.]).bool()
        dense_logits = volume(values, grad=True)
        dense = pipeline.segmentation_loss(dense_logits, target)[2]
        dense.backward()
        mined_logits = volume(values, grad=True)
        mined = pipeline.segmentation_loss(
            mined_logits, target, hard_background_bce_mix=.5, hard_background_top_fraction=.3,
            hard_background_exclude=excluded)[2]
        mined.backward()
        dense_grad = dense_logits.grad.flatten()
        mined_grad = mined_logits.grad.flatten()
        # The 7.0 background logit is in the boundary band, so among the
        # three eligible negatives only the 3.0 logit earns extra weight.
        torch.testing.assert_close(mined_grad[[0, 4]], dense_grad[[0, 4]])
        torch.testing.assert_close(mined_grad[[1, 2]], .5 * dense_grad[[1, 2]])
        torch.testing.assert_close(mined_grad[3], 2. * dense_grad[3])

    def test_empty_and_full_foreground_have_finite_gradients_under_autocast(self):
        for label in (0., 1.):
            with self.subTest(label=label), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                logits = volume([-8., -1., 2., 4.], grad=True, dtype=torch.bfloat16)
                target = volume([label] * 4, dtype=torch.bfloat16)
                result = pipeline.segmentation_loss(
                    logits, target, hard_background_bce_mix=.7, hard_background_top_fraction=.2)
                self.assertTrue(all(torch.isfinite(value) for value in result))
                result[0].backward()
                self.assertTrue(torch.isfinite(logits.grad).all())
                self.assertGreater(logits.grad.abs().sum().item(), 0.)
                if label == 1.:
                    dense = F.binary_cross_entropy_with_logits(logits.float(), target.float())
                    torch.testing.assert_close(result[2], dense)

    def test_disabled_and_full_fraction_keep_exact_legacy_loss(self):
        logits = volume([[1., -2., 5., 3.], [0.4, -1., -4., 0.8]])
        target = volume([[0., 0., 1., 0.], [0., 1., 0., 1.]])
        exclude = volume([[0., 1., 1., 0.], [1., 1., 1., 1.]]).bool()
        dense = pipeline.segmentation_loss(logits, target)
        for options in (dict(hard_background_bce_mix=0., hard_background_top_fraction=.2),
                        dict(hard_background_bce_mix=.9, hard_background_top_fraction=1.)):
            same = pipeline.segmentation_loss(logits, target, hard_background_exclude=exclude, **options)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(dense, same)))

    def test_no_eligible_background_keeps_every_dense_term(self):
        logits = volume([.1, -6., 5., 1.], grad=True)
        target = volume([1., 1., 0., 0.])
        excluded = volume([0., 0., 1., 1.]).bool()
        dense = pipeline.segmentation_loss(logits, target)
        actual = pipeline.segmentation_loss(
            logits, target, hard_background_bce_mix=.6, hard_background_top_fraction=.25,
            hard_background_exclude=excluded)
        for value, expected in zip(actual, dense):
            torch.testing.assert_close(value, expected)
        actual[0].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_total_loss_preserves_dense_auxiliary_and_boundary_terms(self):
        output = {"logits": volume([-1., -4., 2., 7.]),
                  "aux1": volume([-2., 5.]), "aux2": volume([2., 4.]),
                  "boundary_logits": volume([-2., -1., 2., 4.])}
        target = volume([1., 0., 0., 0.])
        band = volume([1., 0., 0., 1.])
        base_loss, base = pipeline.total_loss(output, target, band)
        hard_loss, hard = pipeline.total_loss(
            output, target, band, hard_background_bce_mix=.4, hard_background_top_fraction=.25)
        expected_main = pipeline.segmentation_loss(
            output["logits"], target, hard_background_bce_mix=.4, hard_background_top_fraction=.25,
            hard_background_exclude=band.bool())
        for name in ("dice_loss", "aux1_loss", "aux2_loss", "boundary_loss"):
            self.assertEqual(hard[name], base[name])
        self.assertAlmostEqual(hard["bce_loss"], expected_main[2].item(), places=6)
        self.assertAlmostEqual((hard_loss - base_loss).item(), hard["bce_loss"] - base["bce_loss"], places=6)
        self.assertGreater(hard["bce_loss"], base["bce_loss"])


class HardBackgroundConfigurationTests(unittest.TestCase):
    def args(self, *options):
        args = pipeline.build_parser().parse_args([
            "train", "--manifest", "synthetic-unused-manifest", "--splits", "synthetic-unused-split",
            "--run", "synthetic-unused-run", *options])
        args._provided = {token for token in options if token.startswith("--")}
        return args

    def test_cli_is_opt_in_and_finite(self):
        default = self.args()
        self.assertEqual(default.hard_background_bce_mix, 0.)
        self.assertEqual(default.hard_background_top_fraction, .1)
        pipeline.validate_train_args(self.args("--hard-background-bce-mix", ".2",
                                               "--hard-background-top-fraction", ".1"))
        for flag, bad in (("--hard-background-bce-mix", "1.1"), ("--hard-background-bce-mix", "-0.1"),
                          ("--hard-background-top-fraction", "0"), ("--hard-background-top-fraction", "1.1"),
                          ("--hard-background-bce-mix", "nan"), ("--hard-background-top-fraction", "inf")):
            with self.subTest(flag=flag, bad=bad), self.assertRaises(pipeline.UserError):
                pipeline.validate_train_args(self.args(flag, bad))

    def test_non_dice_bce_loss_cannot_enable_extra_weighting(self):
        pipeline.validate_train_args(self.args("--loss", "focal_tversky"))
        with self.assertRaises(pipeline.UserError):
            pipeline.validate_train_args(self.args("--loss", "focal_tversky", "--hard-background-bce-mix", ".2"))

    def test_legacy_resume_cannot_silently_adopt_new_objective(self):
        args = self.args("--resume", "synthetic-unused.pt", "--hard-background-bce-mix", ".2")
        manifest = {"fingerprint": "synthetic-manifest"}
        split = {"fingerprint": "synthetic-split"}
        old = {"manifest_fingerprint": manifest["fingerprint"], "split_fingerprint": split["fingerprint"],
               "run_path": str(Path(args.run).resolve()), "train_args": {}}
        with (patch.object(pipeline, "load_manifest", return_value=(manifest, Path.cwd())),
              patch.object(pipeline, "load_json", return_value=split),
              patch.object(pipeline, "validate_split", return_value=split),
              patch.object(pipeline, "safe_load_checkpoint", return_value=old),
              patch.object(pipeline, "SegmentationModel") as model):
            with self.assertRaisesRegex(pipeline.UserError, "Legacy resume cannot change --hard-background-bce-mix"):
                pipeline.train_command(args)
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
