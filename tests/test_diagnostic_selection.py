"""Check training-case diagnostic selection without training or patient data."""
import argparse
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import lung_ct_segmentation as pipeline


class StopBeforeTraining(Exception):
    pass


class TinyModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


class DiagnosticSelectionTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"case_id": case_id, "patient_id": f"patient-{i}",
             "source_identity": f"source-{i}", "annotation_status": "positive"}
            for i, case_id in enumerate(("large", "small", "val-only", "test-only"))
        ]
        self.manifest = {"fingerprint": "synthetic-manifest", "records": self.records,
                         "settings": {"spacing_zyx_mm": [2.5, 1., 1.], "target_roi": "GTV-1"}}
        self.split = {"manifest_fingerprint": self.manifest["fingerprint"], "partitions": {
            "train": ["large", "small"], "val": ["val-only"], "test": ["test-only"], "external": []}}
        self.split["fingerprint"] = pipeline.stable_hash(self.split)
        self.root = Path("synthetic-diagnostic-fixture").resolve()

    def args(self, flags=()):
        args = pipeline.build_parser().parse_args([
            "train", "--manifest", "unused-manifest", "--splits", "unused-split",
            "--run", str(self.root / "run"), "--device", "cpu", "--precision", "fp32",
            "--preset", "compact", *flags])
        args._provided = {token for token in flags if token.startswith("--")}
        return args

    def mock_inputs(self, stack, saved=None):
        stack.enter_context(patch.object(pipeline, "load_manifest", return_value=(self.manifest, self.root)))
        stack.enter_context(patch.object(pipeline, "load_json", return_value=self.split))
        if saved is not None:
            stack.enter_context(patch.object(pipeline, "safe_load_checkpoint", return_value=saved))

    def saved(self, train_args, diagnostic_ids=None):
        return {"manifest_fingerprint": self.manifest["fingerprint"],
                "split_fingerprint": self.split["fingerprint"], "run_path": str(self.root / "run"),
                "train_args": train_args, "overfit_cases": len(diagnostic_ids or []),
                "diagnostic_case_ids": diagnostic_ids or [], "precision": "fp32", "acquisition_stats": {}}

    def test_explicit_ids_select_exact_cases_in_supplied_order(self):
        records = pipeline.choose_records(self.manifest, self.split, "train")
        self.assertEqual(pipeline.select_training_diagnostic(records, case_ids=["small", "large"]),
                         [self.records[1], self.records[0]])
        self.assertEqual(pipeline.select_training_diagnostic(records, count=1), self.records[:1])
        self.assertIsNone(pipeline.select_training_diagnostic(records))

    def test_rejects_held_out_unknown_duplicate_and_too_many_ids(self):
        records = pipeline.choose_records(self.manifest, self.split, "train")
        for invalid in (["val-only"], ["test-only"], ["unknown"], ["small", "small"],
                        ["small", "other", "large"], []):
            with self.subTest(invalid=invalid), self.assertRaises(pipeline.UserError):
                pipeline.select_training_diagnostic(records, case_ids=invalid)

    def test_parser_requires_one_selection_method(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args(("--overfit-cases", "1", "--overfit-case-id", "small"))

    def test_fresh_diagnostic_is_marked_before_training_and_never_reads_val_cases(self):
        args = self.args(("--overfit-case-id", "small"))
        with contextlib.ExitStack() as stack:
            self.mock_inputs(stack)
            stack.enter_context(patch.object(Path, "mkdir"))
            stack.enter_context(patch.object(pipeline.shutil, "copy2"))
            stack.enter_context(patch.object(pipeline, "environment", return_value={}))
            atomic = stack.enter_context(patch.object(pipeline, "atomic_json"))
            stats = stack.enter_context(patch.object(pipeline, "acquisition_statistics", return_value={}))
            choose = stack.enter_context(patch.object(pipeline, "choose_records", wraps=pipeline.choose_records))
            stack.enter_context(patch.object(pipeline, "SegmentationModel", TinyModel))
            checkpoint = stack.enter_context(patch.object(
                pipeline, "atomic_checkpoint", side_effect=StopBeforeTraining))
            loader = stack.enter_context(patch.object(pipeline, "DataLoader"))
            with self.assertRaises(StopBeforeTraining):
                pipeline.train_command(args)
        self.assertTrue(args.no_augmentation)
        choose.assert_called_once_with(self.manifest, self.split, "train")
        stats.assert_called_once_with([self.records[1]], self.root)
        loader.assert_not_called()
        payload = checkpoint.call_args.args[1]
        self.assertEqual(payload["overfit_cases"], 1)
        self.assertEqual(payload["diagnostic_case_ids"], ["small"])
        self.assertEqual(payload["train_args"]["overfit_cases"], 0)
        self.assertEqual(payload["train_args"]["overfit_case_id"], ["small"])
        protocol = next(call.args[1] for call in atomic.call_args_list if call.args[0].name == "protocol.json")
        self.assertEqual(protocol["partition"], "train-diagnostic")
        self.assertEqual(protocol["diagnostic_case_ids"], ["small"])

    def test_legacy_checkpoint_cannot_be_turned_into_an_explicit_diagnostic(self):
        args = self.args(("--resume", "unused.pt", "--overfit-case-id", "small"))
        with contextlib.ExitStack() as stack:
            self.mock_inputs(stack, self.saved({}))
            model = stack.enter_context(patch.object(pipeline, "SegmentationModel"))
            with self.assertRaisesRegex(pipeline.UserError, "Legacy resume cannot change --overfit-case-id"):
                pipeline.train_command(args)
        model.assert_not_called()

    def test_saved_explicit_ids_restore_and_conflicting_ids_are_rejected(self):
        saved = self.saved({"overfit_case_id": ["small"], "overfit_cases": 0}, ["small"])
        args = self.args(("--resume", "unused.pt"))
        with contextlib.ExitStack() as stack:
            self.mock_inputs(stack, saved)
            select = stack.enter_context(patch.object(
                pipeline, "load_hard_negative_index", side_effect=StopBeforeTraining))
            with self.assertRaises(StopBeforeTraining):
                pipeline.train_command(args)
            self.assertEqual(select.call_args.args[3], [self.records[1]])
            self.assertTrue(args.no_augmentation)
            with self.assertRaisesRegex(pipeline.UserError, "Resume cannot change --overfit-case-id"):
                pipeline.train_command(self.args(("--resume", "unused.pt", "--overfit-case-id", "large")))

    def test_diagnostic_checkpoints_never_run_regular_inference(self):
        for fields in ({"overfit_cases": 1}, {"diagnostic_case_ids": ["small"]}):
            for command in ("evaluate", "predict"):
                args = argparse.Namespace(command=command, device="cpu", manifest="unused-manifest",
                                          checkpoint="diagnostic.pt")
                with self.subTest(command=command, fields=fields), contextlib.ExitStack() as stack:
                    self.mock_inputs(stack)
                    stack.enter_context(patch.object(pipeline, "load_inference_model",
                                                      return_value=(None, fields)))
                    evaluate = stack.enter_context(patch.object(pipeline, "evaluate_records"))
                    with self.assertRaisesRegex(pipeline.UserError, "cannot be used for regular evaluation"):
                        pipeline.inference_command(args)
                    evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
