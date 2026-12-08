"""Explain selected validation misses with frozen weights; never train or tune.

Uses three purposefully selected validation cases at most. Reference masks are
used after full-volume inference and in explicitly labelled oracle crop probes.
Do not use this small sample to choose a deployment threshold or estimate Dice.
"""
import argparse
import gc
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lung_ct_segmentation as pipeline


CUTOFFS = (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95)


def positive_scores(probability):
    return {"target_max_probability": float(np.max(probability)),
            "target_median_probability": float(np.median(probability)),
            "target_p90_probability": float(np.quantile(probability, .9))}


def probability_profile(probability, reference, spacing_zyx_mm, thresholds=CUTOFFS):
    probability, reference = np.asarray(probability), np.asarray(reference)
    if probability.ndim != 3 or probability.shape != reference.shape or not probability.size:
        raise pipeline.UserError("Probability and reference must share a nonempty 3D grid.")
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise pipeline.UserError("Probability must be finite and in [0,1].")
    if not np.isin(np.unique(reference), (0, 1)).all():
        raise pipeline.UserError("Expected a binary reference.")
    spacing = pipeline.positive_spacing(spacing_zyx_mm)
    thresholds = tuple(float(t) for t in thresholds)
    if not thresholds or any(not math.isfinite(t) or not 0 < t < 1 for t in thresholds):
        raise pipeline.UserError("Diagnostic cutoffs must be finite and strictly between 0 and 1.")
    voxel_ml = float(np.prod(spacing) / 1000)
    target = probability[reference != 0]
    if not target.size:
        raise pipeline.UserError("Expected a positive reference for the localization probe.")
    stats = positive_scores(target)
    background_at_median = 0
    background_max = None
    fp = [0] * len(thresholds)
    # Stream background slices; never copy the entire background vector.
    for start in range(0, probability.shape[0], 8):
        p = probability[start:start + 8]
        outside = reference[start:start + 8] == 0
        if outside.any():
            peak = float(np.max(p, where=outside, initial=0.))
            background_max = peak if background_max is None else max(peak, background_max)
            background_at_median += int(np.count_nonzero(outside & (p >= stats["target_median_probability"])))
            for index, cutoff in enumerate(thresholds):
                fp[index] += int(np.count_nonzero(outside & (p >= cutoff)))
    rows = []
    for cutoff, negative in zip(thresholds, fp):
        tp = int(np.count_nonzero(target >= cutoff))
        rows.append({"threshold": cutoff, "dice": 2 * tp / (target.size + tp + negative),
                     "recall": tp / target.size, "false_positive_volume_ml": negative * voxel_ml})
    return {**stats, "target_voxels": int(target.size), "reference_volume_ml": target.size * voxel_ml,
            "background_max_probability": background_max,
            "background_volume_at_target_median_ml": background_at_median * voxel_ml, "thresholds": rows}


def select_sentinels(control_rows, changed_rows):
    def keyed(rows):
        mapping = {}
        for row in rows:
            cid = pipeline.safe_case_id(row["case_id"])
            if cid in mapping or row.get("status") != "success":
                raise pipeline.UserError("Sentinel selection requires unique successful rows.")
            mapping[cid] = row
        return mapping
    control, changed = keyed(control_rows), keyed(changed_rows)
    if not control or set(control) != set(changed):
        raise pipeline.UserError("Pilot validation case sets disagree.")
    for cid, a in control.items():
        b = changed[cid]
        if (a["patient_id"] != b["patient_id"]
                or abs(a["reference_volume_ml"] - b["reference_volume_ml"]) > 1e-6):
            raise pipeline.UserError("Matched validation identities or reference volumes disagree.")
    positives = sorted((cid for cid, r in control.items() if r["reference_volume_ml"] > 0),
                       key=lambda cid: (control[cid]["reference_volume_ml"], cid))
    small = [cid for cid in positives if control[cid]["reference_volume_ml"] < 20]
    shared = [cid for cid in positives if control[cid]["zero_overlap"] and changed[cid]["zero_overlap"]]
    newly = [cid for cid in small if not control[cid]["zero_overlap"] and changed[cid]["zero_overlap"]]
    retained = [cid for cid in small if not control[cid]["zero_overlap"] and not changed[cid]["zero_overlap"]]
    output = []
    if shared:
        output.append((shared[0], "smallest_shared_miss"))
    if newly:
        output.append((newly[len(newly) // 2], "median_size_new_small_miss"))
    if retained:
        best = min(retained, key=lambda cid: (-min(control[cid]["dice"], changed[cid]["dice"]), cid))
        output.append((best, "small_overlap_positive_control"))
    if not output:
        raise pipeline.UserError("No eligible localization sentinels in these pilot results.")
    return output


def target_crop_probe(model, hu, label, meta, saved, device, precision, full_working):
    """Score the same target voxels in two reference-localized crops, not a deployable prediction."""
    coords = np.argwhere(label != 0)
    patch = np.asarray(saved["patch"])
    if not len(coords):
        raise pipeline.UserError("Working-grid reference is empty.")
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    volume_end = np.maximum(0, np.asarray(hu.shape) - patch)
    min_start, max_start = np.maximum(0, hi - patch + 1), np.minimum(lo, volume_end)
    if np.any(min_start > max_start):
        return {"status": "target_does_not_fit_one_crop"}
    centre = np.clip((lo + hi) // 2 - patch // 2, min_start, max_start)
    # Move the target away from the centre along the axis with most room.
    requested_shift = patch // 4
    lower = np.maximum(min_start, centre - requested_shift)
    upper = np.minimum(max_start, centre + requested_shift)
    axis = int(np.argmax(np.maximum(centre - lower, upper - centre) / patch))
    shifted = centre.copy()
    shifted[axis] = lower[axis] if centre[axis] - lower[axis] >= upper[axis] - centre[axis] else upper[axis]
    starts = [("centred", centre)]
    if shifted[axis] != centre[axis]:
        starts.append(("shifted", shifted))
    torch = pipeline.require("torch")
    q = torch.from_numpy(pipeline.inference_descriptor(meta, saved["acquisition_stats"],
                         saved.get("metadata_control", "normal"))[None]).to(device)
    out = {"status": "oracle_crop_only_not_an_accuracy_metric",
           "whole_scan_same_working_voxels": positive_scores(full_working[tuple(coords.T)]), "crops": []}
    for name, start in starts:
        crop = pipeline.extract_patch(hu, start, patch, -1024.)
        image = torch.from_numpy(pipeline.windows_from_hu(crop, model.config.channels)[None]).to(device)
        with torch.inference_mode(), pipeline.autocast_context(device, precision):
            output = model(image, q, collect_aux=False)["logits"][0, 0].float().sigmoid().cpu().numpy()
        probabilities = output[tuple((coords - start).T)]
        out["crops"].append({"placement": name, "offset_from_centred_zyx": (start - centre).tolist(),
                             **positive_scores(probabilities),
                             "recall_at_0_50": float(np.mean(probabilities >= .5))})
    return out


def probe_one(record, base, model, saved, device, precision, overlap):
    sitk = pipeline.require("SimpleITK")
    directory, metadata = pipeline.cache_path(base, record)
    arrays = []
    try:
        for name in ("hu", "mask", "native_mask"):
            arrays.append(np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False))
        hu, working_mask, native_mask = arrays
        # The volume prediction path takes CT only. The reference is introduced
        # after reconstruction, for the forensic metrics and oracle crop study.
        working, timing = pipeline.predict_working_volume(
            model, hu, metadata, saved["acquisition_stats"], tuple(saved["patch"]), overlap,
            device, precision, saved.get("metadata_control", "normal"))
        native_image = pipeline.native_probability(working, metadata)
        score = probability_profile(sitk.GetArrayViewFromImage(native_image),
                                    native_mask, metadata["native_spacing_zyx_mm"])
        del native_image
        crops = target_crop_probe(model, hu, working_mask, metadata, saved, device, precision, working)
        return {"full_native": score, "crop_probe": crops, "inference_seconds": timing["inference_seconds"]}
    finally:
        for array in arrays:
            array._mmap.close()


def replay_delta_at_half(full_native, original):
    if not math.isclose(float(original["threshold"]), .5, abs_tol=1e-8, rel_tol=0) or pipeline.postprocessing_recipe(
            original.get("postprocessing", "none"))["mode"] != "none":
        raise pipeline.UserError("Probe requires unfiltered pilot metrics at cutoff 0.50.")
    replay = next(row for row in full_native["thresholds"] if row["threshold"] == .5)
    delta = replay["dice"] - float(original["dice"])
    # Allow small numerical differences across CUDA kernels. Reject a changed
    # reconstruction before using its confidence scores to explain failures.
    if not math.isfinite(delta) or abs(delta) > .002:
        raise pipeline.UserError(f"Replay Dice differed from the saved result by {delta:.6f}.")
    return delta


def run(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise pipeline.UserError("Choose a fresh diagnostic output path.")
    manifest, base = pipeline.load_manifest(args.manifest)
    split = pipeline.validate_split(manifest, pipeline.load_json(args.splits))
    validation = {r["case_id"]: r for r in pipeline.choose_records(manifest, split, "val")}
    inputs = []
    for role, root in (("control", Path(args.control)), ("changed", Path(args.changed))):
        config = pipeline.load_json(root / "resolved_config.json")
        if (config["manifest_fingerprint"] != manifest["fingerprint"]
                or config["split_fingerprint"] != split["fingerprint"]):
            raise pipeline.UserError("Pilot config does not match this manifest and split.")
        rows = pipeline.load_json(root / "validation" / f"epoch_{args.epoch:04d}" / "patient_metrics.json")
        if len(rows) != len(validation) or {r["case_id"] for r in rows} != validation.keys():
            raise pipeline.UserError("Require the complete original validation list.")
        if any(r["patient_id"] != validation[r["case_id"]]["patient_id"] for r in rows):
            raise pipeline.UserError("Saved validation patient IDs do not match the manifest.")
        inputs.append((role, root, rows))
    sentinels = select_sentinels(inputs[0][2], inputs[1][2])
    report = {"scope": "Purposive validation diagnostics, no retraining, no test data accessed, no threshold selected.",
              "manifest_fingerprint": manifest["fingerprint"], "split_fingerprint": split["fingerprint"],
              "epoch": args.epoch, "status": "in_progress",
              "cases": [{"case_id": cid, "selection": reason} for cid, reason in sentinels], "models": {}}
    device = pipeline.select_device(args.device)
    for role, root, rows in inputs:
        path = root / "checkpoints" / "best.pt"
        model, saved = pipeline.load_inference_model(path, device)
        if (saved.get("completed_epochs") != args.epoch or saved.get("overfit_cases")
                or saved.get("manifest_fingerprint") != manifest["fingerprint"]
                or saved.get("split_fingerprint") != split["fingerprint"]):
            raise pipeline.UserError("Best checkpoint must be a real cohort run for the requested validation epoch.")
        precision = pipeline.resolve_precision(device, saved["precision"])
        overlap = float(saved["train_args"]["overlap"])
        metrics = {row["case_id"]: row for row in rows}
        report["models"][role] = {"checkpoint_sha256": pipeline.file_digest(path),
                                  "run": str(root), "precision": precision, "overlap": overlap, "cases": []}
        for cid, reason in sentinels:
            print(f"{role}: running {reason}", flush=True)
            result = probe_one(validation[cid], base, model, saved, device, precision, overlap)
            # Ensure the original protocol is reproduced before interpreting scores.
            row = metrics[cid]
            result["original_dice_at_0_50"] = row["dice"]
            result["dice_delta_from_original_at_0_50"] = replay_delta_at_half(result["full_native"], row)
            result["case_id"], result["selection"] = cid, reason
            report["models"][role]["cases"].append(result)
            pipeline.atomic_json(output, report)
            print(f"{role}: {reason} completed; target p50 "
                  f"{result['full_native']['target_median_probability']:.4f}", flush=True)
        del model, saved
        gc.collect()
    report["status"] = "complete"
    pipeline.atomic_json(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--control", default="runs/pilot_size_only")
    parser.add_argument("--changed", default="runs/pilot_hard_background_seed42")
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (pipeline.UserError, OSError, RuntimeError, KeyError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
