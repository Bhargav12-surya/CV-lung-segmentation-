"""Export a native-CT nnU-Net v2 baseline and score original validation scans.

This tool never trains or runs inference. Project test cases and validation labels
are excluded from the nnU-Net dataset. All outputs are private experiment files.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lung_ct_segmentation as pipeline


def load_cohort(manifest_path, split_path):
    manifest, base = pipeline.load_manifest(manifest_path)
    split = pipeline.validate_split(manifest, pipeline.load_json(split_path))
    train = pipeline.choose_records(manifest, split, "train")
    val = pipeline.choose_records(manifest, split, "val")
    ids = [pipeline.safe_case_id(row["case_id"]) for row in train + val]
    if len(set(cid.casefold() for cid in ids)) != len(ids):
        raise pipeline.UserError("Training/validation case IDs collide on a case-insensitive filesystem.")
    return manifest, base, split, train, val


def assert_native_geometry(image, metadata, description):
    actual = pipeline.grid_dict(image)
    native = metadata["native_grid"]
    if (actual["size_xyz"] != native["size_xyz"]
            or not np.allclose(actual["spacing_xyz_mm"], native["spacing_xyz_mm"], atol=1e-5, rtol=0)
            or not np.allclose(actual["origin_xyz_mm"], native["origin_xyz_mm"], atol=1e-3, rtol=0)
            or not np.allclose(actual["direction_xyz"], native["direction_xyz"], atol=1e-5, rtol=0)):
        raise pipeline.UserError(f"{description} does not match the native CT geometry.")


def native_ct(record, metadata):
    """Recover the original HU grid, not an upsampled copy of the training cache."""
    sitk = pipeline.require("SimpleITK")
    sources = metadata["sources"]
    if record["route"] == "raw":
        # Preparation records CT files followed by the RTSTRUCT. Do not open the
        # RTSTRUCT: image export for validation must not consume its reference.
        series_uid = metadata["acquisition"]["series_uid"]
        ct_sources = sources[:-1]
        if len(ct_sources) < 2 or series_uid != record["source_identity"]:
            raise pipeline.UserError("Incomplete or inconsistent native DICOM CT source provenance.")
    elif record["route"] == "paired" and sources:
        ct_sources = sources[:1]
    else:
        raise pipeline.UserError(f"Unsupported or incomplete CT source for {record['case_id']}.")
    paths = []
    for source in ct_sources:
        path = source["path"]
        actual = pipeline.file_identity(path, "sha256" if source.get("sha256") else "stat")
        if actual != source:
            raise pipeline.UserError(
                f"CT source changed since preparation for {record['case_id']}. Verify the original data.")
        paths.append(path)
    if record["route"] == "raw":
        image = pipeline.read_inspected_ct(*pipeline.inspect_raw_ct(paths, series_uid))
    else:
        image = sitk.ReadImage(paths[0], sitk.sitkFloat32)
    assert_native_geometry(image, metadata, f"Original CT for {record['case_id']}")
    voxels = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(voxels).all() or voxels.min() < -40000 or voxels.max() > 100000:
        raise pipeline.UserError(f"Invalid original HU values for {record['case_id']}.")
    return image


def native_label(cache, record, metadata):
    native = np.load(cache / "native_mask.npy", mmap_mode="r", allow_pickle=False)
    try:
        if list(native.shape[::-1]) != metadata["native_grid"]["size_xyz"]:
            raise pipeline.UserError(f"Cached reference has wrong native shape: {record['case_id']}.")
        result = pipeline.validate_binary(native, allow_empty=record["annotation_status"] == "negative").copy()
        if record["annotation_status"] == "negative" and result.any():
            raise pipeline.UserError(f"Verified-negative reference has foreground: {record['case_id']}.")
        return result
    finally:
        if native._mmap is not None:
            native._mmap.close()


def cohort_provenance(manifest, split, train, val):
    values = {"schema": 1, "manifest_fingerprint": manifest["fingerprint"],
              "split_fingerprint": split["fingerprint"], "target": manifest["settings"]["target_roi"],
              "train_case_ids": [r["case_id"] for r in train], "validation_case_ids": [r["case_id"] for r in val],
              "image_grid": "native", "test_exported": False}
    return {**values, "fingerprint": pipeline.stable_hash(values)}


def export_dataset(manifest_path, split_path, dataset_dir):
    sitk = pipeline.require("SimpleITK")
    dataset = Path(dataset_dir).resolve()
    if not re.fullmatch(r"Dataset\d{3}_[A-Za-z0-9][A-Za-z0-9_]*", dataset.name):
        raise pipeline.UserError("Use a new nnU-Net dataset path such as nnUNet_raw/Dataset501_NSCLCTumour.")
    if dataset.exists():
        raise pipeline.UserError(f"Output already exists; choose a new path: {dataset}")
    manifest, base, split, train, val = load_cohort(manifest_path, split_path)
    if not any(r["annotation_status"] == "positive" for r in train):
        raise pipeline.UserError("Training needs at least one positive tumour reference.")
    dataset.mkdir(parents=True)
    for name in ("imagesTr", "labelsTr", "imagesTs"):
        (dataset / name).mkdir()
    # Write metadata last. An incomplete export is intentionally not a usable
    # nnU-Net dataset; preserve the partial directory for diagnosis.
    for subset, records in (("train", train), ("val", val)):
        for index, record in enumerate(records, 1):
            case = record["case_id"]
            cache, metadata = pipeline.cache_path(base, record)
            image = native_ct(record, metadata)
            image_folder = "imagesTr" if subset == "train" else "imagesTs"
            sitk.WriteImage(image, str(dataset / image_folder / f"{case}_0000.nii.gz"), True)
            del image
            if subset == "train":
                label = native_label(cache, record, metadata)
                mask = pipeline.image_on_grid(label, metadata["native_grid"])
                sitk.WriteImage(mask, str(dataset / "labelsTr" / f"{case}.nii.gz"), True)
                del mask, label
            print(f"Exported nnU-Net {subset} scan {index}/{len(records)}", flush=True)
    pipeline.atomic_json(dataset / "baseline_export.json", cohort_provenance(manifest, split, train, val))
    pipeline.atomic_json(dataset / "dataset.json", {"channel_names": {"0": "CT"},
                         "labels": {"background": 0, "tumour": 1},
                         "numTraining": len(train), "file_ending": ".nii.gz"})
    return dataset


def score_validation(manifest_path, split_path, dataset_dir, predictions_dir, output_dir):
    sitk = pipeline.require("SimpleITK")
    dataset = Path(dataset_dir).resolve()
    predictions = Path(predictions_dir).resolve()
    output = Path(output_dir).resolve()
    if output.exists():
        raise pipeline.UserError(f"Output already exists; choose a new path: {output}")
    manifest, base, split, train, val = load_cohort(manifest_path, split_path)
    expected = cohort_provenance(manifest, split, train, val)
    if (not (dataset / "dataset.json").is_file()
            or pipeline.load_json(dataset / "baseline_export.json") != expected):
        raise pipeline.UserError("Dataset export does not match the current manifest and split.")
    expected_files = {f"{r['case_id']}.nii.gz" for r in val}
    actual_files = {p.name for p in predictions.glob("*.nii.gz") if p.is_file()}
    if expected_files != actual_files:
        raise pipeline.UserError("Need exactly the complete validation prediction set: "
                                 f"{len(expected_files - actual_files)} missing, "
                                 f"{len(actual_files - expected_files)} unexpected.")
    rows = []
    for index, record in enumerate(val, 1):
        case = record["case_id"]
        cache, metadata = pipeline.cache_path(base, record)
        path = predictions / f"{case}.nii.gz"
        prediction = sitk.ReadImage(str(path))
        assert_native_geometry(prediction, metadata, f"Validation prediction for {case}")
        mask = pipeline.validate_binary(sitk.GetArrayFromImage(prediction), allow_empty=True)
        reference = native_label(cache, record, metadata)
        metrics = pipeline.evaluate_arrays(mask, reference, metadata["native_grid"]["spacing_xyz_mm"][::-1])
        rows.append({"case_id": case, "patient_id": record["patient_id"], "status": "success",
                     "prediction_sha256": pipeline.file_digest(path), **metrics})
        del prediction, mask, reference
        print(f"Scored nnU-Net validation scan {index}/{len(val)}", flush=True)
    summary = pipeline.bootstrap_summary(rows)
    summary["small_tumour_under_20_ml"] = pipeline.bootstrap_summary(
        [r for r in rows if 0 < r["reference_volume_ml"] < 20])
    output.mkdir(parents=True)
    pipeline.atomic_json(output / "protocol.json", {"partition": "val", "method": "external nnU-Net masks",
                         "target": expected["target"], "manifest_fingerprint": expected["manifest_fingerprint"],
                         "split_fingerprint": expected["split_fingerprint"],
                         "export_fingerprint": expected["fingerprint"],
                         "case_ids": expected["validation_case_ids"], "test_used": False,
                         "scope": "Scoring only; model training/checkpoint provenance is not inferred from masks."})
    pipeline.atomic_json(output / "patient_metrics.json", rows)
    pipeline.write_csv(output / "patient_metrics.csv", rows)
    pipeline.atomic_json(output / "aggregates.json", summary)
    print(f"Validation mean Dice {summary['metrics']['dice']['mean']:.4f}; "
          f"zero-overlap cases {summary['zero_overlap_cases']}/{len(rows)}.")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Create a fresh native train/validation dataset.")
    score = commands.add_parser("score-validation", help="Rescore complete native validation masks.")
    for command in (export, score):
        command.add_argument("--manifest", required=True, type=Path)
        command.add_argument("--splits", required=True, type=Path)
        command.add_argument("--dataset", required=True, type=Path)
    score.add_argument("--predictions", required=True, type=Path)
    score.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_dataset(args.manifest, args.splits, args.dataset)
            print(f"nnU-Net training/validation export complete: {result}")
        else:
            score_validation(args.manifest, args.splits, args.dataset, args.predictions, args.output)
    except (pipeline.UserError, OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
