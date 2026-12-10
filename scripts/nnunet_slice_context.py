"""Export a matched 2.5D nnU-Net candidate from the existing native CT export.

The centre slice is unchanged. Two extra channels sample CT at +/-3 mm along
the native slice axis; masks, patient split, 2D patch/batch size and training-
only CT normalization stay fixed. No training, inference or test export.
"""
import argparse
import copy
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import nnunet_baseline as baseline

pipeline = baseline.pipeline
CONTEXT_OFFSETS_MM = (0., -3., 3.)
DATASET_NAME = re.compile(r"Dataset(\d{3})_[A-Za-z0-9][A-Za-z0-9_]*")


def shift_native_slices(hu, spacing_mm, offset_mm):
    """Sample the same in-plane coordinates at z + offset_mm; replicate edges."""
    hu = np.asarray(hu, dtype=np.float32)
    if hu.ndim != 3 or not hu.size or not np.isfinite(hu).all():
        raise pipeline.UserError("Slice context needs a finite nonempty ZYX CT volume.")
    if not math.isfinite(spacing_mm) or spacing_mm <= 0 or not math.isfinite(offset_mm):
        raise pipeline.UserError("Slice spacing must be positive and the offset finite.")
    depth = hu.shape[0]
    shift = max(1 - depth, min(depth - 1, offset_mm / spacing_mm))
    result = np.empty_like(hu)
    for z in range(depth):
        at = max(0., min(depth - 1, z + shift))
        lower = int(at)
        fraction = at - lower
        if fraction == 0:
            result[z] = hu[lower]
        else:
            np.multiply(hu[lower], 1. - fraction, out=result[z])
            result[z] += hu[lower + 1] * fraction
    return result


def make_context_plan(base_plan, source_dataset_name, target_dataset_name):
    """Clone the one-channel CT plan rather than refitting CT stats or patch size."""
    if (base_plan.get("dataset_name") != source_dataset_name
            or base_plan.get("plans_name") != "nnUNetPlans"):
        raise pipeline.UserError("Expected the original nnUNetPlans for the source dataset.")
    if (base_plan.get("transpose_forward", [])[:1] != [0]
            or base_plan.get("transpose_backward", [])[:1] != [0]):
        raise pipeline.UserError("The 2D plan must keep the native slice axis as its slice axis.")
    config = base_plan.get("configurations", {}).get("2d")
    props = base_plan.get("foreground_intensity_properties_per_channel", {})
    if (not config or config.get("inherits_from") or config.get("previous_stage")
            or config.get("normalization_schemes") != ["CTNormalization"]
            or config.get("use_mask_for_norm") != [False] or set(props) != {"0"}
            or not isinstance(props["0"], dict) or not props["0"]):
        raise pipeline.UserError("Need an unchanged single-channel native-CT 2D baseline plan.")
    result = copy.deepcopy(base_plan)
    target_config = copy.deepcopy(config)
    target_config["normalization_schemes"] = ["CTNormalization"] * len(CONTEXT_OFFSETS_MM)
    target_config["use_mask_for_norm"] = [False] * len(CONTEXT_OFFSETS_MM)
    result["dataset_name"] = target_dataset_name
    result["configurations"] = {"2d": target_config}
    result["foreground_intensity_properties_per_channel"] = {
        str(i): copy.deepcopy(props["0"]) for i in range(len(CONTEXT_OFFSETS_MM))
    }
    return result


def require_exact_files(folder, expected):
    actual = {p.name for p in folder.glob("*.nii.gz") if p.is_file()}
    if actual != expected:
        raise pipeline.UserError(f"{folder.name} does not exactly match the source cohort "
                                 f"({len(expected - actual)} missing; {len(actual - expected)} extra).")


def write_context_images(source, destination, metadata, case):
    sitk = pipeline.require("SimpleITK")
    central = sitk.ReadImage(str(source))
    baseline.assert_native_geometry(central, metadata, f"Source CT for {case}")
    hu = sitk.GetArrayViewFromImage(central)
    if not np.isfinite(hu).all() or hu.min() < -40000 or hu.max() > 100000:
        raise pipeline.UserError(f"Invalid original HU values for {case}.")
    shutil.copyfile(source, destination / f"{case}_0000.nii.gz")
    for channel, offset in enumerate(CONTEXT_OFFSETS_MM[1:], start=1):
        shifted = shift_native_slices(hu, central.GetSpacing()[2], offset)
        image = sitk.GetImageFromArray(shifted)
        image.CopyInformation(central)
        sitk.WriteImage(image, str(destination / f"{case}_{channel:04d}.nii.gz"), True)
        del shifted, image


def export_context(manifest_path, split_path, source_dataset_dir, target_dataset_dir, preprocessed_root):
    sitk = pipeline.require("SimpleITK")
    source, target = Path(source_dataset_dir).resolve(), Path(target_dataset_dir).resolve()
    preprocessed = Path(preprocessed_root).resolve()
    pre_target = preprocessed / target.name
    names = (DATASET_NAME.fullmatch(source.name), DATASET_NAME.fullmatch(target.name))
    if not all(names) or names[0][1] == names[1][1]:
        raise pipeline.UserError("Use two distinct nnU-Net dataset IDs, e.g. Dataset501_* and Dataset502_*.")
    if (target.exists() or pre_target.exists() or target == pre_target
            or target.is_relative_to(source) or pre_target.is_relative_to(source)):
        raise pipeline.UserError("Choose fresh, separate raw and preprocessed destinations.")
    # nnU-Net resolves datasets by number, so reject aliases of the new ID too.
    for root in (target.parent, preprocessed):
        if any(path.is_dir() for path in root.glob(f"Dataset{names[1][1]}_*")):
            raise pipeline.UserError("Target dataset ID already exists in raw or preprocessed.")
    manifest, base, split, train, val = baseline.load_cohort(manifest_path, split_path)
    provenance = baseline.cohort_provenance(manifest, split, train, val)
    if pipeline.load_json(source / "baseline_export.json") != provenance:
        raise pipeline.UserError("Source export does not match the current manifest and patient split.")
    expected_dataset = {"channel_names": {"0": "CT"}, "labels": {"background": 0, "tumour": 1},
                        "numTraining": len(train), "file_ending": ".nii.gz"}
    if pipeline.load_json(source / "dataset.json") != expected_dataset or (source / "labelsTs").exists():
        raise pipeline.UserError("Source must be the original binary CT export without validation labels.")
    require_exact_files(source / "imagesTr", {f"{r['case_id']}_0000.nii.gz" for r in train})
    require_exact_files(source / "imagesTs", {f"{r['case_id']}_0000.nii.gz" for r in val})
    require_exact_files(source / "labelsTr", {f"{r['case_id']}.nii.gz" for r in train})
    pre_source = preprocessed / source.name
    base_plan = pipeline.load_json(pre_source / "nnUNetPlans.json")
    plan = make_context_plan(base_plan, source.name, target.name)
    base_fingerprint = pipeline.load_json(pre_source / "dataset_fingerprint.json")
    if (base_fingerprint.get("foreground_intensity_properties_per_channel")
            != base_plan["foreground_intensity_properties_per_channel"]):
        raise pipeline.UserError("The source plan and its training-only CT fingerprint disagree.")
    new_fingerprint = {**base_fingerprint, "foreground_intensity_properties_per_channel":
                       plan["foreground_intensity_properties_per_channel"]}
    dataset_json = {**expected_dataset, "channel_names": {str(i): "CT" for i in range(len(CONTEXT_OFFSETS_MM))}}
    for directory in ("imagesTr", "labelsTr", "imagesTs"):
        (target / directory).mkdir(parents=True)
    for folder, records in (("imagesTr", train), ("imagesTs", val)):
        for index, record in enumerate(records, 1):
            case = pipeline.safe_case_id(record["case_id"])
            cache, metadata = pipeline.cache_path(base, record)
            write_context_images(source / folder / f"{case}_0000.nii.gz", target / folder, metadata, case)
            if folder == "imagesTr":
                label_path = source / "labelsTr" / f"{case}.nii.gz"
                label = sitk.ReadImage(str(label_path))
                baseline.assert_native_geometry(label, metadata, f"Training label for {case}")
                if not np.array_equal(sitk.GetArrayViewFromImage(label), baseline.native_label(cache, record, metadata)):
                    raise pipeline.UserError(f"Original training label was altered for {case}.")
                shutil.copyfile(label_path, target / "labelsTr" / label_path.name)
                del label
            if index == len(records) or index % 10 == 0:
                print(f"Exported context {folder}: {index}/{len(records)}", flush=True)
    context_protocol = {"schema": 1, "cohort_fingerprint": provenance["fingerprint"],
                        "source_dataset": source.name, "dataset": target.name,
                        "slice_offsets_mm": list(CONTEXT_OFFSETS_MM),
                        "interpolation": "linear_native_slice_axis_edge_replicated",
                        "ct_normalization": "reuse_centre_channel_training_statistics",
                        "base_plan_fingerprint": pipeline.stable_hash(base_plan),
                        "context_plan_fingerprint": pipeline.stable_hash(plan)}
    pre_target.mkdir(parents=True)
    pipeline.atomic_json(pre_target / "nnUNetPlans.json", plan)
    pipeline.atomic_json(pre_target / "dataset_fingerprint.json", new_fingerprint)
    pipeline.atomic_json(pre_target / "dataset.json", dataset_json)
    pipeline.atomic_json(target / "context_export.json", {
        **context_protocol, "fingerprint": pipeline.stable_hash(context_protocol)})
    pipeline.atomic_json(target / "baseline_export.json", provenance)
    # Dataset metadata is the readiness marker. Existing exports are never altered.
    pipeline.atomic_json(target / "dataset.json", dataset_json)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--source-dataset", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--preprocessed-root", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        output = export_context(args.manifest, args.splits, args.source_dataset, args.dataset, args.preprocessed_root)
    except (pipeline.UserError, OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(f"Matched 2.5D export complete: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
