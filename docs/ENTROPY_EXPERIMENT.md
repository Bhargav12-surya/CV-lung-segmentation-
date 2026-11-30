# Small-tumour entropy experiment

This experiment keeps NSCLC-Radiomics, the GTV-1 target, and the medium MSF-HSAT model. It tests whether **local CT texture entropy** helps select useful training regions around small tumours. It does not establish an improvement until both variants are evaluated on the same patients.

## 1. Download the original data

1. Open [NSCLC-Radiomics on The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/nsclc-radiomics/) ([official backup page](https://wiki.cancerimagingarchive.net/display/Public/NSCLC-Radiomics)).
2. Under **Data Access**, choose Version 4's **Images, Segmentations, and Radiation Therapy Structures** download (about **35.78 GB**). Open the downloaded `.tcia` manifest with the NBIA/TCIA Data Retriever. Do not choose the CT-only row: training also needs the **RTSTRUCT** tumour contours. This pipeline uses CT + RTSTRUCT and ignores DICOM SEG.
3. Save the downloaded series under `D:\CV\data\nsclc_radiomics`, keeping the series folders intact. Allow additional disk space for the prepared cache. Data and checkpoints are intentionally excluded from GitHub.

If you have backups, recover the original prepared manifest, patient split and saved checkpoints together. The split must match the manifest. If the original artifacts are unavailable, create **one** new patient split for both runs and treat the previous scores as historical, not a matched comparison.

## 2. Prepare and verify

Use a CUDA-enabled PyTorch environment for training. If you only have the CPU
test environment, create a separate one in PowerShell:

```powershell
Set-Location D:\CV
py -3.12 -m venv .venv-gpu
$projectPython = ".\.venv-gpu\Scripts\python.exe"
```

Install the Windows CUDA build from the [official PyTorch selector](https://pytorch.org/get-started/locally/),
replacing its `pip install` prefix with `& $projectPython -m pip install` and
keeping the package and index arguments it gives you. Then run:

```powershell
& $projectPython -m pip install -r requirements.txt
& $projectPython lung_ct_segmentation.py doctor
```

Confirm that `doctor` lists the intended CUDA GPU. If you already have a working cache and matching split, **skip** the following two commands:

```powershell
& $projectPython lung_ct_segmentation.py prepare `
  --dicom-root data/nsclc_radiomics --output prepared/nsclc `
  --roi GTV-1 --spacing 2.5 1 1 --release "TCIA-NSCLC-Radiomics-v4"
& $projectPython lung_ct_segmentation.py split `
  --manifest prepared/nsclc/manifest.json --output splits/main.json `
  --seed 42 --val-fraction 0.2 --test-fraction 0.2
```

Review the preparation QC and ensure that both runs use these exact same manifest and split files. A seed alone does not guarantee that a rebuilt cohort matches the previous experiment.

## 3. Compare size-aware sampling with and without entropy

Size-aware sampling changes how often **foreground** patches come from small training patients. The entropy option changes **where within a selected small tumour** the foreground anchor is chosen. It compares the usual random anchor with up to seven additional foreground candidates, using the Shannon entropy of a 16-bin CT-intensity histogram within roughly 5 mm of each candidate along each axis. It keeps the usual anchor if no candidate scores higher. This is a measure of texture variation, not the model's prediction uncertainty. A high-entropy region is not necessarily tumour: the training contour restricts candidates to actual foreground.

`--small-tumor-entropy-probability` defaults to `0` (off). With `0.5`, the rule is attempted on about half of eligible small-tumour foreground draws. Normal foreground, anatomical-background and uniform routes remain available. The full training patch retains context; no tumour mask, texture gate, or entropy-based crop is needed at inference.

Start with a matched pilot. The **only** scientific difference between these two runs is the entropy probability. The `20 mL` cutoff and sampling shares are starting settings, not optimized values. Each command starts training **after** preflight; run the second only after the first finishes successfully.

```powershell
$commonTrain = @(
  '--manifest', 'prepared/nsclc/manifest.json', '--splits', 'splits/main.json',
  '--model', 'hybrid3d', '--preset', 'medium', '--preflight',
  '--max-epochs', '20', '--steps-per-epoch', '200', '--batch-size', '1',
  '--accumulation', '2', '--lr', '5e-5', '--seed', '42', '--workers', '0',
  '--val-every', '10', '--threshold', '0.5', '--loss', 'dice_bce',
  '--val-postprocessing', 'none', '--foreground-probability', '0.5',
  '--anatomical-background-probability', '0.4', '--hard-negative-probability', '0',
  '--small-tumor-probability', '0.35', '--small-tumor-max-ml', '20'
)

& $projectPython lung_ct_segmentation.py train @commonTrain `
  --run runs/pilot_size_only --small-tumor-entropy-probability 0
if ($LASTEXITCODE -ne 0) { throw "Size-only pilot failed; stop before the next run." }

& $projectPython lung_ct_segmentation.py train @commonTrain `
  --run runs/pilot_size_entropy --small-tumor-entropy-probability 0.5
```

Use fresh output paths. Do not resume the control with the entropy flag enabled. Inspect `runs/pilot_size_entropy/sampling/epoch_*.json` for `entropy_guidance_attempts` and `entropy_guidance_changes`. A short pilot checks feasibility; it does not prove better performance after full training.

## 4. Judge the result on the full validation scans

Evaluate both `best.pt` checkpoints with the same **0.50 cutoff** and **no component filtering**. Do not pass an operating-point file for this comparison:

```powershell
foreach ($variant in 'pilot_size_only', 'pilot_size_entropy') {
  & $projectPython lung_ct_segmentation.py evaluate `
    --manifest prepared/nsclc/manifest.json --splits splits/main.json --partition val `
    --checkpoint "runs/$variant/checkpoints/best.pt" --output "evaluations/$variant"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $variant" }
}
```

Compare `aggregates.json` and `patient_metrics.csv`: overall mean Dice, Dice and zero-overlap counts for targets **under 20 mL**, recall, and false-positive volume. Read `zero_overlap` rather than checking only for empty masks: a prediction can contain foreground and still miss the actual tumour entirely. Real improvement should not come from discarding difficult scans or hiding more misses behind a higher average. If promising, repeat with a matched longer budget and additional seeds. Keep the test set out of tuning; see the [evaluation protocol](EVALUATION.md).
