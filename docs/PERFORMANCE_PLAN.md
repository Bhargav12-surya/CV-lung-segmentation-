# Improving whole-scan tumour segmentation

The target is **mean patient Dice of 0.80 on unseen full CT volumes**, with every
eligible patient counted. It is a research target, not a projected result. A
tumour-centred crop, a known tumour slice, a user-supplied box, a score for the
lungs instead of the tumour, or a median cannot substitute for that target.

## What the evidence says

- [Our recorded medium-patch run](readme-media/experiment-records.md) measured
  0.4618 mean validation Dice at 0.50 and 0.5066 at validation-selected 0.95, on
  83 validation patients. At 0.95, mean recall fell to 0.5271 and six tumours
  were completely missed. No medium-model held-out test score is recorded.
  A filter that only removes predicted voxels cannot recover these targets.
- [BackSplit, Table 1](https://arxiv.org/html/2511.19394v1#S4.T1) reports
  0.5020 → 0.5386 for ResEncU-Net with auxiliary labels on 415 NSCLC-Radiomics
  CTs using five-fold validation. This supports testing anatomical supervision,
  but is not a score on our split and does not make 0.80 routine.
- [CoreFormer](https://www.nature.com/articles/s41746-025-02221-w.pdf) reports
  0.832 on NSCLC-Radiomics using lesion-centred patches. The location assistance
  makes this a different problem from fully automatic whole-scan prediction.
  [Primakov et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9198097/) achieved a
  median of 0.82 on external whole CTs with a larger multi-institution study.
  Their study included Lung1 data; do not treat those released weights as a
  clean pretrained baseline for a Lung1 holdout.
- [Isensee et al.](https://arxiv.org/abs/2404.09556) show why a properly
  configured nnU-Net is worth measuring before adding more architecture.
  This is the next comparison, not a replacement chosen in advance.

## 1. Finish TCIA download, prepare once, and lock the patient split

Complete [the preparation steps](ENTROPY_EXPERIMENT.md#2-prepare-and-verify)
before starting an experiment. Inspect the preparation QC and split counts:
the historical run used 413 eligible cases (247/83/83); an incomplete
download or a changed eligibility set is not comparable. Pick one manifest
and patient split and use them everywhere. Do not edit a split to drop
difficult patients. Do not use the test set to choose methods or cutoffs.

## 2. Optional short diagnostic: can MSF-HSAT learn a small target at all?

This uses one real **training** patient only, disables augmentation, and
evaluates the same training case. It is a learning-pipeline check, not an
accuracy benchmark. No need to retrain the full cohort if this fails badly:
review the CT/reference overlay, target voxel count after resampling, and
training logs first. Passing this check says nothing about generalization.

```powershell
Set-Location D:\CV
$projectPython = ".\.venv-gpu\Scripts\python.exe"
$preparedManifest = Get-Content prepared\nsclc\manifest.json -Raw | ConvertFrom-Json
$fixedSplit = Get-Content splits\main.json -Raw | ConvertFrom-Json
$smallTrainingCases = @($preparedManifest.records | Where-Object {
    $_.case_id -in $fixedSplit.partitions.train -and
    $_.reference_volume_ml -gt 0 -and $_.reference_volume_ml -lt 20
} | Sort-Object reference_volume_ml,case_id)
if ($smallTrainingCases.Count -eq 0) { throw "No small training cases found." }
$diagnosticCase = $smallTrainingCases[0].case_id

& $projectPython lung_ct_segmentation.py train `
  --manifest prepared/nsclc/manifest.json --splits splits/main.json `
  --run runs/diagnostic_small_v1 --overfit-case-id $diagnosticCase `
  --model hybrid3d --preset medium --device cuda:0 --preflight `
  --max-epochs 20 --steps-per-epoch 50 --batch-size 1 --accumulation 1 `
  --lr 2e-4 --foreground-probability 0.75 --val-every 5 --workers 0
```

Case IDs must come from this manifest and training partition, not from
historical missed-validation cases. Use a new run directory. The diagnostic
report is under the run's `diagnostic_evaluation/`, and normal inference and
evaluation reject its checkpoints.

## 3. Measure one native-CT nnU-Net v2 candidate

This is a **separate candidate model**, not a measured improvement to MSF-HSAT.
The adapter exports original HU volumes and verified native masks, without
tumour-centred cropping or fake upsampling from the MSF-HSAT training cache.
Only the project training CTs and masks go into `imagesTr/` and `labelsTr/`.
nnU-Net uses those entries for configuration/foreground intensity statistics.
The folder `imagesTs/` here contains **only the original validation CTs** for
prediction; it contains no masks. Project test CTs and masks are not exported
or scored. See the [upstream dataset format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/reference/dataset-format.md).

Allow extra disk space for a native NIfTI export and nnU-Net's own cache.
Do not export while the raw-data download is in progress. The original
CT files must still match the prepared manifest. Use fresh paths. The adapter
below does not install nnU-Net, train, or run inference for you.

```powershell
$env:nnUNet_raw = "D:\CV\outputs\nnunet\raw"
$env:nnUNet_preprocessed = "D:\CV\outputs\nnunet\preprocessed"
$env:nnUNet_results = "D:\CV\outputs\nnunet\results"
$nnDataset = Join-Path $env:nnUNet_raw "Dataset501_NSCLCTumour"
& $projectPython scripts/nnunet_baseline.py export `
  --manifest prepared/nsclc/manifest.json --splits splits/main.json --dataset $nnDataset
```

Install [official nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) in a separate
CUDA-enabled environment, then activate it in this PowerShell session. Verify
that its Python can see the GPU before running the following. The 2D
configuration fits a smaller memory budget than the larger 3D candidates in
general; it still predicts **every slice** in every validation CT. A 50-epoch
run is a pilot and can take hours. The `all` fold trains on only the exported
project-training cases; do not use its internal metrics as independent evidence.

```powershell
nnUNetv2_plan_and_preprocess -d 501 -c 2d -npfp 1 -np 1 --verify_dataset_integrity
if ($LASTEXITCODE -ne 0) { throw "nnU-Net preparation failed." }
nnUNetv2_train 501 2d all -tr nnUNetTrainer_50epochs
if ($LASTEXITCODE -ne 0) { throw "nnU-Net training failed." }
nnUNetv2_predict -i (Join-Path $nnDataset "imagesTs") `
  -o outputs/nnunet/val_2d_50ep -d 501 -c 2d -f all `
  -tr nnUNetTrainer_50epochs -npp 1 -nps 1
if ($LASTEXITCODE -ne 0) { throw "nnU-Net validation inference failed." }
& $projectPython scripts/nnunet_baseline.py score-validation `
  --manifest prepared/nsclc/manifest.json --splits splits/main.json `
  --dataset $nnDataset --predictions outputs/nnunet/val_2d_50ep `
  --output evaluations/nnunet_val_2d_50ep
```

The scorer requires exactly the validation case list and native physical grids.
It reports per-patient and aggregate Dice, recall, completely missed targets
(zero overlap rather than just an empty mask), boundary metrics, and a
<20 mL subgroup. Its report is validation-only and does not authenticate the
weight file from the masks; retain the nnU-Net plans, logs and final checkpoint.

### A matched three-slice alternative to full 3D

The 50-epoch native 2D baseline reached **0.5206 mean Dice** on the locked 83
validation scans and missed seven. Lowering the threshold to 0.20 recovered
none of those seven. First consider a single native `3d_fullres` pilot if its
time and memory fit your budget. A one-batch synthetic check fit the default
saved plan, but full training has not been measured.

For a closer comparison to 2D, `scripts/nnunet_slice_context.py` enables a
separate **2.5D** experiment. The model uses native CT from the centre slice and two
views sampled 3 mm to either side along the native slice axis. It still
predicts every centre slice, with no annotation, box, or known tumour slice
at inference. The exporter reuses the existing CT export, verifies the
training masks, and keeps the original split, planar patch, batch size and
training-only CT normalization. It excludes validation masks and the test
set. The extra channels need disk space; they do not require redownloading
the dataset. Use the context checkpoint only with three-channel inputs. On
the RTX 5050, a synthetic batch with the 512×512 patch, batch size 12 and
three channels reserved 6.66 GiB. That is similar to the tested 3D plan, so
this is an alternative in context and convolution cost, not a measured
VRAM or end-to-end runtime saving.

An [adjacent-slice lung CT study](https://publications.eai.eu/index.php/phat/article/view/10388)
supports testing this idea. Its results used a different architecture,
cohort and crop protocol. The exporter does not reproduce that experiment
or establish any Dice improvement here.

```powershell
Set-Location D:\CV
$projectPython = ".\.venv-gpu\Scripts\python.exe"
$env:nnUNet_raw = "D:\CV\outputs\nnunet\raw"
$env:nnUNet_preprocessed = "D:\CV\outputs\nnunet\preprocessed"
$env:nnUNet_results = "D:\CV\outputs\nnunet\results"
$contextDataset = Join-Path $env:nnUNet_raw "Dataset502_NSCLCContext"

& $projectPython scripts/nnunet_slice_context.py `
  --manifest prepared/nsclc/manifest.json --splits splits/main.json `
  --source-dataset (Join-Path $env:nnUNet_raw "Dataset501_NSCLCTumour") `
  --dataset $contextDataset --preprocessed-root $env:nnUNet_preprocessed
if ($LASTEXITCODE -ne 0) { throw "Context export failed. Stop here." }

# Preprocess with the matched plans already written by the exporter.
# Do not use plan_and_preprocess on 502: that would refit the recipe.
& .\.venv-nnunet\Scripts\nnUNetv2_preprocess.exe -d 502 -c 2d -np 1 -plans_name nnUNetPlans
```

Only after preprocessing succeeds, use the same 50-epoch trainer. Compare the
final checkpoint, not the in-training pseudo Dice. Do not launch this and the
full 3D pilot at the same time.

```powershell
$env:nnUNet_n_proc_DA = "2"
& .\.venv-nnunet\Scripts\nnUNetv2_train.exe 502 2d all -tr nnUNetTrainer_50epochs -device cuda
if ($LASTEXITCODE -ne 0) { throw "Context training failed. Stop here." }

& .\.venv-nnunet\Scripts\nnUNetv2_predict.exe `
  -i (Join-Path $contextDataset "imagesTs") -o outputs/nnunet/val_context_50ep `
  -d 502 -c 2d -f all -tr nnUNetTrainer_50epochs -chk checkpoint_final.pth -device cuda -npp 1 -nps 1
if ($LASTEXITCODE -ne 0) { throw "Context prediction failed. Stop here." }

& $projectPython scripts/nnunet_baseline.py score-validation `
  --manifest prepared/nsclc/manifest.json --splits splits/main.json `
  --dataset $contextDataset --predictions outputs/nnunet/val_context_50ep `
  --output evaluations/nnunet_val_context_50ep
```

Keep the candidate only if it improves mean whole-scan Dice and reduces
zero-overlap misses without a large false-positive increase; inspect small
tumour recall separately. Do not extend a failed experiment or tune on the
test set. An organ-supervision experiment is another option: [BackSplit](https://arxiv.org/html/2511.19394v1#S4.T1)
motivates it, but manual organ contours are incomplete here. A future
implementation needs coverage-aware loss/sampling, not labels that turn
unannotated anatomy into background.

## 4. Decide from comparable validation results

Use the same whole scans, physical grids, and metrics for MSF-HSAT and nnU-Net.
If the historical checkpoints and split are unavailable, don't use the old
0.5066 as a paired control. Train fresh controls on the rebuilt split. Keep
the [entropy off/on experiment](ENTROPY_EXPERIMENT.md) isolated from changes in
patch size or loss. Compare tumour recovery as well as mean Dice, especially
small-tumour Dice, recall, zero-overlap cases, and false-positive volume.

If the 2D baseline is promising, a separate 3D full-resolution run with a
memory-aware plan is the next candidate; use actual memory measurements rather
than assuming a large preset fits an 8 GB card. If both baselines miss the same
tumours, next review localization and train-only anatomy supervision rather
than repeatedly increasing thresholds. Freeze a winning configuration
before evaluating once on the isolated test patients. Neither the adapter
nor the synthetic tests claim any accuracy gain.
