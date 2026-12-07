# Hard-background loss experiment

## What this tests

In the **same 83 validation patients**, the completed entropy-off pilot reached
mean Dice **0.1400**, recall **0.6282**, and **573 mL** of mean false-positive
volume at epoch 20 (cutoff 0.50, no component filtering). Entropy-on increased
false-positive volume to **819 mL**, lowered Dice to **0.1092**, and still missed
three tumours. The short pilots trained for 2,000 optimizer updates; these are
not directly comparable with the earlier 100-epoch models.

This experiment asks whether there is a better way to teach the model about
background during training, instead of just increasing the prediction cutoff.
[Ma et al.](https://pubmed.ncbi.nlm.nih.gov/33813286/) found Dice combined with
Top-K cross-entropy to be among the more robust loss choices in their medical
segmentation benchmark. [nnU-Net's Top-K implementation](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/loss/robust_ce_loss.py)
illustrates the hard-voxel idea. The option here is a **different, more targeted
adaptation**: its benefit on GTV-1 segmentation is unmeasured, and no source
predicts a gain or guarantees Dice of 0.80 on this split.

## What changes in the model

With `--loss dice_bce --hard-background-bce-mix 0.25`:

- For the main segmentation head, keep standard BCE supervision on tumour
  voxels and background voxels in the annotated boundary band.
- Away from that band, keep 75% of the usual background BCE contribution and
  shift the other 25% to the highest-loss eligible background voxels in each
  patch. With `--hard-background-top-fraction 0.1`, the hard set is the top
  10% of those eligible voxels, rounded up. If none are eligible, use standard BCE.
- Keep Dice, auxiliary losses, the boundary loss, sampling, inference, and
  the input cache unchanged. No offline mining pass or extra dataset is needed.

The feature is **off by default** (`--hard-background-bce-mix 0`). The guard
around the contour avoids explicitly concentrating the extra background
pressure there, but recall can still drop; measure it rather than assuming
small tumours are protected. A value of 0.25 is a starting experiment, not an
optimized setting. Total training loss is not directly comparable when the loss
formula changes.

## Run one matched pilot in Windows PowerShell

Use the original `D:\CV` project, the existing GPU environment, and the same
prepared manifest and split used by `runs/pilot_size_only`. Do not regenerate
them, run beside another GPU job, or resume a checkpoint with the new loss.
The command controls for model, patch size, seed, optimizer budget, and
validation schedule; its only scientific change from the entropy-off pilot is
the hard-background mix. `--preflight` checks the new objective before starting
training. For a memory probe only, use `--preflight-only` and a separate new
run directory instead.

```powershell
Set-Location D:\CV
$projectPython = ".\.venv-gpu\Scripts\python.exe"
$control = Get-Content -LiteralPath runs\pilot_size_only\resolved_config.json -Raw | ConvertFrom-Json
$manifest = Get-Content -LiteralPath prepared\nsclc\manifest.json -Raw | ConvertFrom-Json
$split = Get-Content -LiteralPath splits\main.json -Raw | ConvertFrom-Json
if ($control.manifest_fingerprint -ne $manifest.fingerprint -or
    $control.split_fingerprint -ne $split.fingerprint) {
    throw "The current data/split differs from the saved control."
}

& $projectPython lung_ct_segmentation.py train `
  --manifest prepared/nsclc/manifest.json --splits splits/main.json `
  --run runs/pilot_hard_background_seed42 --model hybrid3d --preset medium `
  --device cuda:0 --preflight --max-epochs 20 --steps-per-epoch 200 `
  --batch-size 1 --accumulation 2 --lr 5e-5 --seed 42 --workers 0 `
  --val-every 10 --threshold 0.5 --loss dice_bce --val-postprocessing none `
  --foreground-probability 0.5 --anatomical-background-probability 0.4 `
  --small-tumor-probability 0.35 --small-tumor-max-ml 20 `
  --small-tumor-entropy-probability 0 `
  --hard-background-bce-mix 0.25 --hard-background-top-fraction 0.1
```

## Decide using the same full validation scans

Compare the epoch-20 outputs in each run's `validation/epoch_0020/` with the
same 0.50 cutoff and no filtering. Require complete validation coverage on the
same 83 patients. Look for **less false-positive volume and higher Dice**
without lower recall or more zero-overlap cases, especially among the 25
reference tumours below 20 mL. Zero overlap includes masks that contain
foreground but miss the target entirely.

If false positives drop only because the model erases more true tumour,
keep the usual loss. If the pilot helps, verify with a matched longer
training budget before adopting it. Do not compare a pilot directly to the
historical validation-selected cutoff, and keep the test set untouched while
choosing settings.
