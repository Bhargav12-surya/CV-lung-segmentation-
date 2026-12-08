# Finding and addressing whole-scan misses

Do not commit to a 100-epoch run just because a short training objective raises
average Dice. The standard pilot missed 3 of 83 validation tumours at cutoff
0.50. Hard-background BCE missed 10, while its higher Dice came mainly from
tumours at least 20 mL. All missed cases had nonempty masks in the wrong location.

## What the short diagnostic found

The native label round trip retained at least 99.4% of the true foreground
on the ten inspected misses. Each tumour was covered by the sliding windows.
That does not certify every contour, but there was no evidence that resampling
deleted these targets or that the scan grid skipped them.

We replayed the original reconstruction for the two 20-epoch checkpoints on
three selected validation scans. Original Dice at 0.50 was reproduced to within
0.00008. No training, test inference, or new threshold selection was performed.

- On the 1.19 mL shared miss, the standard model scored at most 0.242 inside
  the target, versus up to 0.981 outside. Lowering the cutoff to the target's
  median probability would label about 1,879 mL of background to recover half
  of that tumour. Even a tumour-centred patch recovered less than 1% at 0.50.
  This is not a practical threshold-only correction.
- On the 4.19 mL tumour newly missed by the hard-background pilot, its median
  target score was 0.120 on the full scan, 0.683 in a reference-centred crop,
  and 0.159 when the crop was shifted by 12 slices. The standard model also
  lost target confidence when the crop was moved off centre. The 12.12 mL
  comparison case stayed confident under the same check. Location and crop
  context matter for some failures, but cannot explain every miss.

The centred and shifted checks use the annotation **only for diagnosis**.
They do not give the automatic model a location at inference, and neither
these three cases nor the best cutoff on them are a performance estimate.
`scripts/localization_probe.py` emits local aggregate evidence for the
selected cases without exporting any images. Keep the test partition isolated.

The previous small-tumour setting was not an oversampling boost: 92 of 248
training patients (37.1%) have tumours under 20 mL, while the requested share
was only 35% of foreground draws (realized about 35%). The sampler now warns
when a requested share does not exceed the uniform-positive-patient share.

## What changed

`--foreground-grid-probability` is an optional training-only change. For
the selected fraction of foreground crops, it picks a real sliding-window
position containing the sampled tumour voxel, using the closest window centre.
Other examples retain the ordinary sampler. Inference, architecture,
ground-truth masks, and the base loss are unchanged. This aligns positive
training context to the grid the model actually sees on full scans, rather
than ensuring the tumour is always exactly in the centre of its crop.

The flag defaults to zero. It cannot be combined with foreground jitter, and
an old checkpoint cannot silently adopt it on resume. Sampling logs record
how many patches used the inference grid. It is a candidate repair for the
measured crop sensitivity, **not** a demonstrated Dice improvement and **not**
a fix for cases the model cannot recognize even when centred.

## If you try one targeted pilot

Compare against the existing `pilot_size_only` on the same manifest, split,
seed, loss, cutoff and 2,000 updates. Do not change size sampling in this
comparison; test a real small-case increase separately only if warranted.
Run a fresh job, not a resume. To save time, the example evaluates once at
the fixed epoch-20 endpoint used in both runs. The training budget and learning
rate schedule are the same as the control. The old logs suggest approximately
55 minutes for training plus one validation pass, not including fresh-run
setup and report generation. Do not choose an earlier checkpoint.

```powershell
Set-Location D:\CV
.\.venv-gpu\Scripts\python.exe lung_ct_segmentation.py train `
  --manifest prepared/nsclc/manifest.json --splits splits/main.json `
  --run runs/pilot_foreground_grid_seed42 --model hybrid3d --preset medium `
  --device cuda:0 --preflight --max-epochs 20 --steps-per-epoch 200 `
  --batch-size 1 --accumulation 2 --lr 5e-5 --seed 42 --workers 0 `
  --val-every 20 --overlap 0.5 --threshold 0.5 --loss dice_bce --val-postprocessing none `
  --foreground-probability 0.5 --anatomical-background-probability 0.4 `
  --small-tumor-probability 0.35 --small-tumor-max-ml 20 `
  --small-tumor-entropy-probability 0 --hard-background-bce-mix 0 `
  --foreground-grid-probability 0.5
```

At epoch 20, use the following screening criteria against the existing control
at cutoff 0.50. All 83 validation cases must succeed under the same recipe.

- Fewer than three **zero-overlap** cases, even if the predicted mask is
  nonempty. Use `validation_zero_overlap_cases`, not just the empty-mask count.
- Higher mean recall than 0.4378 among the 25 tumours under 20 mL.
- Higher mean Dice than 0.1400 and no increase in mean false-positive volume
  above 572.7 mL; compare using the actual unrounded control results.

Failing the screen is a reason to stop. Passing is evidence to continue
investigating, not permission to budget 100 epochs or a forecast of Dice 0.80.
If the change fails, test a different design such as the
[native-CT baseline](PERFORMANCE_PLAN.md#3-measure-one-native-ct-nnu-net-v2-candidate)
before investing in another cutoff or loss tweak.
