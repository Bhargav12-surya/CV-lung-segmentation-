# MSF-HSAT · 3D lung tumor segmentation

MSF-HSAT takes a chest CT and outlines the primary lung tumor across the scan. We trained the PyTorch model on expert contours using an 8 GB laptop GPU. It reads overlapping 3D patches and joins their predictions into one mask in the scan’s original coordinates.

[Results](#recorded-results) · [Inside the model](#model-architecture) · [Run the checks](#installation)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/readme-media/scan-to-mask.png">
  <img src="docs/readme-media/scan-to-mask.gif" width="100%" alt="A schematic chest slice, an overlapping window moving across it, and the tumor outline obtained after blending the scores and applying a cutoff.">
</picture>

The illustration shows one axial slice of a synthetic volume. The moving square is a cross-section of a 3D patch. The green outline is the final mask on that slice. [View the still figure](docs/readme-media/scan-to-mask.png)

## Recorded results

Would a larger patch help the model find the tumor? We compared two patch sizes on the same **83 validation patients**, then tried a stricter cutoff on the medium model. Dice measures how much the model’s mask overlaps the expert contour. A perfect match scores 1. Each patient counts equally in the mean. All three rows use unfiltered masks.

| Patch size in voxels (depth × height × width) | Probability cutoff | Mean Dice | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Compact · 32 × 96 × 96 | 0.50 | 0.3774 | 0.2858 | 0.7036 |
| Medium · 48 × 128 × 128 | 0.50 | 0.4618 | 0.4032 | 0.6705 |
| Medium · same checkpoint | 0.95 | **0.5066** | **0.5610** | 0.5271 |

The larger patch improved mean overlap at the same cutoff. On the medium model, raising the cutoff reduced the average extra volume drawn by the model from **64.7 to 21.8 mL**. It also increased the average tumor volume left out from **20.9 to 31.9 mL**. At 0.95, six masks missed the reference entirely. All six tumors were smaller than 20 mL. [Measurements and run notes](docs/readme-media/experiment-records.md)

<details>
<summary>Watch the training curves and threshold comparison</summary>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/readme-media/patch-study.png">
  <img src="docs/readme-media/patch-study.gif" width="100%" alt="Mean validation Dice for the compact and medium patches at ten-epoch intervals, followed by the precision and recall trade-off at cutoffs of 0.50 and 0.95.">
</picture>

[View both charts as a still figure](docs/readme-media/patch-study.png)

</details>

**Held-out test.** An earlier compact checkpoint scored **0.4217 mean Dice** on 83 separate test patients at its frozen cutoff of 0.98. The medium checkpoint’s held-out test result is pending. [Historical results](docs/RESULTS.md) · [Evaluation protocol](docs/EVALUATION.md)

## Model architecture

MSF-HSAT stands for *Multi-Scale Feature Fusion and Hybrid Spectral Attention Transformer*. [PyTorch implementation](lung_ct_segmentation.py)

- **Read a patch.** Two intensity windows show lung and soft tissue from the same CT. A five-stage 3D convolutional encoder compresses a medium patch into 384 spatial tokens. Two transformer blocks exchange information across that patch.
- **Recover the outline.** At two encoder stages, a 3D Haar transform separates coarse structure from fine detail. The decoder learns how much weight to give those features as it rebuilds the mask.
- **Cover the whole scan.** At inference, neighboring patches overlap by 50%. The program blends their scores with Gaussian weights, applies a sigmoid, and maps the probabilities back to the original CT grid before applying the cutoff. Only the CT is needed to produce a prediction.

## Dataset and preprocessing

We used the **NSCLC-Radiomics** collection from The Cancer Imaging Archive. Of 422 source patients, 413 passed the project’s quality checks. The patient-level split was **247 training, 83 validation, and 83 test**. The target is the expert-drawn primary gross tumor volume, **GTV-1**.

The pipeline accepts CT with DICOM RTSTRUCT contours or paired NIfTI images and masks. It checks image and contour alignment and resamples to 2.5 × 1 × 1 mm. The compact patch covers 80 mm through the slice stack. The medium patch covers 120 mm. This is an academic segmentation study. [Dataset and attribution](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI)

## Installation

To try the code without downloading patient scans, run the synthetic checks. These commands use Windows PowerShell and Python 3.12. Python 3.11 is also supported.

~~~powershell
git clone https://github.com/Bhargav12-surya/CV-lung-segmentation-.git
Set-Location CV-lung-segmentation-
py -3.12 -m venv .venv
$projectPython = ".\.venv\Scripts\python.exe"
& $projectPython -m pip install "torch>=2.3,<3" --index-url https://download.pytorch.org/whl/cpu
& $projectPython -m pip install -r requirements.txt
& $projectPython lung_ct_segmentation.py doctor
& $projectPython lung_ct_segmentation.py self-test --output self_test.json
~~~

`doctor` reports the environment. The self-test exercises the pipeline on small synthetic inputs and writes its results to `self_test.json`. For GPU training, repeat the setup in a fresh environment and install the CUDA build that matches your system in place of the CPU wheel. [PyTorch installation options](https://pytorch.org/get-started/locally/)

## Training and evaluation workflow

The repository contains the implementation and aggregate results. To train, obtain the collection separately, prepare its scans, and create a patient split. To predict on an unlabeled scan, use a trained checkpoint with the `predict` command. [Data preparation and command examples](docs/USER_GUIDE.md)

To test whether local CT texture helps with small tumours, see the [entropy experiment guide](docs/ENTROPY_EXPERIMENT.md). Entropy-guided crop selection is optional, off by default, and has no measured performance result yet.

For the next accuracy comparison, see the [performance plan](docs/PERFORMANCE_PLAN.md): a training-case diagnostic and a native-CT nnU-Net v2 candidate evaluated on the same whole validation scans.

To test whether neighbouring slices help without changing the 2D patch or tumour labels, see the [matched three-slice candidate](docs/PERFORMANCE_PLAN.md#a-matched-three-slice-alternative-to-full-3d).

For the pilot's high false-positive volume, see the [hard-background loss experiment](docs/HARD_BACKGROUND_EXPERIMENT.md). This optional training objective keeps the existing inference path and needs a matched validation run before adoption.

For the missed-tumour diagnosis and the optional inference-grid-aligned training sampler, see [localization repair](docs/LOCALIZATION_REPAIR.md).

<details>
<summary>Train the medium model with a prepared manifest and split</summary>

Run this from the repository root with a new output directory. Set `$projectPython` to the Python executable in your GPU environment first.

~~~powershell
& $projectPython lung_ct_segmentation.py train `
  --manifest prepared/nsclc/manifest.json --splits splits/main.json `
  --run runs/msf_hsat_medium_seed42 --model hybrid3d --preset medium `
  --max-epochs 100 --steps-per-epoch 1000 --batch-size 1 --accumulation 2 `
  --lr 5e-5 --seed 42 --workers 0 --val-every 10 `
  --foreground-probability 0.5 --anatomical-background-probability 0.4 `
  --hard-negative-probability 0 --preflight
~~~

Preflight checks memory use and then starts training. Use `evaluate` on the validation partition to export full-volume probability maps and an HTML report. Use `select-threshold` on those saved probabilities to freeze the cutoff before evaluating the held-out patients.

</details>

Team 15 · V. Pujya Ganesh, P. Bhargav Ram, Vishnu Karthik C, and Amith Vignesh K · Amrita Vishwa Vidyapeetham, Faridabad. [Code license](LICENSE)
