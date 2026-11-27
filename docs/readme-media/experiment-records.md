# Measurements behind the animation

Team 15 recorded the two 100-epoch training runs and the medium-checkpoint threshold sweep on the same 83 validation patients from TCIA NSCLC-Radiomics. The animation uses cohort averages. Lines connect observations at ten-epoch intervals.

## Patch-size comparison during training

Both runs used a probability cutoff of 0.50 for checkpoint monitoring. Patch dimensions are depth × height × width. At the working spacing of 2.5 × 1 × 1 mm, the compact patch covers 80 × 96 × 96 mm and the medium patch covers 120 × 128 × 128 mm. The wireframes show their relative physical dimensions.

| Epoch | Compact mean Dice | Medium mean Dice |
| ---: | ---: | ---: |
| 10 | 0.080258 | 0.097272 |
| 20 | 0.176868 | 0.184606 |
| 30 | 0.188857 | 0.200436 |
| 40 | 0.152244 | 0.127836 |
| 50 | 0.149684 | 0.275681 |
| 60 | 0.239812 | 0.359779 |
| 70 | 0.323316 | 0.417079 |
| 80 | 0.309176 | 0.446291 |
| 90 | 0.364307 | 0.455632 |
| 100 | 0.377400 | 0.461745 |

## Threshold sweep after training

The team evaluated the saved medium checkpoint's whole-scan probabilities with two different cutoffs and disabled component filtering for both rows.

| Cutoff | Mean Dice | Precision | Recall | Mean false-positive volume (mL) | Mean false-negative volume (mL) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.461807 | 0.403234 | 0.670532 | 64.662725 | 20.945000 |
| 0.95 | 0.506586 | 0.560962 | 0.527079 | 21.843151 | 31.900408 |

The last medium training-log entry is 0.461745. The separate post-training evaluation at the same cutoff reports 0.461807. The animation uses the training log for the curve and the post-training evaluation for the threshold comparison.

## Where the numbers come from

- Team 15's final Computer Vision presentation, slides 27–28, contains the two training curves and the medium threshold and error-volume charts.
- Team 15's corrected MSF-HSAT presentation, slides 13, 16 and 17, documents the aggregate validation comparison, size breakdown and run records. The two local records are `evaluations/medium_val_20261118/aggregates.json` and `evaluations/medium_val_frozen_20261119/aggregates.json`.
- The repository's [recorded experiments](../RESULTS.md) document the older compact checkpoints. The historical compact test and the medium validation sweep use different cohorts. See the [evaluation protocol](../EVALUATION.md) for how checkpoints and cutoffs are frozen.
