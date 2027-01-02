# Reporting video-level deepfake detection

A frame classifier produces one score per sampled face or frame. A video
evaluation needs one decision and one ground-truth label per clip. Otherwise,
long clips can contribute many more decisions than short clips.

## Freeze the evaluation rules

1. Define the evaluation unit and positive class. For this study, use one
   clip as the unit and a manipulated clip as the positive class.
2. Record frame sampling, face selection and the minimum number of usable
   scores. Report how many test clips had too few usable scores, by class
   when labels are available. Treat those clips as unscored and report
   coverage alongside performance on scored clips.
3. Pick the aggregation rule and decision threshold on validation clips.
   Keep both fixed on test clips. Record the rule, threshold, and counts
   of scored and unscored clips with the resulting confusion matrix.
4. Compare configurations on the same held-out clips. If multiple test clips
   derive from one original recording, resample original-recording groups
   when estimating uncertainty so those clips stay together.

## Worked example

Suppose two manipulated clips have scores of 0.9, 0.8, 0.7, 0.2 and 0.4,
respectively. The first clip has four frames, and the second has one. At a
threshold of 0.5, frame-level recall is 3/5 (60%) if every sampled frame is
treated as positive. Averaging within each clip gives scores of 0.65 and
0.4, so clip-level recall is 1/2 (50%). This toy example has only positive
clips, so it cannot estimate a false-positive rate.

The [evaluation overview](../README.md#-evaluation-metrics) lists the
metrics used in the study.
