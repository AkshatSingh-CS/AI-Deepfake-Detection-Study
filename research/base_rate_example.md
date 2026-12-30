# How prevalence changes deepfake alert precision

A detector can keep the same true-positive and false-positive rates while reviewers see a very different fraction of useful alerts. This worked example uses invented rates and an imaginary review queue.

Assume a fixed threshold catches 90% of fake clips and incorrectly flags 1% of genuine clips. Each batch contains 100,000 clips.

| Fake prevalence | Fake clips flagged | Genuine clips flagged | Precision among flagged clips |
| ---: | ---: | ---: | ---: |
| 10% | 9,000 | 900 | 90.9% |
| 1% | 900 | 990 | 47.6% |
| 0.1% | 90 | 999 | 8.3% |

Reproduce the table with Python's standard library.

```python
total = 100_000
for fake_clips in (10_000, 1_000, 100):
    true_positives = fake_clips * 90 // 100
    false_positives = (total - fake_clips) * 1 // 100
    precision = true_positives / (true_positives + false_positives)
    print(fake_clips, true_positives, false_positives, f"{precision:.1%}")
```

For a planned review queue, freeze the threshold on validation data and estimate both rates on a held-out set at the intended unit of review, such as one decision per clip. Report the genuine and fake sample counts, along with the confusion matrix. Model expected alert volume over a plausible range of fake prevalence. In the lowest-prevalence example, reviewers would see 1,089 alerts for 90 flagged fakes.

The projections assume the held-out rates transfer to the queue. Compression, capture devices, manipulation methods and case mix can change those rates. Validate on representative clips before treating a projection as a staffing estimate.
