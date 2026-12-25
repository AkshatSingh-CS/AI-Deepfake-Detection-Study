# Group-aware deepfake dataset splits

A random frame-level split is not a reliable video-level evaluation. Frames or
manipulations derived from the same original recording can share background,
identity and capture artifacts. Split at the source-group level **before**
extracting frames, augmenting, or re-encoding.

## Local preflight

The standard-library checker in
[`examples/check_split_manifest.py`](../examples/check_split_manifest.py)
accepts a local CSV with exactly these columns, in this order:

```csv
sample_id,source_group,split,label
r1,g1,train,real
f1,g1,train,fake
r2,g2,validation,real
f2,g2,validation,fake
r3,g3,test,real
f3,g3,test,fake
```

These are invented identifiers, not dataset entries. Save the example as
`split.csv` and run from the repository root:

```sh
python examples/check_split_manifest.py split.csv
python -m unittest discover -s tests -p test_split_manifest.py
```

The checker rejects duplicate sample IDs, unrecognized labels or partitions,
empty identifiers, missing partitions, and source groups spanning more than one
partition. It reports real/fake counts by partition without opening media.
Inspect those counts before starting an experiment; empty classes or substantial
imbalance need attention even when the overlap check passes.

## Assigning groups

- Give the original clip, its frames, and derived manipulations the same group.
  If a manipulation has multiple related sources, group the connected set.
- Where the goal is evaluation on unseen identities, also group across clips
  sharing an identity, using dataset-provided identifiers if available.
- Keep the test set untouched during preprocessing decisions, model selection,
  hyperparameter tuning and threshold calibration. Make those decisions with
  training and validation data.
- Record the dataset release, split method, random seed (if applicable), group
  definition, and per-split video and class counts with results.

A passing audit verifies only the IDs supplied to it. It cannot discover
incorrect grouping, near-duplicate media, hidden identity overlap, or metadata
errors. These need separate checks. Follow dataset access and sharing terms;
do not commit raw media, names, or dataset credentials. Keep real manifests
local unless redistribution is permitted.
