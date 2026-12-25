"""Check an explicitly grouped train/validation/test CSV before using it.

No media is opened. Identifiers need only be stable, opaque local strings.
"""

import argparse
import csv
from collections import Counter
from typing import TextIO

SPLITS = ("train", "validation", "test")
LABELS = ("real", "fake")
FIELDS = ("sample_id", "source_group", "split", "label")


def audit_manifest(stream: TextIO) -> dict:
    """Return counts; raise ValueError for invalid rows or csv.Error for malformed CSV."""
    reader = csv.DictReader(stream, strict=True)
    if reader.fieldnames != list(FIELDS):
        raise ValueError("Expected columns: " + ",".join(FIELDS))

    seen = set()
    groups = {}
    counts = {split: Counter({label: 0 for label in LABELS}) for split in SPLITS}

    for row in reader:
        line = reader.line_num
        if None in row or any(row[field] is None for field in FIELDS):
            raise ValueError(f"Line {line}: expected exactly four values")
        sample, group, split, label = (row[field].strip() for field in FIELDS)
        if not sample or not group:
            raise ValueError(f"Line {line}: empty sample_id or source_group")
        if split not in SPLITS or label not in LABELS:
            raise ValueError(f"Line {line}: unknown split or label")
        if sample in seen:
            raise ValueError(f"Line {line}: duplicate sample_id")
        if group in groups and groups[group] != split:
            raise ValueError(f"Line {line}: source_group crosses split boundaries")
        seen.add(sample)
        groups[group] = split
        counts[split][label] += 1

    for split in SPLITS:
        if not sum(counts[split].values()):
            raise ValueError(f"Missing samples in {split} split")

    return {split: dict(counts[split]) for split in SPLITS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="Local CSV manifest (no media required)")
    args = parser.parse_args()
    try:
        with open(args.manifest, encoding="utf-8-sig", newline="") as stream:
            counts = audit_manifest(stream)
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        parser.exit(1, f"Manifest not approved: {error}\n")

    print("Split manifest passed the group-overlap and format checks.")
    for split in SPLITS:
        print(f"{split}: real={counts[split]['real']}, fake={counts[split]['fake']}")


if __name__ == "__main__":
    main()
