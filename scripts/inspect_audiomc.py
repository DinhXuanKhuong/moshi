#!/usr/bin/env python3
"""Check AudioMC identifiers and rubric counts without decoding audio."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    table = pq.read_table(args.parquet, columns=["id", "axis", "rubric"])
    axes = Counter()
    ids = set()
    rubric_count = 0
    for row in tqdm(table.to_pylist(), desc="Checking AudioMC", unit="conversation"):
        identifier, axis = row["id"], row["axis"]
        rubrics = json.loads(row["rubric"])
        if not identifier or identifier in ids:
            raise ValueError(f"Missing or duplicate id: {identifier!r}")
        if not axis or not isinstance(rubrics, list) or not rubrics:
            raise ValueError(f"Invalid axis or rubrics: {identifier}")
        if any(not isinstance(rubric, str) or not rubric.strip() for rubric in rubrics):
            raise ValueError(f"Invalid rubric text: {identifier}")
        ids.add(identifier)
        axes[axis] += 1
        rubric_count += len(rubrics)
    print(json.dumps({"conversations": len(ids), "rubrics": rubric_count, "axes": dict(axes)}, indent=2))


if __name__ == "__main__":
    main()
