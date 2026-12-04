#!/usr/bin/env python3
"""Aggregate per-conversation AudioMC rubric verdicts from JSON Lines."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    count = len(rows)
    return {
        "conversations": count,
        "rubrics": sum(len(row["rubric_passes"]) for row in rows),
        "apr_percent": 100 * sum(all(row["rubric_passes"]) for row in rows) / count,
        "ars_percent": 100 * sum(
            sum(row["rubric_passes"]) / len(row["rubric_passes"]) for row in rows
        ) / count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verdicts", type=Path, help="JSONL containing id, axis and rubric_passes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = defaultdict(list)
    rows = []
    ids = set()
    with args.verdicts.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            identifier = row.get("id")
            axis = row.get("axis")
            verdicts = row.get("rubric_passes")
            if not isinstance(identifier, str) or not identifier or identifier in ids:
                raise ValueError(f"Invalid or duplicate ID at line {line_number}")
            if not isinstance(axis, str) or not axis:
                raise ValueError(f"Missing axis at line {line_number}")
            if not isinstance(verdicts, list) or not verdicts or any(type(v) is not bool for v in verdicts):
                raise ValueError(f"Incomplete or invalid rubric verdicts at line {line_number}")
            ids.add(identifier)
            rows.append(row)
            groups[axis].append(row)
    if not rows:
        raise ValueError("No verdicts found")
    result = {"overall": summarize(rows), "by_axis": {key: summarize(value) for key, value in sorted(groups.items())}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
