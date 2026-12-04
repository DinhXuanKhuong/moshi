#!/usr/bin/env python3
"""Download a pinned Audio MultiChallenge snapshot to the research volume."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/media/volume/RealtimeSpeechLM/datasets/audiomc"),
        help="Parent directory for revision-specific snapshots",
    )
    parser.add_argument(
        "--revision", default="main", help="Hugging Face branch, tag, or full commit hash"
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        parser.error("Install the dependency first: python -m pip install -U huggingface_hub")

    repo_id = "ScaleAI/audiomc"
    info = HfApi().dataset_info(repo_id, revision=args.revision)
    revision = info.sha
    destination = args.output_dir / revision
    marker = destination / ".audiomc-download.json"

    if destination.exists():
        if not marker.is_file():
            parser.error(f"Destination already exists without a download marker: {destination}")
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        if metadata != {"repo_id": repo_id, "revision": revision}:
            parser.error(f"Download marker does not match the requested dataset: {marker}")
    else:
        destination.mkdir(parents=True)
        marker.write_text(
            json.dumps({"repo_id": repo_id, "revision": revision}, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"Downloading {repo_id} at {revision} to {destination}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=destination,
    )
    print(f"Download complete: {destination}")
    print("AudioMC is reserved for evaluation. Record the revision for reproducibility.")


if __name__ == "__main__":
    main()
