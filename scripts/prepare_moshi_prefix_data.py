#!/usr/bin/env python3
"""Convert aligned 24 kHz stereo dialogues to training tensors for Moshiko."""

import argparse
import json
import math
from pathlib import Path

from safetensors.torch import save_file
import soundfile as sf
import torch
from torch.nn import functional as F
from tqdm import tqdm

from moshi.models import loaders


def align_text(words, tokenizer, count, frame_rate, pad_id, epad_id):
    tokens = torch.full((count,), pad_id, dtype=torch.long)
    cursor = 0
    previous = -1.0
    for word in words:
        start, spelling = float(word["start"]), word["text"]
        if not math.isfinite(start) or start < 0 or start < previous or start * frame_rate >= count:
            raise ValueError("Assistant word times must be ordered and inside the clip")
        previous = start
        if not spelling.strip():
            raise ValueError("Assistant word text must be nonempty")
        encoded = tokenizer.encode(spelling.strip())
        frame = max(cursor, int(start * frame_rate))
        if frame + len(encoded) > count:
            raise ValueError("Not enough audio frames to align the final text tokens")
        if frame > cursor:
            tokens[frame - 1] = epad_id
        tokens[frame:frame + len(encoded)] = torch.tensor(encoded, dtype=torch.long)
        cursor = frame + len(encoded)
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL with stereo WAV and assistant word timestamps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-frames", type=int, default=512)
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error("The input manifest is empty")
    ids = [row["id"] for row in rows]
    if any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
        parser.error("Each dialogue needs a unique string ID")
    if any("audiomc" in str(row.get("source", "")).lower() for row in rows):
        parser.error("AudioMC is reserved for evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = loaders.CheckpointInfo(
        args.checkpoints / loaders.MOSHI_NAME, args.checkpoints / loaders.MIMI_NAME,
        args.checkpoints / loaders.TEXT_TOKENIZER_NAME,
    )
    mimi = checkpoint.get_mimi(args.device).eval()
    tokenizer = checkpoint.get_text_tokenizer()
    frame_rate = mimi.frame_rate
    frame_size = int(mimi.sample_rate / frame_rate)
    with torch.inference_mode(), (args.output / "manifest.tmp").open("w", encoding="utf-8") as manifest:
        for index, row in enumerate(tqdm(rows, desc="Tokenizing Moshi dialogues", unit="dialogue")):
            pcm, rate = sf.read(args.input.parent / row["audio"], dtype="float32", always_2d=True)
            if rate != mimi.sample_rate or pcm.shape[1] != 2 or not len(pcm):
                raise ValueError(f"{row['id']}: expected nonempty 24 kHz stereo (assistant left, user right)")
            count = math.ceil(len(pcm) / frame_size)
            if count > args.max_frames:
                raise ValueError(f"{row['id']}: {count} frames exceed --max-frames; curate a shorter context")
            start, end = float(row["response_start"]), float(row["response_end"])
            if not 0 <= start < end <= len(pcm) / rate:
                raise ValueError(f"{row['id']}: invalid response interval in seconds")
            begin = int(start * frame_rate)
            stop = min(count, math.ceil(end * frame_rate))
            mask = (torch.arange(count) >= begin) & (torch.arange(count) < stop)
            # These are the original Moshiko checkpoint's PAD and EPAD IDs.
            text = align_text(row["assistant_words"], tokenizer, count, frame_rate, pad_id=3, epad_id=0)
            if not ((text[mask] != 3) & (text[mask] != 0)).any():
                raise ValueError(f"{row['id']}: answer interval contains no assistant text token")
            audio = torch.from_numpy(pcm.T.copy()).unsqueeze(1).to(args.device)
            audio = mimi.encode(F.pad(audio, (0, count * frame_size - pcm.shape[0]))).cpu()
            if audio.shape != (2, 8, count):
                raise RuntimeError(f"{row['id']}: unexpected Mimi shape {audio.shape}")
            codes = torch.cat((text.unsqueeze(0), audio[0], audio[1]), dim=0)
            filename = f"{index:08d}.safetensors"
            save_file({"codes": codes.to(torch.int16), "response_mask": mask}, str(args.output / filename))
            manifest.write(json.dumps(dict(id=row["id"], frames=count, path=filename,
                                           source=row.get("source", "independent"))) + "\n")
    (args.output / "manifest.tmp").replace(args.output / "manifest.jsonl")


if __name__ == "__main__":
    main()
