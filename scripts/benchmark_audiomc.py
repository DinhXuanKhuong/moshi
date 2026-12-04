#!/usr/bin/env python3
"""Generate fixed-context AudioMC responses with the original Moshiko checkpoint."""

import argparse
from bisect import bisect_right
import hashlib
import io
from itertools import islice
import json
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf
import torch
from tqdm import tqdm

from audiomc_tts import Espeak
from moshi.models import LMGen, loaders
from moshi.models.prefix_tuning import load_prefix


RATE = 24000
FRAME = 1920
FRAME_SECONDS = FRAME / RATE
RMS_THRESHOLD = 0.01
GAP_FRAMES = 3
TAIL_FRAMES = 375
STOP_SILENCE = 15
PROTOCOL = "moshiko-audiomc-fixed-espeak-v1"
MODEL = "kyutai/moshiko-pytorch-bf16"


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def resample(samples, rate):
    gcd = math.gcd(rate, RATE)
    return resample_poly(samples, RATE // gcd, rate // gcd).astype(np.float32)


def frames(samples, count=None):
    needed = math.ceil(len(samples) / FRAME)
    count = max(needed, count or 0)
    return np.pad(samples, (0, count * FRAME - len(samples))).reshape(-1, FRAME)


def render_turn(transcript, tts, tokenizer, pad, epad):
    pcm, onsets = tts.render(transcript)
    waveform = resample(np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768, tts.rate)
    chars, times = zip(*onsets)
    tokens = {}
    next_frame = 0
    try:
        encoded = tokenizer.encode(transcript, return_type="proto")
    except TypeError:
        encoded = tokenizer.encode(transcript, out_type="immutable_proto")
    for piece in encoded.pieces:
        # A SentencePiece may include the preceding space. Anchor it to the
        # first non-whitespace character that it represents.
        offset = piece.begin + len(piece.surface) - len(piece.surface.lstrip())
        word = max(0, bisect_right(chars, offset) - 1)
        target = round(times[word] / (1000 * FRAME_SECONDS))
        index = max(target, next_frame)
        if index > next_frame:
            tokens[index - 1] = epad
        tokens[index] = piece.id
        next_frame = index + 1
    audio = frames(waveform, next_frame)
    text = np.full(len(audio), pad, dtype=np.int64)
    for index, token in tokens.items():
        text[index] = token
    return audio, text


def read_user(blob):
    samples, rate = sf.read(io.BytesIO(blob["bytes"]), dtype="float32", always_2d=True)
    if len(samples) == 0:
        raise ValueError("User audio is empty")
    return frames(resample(samples.mean(axis=1), rate))


def make_timeline(row, tts, tokenizer, pad, epad):
    user, assistant, text = [], [], []
    turns = [i for i in range(1, 9) if (row.get(f"user_turn_{i}_audio") or {}).get("bytes")]
    if not turns or turns != list(range(1, turns[-1] + 1)):
        raise ValueError(f"Invalid user turn sequence for {row['id']}")
    gap = np.zeros((GAP_FRAMES, FRAME), dtype=np.float32)
    for i in turns:
        audio = read_user(row[f"user_turn_{i}_audio"])
        if i == turns[-1]:
            final_user = audio
            break
        spoken = row.get(f"assistant_turn_{i}_transcript")
        user.extend([audio, gap])
        assistant.extend([np.zeros_like(audio), gap])
        text.append(np.full(len(audio) + len(gap), pad, dtype=np.int64))
        if spoken and spoken.strip():
            reply, reply_text = render_turn(spoken.strip(), tts, tokenizer, pad, epad)
            user.extend([np.zeros_like(reply), gap])
            assistant.extend([reply, gap])
            text.extend([reply_text, np.full(len(gap), pad, dtype=np.int64)])
    history = sum(map(len, user))
    user.extend([final_user, np.zeros((TAIL_FRAMES, FRAME), dtype=np.float32)])
    assistant.extend([np.zeros_like(final_user), np.zeros((TAIL_FRAMES, FRAME), dtype=np.float32)])
    text.append(np.full(len(final_user) + TAIL_FRAMES, pad, dtype=np.int64))
    return np.concatenate(user), np.concatenate(assistant), np.concatenate(text), history, len(final_user)


def speech_mask(pcm):
    return np.sqrt(np.mean(pcm ** 2, axis=-1)) >= RMS_THRESHOLD


def first_speech(active):
    return next((i for i in range(len(active) - 1) if active[i] and active[i + 1]), None)


def delayed_targets(targets, delays, boundary, initial, sentinel):
    # LMGen generates output frame t at step t + stream_delay. Past
    # frames crossing the replay boundary are forced one stream at a time.
    forced = torch.full_like(targets, sentinel)
    for stream, delay in enumerate(delays):
        forced[:, stream, :delay] = initial[:, stream, :]
        forced[:, stream, delay:delay + boundary] = targets[:, stream, :boundary]
    return forced


@torch.no_grad()
def generate(mimi, gen, tokenizer, timeline, seed, verify_replay=False):
    user, assistant, text, boundary, final_length = timeline
    device = gen.lm_model.device
    user_voiced = np.flatnonzero(speech_mask(user[boundary:boundary + final_length]))
    user_end = int(user_voiced[-1]) + 1 if len(user_voiced) else final_length
    user_end += boundary
    last_input = boundary + final_length
    user = torch.from_numpy(user).to(device)
    assistant = torch.from_numpy(assistant[:boundary].reshape(1, 1, -1)).to(device)
    text = torch.from_numpy(text).to(device)
    model = gen.lm_model
    if boundary:
        with mimi.streaming(1):
            assistant_codes = torch.cat(
                [mimi.encode(chunk) for chunk in assistant.split(FRAME, dim=-1)], dim=-1
            )
        if assistant_codes.shape[-1] != boundary:
            raise RuntimeError("Mimi assistant codes and frame-aligned transcript disagree")
    else:
        assistant_codes = torch.empty((1, model.dep_q, 0), device=device, dtype=torch.long)
    outputs = torch.full((1, model.dep_q + 1, len(user)), model.ungenerated_token_id,
                         device=device, dtype=torch.long)
    outputs[0, 0, :boundary] = text[:boundary]
    outputs[:, 1:, :boundary] = assistant_codes
    delays = model.delays[:model.dep_q + 1]
    forced = delayed_targets(outputs, delays, boundary, model._get_initial_token(), model.ungenerated_token_id)
    pcm, tokens, timings, output_steps, warmup = [], [], [], [], []
    pad_ids = {model.text_padding_token_id, model.end_of_text_padding_id, tokenizer.bos_id(), tokenizer.eos_id()}
    torch.manual_seed(seed)
    spoken = False
    quiet = 0
    stopped = False
    torch.cuda.synchronize(device)
    start_session = time.perf_counter()
    with mimi.streaming(1), gen.streaming(1):
        torch.cuda.synchronize(device)
        setup = time.perf_counter() - start_session
        for step in range(len(user)):
            start = time.perf_counter()
            if step < 2:
                if step == 0:
                    first = mimi.encode(user[0].reshape(1, 1, FRAME))
                user_codes = first
            else:
                user_codes = mimi.encode(user[step - 1].reshape(1, 1, FRAME))
            output = gen.step(user_codes, forced_tokens=forced[:, :, step])
            if output is not None:
                aligned_frame = step - gen.max_delay
                if verify_replay and aligned_frame < boundary:
                    reference = outputs[:, :, aligned_frame:aligned_frame + 1]
                    if not torch.equal(output, reference):
                        raise RuntimeError(f"Forced replay mismatch at input frame {aligned_frame}")
                chunk = mimi.decode(output[:, 1:])[0, 0].float().cpu().numpy().copy()
                token = int(output[0, 0, 0])
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            if step < 4:
                warmup.append(elapsed)
            elif step >= boundary:
                timings.append(elapsed)
            if output is None or step - gen.max_delay < boundary:
                continue
            pcm.append(chunk)
            tokens.append(token)
            output_steps.append(step)
            is_active = bool(speech_mask(chunk)) or token not in pad_ids
            spoken |= is_active
            quiet = 0 if is_active else quiet + 1
            if step >= last_input + gen.max_delay and spoken and quiet >= STOP_SILENCE:
                stopped = True
                break
    audio = np.stack(pcm) if pcm else np.empty((0, FRAME), dtype=np.float32)
    onset = first_speech(speech_mask(audio))
    response_tokens = [token for token in tokens if token not in pad_ids]
    onset_step = output_steps[onset] if onset is not None else None
    return audio.flatten(), {
        "response": tokenizer.decode(response_tokens).strip(),
        "response_tokens": len(response_tokens),
        "history_seconds": boundary * FRAME_SECONDS,
        "final_user_seconds": final_length * FRAME_SECONDS,
        "time_to_first_speech_ms": None if onset_step is None else (onset_step - user_end + 1) * FRAME_SECONDS * 1000,
        "early_speech": onset_step is not None and onset_step + 1 < user_end,
        "no_audible_response": onset_step is None,
        "reached_limit": not stopped,
        "setup_seconds": setup,
        "warmup_seconds": sum(warmup),
        "frame_ms": [1000 * elapsed for elapsed in timings],
        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def batch_inputs(mimi, model, timelines, seeds):
    device = model.device
    batch = len(timelines)
    steps = max(len(item[0]) for item in timelines)
    history = max(item[3] for item in timelines)
    user = np.zeros((steps, batch, FRAME), np.float32)
    assistant = np.zeros((history, batch, FRAME), np.float32)
    target = torch.full((batch, model.dep_q + 1, steps), model.ungenerated_token_id,
                        dtype=torch.long, device=device)
    forced = torch.empty_like(target)
    for lane, (user_pcm, assistant_pcm, text, boundary, _) in enumerate(timelines):
        user[:len(user_pcm), lane] = user_pcm
        assistant[:boundary, lane] = assistant_pcm[:boundary]
        target[lane, 0, :boundary] = torch.as_tensor(text[:boundary], device=device)
    if history:
        assistant_gpu = torch.from_numpy(assistant).to(device)
        with mimi.streaming(batch):
            audio = torch.cat([mimi.encode(frame.unsqueeze(1)) for frame in assistant_gpu], dim=-1)
        if audio.shape != (batch, model.dep_q, history):
            raise RuntimeError("Mimi returned unaligned history audio")
        for lane, (_, _, _, boundary, _) in enumerate(timelines):
            target[lane, 1:, :boundary] = audio[lane, :, :boundary]
    delays = model.delays[:model.dep_q + 1]
    initial = model._get_initial_token()
    for lane, (_, _, _, boundary, _) in enumerate(timelines):
        lane_slice = slice(lane, lane + 1)
        forced[lane_slice] = delayed_targets(target[lane_slice], delays, boundary, initial,
                                            model.ungenerated_token_id)
    # Each dialogue consumes the same draws regardless of lane, batch order or resume.
    uniforms = torch.stack([
        torch.rand((steps, model.dep_q + 1), generator=torch.Generator().manual_seed(seed))
        for seed in seeds
    ], dim=1).to(device)
    return torch.from_numpy(user).to(device), target, forced, uniforms


def collect_block(block, transcripts, timelines, pcm, tokens, stops, spoken, quiet, delay, start, pad_ids):
    """Apply the serial stopping rule to each lane, including within a copied block."""
    active_frames = speech_mask(block) | ~np.isin(transcripts, list(pad_ids))
    for lane, (user, _, _, boundary, final_length) in enumerate(timelines):
        if stops[lane] is not None:
            continue
        for offset, (chunk, token) in enumerate(zip(block[:, lane], transcripts[:, lane])):
            step = start + offset
            if step >= len(user) or step - delay < boundary:
                continue
            pcm[lane].append(chunk)
            tokens[lane].append(int(token))
            active = bool(active_frames[offset, lane])
            spoken[lane] |= active
            quiet[lane] = 0 if active else quiet[lane] + 1
            if step >= boundary + final_length + delay and spoken[lane] and quiet[lane] >= STOP_SILENCE:
                stops[lane] = step
                break


@torch.no_grad()
def generate_batch(mimi, gen, tokenizer, timelines, seeds, verify_replay=False, block_size=16):
    device = gen.lm_model.device
    batch = len(timelines)
    model = gen.lm_model
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    user, targets, forced, uniforms = batch_inputs(mimi, model, timelines, seeds)
    pad_ids = {model.text_padding_token_id, model.end_of_text_padding_id, tokenizer.bos_id(), tokenizer.eos_id()}
    pcm, tokens, stops = [[] for _ in timelines], [[] for _ in timelines], [None] * batch
    spoken, quiet = [False] * batch, [0] * batch
    delay = gen.max_delay
    block = torch.empty((block_size, batch, FRAME), device=device, dtype=torch.float32)
    text_block = torch.empty((block_size, batch), device=device, dtype=torch.long)
    boundaries = torch.tensor([item[3] for item in timelines], device=device)
    earliest_output = min(item[3] for item in timelines) + delay
    replay_ok = torch.ones((), dtype=torch.bool, device=device)
    buffered = 0
    with mimi.streaming(batch), gen.streaming(batch):
        for step in range(len(user)):
            if step == 0:
                first = mimi.encode(user[0].unsqueeze(1))
            user_codes = first if step < 2 else mimi.encode(user[step - 1].unsqueeze(1))
            output = gen.step(user_codes, forced_tokens=forced[:, :, step],
                              sampling_uniforms=uniforms[step])
            if output is None:
                continue
            aligned = step - delay
            if verify_replay:
                is_history = (aligned < boundaries)[:, None, None]
                replay_ok.logical_and_((~is_history | (output == targets[:, :, aligned:aligned + 1])).all())
            decoded = mimi.decode(output[:, 1:])
            if step < earliest_output:
                continue
            block[buffered].copy_(decoded[:, 0])
            text_block[buffered].copy_(output[:, 0, 0])
            buffered += 1
            if buffered == block_size or step + 1 == len(user):
                collect_block(block[:buffered].cpu().numpy(), text_block[:buffered].cpu().numpy(),
                              timelines, pcm, tokens, stops, spoken, quiet,
                              delay, step + 1 - buffered, pad_ids)
                buffered = 0
                if all(stop is not None or step + 1 >= len(item[0])
                       for stop, item in zip(stops, timelines)):
                    break
    if verify_replay and not bool(replay_ok):
        raise RuntimeError("Forced replay mismatch in batch")
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    results = []
    for lane, (user_pcm, _, _, boundary, final_length) in enumerate(timelines):
        audio = np.stack(pcm[lane]) if pcm[lane] else np.empty((0, FRAME), np.float32)
        onset = first_speech(speech_mask(audio))
        user_voiced = np.flatnonzero(speech_mask(user_pcm[boundary:boundary + final_length]))
        user_end = boundary + (int(user_voiced[-1]) + 1 if len(user_voiced) else final_length)
        onset_step = onset + boundary + delay if onset is not None else None
        response_tokens = [token for token in tokens[lane] if token not in pad_ids]
        results.append((audio.flatten(), {
            "response": tokenizer.decode(response_tokens).strip(),
            "response_tokens": len(response_tokens), "history_seconds": boundary * FRAME_SECONDS,
            "final_user_seconds": final_length * FRAME_SECONDS,
            "time_to_first_speech_ms": None if onset_step is None else (onset_step - user_end + 1) * FRAME_SECONDS * 1000,
            "early_speech": onset_step is not None and onset_step + 1 < user_end,
            "no_audible_response": onset_step is None, "reached_limit": stops[lane] is None,
            "setup_seconds": None, "frame_ms": [],
            "processed_frames": stops[lane] + 1 if stops[lane] is not None else len(user_pcm),
            "batch_seconds": elapsed, "batch_slots": batch, "batch_steps": step + 1,
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }))
    return results


def dataset_rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
        yield from batch.to_pylist()


def percentile(values):
    if not values:
        return {"p50": None, "p95": None}
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": float(p50), "p95": float(p95)}


def finish(run, records):
    times = [item for row in records for item in row["frame_ms"]]
    latencies = [row["time_to_first_speech_ms"] for row in records if row["time_to_first_speech_ms"] is not None]
    totals = {
        "conversations": len(records),
        "frame_processing_ms": percentile(times),
        "rtf": sum(times) / (1000 * len(times) * FRAME_SECONDS) if times else None,
        "time_to_first_speech_ms": percentile([value for value in latencies if value >= 0]),
        "early_speech_count": sum(row["early_speech"] for row in records),
        "no_audible_response_count": sum(row["no_audible_response"] for row in records),
        "empty_text_count": sum(not row["response"] for row in records),
        "reached_limit_count": sum(row["reached_limit"] for row in records),
        "response_tokens": percentile([row["response_tokens"] for row in records]),
        "session_setup_seconds": percentile([row["setup_seconds"] for row in records if row["setup_seconds"] is not None]),
        "peak_vram_allocated_bytes": max(row["peak_vram_allocated_bytes"] for row in records),
        "peak_vram_reserved_bytes": max(row["peak_vram_reserved_bytes"] for row in records),
    }
    batches = {row["batch_id"]: row for row in records if "batch_id" in row}
    if batches:
        seconds = sum(row["batch_seconds"] for row in batches.values())
        slots = sum(row["batch_slots"] * row["batch_steps"] for row in batches.values())
        frames = sum(row["processed_frames"] for row in records)
        totals["batch_inference"] = {
            "batches": len(batches),
            "seconds": seconds,
            "conversations_per_minute": 60 * len(records) / seconds,
            "audio_seconds_per_second": frames * FRAME_SECONDS / seconds,
            "active_frame_fraction": frames / slots,
        }
    temp = run / "responses.tmp"
    with temp.open("w") as stream:
        for row in records:
            stream.write(json.dumps({"id": row["id"], "response": row["response"]}) + "\n")
    temp.replace(run / "responses.jsonl")
    atomic_json(run / "performance.json", totals)
    print(json.dumps(totals, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("run", type=Path)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="Run only the first N rows for a smoke check")
    subset.add_argument("--conversation-id", action="append", help="Select a test ID; may be repeated")
    parser.add_argument("--verify-replay", action="store_true",
                        help="Check every aligned history frame against the forced tokens")
    parser.add_argument("--prefix-adapter", type=Path, help="Optional Temporal Transformer K/V adapter")
    parser.add_argument("--batch-size", type=int, default=1, help="Maximum concurrent conversations")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    total = pq.ParquetFile(args.dataset).metadata.num_rows
    if total != 452:
        parser.error(f"Expected the 452-row AudioMC test snapshot, found {total}")
    identifiers = pq.read_table(args.dataset, columns=["id"])["id"].to_pylist()
    if len(set(identifiers)) != total:
        parser.error("AudioMC conversation IDs must be unique")
    selected = set(args.conversation_id or [])
    if selected.difference(identifiers):
        parser.error("One or more --conversation-id values are absent from the test split")
    resume_total = len(selected) if selected else min(args.limit or total, total)
    device = torch.device("cuda")
    tts = Espeak()
    files = [args.checkpoints / name for name in (loaders.MOSHI_NAME, loaders.MIMI_NAME, loaders.TEXT_TOKENIZER_NAME)]
    hashes = {}
    for file in tqdm(files, desc="Fingerprinting checkpoint", unit="file"):
        with file.open("rb") as stream:
            hashes[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    with args.dataset.open("rb") as stream:
        dataset_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "protocol": PROTOCOL, "model": MODEL, "checkpoints": hashes, "dataset_sha256": dataset_hash,
        "dataset_revision": args.dataset.parent.parent.name, "expected_rows": resume_total,
        "selected_conversation_ids": sorted(selected),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(device),
        "tts": tts.version, "tts_voice": "en-us", "tts_words_per_minute": 155,
        "verify_replay": args.verify_replay,
        "sampling": {"audio_temperature": 0.8, "text_temperature": 0.7,
                     "audio_top_k": 250, "text_top_k": 25},
        "seed": 42, "dtype": "bfloat16",
        "frame_ms": 1000 * FRAME_SECONDS, "gap_frames": GAP_FRAMES,
        "tail_frames": TAIL_FRAMES, "stop_silence_frames": STOP_SILENCE,
        "vad_rms_threshold": RMS_THRESHOLD,
    }
    if args.prefix_adapter is not None:
        with args.prefix_adapter.open("rb") as stream:
            manifest["prefix_adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.batch_size > 1:
        manifest.update(batch_size=args.batch_size, batch_sampling="per-dialogue-inverse-cdf-v1",
                        batch_window=args.batch_size * 2)
    args.run.mkdir(parents=True, exist_ok=True)
    manifest_path = args.run / "generation_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Run directory belongs to different inputs or configuration")
    atomic_json(manifest_path, manifest)
    cache = args.run / "conversations"
    cache.mkdir(exist_ok=True)
    mimi = gen = tokenizer = None
    results = []
    seen = set()
    rows = enumerate(dataset_rows(args.dataset))
    if selected:
        rows = ((index, row) for index, row in rows if row["id"] in selected)
    pending = []

    def flush_pending(progress):
        pending.sort(key=lambda item: len(item[3][0]))
        for start in range(0, len(pending), args.batch_size):
            group = pending[start:start + args.batch_size]
            torch.cuda.reset_peak_memory_stats(device)
            if args.batch_size == 1:
                generated = [generate(mimi, gen, tokenizer, group[0][3], group[0][0], args.verify_replay)]
            else:
                try:
                    generated = generate_batch(mimi, gen, tokenizer, [item[3] for item in group],
                                               [item[0] for item in group], args.verify_replay)
                except torch.cuda.OutOfMemoryError as error:
                    raise SystemExit(
                        f"CUDA OOM at batch size {len(group)}. Retry with a smaller --batch-size "
                        "and a new run directory."
                    ) from error
            for (_, identifier, axis, _), (audio, result) in zip(group, generated, strict=True):
                sf.write(cache / f"{identifier}.wav", audio, RATE)
                result.update(id=identifier, axis=axis)
                if args.batch_size > 1:
                    result["batch_id"] = group[0][1]
                atomic_json(cache / f"{identifier}.json", result)
                results.append(result)
                progress.update()
        pending.clear()

    with tqdm(total=resume_total, desc="Moshiko inference", unit="conversation") as progress:
        for index, row in islice(rows, resume_total):
            identifier = row["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier) or identifier in seen:
                raise ValueError(f"Invalid or duplicate conversation ID {identifier!r}")
            seen.add(identifier)
            metadata = cache / f"{identifier}.json"
            wave = cache / f"{identifier}.wav"
            if metadata.exists() and wave.exists():
                results.append(json.loads(metadata.read_text()))
                progress.update()
                continue
            if gen is None:
                checkpoint = loaders.CheckpointInfo(*files)
                mimi = checkpoint.get_mimi(device)
                model = checkpoint.get_moshi(device, dtype=torch.bfloat16).eval()
                if args.prefix_adapter is not None:
                    load_prefix(model, args.prefix_adapter, base_sha256=hashes[loaders.MOSHI_NAME])
                gen = LMGen(model)
                tokenizer = checkpoint.get_text_tokenizer()
            timeline = make_timeline(row, tts, tokenizer, gen.lm_model.text_padding_token_id,
                                     gen.lm_model.end_of_text_padding_id)
            pending.append((42 + index, identifier, row["axis"], timeline))
            if len(pending) >= (args.batch_size * 2 if args.batch_size > 1 else 1):
                flush_pending(progress)
        flush_pending(progress)
    order = {identifier: index for index, identifier in enumerate(identifiers)}
    results.sort(key=lambda row: order[row["id"]])
    finish(args.run, results)


if __name__ == "__main__":
    main()
