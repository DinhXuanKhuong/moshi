#!/usr/bin/env python3
"""Train a prefix adapter from independently prepared, frame-aligned Moshi tokens."""

import argparse
from collections import defaultdict
from functools import partial
from hashlib import file_digest
from itertools import islice
import json
from pathlib import Path
import random
import time

from safetensors.torch import load_file
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from moshi.models import loaders
from moshi.models.prefix_tuning import attach_prefix, prefix_parameters, save_prefix


class TokenDataset(Dataset):
    def __init__(self, path, context):
        self.items = []
        self.ids = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            item_id, frames = row["id"], row["frames"]
            if not isinstance(item_id, str) or not item_id or item_id in self.ids:
                raise ValueError(f"Invalid or duplicate example ID in {path}")
            if "audiomc" in str(row.get("source", "")).lower():
                raise ValueError("AudioMC is reserved for evaluation")
            if not isinstance(frames, int) or not 1 <= frames <= context:
                raise ValueError(f"{item_id}: frame count {frames} exceeds budget {context}; prepare a shorter example")
            self.ids.add(item_id)
            self.items.append((path.parent / row["path"], frames, item_id))
        if not self.items:
            raise ValueError(f"No examples in {path}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, frames, _ = self.items[index]
        data = load_file(path)
        codes, mask = data["codes"], data["response_mask"]
        if codes.ndim != 2 or codes.shape[-1] != frames or mask.shape != (frames,):
            raise ValueError(f"Invalid token or mask shape: {path}")
        return codes.long(), mask.bool()


def bucket_batches(dataset, batch_size, frame_budget, bucket_width, seed=None):
    buckets = defaultdict(list)
    for index, (_, frames, _) in enumerate(dataset.items):
        buckets[(frames - 1) // bucket_width].append(index)
    rng = random.Random(seed) if seed is not None else None
    batches = []
    for indices in buckets.values():
        longest = max(dataset.items[i][1] for i in indices)
        size = min(batch_size, frame_budget // longest) if frame_budget else batch_size
        if size < 1:
            raise ValueError(f"An example with {longest} frames exceeds --batch-frames")
        if rng:
            rng.shuffle(indices)
        batches.extend(indices[start:start + size] for start in range(0, len(indices), size))
    if rng:
        rng.shuffle(batches)
    return batches


def collate(samples, *, streams, dep_q, delays, vocab, pad_id, epad_id, padding_weight, audio_loss):
    longest = max(codes.shape[-1] for codes, _ in samples)
    codes = torch.full((len(samples), streams, longest), -1, dtype=torch.long)
    answer = torch.zeros((len(samples), longest), dtype=torch.bool)
    for index, (item, mask) in enumerate(samples):
        if item.shape[0] != streams or not mask.any():
            raise ValueError(f"Expected {streams} audio/text streams and a nonempty response mask")
        if ((item[0] < 0) | (item[0] >= vocab[0])).any() or ((item[1:] < 0) | (item[1:] >= vocab[1])).any():
            raise ValueError("Prepared tokens are outside the checkpoint vocabulary")
        codes[index, :, :item.shape[1]] = item
        answer[index, :item.shape[1]] = mask
    text_mask = answer & (codes[:, 0] >= 0)
    text_pad = (codes[:, 0] == pad_id) | (codes[:, 0] == epad_id)
    text_count = float((text_mask & ~text_pad).sum()) + padding_weight * float((text_mask & text_pad).sum())
    audio_mask = None
    audio_count = 0
    if audio_loss:
        # Index losses directly in delayed time, excluding unavailable tail targets.
        audio_mask = torch.zeros((len(samples), dep_q, longest), dtype=torch.bool)
        for channel, delay in enumerate(delays[1:1 + dep_q]):
            if delay < longest:
                audio_mask[:, channel, delay:] = answer[:, :longest - delay] & (codes[:, channel + 1, :longest - delay] >= 0)
        audio_count = int(audio_mask.sum())
    return codes, text_mask, audio_mask, text_count, audio_count, sum(item.shape[-1] for item, _ in samples)


def losses(model, batch, padding_weight, audio_weight, device):
    codes, text_mask, audio_mask, _, audio_count, _ = batch
    codes = codes.to(device, non_blocking=True)
    text_mask = text_mask.to(device, non_blocking=True)
    sequence = model.prepare_training_sequence(codes)
    hidden = model.forward_temporal(sequence[..., :-1])
    targets = codes[:, 0][text_mask]
    token_weights = torch.where(
        (targets == model.text_padding_token_id) | (targets == model.end_of_text_padding_id),
        padding_weight, 1.0,
    )
    logits = model.text_linear(hidden[text_mask]).float()
    text_loss = (F.cross_entropy(logits, targets, reduction="none") * token_weights).sum()
    if not audio_weight or not audio_count:
        return text_loss, None
    mask = audio_mask.to(device, non_blocking=True).transpose(1, 2)
    frames = mask.any(dim=-1)
    # Depformer attends over codebooks within each frame, so select only target frames.
    inputs = sequence[..., 1:].transpose(1, 2)[frames].T.unsqueeze(0)
    targets = inputs[:, 1:1 + model.dep_q].transpose(1, 2)
    mask = mask[frames].unsqueeze(0)
    audio_logits = model.forward_depformer_training(inputs, hidden[frames].unsqueeze(0)).transpose(1, 2)
    audio_loss = F.cross_entropy(audio_logits[mask].float(), targets[mask], reduction="sum")
    return text_loss, audio_loss


def run_epoch(model, loader, args, device, optimizer=None):
    training = optimizer is not None
    totals = torch.zeros(2, device=device)
    text_weight_total = audio_weight_total = 0
    frames_total = padded_frames_total = optimizer_steps = 0
    batches = iter(loader)
    interval = args.grad_accum if training else 1
    model.transformer.checkpointing = training and args.activation_checkpointing
    if model.depformer is not None:
        model.depformer.checkpointing = training and args.activation_checkpointing and bool(args.audio_loss_weight)
    progress = tqdm(total=len(loader), desc="Training" if training else "Validation", unit="batch")
    start = time.perf_counter()
    with progress, torch.set_grad_enabled(training):
        while group := list(islice(batches, interval)):
            text_count = sum(batch[3] for batch in group)
            audio_count = sum(batch[4] for batch in group)
            if text_count <= 0:
                raise ValueError("A batch group has no weighted text targets")
            if training:
                optimizer.zero_grad(set_to_none=True)
            for batch in group:
                text_sum, audio_sum = losses(model, batch, args.padding_weight, args.audio_loss_weight, device)
                loss = text_sum / text_count
                if audio_sum is not None:
                    loss = loss + args.audio_loss_weight * audio_sum / audio_count
                    totals[1] += audio_sum.detach()
                if training:
                    loss.backward()
                totals[0] += text_sum.detach()
                frames_total += batch[5]
                padded_frames_total += batch[0].shape[0] * batch[0].shape[-1]
                progress.update()
            if training:
                torch.nn.utils.clip_grad_norm_(list(prefix_parameters(model).values()), args.grad_clip,
                                             error_if_nonfinite=True)
                optimizer.step()
                optimizer_steps += 1
            text_weight_total += text_count
            audio_weight_total += audio_count
    text_sum, audio_sum = totals.tolist()
    text_ce = text_sum / text_weight_total
    audio_ce = audio_sum / audio_weight_total if audio_weight_total else None
    duration = time.perf_counter() - start
    return dict(
        loss=text_ce + args.audio_loss_weight * (audio_ce or 0), text_ce=text_ce, audio_ce=audio_ce,
        seconds=duration, frames_per_second=frames_total / duration,
        frame_utilization=frames_total / padded_frames_total, optimizer_steps=optimizer_steps,
        supervised_text_weight=text_weight_total, supervised_audio_tokens=audio_weight_total,
    )


CUDA_PEAK_KEYS = ("peak_cuda_allocated_gib", "peak_cuda_reserved_gib")


def cuda_peaks(device):
    return {
        CUDA_PEAK_KEYS[0]: torch.cuda.max_memory_allocated(device) / 2**30,
        CUDA_PEAK_KEYS[1]: torch.cuda.max_memory_reserved(device) / 2**30,
    }


def run_phase(model, loader, args, device, optimizer, epoch, label):
    if device.type != "cuda":
        return run_epoch(model, loader, args, device, optimizer)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        metrics = run_epoch(model, loader, args, device, optimizer)
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        allocated, reserved = cuda_peaks(device).values()
        tqdm.write(f"[epoch {epoch} {label}] CUDA OOM | "
                   f"peak before failure: {allocated:.2f} GiB allocated, {reserved:.2f} GiB reserved")
        raise

    peaks = cuda_peaks(device)
    allocated, reserved = peaks.values()
    tqdm.write(f"[epoch {epoch} {label}] CUDA peak: "
               f"{allocated:.2f} GiB allocated, {reserved:.2f} GiB reserved")
    return {**metrics, **peaks}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Training token manifest JSONL")
    parser.add_argument("--val", type=Path, required=True, help="Independent validation token manifest JSONL")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix-length", type=int, default=16)
    parser.add_argument("--last-layers", type=int, default=8)
    parser.add_argument("--layers", type=int, nargs="+", help="Explicit zero-based temporal layer indices")
    parser.add_argument("--key-std", type=float, default=0.02)
    parser.add_argument("--value-std", type=float, default=0.002)
    parser.add_argument("--batch-size", type=int, default=2, help="Maximum dialogues in each microbatch")
    parser.add_argument("--batch-frames", type=int, default=512, help="Maximum padded frames per microbatch; 0 disables")
    parser.add_argument("--max-frames", type=int, default=512, help="Reject examples above this length")
    parser.add_argument("--bucket-width", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fused-adamw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--padding-weight", type=float, default=0.5)
    parser.add_argument("--audio-loss-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from the last completed epoch")
    args = parser.parse_args()
    if min(args.prefix_length, args.last_layers, args.batch_size, args.max_frames,
           args.bucket_width, args.grad_accum, args.epochs) < 1:
        parser.error("Lengths, batch size, accumulation, and epoch count must be positive")
    if min(args.batch_frames, args.workers, args.weight_decay, args.audio_loss_weight) < 0:
        parser.error("Frame budget, workers, decay, and audio loss weight must be nonnegative")
    if not 0 < args.padding_weight <= 1 or min(args.lr, args.grad_clip, args.key_std, args.value_std) <= 0:
        parser.error("Invalid optimizer or initialization configuration")
    return args


def main():
    args = arguments()
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or
            (args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported())):
        raise SystemExit("A CUDA GPU with the configured dtype is required")
    torch.manual_seed(args.seed)
    base = args.checkpoints / loaders.MOSHI_NAME
    with base.open("rb") as stream:
        base_hash = file_digest(stream, "sha256").hexdigest()
    checkpoint = loaders.CheckpointInfo(
        base, args.checkpoints / loaders.MIMI_NAME, args.checkpoints / loaders.TEXT_TOKENIZER_NAME,
    )
    train = TokenDataset(args.train, args.max_frames)
    validation = TokenDataset(args.val, args.max_frames)
    if train.ids & validation.ids:
        raise ValueError("Train and validation IDs overlap")
    model = checkpoint.get_moshi(device, dtype=getattr(torch, args.dtype)).eval()
    if model.delays[0] != 0:
        raise ValueError("This trainer expects the original Moshiko's zero text delay")
    layer_count = len(model.transformer.layers)
    layers = args.layers or list(range(layer_count - args.last_layers, layer_count))
    attach_prefix(model, args.prefix_length, layers, args.key_std, args.value_std)
    parameters = prefix_parameters(model)
    optimizer = torch.optim.AdamW(
        parameters.values(), lr=args.lr, weight_decay=args.weight_decay,
        fused=args.fused_adamw and device.type == "cuda",
    )
    collator = partial(
        collate, streams=model.num_codebooks, dep_q=model.dep_q, delays=model.delays,
        vocab=(model.text_card, model.card), pad_id=model.text_padding_token_id,
        epad_id=model.end_of_text_padding_id, padding_weight=args.padding_weight,
        audio_loss=args.audio_loss_weight > 0,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in {"resume", "epochs"}}
    config.update(base_sha256=base_hash, layers=layers)
    for name in ("train", "val"):
        with getattr(args, name).open("rb") as stream:
            config[f"{name}_manifest_sha256"] = file_digest(stream, "sha256").hexdigest()
    state_path = args.output / "training_state.pt"
    config_path = args.output / "config.json"
    first_epoch, best_loss = 0, float("inf")
    if args.resume:
        snapshot = torch.load(state_path, map_location="cpu", weights_only=True)
        if snapshot["config"] != config:
            raise ValueError("Resume configuration or inputs differ")
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(snapshot["prefix"][name])
        optimizer.load_state_dict(snapshot["optimizer"])
        first_epoch, best_loss = snapshot["completed_epochs"], snapshot["best_loss"]
    elif config_path.exists() or state_path.exists():
        raise ValueError("Output directory already contains a run; choose a new directory or --resume")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Training {sum(p.numel() for p in parameters.values()):,} parameters on layers {layers}", flush=True)
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        print(f"CUDA device: {gpu.name}, {gpu.total_memory / 2**30:.2f} GiB total | "
              f"batch_size={args.batch_size}, batch_frames={args.batch_frames}, "
              f"grad_accum={args.grad_accum}", flush=True)
    if first_epoch >= args.epochs:
        print("Requested epochs already completed.", flush=True)
    for epoch in range(first_epoch, args.epochs):
        results = {"epoch": epoch + 1}
        for label, dataset in (("train", train), ("val", validation)):
            batches = bucket_batches(
                dataset, args.batch_size, args.batch_frames, args.bucket_width,
                args.seed + epoch if label == "train" else None,
            )
            loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collator,
                                num_workers=args.workers, pin_memory=device.type == "cuda",
                                multiprocessing_context="spawn" if args.workers else None)
            results[label] = run_phase(model, loader, args, device, optimizer if label == "train" else None,
                                       epoch + 1, label)
        if device.type == "cuda":
            for key in CUDA_PEAK_KEYS:
                results[key] = max(results["train"][key], results["val"][key])
        save_prefix(model, args.output / "last.safetensors", base_sha256=base_hash)
        if results["val"]["loss"] < best_loss:
            best_loss = results["val"]["loss"]
            save_prefix(model, args.output / "best.safetensors", base_sha256=base_hash)
        temporary = state_path.with_suffix(".tmp")
        torch.save({"prefix": {name: value.detach().cpu() for name, value in parameters.items()},
                    "optimizer": optimizer.state_dict(), "completed_epochs": epoch + 1,
                    "best_loss": best_loss, "config": config}, temporary)
        temporary.replace(state_path)
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(results) + "\n")
        print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
