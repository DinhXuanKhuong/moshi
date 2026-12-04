"""Submit, resume and collect AudioMC rubric requests via OpenAI Batch."""

import json
from pathlib import Path


ENDPOINT = "/v1/chat/completions"
TERMINAL = {"completed", "failed", "expired", "cancelled"}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def submit(client, jobs, directory, state_path, attempts):
    index = len(attempts) + 1
    request_path = directory / f"requests-{index:03d}.jsonl"
    with request_path.open("w", encoding="utf-8") as stream:
        for key, body in jobs.items():
            stream.write(json.dumps({"custom_id": key, "method": "POST", "url": ENDPOINT, "body": body},
                                    ensure_ascii=False) + "\n")
    with request_path.open("rb") as stream:
        uploaded = client.files.create(file=stream, purpose="batch")
    attempts.append({"input_file_id": uploaded.id, "request_ids": list(jobs), "batch_id": None})
    write_json(state_path, attempts)
    return create_or_recover(client, state_path, attempts, recovering=False)


def create_or_recover(client, state_path, attempts, *, recovering):
    attempt = attempts[-1]
    input_file_id = attempt["input_file_id"]
    batch = None
    if recovering:
        # A crash after submission can leave the upload ID but no saved batch ID.
        batch = next((item for item in client.batches.list(limit=100)
                      if item.input_file_id == input_file_id), None)
    if batch is None:
        # Avoid an automatic retry on an ambiguous network failure at this boundary.
        batch = client.with_options(max_retries=0).batches.create(
            input_file_id=input_file_id, endpoint=ENDPOINT, completion_window="24h"
        )
    attempt["batch_id"] = batch.id
    write_json(state_path, attempts)
    print(f"OpenAI batch {batch.id}: {batch.status} ({len(attempt['request_ids'])} rubrics).")
    return batch


def get_file(client, file_id, path):
    if file_id and not path.exists():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(client.files.content(file_id).text, encoding="utf-8")
        temporary.replace(path)
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def collect(client, directory, attempts, batch, results, parse_verdict):
    index = len(attempts)
    attempt = attempts[-1]
    expected = set(attempt["request_ids"])
    lines = get_file(client, batch.output_file_id, directory / f"output-{index:03d}.jsonl")
    get_file(client, batch.error_file_id, directory / f"errors-{index:03d}.jsonl")
    collected = {}
    failures = []
    seen = set()
    for line in lines:
        row = json.loads(line)
        key = row["custom_id"]
        if key not in expected or key in seen:
            raise ValueError(f"Unknown or duplicate custom_id in Batch output: {key}")
        seen.add(key)
        response = row.get("response") or {}
        if row.get("error") or response.get("status_code") != 200:
            failures.append({"custom_id": key, "status_code": response.get("status_code")})
            continue
        try:
            body = response["body"]
            model = body["model"]
            if not isinstance(model, str) or not model:
                raise ValueError("Missing response model")
            verdict = parse_verdict(body["choices"][0]["message"]["content"], model)
        except (IndexError, KeyError, TypeError, ValueError):
            failures.append({"custom_id": key, "error": "Invalid judge reply"})
            continue
        collected[key] = verdict
    write_json(directory / f"invalid-verdicts-{index:03d}.json", failures)
    if batch.errors is not None:
        write_json(directory / f"batch-errors-{index:03d}.json", batch.errors.model_dump(mode="json"))
    for key, verdict in collected.items():
        if key in results and results[key] != verdict:
            raise ValueError(f"Conflicting saved result for {key}")
    results.update(collected)
    write_json(directory / "rubric_results.json", results)
    attempt["collected"] = True
    attempt["status"] = batch.status
    write_json(directory / "batch_state.json", attempts)


def run_batch_judge(client, jobs, directory: Path, parse_verdict, retry):
    """Return all requested verdicts, or None until the remote batch is ready."""
    state_path = directory / "batch_state.json"
    attempts = read_json(state_path, [])
    results = read_json(directory / "rubric_results.json", {})
    if not set(results).issubset(jobs):
        raise ValueError("Saved Batch verdicts do not match the requested rubrics")
    if len(results) == len(jobs):
        return results
    if not attempts:
        submit(client, jobs, directory, state_path, attempts)
        print("Run the same command again to check status or collect results.")
        return None

    attempt = attempts[-1]
    if not attempt.get("collected"):
        batch = (client.batches.retrieve(attempt["batch_id"]) if attempt["batch_id"]
                 else create_or_recover(client, state_path, attempts, recovering=True))
        counts = batch.request_counts
        progress = f" ({counts.completed} completed, {counts.failed} failed / {counts.total})" if counts else ""
        print(f"OpenAI batch {batch.id}: {batch.status}{progress}.")
        if batch.status not in TERMINAL:
            print("Run the same command again to check status or collect results.")
            return None
        collect(client, directory, attempts, batch, results, parse_verdict)

    remaining = {key: request for key, request in jobs.items() if key not in results}
    if remaining:
        if retry:
            submit(client, remaining, directory, state_path, attempts)
            print("Run the same command without the retry option to collect the new results.")
            return None
        raise SystemExit(
            f"{len(results)}/{len(jobs)} rubric results collected. Inspect the local error files "
            "and use --retry-failed to submit only the missing requests."
        )
    return results
