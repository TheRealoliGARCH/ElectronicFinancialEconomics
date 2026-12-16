"""Sequential, resumable JSONL evaluation runner; no parallel workers."""
import json
import time
from pathlib import Path

def run_batched(cases, evaluate, output, batch_size=256, sleep_seconds=2.0):
    if batch_size < 1 or sleep_seconds < 0:
        raise ValueError("invalid batch or sleep setting")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        with path.open() as stream:
            for line in stream:
                done.add(json.loads(line)["case_id"])
    count = 0
    with path.open("a") as stream:
        for case in cases:
            key = case["case_id"]
            if key in done:
                continue
            if count and count % batch_size == 0:
                print(f"Completed {count} new cases; cooling for {sleep_seconds}s", flush=True)
                time.sleep(sleep_seconds)
            result = evaluate(case)
            stream.write(json.dumps({"case_id": key, "case": case, "result": result}, allow_nan=False) + "\n")
            stream.flush()
            done.add(key)
            count += 1
    print(f"Completed {count} new cases; {len(done)} total", flush=True)
    return count
