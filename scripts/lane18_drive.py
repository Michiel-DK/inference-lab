"""Lane 18 (early-exit-settle), load (1): ONE greedy load of the 8-bit e2b over all 83 cases through the lab's own sit loop,
with the generated token ids recorded by a tap on `mlx_lm.stream_generate` (scripts/lane18_common.py; nothing sent changes).

  HF_HUB_OFFLINE=1 LAB_WILCO_DIR=<pin clone> python scripts/lane18_drive.py

`lab run --exams` refuses --loads < 3 and its `lab sit` child is a separate process the tap cannot reach. So this applies the
CLI's gates (committed prediction, verify_pin, never overwrite), calls `lab.run.sit_load` IN THIS PROCESS for load 0 (the default
MeteredMLX path, context=None, spec=None) into the scratch partial, then `lab.run.run_loads(n_loads=1)`, which finds that partial
complete and assembles the lab-schema results file without re-running it. Token ids go to
docs/probes/early-exit-settle/tokens.jsonl.gz (one line per model call, in the order of the rows' calls).
A watchdog stops this process if swap grows by more than 2 GB over its value at start."""
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane18_common as L  # noqa: E402
from lab import cases as C, results  # noqa: E402
from lab.cli import _prediction_committed  # noqa: E402

MODEL, NAME, PRED = "mlx-community/gemma-4-e2b-it-8bit", "early-exit-settle", "early-exit-settle"
SWAP_STOP_MB = 2048.0
SCRATCH = Path(".lab-scratch")
TOKENS = Path("docs/probes/early-exit-settle/tokens.jsonl.gz")


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", out).group(1))


def watchdog(base, stop):
    peak = base
    while not stop.is_set():
        used = swap_used_mb()
        peak = max(peak, used)
        if used - base > SWAP_STOP_MB:
            print(f"SWAP STOP: used {used:.0f} MB, base {base:.0f} MB (+{used - base:.0f})", file=sys.stderr, flush=True)
            os.kill(os.getpid(), signal.SIGKILL)
        stop.wait(10)
    print(f"swap: base {base:.0f} MB, peak {peak:.0f} MB (+{peak - base:.0f})", file=sys.stderr, flush=True)


def main():
    ok, why, commit = _prediction_committed(PRED)
    if not ok:
        sys.exit(f"refused: {why}")
    problems = C.verify_pin()
    if problems:
        sys.exit("refused: wilco pin does not hold:\n  " + "\n  ".join(problems))
    out = Path("results") / f"{NAME}.json"
    if out.exists() or TOKENS.exists():
        sys.exit(f"refused: {out} or {TOKENS} exists; results are never overwritten")
    plan = [[e, [x["id"] for x in json.loads(C.cases_path(e).read_text())["cases"]]] for e in sorted(C.EXAMS)]
    SCRATCH.mkdir(exist_ok=True)
    part = SCRATCH / f"{NAME}.load0.jsonl"
    if part.exists():
        sys.exit(f"refused: {part} exists (an earlier attempt); remove it by hand after reading it")
    base = swap_used_mb()
    stop = threading.Event()
    t = threading.Thread(target=watchdog, args=(base, stop), daemon=True)
    t.start()
    tap = L.install_tap()
    from lab.run import sit_load, run_loads
    try:
        sit_load(MODEL, plan, 0, str(part))
    finally:
        stop.set(); t.join(timeout=5)
    rows, footer = __import__("lab.run", fromlist=["_read_partial"])._read_partial(part)
    if rows is None:
        sys.exit("no footer in the partial; load interrupted")
    calls = [(r["exam"], r["case"], i, c) for r in rows for i, c in enumerate(r["calls"])]
    if len(calls) != len(tap.records):
        sys.exit(f"tap recorded {len(tap.records)} calls, rows hold {len(calls)}")
    recs = []
    for (exam, case, i, c), rec in zip(calls, tap.records):
        if len(rec["gen"]) != c["gen_tokens"] or len(rec["prompt"]) != c["prompt_tokens"]:
            sys.exit(f"{exam}/{case} call {i}: tap {len(rec['prompt'])}/{len(rec['gen'])} vs row "
                     f"{c['prompt_tokens']}/{c['gen_tokens']}")
        recs.append({"exam": exam, "case": case, "call": i, "finish_reason": rec["finish_reason"],
                     "prompt_sha256": hashlib.sha256(json.dumps(rec["prompt"]).encode()).hexdigest(),
                     "prompt": rec["prompt"], "gen": rec["gen"]})
    TOKENS.parent.mkdir(parents=True, exist_ok=True)
    L.dump_jsonl_gz(TOKENS, recs)
    print(f"tokens: {len(recs)} calls, {sum(len(r['gen']) for r in recs)} generated ids -> {TOKENS}", file=sys.stderr)
    run_loads(MODEL, NAME, plan, 1, PRED, commit, out, str(SCRATCH), True)
    ok, msg = results.check(str(out))
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
