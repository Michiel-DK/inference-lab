"""Lane 24 arm R: ONE greedy load of the 16-bit e2b over all 83 cases through the lab's own sit loop, with the generated token ids
and, per generated position, the argmax and the top 16 log-probabilities recorded by the lane 24 tap (scripts/lane24_common.py;
nothing sent to the model changes). Lane 18's route to one load in the lab schema (scripts/lane18_drive.py), not edited:

  HF_HUB_OFFLINE=1 LAB_WILCO_DIR=<pin clone> python scripts/lane24_ref.py

applies the CLI's gates (committed prediction, verify_pin, never overwrite), calls `lab.run.sit_load` IN THIS PROCESS for load 0
(the default MeteredMLX path) into the scratch partial, then `lab.run.run_loads(n_loads=1)`, which finds that partial complete
and assembles results/divergence-vs-exam-ref-bf16.json without re-running it. Per-call rows go to
docs/probes/divergence-vs-exam/ref-bf16.jsonl.gz (one line per model call, in the order of the rows' calls), with each generated
token's channel (thinking / answer / marker / end, lane 18's `channels()`). The tap's reads add host syncs: R's tok/s is not a
speed number. A watchdog stops this process if swap grows by more than 2 GB over its value at lane start."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane24_common as L  # noqa: E402
from lab import cases as C, results  # noqa: E402
from lab.cli import _prediction_committed  # noqa: E402

MODEL, NAME, PRED = L.PACKS["bf16"], "divergence-vs-exam-ref-bf16", "divergence-vs-exam"
SWAP_LANE_START_MB = 390.69
SCRATCH = Path(".lab-scratch")
ROWS = L.PROBES / "ref-bf16.jsonl.gz"


def main():
    ok, why, commit = _prediction_committed(PRED)
    if not ok:
        sys.exit(f"refused: {why}")
    problems = C.verify_pin()
    if problems:
        sys.exit("refused: wilco pin does not hold:\n  " + "\n  ".join(problems))
    out = Path("results") / f"{NAME}.json"
    if out.exists() or ROWS.exists():
        sys.exit(f"refused: {out} or {ROWS} exists; results are never overwritten")
    plan = [[e, [x["id"] for x in json.loads(C.cases_path(e).read_text())["cases"]]] for e in sorted(C.EXAMS)]
    SCRATCH.mkdir(exist_ok=True)
    part = SCRATCH / f"{NAME}.load0.jsonl"
    if part.exists():
        sys.exit(f"refused: {part} exists (an earlier attempt); remove it by hand after reading it")
    finish = L.start_watchdog(SWAP_LANE_START_MB)
    tap = L.install_tap()
    from lab.run import sit_load, run_loads, _read_partial
    try:
        sit_load(MODEL, plan, 0, str(part))
    finally:
        finish()
    rows, footer = _read_partial(part)
    if rows is None:
        sys.exit("no footer in the partial; load interrupted")
    calls = [(r["exam"], r["case"], i, c) for r in rows for i, c in enumerate(r["calls"])]
    if len(calls) != len(tap.records):
        sys.exit(f"tap recorded {len(tap.records)} calls, rows hold {len(calls)}")
    tok = tap.tokenizer
    recs, problems = [], []                      # written either way, so a finished load is never lost to a check
    for (exam, case, i, c), rec in zip(calls, tap.records):
        if len(rec["gen"]) != c["gen_tokens"] or len(rec["prompt"]) != c["prompt_tokens"]:
            problems.append(f"{exam}/{case} call {i}: tap {len(rec['prompt'])}/{len(rec['gen'])} vs row "
                            f"{c['prompt_tokens']}/{c['gen_tokens']}")
        chans, _, cc, rc = L.L18.channels(tok, rec["prompt"], rec["gen"], rec["finish_reason"])
        if (cc, rc) != (c["content_chars"], c["reasoning_chars"]):
            problems.append(f"{exam}/{case} call {i}: channels give {cc}/{rc} chars, row "
                            f"{c['content_chars']}/{c['reasoning_chars']}")
        recs.append({"exam": exam, "case": case, "call": i, "finish_reason": rec["finish_reason"], "dtype": rec["dtype"],
                     "code": rec["code"], "n": len(rec["gen"]),
                     "prompt_sha256": hashlib.sha256(json.dumps(rec["prompt"]).encode()).hexdigest(),
                     "prompt": rec["prompt"], "gen": rec["gen"], "channel": chans,
                     "argmax": rec["argmax"], "ids": L.b64("I", L.flat(rec["ids"])),
                     "bits": L.b64(rec["code"], L.flat(rec["bits"]))})
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    L.L18.dump_jsonl_gz(ROWS, recs)
    print(f"rows: {len(recs)} calls, {sum(r['n'] for r in recs)} generated positions -> {ROWS}", file=sys.stderr)
    run_loads(MODEL, NAME, plan, 1, PRED, commit, out, str(SCRATCH), True)
    ok, msg = results.check(str(out))
    print(msg)
    for p in problems:
        print("PROBLEM:", p, file=sys.stderr)
    return 0 if (ok and not problems) else 1


if __name__ == "__main__":
    raise SystemExit(main())
