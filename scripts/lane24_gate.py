"""Lane 24 gates, before any full arm. One process, one load of the 16-bit e2b (R's pack).

  HF_HUB_OFFLINE=1 LAB_WILCO_DIR=<pin clone> python scripts/lane24_gate.py

 (a) the lab's smoke train case (email-triage/client-quote-request, lab/cases.py SMOKE) sat through R's path (wilco run_exam,
     the lab's MeteredMLX, the lane 24 logprob tap), then forced over its own recorded tokens through the same stream_generate loop
     (scripts/lane24_common.forced_pass): the forced full logprobs vector equals the recorded one at every position
     (mx.array_equal), and so do the argmax and the top 16. If not, kill 2's floor arm is added before Q8.
 (b) the longest of the 83 cases by prompt + generated tokens in the committed 16-bit load 0 (call-fields/longcall-support-heldout-2,
     8,935 + 934): peak memory (the adapter's per-call peak_memory_gb) at most 11.5 GB and swap growth under 2 GB over the value at
     lane start (390.69 MB, predictions/divergence-vs-exam.md). It is a held-out case read for memory only; nothing is tuned on it.
Both cases: verdict and per-call token counts against the committed 16-bit load 0. Also the logprobs dtype and a projection of the
probe folder's size from the gate case's encoded rows. Writes docs/probes/divergence-vs-exam/gate.json. Exit 1 if (a) or (b) fails."""
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane24_common as L  # noqa: E402
from lab import cases as C, results  # noqa: E402
from lab.run import import_wilco_runner, resolve_model  # noqa: E402

PACK = "bf16"
MODEL = L.PACKS[PACK]
TRAIN = ("email-triage", C.SMOKE["cases"][0])
SWAP_LANE_START_MB = 390.69
PEAK_CAP_GB = 11.5
OUT = L.PROBES / "gate.json"


def main():
    if C.verify_pin():
        sys.exit(f"refused: wilco pin: {C.verify_pin()}")
    if OUT.exists():
        sys.exit(f"refused: {OUT} exists")
    import mlx.core as mx
    from lab.metering import MeteredMLX
    base = results.load(L.COMMITTED[PACK])
    b0 = {(r["exam"], r["case"]): r for r in base["rows"] if r["load"] == 0}
    lr = max(b0.values(), key=lambda r: max(c["prompt_tokens"] + c["gen_tokens"] for c in r["calls"]))
    longest = (lr["exam"], lr["case"])
    swap0 = L.swap_used_mb()
    finish = L.start_watchdog(SWAP_LANE_START_MB)
    tap = L.install_tap(keep_full=False)
    runner, router = import_wilco_runner()
    t0 = time.perf_counter()
    adapter = MeteredMLX(resolve_model(MODEL)[0], empty_answer_exc=router.TerminationError)
    real = runner.adapter_for
    runner.adapter_for = lambda *a, **k: adapter
    sat = {}
    try:
        for exam, cid in (TRAIN, longest):
            tap.keep_full = (exam, cid) == TRAIN
            doc = json.loads(C.cases_path(exam).read_text())
            case = next(c for c in doc["cases"] if c["id"] == cid)
            n0, r0 = len(adapter.calls), len(tap.records)
            ts = time.perf_counter()
            res = runner.run_exam(runner.load_agent(exam), {**doc, "cases": [case]}, provider="mlx", model=MODEL)
            calls, recs = adapter.calls[n0:], tap.records[r0:]
            ref = b0[(exam, cid)]
            sat[(exam, cid)] = {"split": case.get("split"), "passed": bool(res["cases"][0]["passed"]),
                                "committed_passed": ref["passed"],
                                "prompt_tokens": [c["prompt_tokens"] for c in calls],
                                "committed_prompt_tokens": [c["prompt_tokens"] for c in ref["calls"]],
                                "gen_tokens": [c["gen_tokens"] for c in calls],
                                "committed_gen_tokens": [c["gen_tokens"] for c in ref["calls"]],
                                "tap_gen": [len(r["gen"]) for r in recs],
                                "peak_memory_gb": [c["peak_memory_gb"] for c in calls],
                                "committed_peak_memory_gb": [c["peak_memory_gb"] for c in ref["calls"]],
                                "wall_s": round(time.perf_counter() - ts, 1), "recs": recs}
            print(f"gate sat {exam}/{cid}: {'PASS' if sat[(exam, cid)]['passed'] else 'FAIL'} "
                  f"gen {sat[(exam, cid)]['gen_tokens']} peak {sat[(exam, cid)]['peak_memory_gb']}", file=sys.stderr,
                  flush=True)
    finally:
        runner.adapter_for = real
    model, tok = adapter.model, adapter.tokenizer

    # ---- (a) forced over its own tokens, every call of the train case
    a_rows, a_ok = [], True
    for i, rec in enumerate(sat[TRAIN]["recs"]):
        f = L.forced_pass(model, tok, rec["prompt"], rec["gen"], keep_full=True)
        eq_full = [bool(mx.array_equal(x, y).item()) for x, y in zip(rec["full"], f["full"])]
        row = {"call": i, "n": len(rec["gen"]), "dtype_generation": rec["dtype"], "dtype_forced": f["dtype"],
               "full_vectors_equal": sum(eq_full), "argmax_equal": sum(x == y for x, y in zip(rec["argmax"], f["argmax"])),
               "top16_ids_equal": sum(x == y for x, y in zip(rec["ids"], f["ids"])),
               "top16_bits_equal": sum(x == y for x, y in zip(rec["bits"], f["bits"])),
               "generated_equals_argmax": sum(x == y for x, y in zip(rec["gen"], rec["argmax"])),
               "first_unequal_full": next((k for k, e in enumerate(eq_full) if not e), None)}
        a_rows.append(row)
        a_ok &= (row["full_vectors_equal"] == row["n"] and row["top16_ids_equal"] == row["n"]
                 and row["top16_bits_equal"] == row["n"] and row["argmax_equal"] == row["n"])
        rec["full"] = None
        f["full"] = None

    # ---- size projection: encode the train case as R and as a forced arm with one / two extra id lists
    def enc_ref(rec):
        return {"ids": L.b64("I", L.flat(rec["ids"])), "bits": L.b64(rec["code"], L.flat(rec["bits"])),
                "argmax": L.b64("I", rec["argmax"]), "gen": rec["gen"], "prompt": rec["prompt"]}

    def enc_forced(rec, n_extra):
        d = {"ids": L.b64("I", L.flat(rec["ids"])), "bits": L.b64(rec["code"], L.flat(rec["bits"])),
             "argmax": L.b64("I", rec["argmax"])}
        for j in range(n_extra):
            d[f"extra{j}"] = L.b64(rec["code"], L.flat(rec["bits"]))
        return d
    npos = sum(len(r["gen"]) for r in sat[TRAIN]["recs"])
    sizes = {}
    for name, fn in (("ref", enc_ref), ("q8", lambda r: enc_forced(r, 1)), ("q4", lambda r: enc_forced(r, 2))):
        blob = "".join(json.dumps(fn(r), separators=(",", ":")) + "\n" for r in sat[TRAIN]["recs"]).encode()
        sizes[name] = len(gzip.compress(blob, mtime=0)) / npos
    total_pos = sum(c["gen_tokens"] for r in b0.values() for c in r["calls"])
    projected_mb = sum(sizes.values()) * total_pos / 1e6

    peak_b = max(sat[longest]["peak_memory_gb"])
    swap_end = L.swap_used_mb()
    swap_peak = finish()
    b_ok = peak_b <= PEAK_CAP_GB and (swap_peak - SWAP_LANE_START_MB) < L.SWAP_STOP_MB
    report = {"model": MODEL, "snapshot": resolve_model(MODEL)[1], "mlx": mx.__version__,
              "swap_lane_start_mb": SWAP_LANE_START_MB, "swap_gate_start_mb": swap0, "swap_gate_end_mb": swap_end,
              "swap_gate_peak_mb": swap_peak, "wall_s": round(time.perf_counter() - t0, 1),
              "cases": {"/".join(k): {x: v for x, v in s.items() if x != "recs"} for k, s in sat.items()},
              "gate_a": {"rows": a_rows, "ok": a_ok},
              "gate_b": {"case": "/".join(longest), "peak_memory_gb": peak_b, "cap_gb": PEAK_CAP_GB,
                         "swap_growth_mb": round(swap_peak - SWAP_LANE_START_MB, 2), "ok": b_ok},
              "size_projection": {"bytes_per_position_gz": {k: round(v, 1) for k, v in sizes.items()},
                                  "positions_committed_load0": total_pos, "projected_mb": round(projected_mb, 1)}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("gate_a", "gate_b", "size_projection")}, indent=1))
    return 0 if (a_ok and b_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
