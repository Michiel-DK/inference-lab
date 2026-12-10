"""Lane 24 arms Q8 and Q4: a quantised e2b pack forced over R's prompts and R's generated tokens, one token at a time, through
mlx-lm's own generation loop (scripts/lane24_common.forced_pass: a sampler that returns R's next token whatever the pack prefers).

  HF_HUB_OFFLINE=1 python scripts/lane24_force.py 8bit     # needs docs/probes/divergence-vs-exam/ref-bf16.jsonl.gz
  HF_HUB_OFFLINE=1 python scripts/lane24_force.py 4bit     # also needs forced-8bit.jsonl.gz (reads the 8-bit's own top 16)

One fresh process per arm. Per call one row in docs/probes/divergence-vs-exam/forced-<pack>.jsonl.gz: per position the pack's
argmax (its greedy choice), its own top 16 (ids, exact bits), its values on R's top 16 ids (`at_ref`) and, for the 4-bit, on the
8-bit's top 16 ids at the same position (`at_q8`). The yielded tokens must equal R's (forced_pass raises otherwise). Wall, peak
memory and swap go to forced-<pack>.meta.json. Exam verdicts are NOT re-sat: the packs' verdicts are the committed ones. A watchdog
stops this process if swap grows by more than 2 GB over its value at lane start."""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane24_common as L  # noqa: E402
from lab.run import resolve_model  # noqa: E402

SWAP_LANE_START_MB = 390.69


def main():
    pack = sys.argv[1]
    if pack not in ("8bit", "4bit"):
        sys.exit("usage: lane24_force.py 8bit|4bit")
    ref_path = L.PROBES / "ref-bf16.jsonl.gz"
    out = L.PROBES / f"forced-{pack}.jsonl.gz"
    meta_out = L.PROBES / f"forced-{pack}.meta.json"
    if out.exists() or meta_out.exists():
        sys.exit(f"refused: {out} exists; rows are never overwritten")
    ref = L.L18.load_jsonl_gz(ref_path)
    q8 = L.L18.load_jsonl_gz(L.PROBES / "forced-8bit.jsonl.gz") if pack == "4bit" else None
    import mlx.core as mx
    from mlx_lm import load
    finish = L.start_watchdog(SWAP_LANE_START_MB)
    path, snapshot = resolve_model(L.PACKS[pack])
    t0 = time.perf_counter()
    model, tok = load(path)
    load_s = time.perf_counter() - t0
    rows, peak = [], 0.0
    t1 = time.perf_counter()
    try:
        for j, r in enumerate(ref):
            n = r["n"]
            assert hashlib.sha256(json.dumps(r["prompt"]).encode()).hexdigest() == r["prompt_sha256"]
            ref_ids = L.unb64("I", r["ids"])
            extra = [[ref_ids[k * L.TOPN:(k + 1) * L.TOPN] for k in range(n)]]
            if q8 is not None:
                q = q8[j]
                assert (q["exam"], q["case"], q["call"], q["n"]) == (r["exam"], r["case"], r["call"], n)
                q_ids = L.unb64("I", q["ids"])
                extra.append([q_ids[k * L.TOPN:(k + 1) * L.TOPN] for k in range(n)])
            mx.reset_peak_memory()
            ts = time.perf_counter()
            f = L.forced_pass(model, tok, r["prompt"], r["gen"], extra_ids_per_pos=tuple(extra))
            peak = max(peak, mx.get_peak_memory() / 1e9)
            row = {"exam": r["exam"], "case": r["case"], "call": r["call"], "n": n, "dtype": f["dtype"], "code": f["code"],
                   "prompt_sha256": r["prompt_sha256"], "argmax": f["argmax"],
                   "ids": L.b64("I", L.flat(f["ids"])), "bits": L.b64(f["code"], L.flat(f["bits"])),
                   "at_ref": L.b64(f["code"], L.flat(f["extra"][0])), "wall_s": round(time.perf_counter() - ts, 2)}
            if q8 is not None:
                row["at_q8"] = L.b64(f["code"], L.flat(f["extra"][1]))
            rows.append(row)
            rej = sum(a != g for a, g in zip(f["argmax"], r["gen"]))
            print(f"{pack} {r['exam']}/{r['case']} call {r['call']}: {n} positions, {rej} rejections, "
                  f"{row['wall_s']:.1f}s", file=sys.stderr, flush=True)
    finally:
        swap_peak = finish()
    L.L18.dump_jsonl_gz(out, rows)
    meta = {"pack": pack, "model": L.PACKS[pack], "snapshot": snapshot, "mlx": mx.__version__,
            "mlx_lm": __import__("mlx_lm").__version__, "load_s": round(load_s, 2),
            "forced_wall_s": round(time.perf_counter() - t1, 1), "calls": len(rows),
            "positions": sum(x["n"] for x in rows), "peak_memory_gb": round(peak, 3),
            "swap_lane_start_mb": SWAP_LANE_START_MB, "swap_peak_mb": round(swap_peak, 2),
            "rows_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    meta_out.write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
