"""Lane 18 (early-exit-settle), lens pass (2): per model call of load (1), one teacher-forced pass over prompt + recorded output,
every layer read through the plain logit lens. Writes docs/probes/early-exit-settle/rows.jsonl.gz, one line per generated token.

  HF_HUB_OFFLINE=1 python scripts/lane18_lens.py

Refuses (kill 2) if load (1)'s verdicts differ from lane 04's load 0 on any of the 83 cases: the post is then the moved count,
with no settle table. Never overwrites the rows file. Stops itself if swap grows by more than 2 GB.

Row fields: exam, case, call, k (index in the call's generated ids), seq_pos (input position that predicts it), ch (thinking |
answer | marker | end), id (generated id), piece (its decoded text), tf (teacher-forced layer-34 top-1), margin (top-1 minus top-2
of the softcapped final logits, nats), match (bit l set = layer l's lens top-1 equals tf), cf (cos(h_l, h_34)) and cp
(cos(h_l, h_{l-1})) at layers 3, 7, ..., 31, depth (prediction depth) and first (first-agree), both re-derived by the check."""
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane18_common as L  # noqa: E402
from lab import results  # noqa: E402
from lab.run import resolve_model  # noqa: E402

MODEL = "mlx-community/gemma-4-e2b-it-8bit"
RUN = "results/early-exit-settle.json"
BASE = "results/quant-gemma-4-e2b-it-8bit.json"
TOKENS = Path("docs/probes/early-exit-settle/tokens.jsonl.gz")
ROWS = Path("docs/probes/early-exit-settle/rows.jsonl.gz")


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", out).group(1))


def watchdog(base, stop):
    peak = base
    while not stop.is_set():
        used = swap_used_mb()
        peak = max(peak, used)
        if used - base > 2048:
            print(f"SWAP STOP: used {used:.0f} MB, base {base:.0f} MB", file=sys.stderr, flush=True)
            os.kill(os.getpid(), signal.SIGKILL)
        stop.wait(10)
    print(f"swap: base {base:.0f} MB, peak {peak:.0f} MB (+{peak - base:.0f})", file=sys.stderr, flush=True)


def moved(run, base):
    b0 = {(r["exam"], r["case"]): r for r in base["rows"] if r["load"] == 0}
    return [f"{r['exam']}/{r['case']}" for r in run["rows"] if r["passed"] != b0[(r["exam"], r["case"])]["passed"]]


def main():
    if ROWS.exists():
        sys.exit(f"refused: {ROWS} exists; rows are never regenerated")
    run, base = results.load(RUN), results.load(BASE)
    mv = moved(run, base)
    if mv:
        sys.exit(f"KILL 2: {len(mv)} of {len(run['rows'])} verdicts moved against lane 04 load 0: {mv}; no settle table")
    import mlx.core as mx
    from mlx_lm import load
    recs = L.load_jsonl_gz(TOKENS)
    model, tok = load(resolve_model(MODEL)[0])
    base_swap = swap_used_mb()
    stop = threading.Event()
    threading.Thread(target=watchdog, args=(base_swap, stop), daemon=True).start()
    rows, peak, t0 = [], 0.0, time.perf_counter()
    calls = {(r["exam"], r["case"], i): c for r in run["rows"] for i, c in enumerate(r["calls"])}
    try:
        for n, rec in enumerate(recs):
            c = calls[(rec["exam"], rec["case"], rec["call"])]
            ch, pieces, cc, rc = L.channels(tok, rec["prompt"], rec["gen"], rec["finish_reason"])
            if (cc, rc) != (c["content_chars"], c["reasoning_chars"]):
                sys.exit(f"{rec['exam']}/{rec['case']} call {rec['call']}: channel chars {cc}/{rc} != "
                         f"results {c['content_chars']}/{c['reasoning_chars']}")
            mx.reset_peak_memory()
            toks = L.lens_pass(model, rec["prompt"], rec["gen"])
            peak = max(peak, mx.get_peak_memory() / 1e9)
            for k, (t, g) in enumerate(zip(toks, rec["gen"])):
                rows.append({"exam": rec["exam"], "case": rec["case"], "call": rec["call"], "k": k, "seq_pos": t["seq_pos"],
                             "ch": ch[k], "id": g, "piece": pieces[k], "tf": t["tf_top1"], "margin": t["margin"],
                             "match": t["match"], "cf": t["cos_final"], "cp": t["cos_prev"],
                             "depth": L.settle_depth(t["match"]), "first": L.first_agree(t["match"])})
            print(f"[{n + 1}/{len(recs)}] {rec['exam']}/{rec['case']} call {rec['call']}: {len(toks)} tokens, "
                  f"{time.perf_counter() - t0:.0f}s, peak {peak:.2f} GB", file=sys.stderr, flush=True)
    finally:
        stop.set()
    L.dump_jsonl_gz(ROWS, rows)
    print(f"rows: {len(rows)} -> {ROWS}; lens wall {time.perf_counter() - t0:.0f}s; peak {peak:.2f} GB", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
