"""Lane 18 gate (`early-exit-settle-gate-*`), before any full arm. One process, one load of the 8-bit e2b.

  HF_HUB_OFFLINE=1 LAB_WILCO_DIR=<pin clone> python scripts/lane18_gate.py

Sits two cases through wilco's run_exam with the lab's MeteredMLX and the token tap: the lab's fixed smoke train case
(email-triage/client-quote-request, lab/cases.py SMOKE) and the LONGEST of the 83 by prompt + output tokens in lane 04's load 0
(call-fields/longcall-support-heldout-2, 9,701). Each verdict and per-call token count is compared with lane 04's load 0. Then:
 (a) train case: last-layer logits at every generated position, stock model vs wrapped model: mx.array_equal;
 (b) train case: layer 34's lens (embed.as_linear(norm(h_34))) equals the model's own logits before softcap (as_linear of the
     language model's normed output), and softcap(lens_34) equals the stock logits;
 (c) longest case: the full lens pass (scripts/lane18_common.lens_pass), peak memory (mx.get_peak_memory) under 9 GB, swap growth.
Also, on both cases, reference mismatches (teacher-forced top-1 != generated id), split at sequence position < 512 / >= 512,
as an alignment check. Writes docs/probes/early-exit-settle/gate.json. Exit 1 if a gate fails."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane18_common as L  # noqa: E402
from lab import cases as C, results  # noqa: E402
from lab.run import import_wilco_runner, resolve_model  # noqa: E402

MODEL = "mlx-community/gemma-4-e2b-it-8bit"
BASE = "results/quant-gemma-4-e2b-it-8bit.json"
TRAIN = ("email-triage", C.SMOKE["cases"][0])
OUT = Path("docs/probes/early-exit-settle/gate.json")


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", out).group(1))


def longest_case(base):
    r0 = [r for r in base["rows"] if r["load"] == 0]
    r = max(r0, key=lambda r: max(c["prompt_tokens"] + c["gen_tokens"] for c in r["calls"]))
    return (r["exam"], r["case"]), max(c["prompt_tokens"] + c["gen_tokens"] for c in r["calls"])


def main():
    if C.verify_pin():
        sys.exit(f"refused: wilco pin: {C.verify_pin()}")
    import mlx.core as mx
    from lab.metering import MeteredMLX
    from mlx_lm.models.gemma4_text import logit_softcap
    base = results.load(BASE)
    b0 = {(r["exam"], r["case"]): r for r in base["rows"] if r["load"] == 0}
    longest, longest_n = longest_case(base)
    swap0 = swap_used_mb()
    tap = L.install_tap()
    runner, router = import_wilco_runner()
    adapter = MeteredMLX(resolve_model(MODEL)[0], empty_answer_exc=router.TerminationError)
    real = runner.adapter_for
    runner.adapter_for = lambda *a, **k: adapter
    sat = {}
    try:
        for exam, cid in (TRAIN, longest):
            doc = json.loads(C.cases_path(exam).read_text())
            case = next(c for c in doc["cases"] if c["id"] == cid)
            n0, r0 = len(adapter.calls), len(tap.records)
            res = runner.run_exam(runner.load_agent(exam), {**doc, "cases": [case]}, provider="mlx", model=MODEL)
            calls, recs = adapter.calls[n0:], tap.records[r0:]
            ref = b0[(exam, cid)]
            sat[(exam, cid)] = {"passed": bool(res["cases"][0]["passed"]), "lane04_passed": ref["passed"],
                                "gen_tokens": [c["gen_tokens"] for c in calls],
                                "lane04_gen_tokens": [c["gen_tokens"] for c in ref["calls"]],
                                "tap_gen": [len(r["gen"]) for r in recs], "recs": recs, "calls": calls}
    finally:
        runner.adapter_for = real
    model, tok = adapter.model, adapter.tokenizer
    report = {"model": MODEL, "snapshot": resolve_model(MODEL)[1], "mlx": mx.__version__, "swap_start_mb": swap0, "cases": {}}
    for k, s in sat.items():
        report["cases"]["/".join(k)] = {x: s[x] for x in ("passed", "lane04_passed", "gen_tokens", "lane04_gen_tokens",
                                                          "tap_gen")}
        chk = []
        for r, c in zip(s["recs"], s["calls"]):
            ch, _, cc, rc = L.channels(tok, r["prompt"], r["gen"], r["finish_reason"])
            chk.append({"content_chars": [cc, c["content_chars"]], "reasoning_chars": [rc, c["reasoning_chars"]],
                        "n": {x: ch.count(x) for x in ("thinking", "answer", "marker", "end")}})
        report["cases"]["/".join(k)]["channels"] = chk

    # ---- (a) and (b) on the train case's first call
    rec = sat[TRAIN]["recs"][0]
    seq = rec["prompt"] + rec["gen"]
    P = len(rec["prompt"])
    wanted = list(range(P - 1, len(seq) - 1))
    lm = getattr(model, "language_model", model)
    inner = lm.model

    def outer_logits(chunk, cache, sel, start):
        out = model(chunk, cache=cache)
        if sel is None:
            mx.eval(out)
            return None
        z = out[0, mx.array(sel)]
        mx.eval(z)
        return z

    stock = [r for _, _, r in L.forward_chunks(model, seq, wanted, outer_logits) if r is not None]
    recd = L.Recorder(model)
    recd.install()
    wrapped, lens_ok, pre_ok = [], True, True
    try:
        def wrapped_call(chunk, cache, sel, start):
            recd.sel = mx.array(sel) if sel else None
            recd.h = {}
            out = model(chunk, cache=cache)
            if sel is None:
                mx.eval(out)
                return None
            z = out[0, mx.array(sel)]
            # the model's own logits before softcap: as_linear of the language model's normed output, same positions
            mx.eval(z)
            h34 = recd.h[L.LAST][0]
            lens34 = inner.embed_tokens.as_linear(inner.norm(h34))
            capped = logit_softcap(lm.final_logit_softcapping, lens34)
            mx.eval(lens34, capped)
            return z, lens34, capped

        got = [r for _, _, r in L.forward_chunks(model, seq, wanted, wrapped_call) if r is not None]
    finally:
        recd.remove()
    # pre-softcap logits of the stock model: inner forward (no wrapper), head applied
    def inner_logits(chunk, cache, sel, start):
        h = inner(chunk, cache=cache)
        if sel is None:
            mx.eval(h)
            return None
        z = inner.embed_tokens.as_linear(h[0, mx.array(sel)])
        mx.eval(z)
        return z

    pre = [r for _, _, r in L.forward_chunks(model, seq, wanted, inner_logits) if r is not None]
    gate_a = all(bool(mx.array_equal(s, g[0])) for s, g in zip(stock, got)) and len(stock) == len(got) > 0
    gate_b1 = all(bool(mx.array_equal(p, g[1])) for p, g in zip(pre, got))
    gate_b2 = all(bool(mx.array_equal(s, g[2])) for s, g in zip(stock, got))
    report["gate_a_wrapped_equals_stock"] = gate_a
    report["gate_b_lens34_equals_pre_softcap"] = gate_b1
    report["gate_b_softcap_lens34_equals_stock"] = gate_b2
    report["gate_ab_positions"] = len(wanted)
    del stock, got, pre
    mx.clear_cache()

    # ---- alignment on the train case + (c) on the longest: the real lens pass, timed, peak memory
    for k in (TRAIN, longest):
        rows = []
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        for r in sat[k]["recs"]:
            toks = L.lens_pass(model, r["prompt"], r["gen"])
            for t, g in zip(toks, r["gen"]):
                rows.append((t["seq_pos"], t["tf_top1"] == g, t["margin"]))
        dt = time.perf_counter() - t0
        e = report["cases"]["/".join(k)]
        e["lens_wall_s"] = round(dt, 2)
        e["lens_peak_gb"] = round(mx.get_peak_memory() / 1e9, 3)
        e["prompt_plus_output_tokens"] = [len(r["prompt"]) + len(r["gen"]) for r in sat[k]["recs"]]
        e["positions"] = len(rows)
        e["ref_mismatch"] = sum(1 for _, ok, _ in rows if not ok)
        e["ref_mismatch_lt512"] = sum(1 for p, ok, _ in rows if not ok and p < 512)
        e["ref_mismatch_ge512"] = sum(1 for p, ok, _ in rows if not ok and p >= 512)
        e["ref_mismatch_margins"] = [m for _, ok, m in rows if not ok]
    report["swap_end_mb"] = swap_used_mb()
    report["swap_growth_mb"] = round(report["swap_end_mb"] - swap0, 1)
    report["longest_case"] = "/".join(longest)
    report["longest_lane04_tokens"] = longest_n
    lc = report["cases"]["/".join(longest)]
    report["gate_c_peak_under_9gb"] = lc["lens_peak_gb"] < 9.0
    report["gate_c_swap_under_2gb"] = report["swap_growth_mb"] < 2048
    report["verdicts_match_lane04"] = all(s["passed"] == s["lane04_passed"] for s in sat.values())
    report["gen_tokens_match_lane04"] = all(s["gen_tokens"] == s["lane04_gen_tokens"] == s["tap_gen"] for s in sat.values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=1))
    for k, v in report["cases"].items():
        print(k, {x: y for x, y in v.items() if x != "ref_mismatch_margins"})
    keys = ["gate_a_wrapped_equals_stock", "gate_b_lens34_equals_pre_softcap", "gate_b_softcap_lens34_equals_stock",
            "gate_c_peak_under_9gb", "gate_c_swap_under_2gb"]
    bad = [k for k in keys if not report[k]]
    print("GATE: " + ("pass" if not bad else "FAIL " + ", ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
