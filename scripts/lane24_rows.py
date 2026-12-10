"""Lane 24 (divergence-vs-exam): every posted number, re-derived from the committed rows and results files. Stdlib only, no model.

  python3 scripts/lane24_rows.py            # writes docs/probes/divergence-vs-exam/posted.json
  python3 scripts/lane24_rows.py --check    # re-derives everything; exit 1 if any value differs from posted.json, or if an
                                            # invariant below fails

Inputs: docs/probes/divergence-vs-exam/{ref-bf16,forced-8bit,forced-4bit}.jsonl.gz, gate.json, forced-*.meta.json;
results/divergence-vs-exam-ref-bf16.json (arm R, one load) and the committed load-0 verdicts of
results/quant-gemma-4-e2b-it-bf16.json, results/quant-gemma-4-e2b-it-8bit.json, results/dense-gemma-4-e2b-it-4bit.json.

Names (predictions/divergence-vs-exam.md). At a generated position (every position R generated, the final eos included):
- *divergence* = KL(reference ‖ scored) in nats over the reference's top 16 ids, both renormalised over those 16;
- *rejection* = the scored pack's argmax (its greedy choice at that position) is not the reference's token.
Three comparisons, all along R's path:
- `q8_vs_r`: reference R (its top 16, its generated token), scored the 8-bit forced over R's tokens;
- `q4_vs_r`: reference R, scored the 4-bit forced over R's tokens;
- `q4_vs_q8`: reference the 8-bit (its own top 16 and its argmax at that position), scored the 4-bit at the 8-bit's top 16 ids.
- *verdict differs*: the two packs' pass/fail for a case differ in the committed results, load 0 (for R: the 16-bit's
  committed file, `results/quant-gemma-4-e2b-it-bf16.json`).
Per case, score = mean divergence over all its generated positions (all calls); secondary scores: the mean over answer-channel
positions only (a case with no answer position scores 0, counted), and the count of rejections. AUC = Mann-Whitney, ties 0.5.
Bootstrap: 10,000 resamples of the 83 cases with replacement, random.Random(24); a resample with no differing case or no equal
case has no AUC and is redrawn (the number of redraws is posted); 95 % percentile interval (sorted values at 250 and 9,749).

Invariants (exit 1, and a bug, not a finding, if one fails):
- every R generated token equals R's own argmax at that position; the forced rows line up with R's (exam, case, call, n, prompt);
- a case with no rejection has no differing verdict: for `q8_vs_r` and `q4_vs_r` on every case; for `q4_vs_q8` only on cases
  where the 8-bit also has no rejection against R (elsewhere R's path is not the 8-bit's own run, so the claim does not follow).
"""
import base64
import gzip
import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBES = ROOT / "docs/probes/divergence-vs-exam"
POSTED = PROBES / "posted.json"
TOPN = 16
R_RESULTS = "results/divergence-vs-exam-ref-bf16.json"
COMMITTED = {"bf16": "results/quant-gemma-4-e2b-it-bf16.json", "8bit": "results/quant-gemma-4-e2b-it-8bit.json",
             "4bit": "results/dense-gemma-4-e2b-it-4bit.json"}
FIREWORKS_LINE = 0.007          # their words: "we generally see that KL divergence of < 0.007 results in high-quality deployments"
N_BOOT, SEED = 10_000, 24
RANGES = {                      # the prediction's numbers (predictions/divergence-vs-exam.md), for held / refuted
    "mean_div_q8_vs_r": [0.0005, 0.006], "mean_div_q4_vs_r": [0.03, 0.25], "ratio_q4_over_q8_min": 10,
    "rejection_rate_q8_vs_r": [0.005, 0.03], "rejection_rate_q4_vs_r": [0.06, 0.20],
    "zero_rejection_cases_q8_vs_r": [0, 10], "zero_rejection_cases_q4_vs_r": [0, 2],
    "auc_q4_vs_r": [0.55, 0.75], "auc_q4_vs_q8": [0.55, 0.75], "auc_q8_vs_r": [0.45, 0.70],
    "r_verdicts_equal_min": 83, "r_calls_tokens_equal_cases_min": 80}


# ---------------------------------------------------------------- reading

def load_gz(path):
    with gzip.open(path, "rt") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def unb64(fmt, s):
    raw = base64.b64decode(s)
    n = len(raw) // struct.calcsize(fmt)
    return list(struct.unpack(f"<{n}{fmt}", raw))


def to_float(bits, code):
    return struct.unpack("<f", struct.pack("<I", bits << 16 if code == "H" else bits))[0]


def floats(s, code):
    return [to_float(b, code) for b in unb64(code, s)]


def chunks16(xs):
    return [xs[k * TOPN:(k + 1) * TOPN] for k in range(len(xs) // TOPN)]


def load0(path):
    d = json.loads((ROOT / path).read_text())
    return {(r["exam"], r["case"]): r for r in d["rows"] if r["load"] == 0}, d


# ---------------------------------------------------------------- math

def kl_top(ref_lp, q_lp):
    """KL(p || q), p and q renormalised over the same 16 ids; inputs are log-probabilities."""
    ma, mb = max(ref_lp), max(q_lp)
    za = sum(math.exp(a - ma) for a in ref_lp)
    zb = sum(math.exp(b - mb) for b in q_lp)
    la = [a - ma - math.log(za) for a in ref_lp]
    lb = [b - mb - math.log(zb) for b in q_lp]
    return max(0.0, sum(math.exp(x) * (x - y) for x, y in zip(la, lb)))


def auc(scores, labels, weights=None):
    pos = [(s, w) for s, l, w in zip(scores, labels, weights or [1] * len(scores)) if l and w]
    neg = [(s, w) for s, l, w in zip(scores, labels, weights or [1] * len(scores)) if not l and w]
    wp, wn = sum(w for _, w in pos), sum(w for _, w in neg)
    if not wp or not wn:
        return None
    tot = 0.0
    for sp, a in pos:
        for sn, b in neg:
            tot += a * b * (1.0 if sp > sn else 0.5 if sp == sn else 0.0)
    return tot / (wp * wn)


def boot_auc(scores, labels, rng_seed=SEED, n=N_BOOT):
    """Percentile 95 % interval over n resamples of cases; resamples without both classes are redrawn and counted."""
    rng = random.Random(rng_seed)
    N = len(scores)
    pos = [i for i in range(N) if labels[i]]
    neg = [i for i in range(N) if not labels[i]]
    M = {i: {j: (1.0 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0.0) for j in neg} for i in pos}
    out, redraws = [], 0
    while len(out) < n:
        w = [0] * N
        for _ in range(N):
            w[rng.randrange(N)] += 1
        wp = sum(w[i] for i in pos)
        wn = sum(w[j] for j in neg)
        if not wp or not wn:
            redraws += 1
            continue
        tot = 0.0
        for i in pos:
            if w[i]:
                row = M[i]
                tot += w[i] * sum(w[j] * row[j] for j in neg if w[j])
        out.append(tot / (wp * wn))
    out.sort()
    return [rnd(out[int(0.025 * n)]), rnd(out[int(0.975 * n) - 1])], redraws


def rnd(x, d=6):
    return None if x is None else float(f"{x:.{d}g}")


# ---------------------------------------------------------------- derivation

def derive():
    problems = []
    ref = load_gz(PROBES / "ref-bf16.jsonl.gz")
    q8 = load_gz(PROBES / "forced-8bit.jsonl.gz")
    q4 = load_gz(PROBES / "forced-4bit.jsonl.gz")
    gate = json.loads((PROBES / "gate.json").read_text())
    meta = {p: json.loads((PROBES / f"forced-{p}.meta.json").read_text()) for p in ("8bit", "4bit")}
    for p, rows_name in (("8bit", "forced-8bit.jsonl.gz"), ("4bit", "forced-4bit.jsonl.gz")):
        if hashlib.sha256((PROBES / rows_name).read_bytes()).hexdigest() != meta[p]["rows_sha256"]:
            problems.append(f"{rows_name}: sha256 differs from its meta")
    V = {k: load0(v)[0] for k, v in COMMITTED.items()}
    Rres, Rdoc = load0(R_RESULTS)
    cases = sorted(V["bf16"])

    # ---- arm R against the committed 16-bit load 0 (kill 1)
    moved = [list(c) for c in cases if Rres[c]["passed"] != V["bf16"][c]["passed"]]
    tok_eq = sum(1 for c in cases if [x["gen_tokens"] for x in Rres[c]["calls"]]
                 == [x["gen_tokens"] for x in V["bf16"][c]["calls"]])
    r_heldout = sum(1 for c in cases if Rres[c]["passed"] and Rres[c]["split"] != "train")
    r_calls = [((r["exam"], r["case"]), i) for r in Rdoc["rows"] if r["load"] == 0 for i in range(len(r["calls"]))]
    if [(r["exam"], r["case"], r["call"]) for r in ref] != [(c[0], c[1], i) for c, i in r_calls]:
        problems.append("ref rows do not line up with the R results file's calls")

    # ---- per position
    per = {k: {} for k in ("q8_vs_r", "q4_vs_r", "q4_vs_q8")}       # case -> list of (div, rejected, channel)
    gen_eq_argmax, positions = 0, 0
    for r, a, b in zip(ref, q8, q4):
        key = (r["exam"], r["case"])
        for x in (a, b):
            if (x["exam"], x["case"], x["call"], x["n"], x["prompt_sha256"]) != (r["exam"], r["case"], r["call"], r["n"],
                                                                                    r["prompt_sha256"]):
                problems.append(f"forced row out of line at {key} call {r['call']}")
        n = r["n"]
        if len(r["gen"]) != n or len(r["channel"]) != n:
            problems.append(f"ref row length at {key}")
        r_lp = chunks16(floats(r["bits"], r["code"]))
        q8_at_r = chunks16(floats(a["at_ref"], a["code"]))
        q4_at_r = chunks16(floats(b["at_ref"], b["code"]))
        q8_own = chunks16(floats(a["bits"], a["code"]))
        q4_at_q8 = chunks16(floats(b["at_q8"], b["code"]))
        for k in range(n):
            positions += 1
            gen_eq_argmax += r["gen"][k] == r["argmax"][k]
            ch = r["channel"][k]
            per["q8_vs_r"].setdefault(key, []).append((kl_top(r_lp[k], q8_at_r[k]), a["argmax"][k] != r["gen"][k], ch))
            per["q4_vs_r"].setdefault(key, []).append((kl_top(r_lp[k], q4_at_r[k]), b["argmax"][k] != r["gen"][k], ch))
            per["q4_vs_q8"].setdefault(key, []).append((kl_top(q8_own[k], q4_at_q8[k]), b["argmax"][k] != a["argmax"][k],
                                                        ch))
    if gen_eq_argmax != positions:
        problems.append(f"R: {positions - gen_eq_argmax} generated tokens differ from R's own argmax")

    labels = {"q8_vs_r": ("bf16", "8bit"), "q4_vs_r": ("bf16", "4bit"), "q4_vs_q8": ("8bit", "4bit")}
    out = {"comparisons": {}}
    for comp, (pa, pb) in labels.items():
        differ = [V[pa][c]["passed"] != V[pb][c]["passed"] for c in cases]
        rows = [per[comp][c] for c in cases]
        all_div = [d for rr in rows for d, _, _ in rr]
        ans_div = [d for rr in rows for d, _, ch in rr if ch == "answer"]
        rej = [sum(1 for _, j, _ in rr if j) for rr in rows]
        score = [sum(d for d, _, _ in rr) / len(rr) for rr in rows]
        ans_rows = [[d for d, _, ch in rr if ch == "answer"] for rr in rows]
        score_ans = [sum(x) / len(x) if x else 0.0 for x in ans_rows]
        zero_rej = [c for c, k in zip(cases, rej) if k == 0]
        if comp == "q4_vs_q8":
            q8_clean = {c for c in cases if not any(j for _, j, _ in per["q8_vs_r"][c])}
            inv_cases = [c for c in zero_rej if c in q8_clean]
        else:
            inv_cases = zero_rej
        bad = [list(c) for c in inv_cases if V[pa][c]["passed"] != V[pb][c]["passed"]]
        if bad:
            problems.append(f"{comp}: cases with no rejection but a differing verdict: {bad}")
        res = {"reference": pa, "scored": pb, "positions": len(all_div), "answer_positions": len(ans_div),
               "mean_divergence": rnd(sum(all_div) / len(all_div)),
               "mean_divergence_answer": rnd(sum(ans_div) / len(ans_div)) if ans_div else None,
               "median_divergence": rnd(sorted(all_div)[len(all_div) // 2]),
               "mean_of_case_means": rnd(sum(score) / len(score)),
               "rejections": sum(rej), "rejection_rate": rnd(sum(rej) / len(all_div)),
               "zero_rejection_cases": len(zero_rej), "invariant_cases_checked": len(inv_cases),
               "cases_without_answer_positions": sum(1 for x in ans_rows if not x),
               "verdict_differs": sum(differ),
               "verdict_differs_fail_to_pass": sum(1 for c in cases if not V[pa][c]["passed"] and V[pb][c]["passed"]),
               "verdict_differs_pass_to_fail": sum(1 for c in cases if V[pa][c]["passed"] and not V[pb][c]["passed"]),
               "under_fireworks_line": (sum(all_div) / len(all_div)) < FIREWORKS_LINE}
        for name, sc in (("auc", score), ("auc_answer", score_ans), ("auc_rejections", rej)):
            a_ = auc(sc, differ)
            ci, redraws = boot_auc(sc, differ)
            res[name] = rnd(a_)
            res[name + "_ci95"] = ci
            res[name + "_redraws"] = redraws
        res["differ_cases"] = [{"case": "/".join(c), "score": rnd(s), "rejections": k,
                                "rank_of_83": 1 + sum(1 for t in score if t > s)}
                               for c, s, k, d in zip(cases, score, rej, differ) if d]
        out["comparisons"][comp] = res

    C = out["comparisons"]
    a4r, a48, a8r = C["q4_vs_r"], C["q4_vs_q8"], C["q8_vs_r"]
    out["r_arm"] = {"cases": len(cases), "verdicts_moved_vs_committed_bf16": len(moved), "moved": moved,
                    "cases_with_identical_call_gen_tokens": tok_eq, "heldout_passes": r_heldout,
                    "generated_positions": positions, "gen_equals_own_argmax": gen_eq_argmax,
                    "results_run": Rdoc["run"], "snapshot": Rdoc["model"]["snapshot"]}
    out["kill1_fired"] = len(moved) > 3
    out["gate"] = {"a_ok": gate["gate_a"]["ok"], "a_full_vectors_equal": sum(r["full_vectors_equal"] for r in gate["gate_a"]["rows"]),
                   "a_positions": sum(r["n"] for r in gate["gate_a"]["rows"]), "b_ok": gate["gate_b"]["ok"],
                   "b_peak_memory_gb": rnd(gate["gate_b"]["peak_memory_gb"], 4), "b_swap_growth_mb": gate["gate_b"]["swap_growth_mb"]}
    out["kill2_floor"] = 0.0 if gate["gate_a"]["ok"] else None
    out["kill2_fired"] = not gate["gate_a"]["ok"]
    out["kill3_fired"] = not (a4r["mean_divergence"] > a8r["mean_divergence"])
    out["ratio_q4_over_q8"] = rnd(a4r["mean_divergence"] / a8r["mean_divergence"], 4)
    out["fireworks_line"] = FIREWORKS_LINE
    out["verdicts_differ_under_line"] = {k: v["verdict_differs"] for k, v in C.items()
                                         if k != "q4_vs_q8" and v["under_fireworks_line"]}

    def strong(x):
        return x["auc"] >= 0.80 and x["auc_ci95"][0] > 0.60
    out["decider"] = {"q4_vs_r_strong": strong(a4r), "q4_vs_q8_strong": strong(a48), "q8_vs_r_above_half": a8r["auc"] > 0.5}
    out["decider"]["flips"] = all(out["decider"].values())
    out["arms"] = {p: {k: meta[p][k] for k in ("snapshot", "positions", "calls", "forced_wall_s", "load_s", "peak_memory_gb",
                                               "swap_peak_mb")} for p in meta}

    def inr(v, lo_hi):
        return lo_hi[0] <= v <= lo_hi[1]
    R_ = RANGES
    out["held"] = {
        "r_verdicts_83_of_83": len(cases) - len(moved) >= R_["r_verdicts_equal_min"],
        "r_tokens_80_of_83": tok_eq >= R_["r_calls_tokens_equal_cases_min"],
        "mean_div_q8_vs_r": inr(a8r["mean_divergence"], R_["mean_div_q8_vs_r"]),
        "mean_div_q4_vs_r": inr(a4r["mean_divergence"], R_["mean_div_q4_vs_r"]),
        "ratio_at_least_10": out["ratio_q4_over_q8"] >= R_["ratio_q4_over_q8_min"],
        "q8_under_line_q4_over": a8r["under_fireworks_line"] and not a4r["under_fireworks_line"],
        "rejection_rate_q8_vs_r": inr(a8r["rejection_rate"], R_["rejection_rate_q8_vs_r"]),
        "rejection_rate_q4_vs_r": inr(a4r["rejection_rate"], R_["rejection_rate_q4_vs_r"]),
        "zero_rejection_cases_q8_vs_r": inr(a8r["zero_rejection_cases"], R_["zero_rejection_cases_q8_vs_r"]),
        "zero_rejection_cases_q4_vs_r": inr(a4r["zero_rejection_cases"], R_["zero_rejection_cases_q4_vs_r"]),
        "auc_q4_vs_r": inr(a4r["auc"], R_["auc_q4_vs_r"]), "auc_q4_vs_q8": inr(a48["auc"], R_["auc_q4_vs_q8"]),
        "auc_q8_vs_r": inr(a8r["auc"], R_["auc_q8_vs_r"]), "decider_does_not_flip": not out["decider"]["flips"]}
    out["ranges"] = RANGES
    return out, problems


def main():
    out, problems = derive()
    text = json.dumps(out, indent=1, sort_keys=True) + "\n"
    if "--check" in sys.argv:
        if not POSTED.exists():
            print("FAIL: no posted.json")
            return 1
        old = json.loads(POSTED.read_text())
        new = json.loads(text)
        diffs = []

        def walk(a, b, path):
            if isinstance(a, dict) and isinstance(b, dict):
                for k in sorted(set(a) | set(b)):
                    walk(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}")
            elif a != b:
                diffs.append(f"{path}: posted {a!r}, re-derived {b!r}")
        walk(old, new, "")
        for d in diffs:
            print("MISMATCH", d)
        for p in problems:
            print("INVARIANT", p)
        n_leaves = text.count("\n")
        print(f"lane24_rows --check: {len(diffs)} mismatches, {len(problems)} invariant failures ({n_leaves} lines compared)")
        return 1 if (diffs or problems) else 0
    POSTED.write_text(text)
    for p in problems:
        print("INVARIANT", p)
    print(text)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
