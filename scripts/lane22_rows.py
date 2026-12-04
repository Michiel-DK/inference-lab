"""Lane 22 (vllm-metal): every posted number, re-derived from committed files (stdlib only, no server, no model).

  python3 scripts/lane22_rows.py            # writes docs/probes/vllm-metal/summary.json and prints it
  python3 scripts/lane22_rows.py --check    # re-derives; exit 1 if any POSTED value differs, or the files drift

Inputs: results/vllm-metal-s1-<m>.json (vLLM server, concurrency 1), results/vllm-metal-c-<m>.json (plain mlx-lm in
the lane venv), load 0 of results/dense-gemma-4-e2b-it-4bit.json (lane 02, the lab env), the gate files, and
docs/probes/vllm-metal/{load.jsonl, prompt-ids.json}.

Definitions (fixed in predictions/vllm-metal.md before the run):
- round throughput = completion tokens of the round's 20 requests / the round's wall (first send to last response);
  level throughput = median of the level's 3 rounds; ratios are level over level;
- p50 / p95 = nearest rank over the level's 60 counted requests (p95 = the 57th of 60 sorted values);
- "single-stream rate" = sum of gen_tokens / sum of call wall_s over every call of the arm (both arms, same quantity);
- bytes under load = requests whose answer hash (after the thinking split) differs from the same case's c=1 round 0;
  raw = the same over the whole streamed text (thought included).
"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = "gemma-4-e2b-it-4bit"
S1, CTL, BASE = f"vllm-metal-s1-{M}", f"vllm-metal-c-{M}", f"dense-{M}"
GATES = (f"vllm-metal-gate-s1-{M}", f"vllm-metal-gate-c-{M}")
PROBE = ROOT / "docs/probes/vllm-metal"
OUT = PROBE / "summary.json"

# Posted in LESSONS.md / SHOWCASE.md / the report, filled after the run from this script's own output; --check
# re-derives each. Floats are compared at the precision written here (round(x, n) with n = digits after the point).
POSTED = {
    "prompt_ids_identical": "83/83",
    "gate.passed_both": True,
    "s1_vs_c.cases": 83, "s1_vs_c.identical": 79, "s1_vs_c.moved": 4,
    "s1_vs_c.fail_to_pass": 3, "s1_vs_c.pass_to_fail": 1,
    "s1_vs_c.moved_ids": ["call-fields/longcall-quiet-train-1", "call-fields/pricing-objection-heldout-short",
                          "call-fields/support-long-train", "recap/two-urgent-among-noise"],
    "all_pass.s1": 39, "all_pass.c": 37, "error_bucket_rows.s1": 0, "error_bucket_rows.c": 0,
    "c_vs_lane02.moved": 3,
    "heldout_total.s1": 23, "heldout_total.c": 23, "heldout_total.lane02_load0": 23,
    "heldout.s1.email-triage": 14, "heldout.s1.call-fields": 6, "heldout.s1.recap": 3,
    "heldout.c.email-triage": 14, "heldout.c.call-fields": 7, "heldout.c.recap": 2,
    "first_call_prompt_tokens_same_s1_c": 83, "first_call_gen_tokens_same_s1_c": 11,
    "rate_e2e_s1": 42.6, "rate_e2e_c": 70.2, "rate_s1_over_c": 0.61,
    "gen_tps_c_mlx": 75.9, "peak_gb_c_mlx": 3.67,
    "s1_server_peak_group_rss_mb": 5008.4, "s1_server_swap_growth_mb": 63.3,
    "kill2_fired": True, "decider_flip1": False, "decider_flip2": True,
    "load.L.levels.1.throughput": 53.2, "load.L.levels.2.throughput": 76.5,
    "load.L.levels.4.throughput": 98.0, "load.L.levels.8.throughput": 92.2,
    "load.L.levels.1.e2e_p50": 5.44, "load.L.levels.1.e2e_p95": 6.98,
    "load.L.levels.2.e2e_p50": 7.18, "load.L.levels.2.e2e_p95": 10.25,
    "load.L.levels.4.e2e_p50": 11.17, "load.L.levels.4.e2e_p95": 15.24,
    "load.L.levels.8.e2e_p50": 22.23, "load.L.levels.8.e2e_p95": 28.78,
    "load.L.levels.1.ttft_p95": 0.22, "load.L.levels.8.ttft_p95": 1.05,
    "load.L.levels.4.bytes_differ_from_c1_round0": 7, "load.L.levels.4.raw_differ_from_c1_round0": 41,
    "load.L.c2_over_c1": 1.44, "load.L.c4_over_c1": 1.84, "load.L.c8_over_c4": 0.94, "load.L.p95_c4_over_c1": 2.18,
    "load.L.server_peak_group_rss_mb": 4698.5, "load.L.server_swap_growth_mb": 0.0,
    "load.L-mlx.levels.1.throughput": 56.3, "load.L-mlx.levels.2.throughput": 70.1,
    "load.L-mlx.levels.4.throughput": 84.7, "load.L-mlx.levels.8.throughput": 91.6,
    "load.L-mlx.levels.1.e2e_p50": 4.82, "load.L-mlx.levels.1.e2e_p95": 6.87,
    "load.L-mlx.levels.2.e2e_p50": 7.17, "load.L-mlx.levels.2.e2e_p95": 11.01,
    "load.L-mlx.levels.4.e2e_p50": 12.95, "load.L-mlx.levels.4.e2e_p95": 17.14,
    "load.L-mlx.levels.8.e2e_p50": 23.93, "load.L-mlx.levels.8.e2e_p95": 30.06,
    "load.L-mlx.levels.4.bytes_differ_from_c1_round0": 7, "load.L-mlx.levels.4.raw_differ_from_c1_round0": 43,
    "load.L-mlx.c4_over_c1": 1.505, "load.L-mlx.c8_over_c4": 1.08, "load.L-mlx.p95_c4_over_c1": 2.5,
    "load.L-mlx.server_peak_group_rss_mb": 3318.2, "load.L-mlx.levels.8.connect_retries": 0,
    "load.L_over_Lmlx_c4": 1.16, "load.L_over_Lmlx_c1": 0.95,
    "load.L-mlx.server_swap_growth_mb": 0.0, "load.L-mlx.levels.1.ttft_p95": 0.5,
    "model_b_gate.swap_growth_mb": 2756.6, "model_b_gate.kv_probe_refused": True, "model_b_gate.results_file": False,
}


def res(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def by_case(d, load=0):
    return {(r["exam"], r["case"]): r for r in d["rows"] if r.get("load", 0) == load}


def rate(rows):
    calls = [c for r in rows.values() for c in r["calls"]]
    return sum(c["gen_tokens"] for c in calls) / sum(c["wall_s"] for c in calls)


def heldout(rows):
    out = {}
    for (e, _), r in rows.items():
        if r["split"] == "heldout":
            out[e] = out.get(e, 0) + bool(r["passed"])
    return out


def nearest_rank(xs, p):
    s = sorted(xs)
    return s[max(1, math.ceil(p / 100 * len(s))) - 1]


def verdict_diff(a, b):
    assert set(a) == set(b), sorted(set(a) ^ set(b))
    moved = sorted(f"{e}/{c}" for (e, c) in a if a[(e, c)]["passed"] != b[(e, c)]["passed"])
    up = sum(1 for k in a if not a[k]["passed"] and b[k]["passed"])
    return {"cases": len(a), "identical": len(a) - len(moved), "moved": len(moved), "moved_ids": moved,
            "fail_to_pass": up, "pass_to_fail": len(moved) - up}


def first_call_same(a, b, key):
    return sum(1 for k in a if a[k]["calls"] and b[k]["calls"] and a[k]["calls"][0][key] == b[k]["calls"][0][key])


def load_table():
    p = PROBE / "load.jsonl"
    if not p.exists():
        return None
    lines = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    meta = {x["_meta"]["arm"]: x["_meta"] for x in lines if "_meta" in x}
    rounds = [x["_round"] for x in lines if "_round" in x]
    rows = [x for x in lines if "arm" in x and "_meta" not in x]
    table = {}
    for arm in sorted(meta):
        ar = [r for r in rows if r["arm"] == arm and r["round"] >= 0]
        ref = {r["case"]: r["content_sha256"] for r in ar if r["level"] == 1 and r["round"] == 0}
        ref_raw = {r["case"]: r["raw_sha256"] for r in ar if r["level"] == 1 and r["round"] == 0}
        t = {"server_peak_group_rss_mb": meta[arm]["server"]["peak_group_rss_mb"],
             "server_swap_growth_mb": meta[arm]["server"]["swap_growth_mb"], "levels": {}}
        for c in meta[arm]["levels"]:
            lr = [r for r in ar if r["level"] == c]
            thr = []
            for rd in sorted({r["round"] for r in lr}):
                rr = [r for r in lr if r["round"] == rd]
                wall = [x for x in rounds if x["arm"] == arm and x["level"] == c and x["round"] == rd][0]["wall_s"]
                thr.append(sum(r["completion_tokens"] for r in rr) / wall)
            e2e = [r["e2e_s"] for r in lr]
            ttft = [r["ttft_s"] for r in lr]
            t["levels"][str(c)] = {
                "n": len(lr), "throughput_rounds": thr, "throughput": statistics.median(thr),
                "e2e_p50": nearest_rank(e2e, 50), "e2e_p95": nearest_rank(e2e, 95),
                "ttft_p50": nearest_rank(ttft, 50), "ttft_p95": nearest_rank(ttft, 95),
                "completion_tokens": sum(r["completion_tokens"] for r in lr),
                "bytes_differ_from_c1_round0": sum(1 for r in lr if r["content_sha256"] != ref[r["case"]]),
                "raw_differ_from_c1_round0": sum(1 for r in lr if r["raw_sha256"] != ref_raw[r["case"]]),
                "cases_answer_differs": sorted({r["case"] for r in lr if r["content_sha256"] != ref[r["case"]]}),
                "connect_retries": sum(r.get("connect_retries", 0) for r in lr),
                "finish_length": sum(1 for r in lr if r["finish_reason"] == "length")}
        L = t["levels"]
        t["c2_over_c1"] = L["2"]["throughput"] / L["1"]["throughput"]
        t["c4_over_c1"] = L["4"]["throughput"] / L["1"]["throughput"]
        t["c8_over_c1"] = L["8"]["throughput"] / L["1"]["throughput"]
        t["c8_over_c4"] = L["8"]["throughput"] / L["4"]["throughput"]
        t["p95_c4_over_c1"] = L["4"]["e2e_p95"] / L["1"]["e2e_p95"]
        table[arm] = t
    if "L" in table and "L-mlx" in table:
        table["L_over_Lmlx_c4"] = table["L"]["levels"]["4"]["throughput"] / table["L-mlx"]["levels"]["4"]["throughput"]
        table["L_over_Lmlx_c1"] = table["L"]["levels"]["1"]["throughput"] / table["L-mlx"]["levels"]["1"]["throughput"]
    return table


def derive():
    out = {}
    pid = json.loads((PROBE / "prompt-ids.json").read_text())
    out["prompt_ids_identical"] = f"{pid['summary']['identical']}/{pid['summary']['requests']}"
    g_s1, g_c = (by_case(res(n)) for n in GATES)
    k = ("email-triage", "client-quote-request")
    out["gate"] = {"s1": {x: g_s1[k]["calls"][0][x] for x in ("prompt_tokens", "gen_tokens", "content_chars")},
                   "c": {x: g_c[k]["calls"][0][x] for x in ("prompt_tokens", "gen_tokens", "content_chars")},
                   "passed_both": g_s1[k]["passed"] and g_c[k]["passed"],
                   "s1_server_swap_growth_mb": res(GATES[0])["model"]["server"]["swap_growth_mb"],
                   "s1_server_peak_group_rss_mb": res(GATES[0])["model"]["server"]["peak_group_rss_mb"]}
    have = all((ROOT / "results" / f"{n}.json").exists() for n in (S1, CTL))
    if have:
        ds, dc, db = res(S1), res(CTL), res(BASE)
        s, c, b = by_case(ds), by_case(dc), by_case(db)
        out["s1_vs_c"] = verdict_diff(c, s)
        out["c_vs_lane02"] = verdict_diff(b, c)
        out["s1_vs_lane02"] = verdict_diff(b, s)
        out["heldout"] = {"s1": heldout(s), "c": heldout(c), "lane02_load0": heldout(b)}
        out["heldout_total"] = {k2: sum(v.values()) for k2, v in out["heldout"].items()}
        out["all_pass"] = {"s1": sum(bool(r["passed"]) for r in s.values()),
                           "c": sum(bool(r["passed"]) for r in c.values())}
        out["error_bucket_rows"] = {"s1": sum("wilco_error" in r for r in s.values()),
                                    "c": sum("wilco_error" in r for r in c.values())}
        out["first_call_prompt_tokens_same_s1_c"] = first_call_same(s, c, "prompt_tokens")
        out["first_call_gen_tokens_same_s1_c"] = first_call_same(s, c, "gen_tokens")
        out["first_call_gen_tokens_same_c_lane02"] = first_call_same(c, b, "gen_tokens")
        out["first_call_gen_tokens_same_s1_lane02"] = first_call_same(s, b, "gen_tokens")
        out["rate_e2e_s1"] = rate(s)
        out["rate_e2e_c"] = rate(c)
        out["rate_s1_over_c"] = out["rate_e2e_s1"] / out["rate_e2e_c"]
        out["gen_tps_c_mlx"] = dc["aggregates"]["gen_tps"]
        out["peak_gb_c_mlx"] = dc["aggregates"]["peak_memory_gb_max"]
        out["s1_server_peak_group_rss_mb"] = ds["model"]["server"]["peak_group_rss_mb"]
        out["s1_server_swap_growth_mb"] = ds["model"]["server"]["swap_growth_mb"]
        out["wall_s_total"] = {"s1": ds["aggregates"]["wall_s_total"], "c": dc["aggregates"]["wall_s_total"]}
        out["kill2_fired"] = out["s1_vs_c"]["moved"] > 3
    gb = (PROBE / "gate-model-b.txt").read_text()
    used = [float(x) for x in re.findall(r"used = ([\d.]+)M", gb)]
    out["model_b_gate"] = {"swap_before_mb": used[0], "swap_after_mb": used[1],
                           "swap_growth_mb": round(used[1] - used[0], 2),
                           "kv_probe_refused": "ValueError: KV commit probe" in gb,
                           "results_file": (ROOT / "results" / "vllm-metal-s1-gemma-4-e4b-it-8bit.json").exists()}
    lt = load_table()
    if lt is not None:
        out["load"] = lt
    if have and lt is not None and "L" in lt:
        out["decider_flip1"] = (lt["L"]["c4_over_c1"] >= 2.0 and lt["L"]["p95_c4_over_c1"] < 2.0
                                and out["s1_vs_c"]["moved"] <= 3)
    if have:
        out["decider_flip2"] = out["gate"]["passed_both"] and ds["aggregates"]["n_cases"] == 83
    return out


def flat(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{pre}{k}.")
        else:
            yield f"{pre}{k}", v


def compare(posted, got):
    fg = dict(flat(got))
    bad = []
    for k, v in posted.items():
        if k not in fg:
            bad.append(f"{k}: posted, not derivable")
            continue
        g = fg[k]
        if isinstance(v, float):
            digits = len(repr(v).split(".")[1]) if "." in repr(v) else 0
            if round(g, digits) != v:
                bad.append(f"{k}: posted {v}, derives {round(g, digits)}")
        elif g != v:
            bad.append(f"{k}: posted {v!r}, derives {g!r}")
    return bad


# Numbers in the LESSONS row's result column that are structure, not results: the exit code 0, the 83 cases, the
# concurrency levels 1 2 4 8, the 60 requests per level, lane 02, the 1 GiB pool.
ALLOW = {"0", "1", "2", "4", "8", "60", "83", "02"}
NUM = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])")


def fmt(v):
    return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)


def row_problems(posted):
    """Every number in the result column of the vllm-metal LESSONS row is a posted value (or structure), and every
    posted number and case id appears in it. Backticked spans (names, paths, ids) are not read as numbers."""
    rows = [x for x in (ROOT / "LESSONS.md").read_text().splitlines() if x.startswith("| vllm-metal-s1-")]
    if len(rows) != 1:
        return [f"expected one vllm-metal row in LESSONS.md, found {len(rows)}"]
    col = rows[0].split(" | ")[2]
    bare = re.sub(r"`[^`]*`", " ", col)
    nums = {fmt(v) for v in posted.values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    bad = [f"row number {n} is not a posted value" for n in NUM.findall(bare) if n not in nums | ALLOW]
    found = set(NUM.findall(bare))
    bad += [f"posted {k} = {fmt(v)} not in the row" for k, v in posted.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and fmt(v) not in found]
    bad += [f"moved case {i} not in the row" for i in posted.get("s1_vs_c.moved_ids", []) if f"`{i}`" not in col]
    return bad


def main():
    got = derive()
    if "--check" in sys.argv:
        bad = compare(POSTED, got) + row_problems(POSTED)
        if OUT.exists() and json.loads(OUT.read_text()) != json.loads(json.dumps(got)):
            bad.append(f"{OUT.name} differs from what the committed files derive")
        if bad:
            print("MISMATCH:\n  " + "\n  ".join(bad))
            return 1
        print(f"ok: {len(POSTED)} posted values re-derived; every number in the LESSONS row's result column is one "
              f"of them; {OUT.relative_to(ROOT)} matches")
        return 0
    OUT.write_text(json.dumps(got, indent=1) + "\n")
    print(json.dumps(got, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
