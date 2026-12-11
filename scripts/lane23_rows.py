"""Lane 23 (ngram-spec): every posted number, re-derived from committed files (stdlib only, no server, no model).

  python3 scripts/lane23_rows.py            # writes docs/probes/ngram-spec/summary.json and prints it
  python3 scripts/lane23_rows.py --check    # re-derives; exit 1 if any POSTED value differs, or the files drift

Inputs: results/ngram-spec-{n,n5}-<m>.json (this lane), results/vllm-metal-s1-<m>.json (lane 22's S1: the same server,
speculation off: the baseline), the gate file, and docs/probes/ngram-spec/bracket.jsonl (b0 before N, b1 after the last
arm; 6 train cases, speculation off).

Definitions (fixed in predictions/ngram-spec.md and lane 22's, before the run):
- rate = sum of gen_tokens / sum of call wall_s over the calls considered (lane 22's "single-stream rate": end to end,
  prefill and HTTP included); per exam = the same over that exam's calls; ratio = arm rate / S1 rate on the same cases;
- verdict diff = cases whose pass/fail differs between two sittings (case ids listed);
- bytes = per-call content_sha256 (the answer after the lab's thinking split) equal, all calls of a case equal;
- acceptance = vllm:spec_decode_num_accepted_tokens_total / vllm:spec_decode_num_draft_tokens_total from the server's
  /metrics just before it stopped; mean acceptance length = 1 + accepted / drafts (tokens per verify step);
- kills and the decider as the prediction states them.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from lane22_rows import by_case, heldout, rate, verdict_diff  # noqa: E402

M = "gemma-4-e2b-it-4bit"
S1 = f"vllm-metal-s1-{M}"
ARMS = {"n": f"ngram-spec-n-{M}", "n5": f"ngram-spec-n5-{M}"}
GATE = f"ngram-spec-gate-n-{M}"
PROBE = ROOT / "docs/probes/ngram-spec"
OUT = PROBE / "summary.json"
EXAMS = ("call-fields", "email-triage", "recap")

# Posted in LESSONS.md / SHOWCASE.md / the report, filled after the run from this script's own output; --check
# re-derives each. Floats are compared at the precision written here.
POSTED = {
    "s1.rate": 42.57,
    "n.rate": 39.97,
    "n.ratio": 0.939,
    "n.per_exam.call-fields.ratio": 0.964,
    "n.per_exam.email-triage.ratio": 0.969,
    "n.per_exam.recap.ratio": 0.886,
    "n.vs_s1.moved": 0,
    "n.per_exam.call-fields.moved": 0,
    "n.per_exam.email-triage.moved": 0,
    "n.per_exam.recap.moved": 0,
    "n.vs_s1.moved_ids": [],
    "n.bytes_same_s1": 83,
    "n.all_pass": 39,
    "n.heldout_total": 23,
    "n.gen_tokens": 62852,
    "n.error_bucket_rows": 0,
    "n.acceptance.acceptance_rate": 0.503,
    "n.acceptance.accepted_tokens": 16525,
    "n.acceptance.draft_tokens": 32850,
    "n.acceptance.mean_acceptance_length": 2.51,
    "n.server.peak_group_rss_mb": 4846.4,
    "n.rss_over_s1": 0.968,
    "gate.passed": True,
    "bracket.b0.ratio_s1": 0.962,
    "bracket.b1.ratio_s1": 0.972,
    "bracket.bs.ratio_s1": 0.859,
    "bracket.b1_vs_b0.rate_ratio": 1.01,
    "bracket.b1_vs_b0.moved": 0,
    "bracket.n_on_bracket.over_b0": 0.991,
    "bracket.n_on_bracket.over_bs": 1.11,
    "kill2_fired": False,
    "kill3_fired": True,
    "decider_flip": False,
}


def res(name):
    p = ROOT / "results" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def exam_rate(rows, exam):
    return rate({k: r for k, r in rows.items() if k[0] == exam})


def bytes_same(a, b):
    """Cases whose every call's answer hash is equal (same number of calls)."""
    n = 0
    for k in a:
        ca, cb = a[k]["calls"], b[k]["calls"]
        n += len(ca) == len(cb) and all(x["content_sha256"] == y["content_sha256"] for x, y in zip(ca, cb))
    return n


def first_call_same(a, b, key):
    return sum(1 for k in a if a[k]["calls"] and b[k]["calls"] and a[k]["calls"][0][key] == b[k]["calls"][0][key])


def error_rows(rows):
    return sum(1 for r in rows.values() if "wilco_error" in r)


def acceptance(d):
    return d["model"].get("spec_acceptance")


def arm_block(d, base):
    a = by_case(d)
    s = {k: base[k] for k in a}
    vd = verdict_diff(s, a)
    out = {
        "cases": len(a),
        "vs_s1": {k: vd[k] for k in ("identical", "moved", "moved_ids", "fail_to_pass", "pass_to_fail")},
        "all_pass": sum(r["passed"] for r in a.values()), "all_pass_s1": sum(r["passed"] for r in s.values()),
        "heldout": heldout(a), "heldout_total": sum(heldout(a).values()),
        "error_bucket_rows": error_rows(a),
        "first_call_prompt_tokens_same_s1": first_call_same(a, s, "prompt_tokens"),
        "bytes_same_s1": bytes_same(s, a),
        "rate": round(rate(a), 4), "rate_s1": round(rate(s), 4), "ratio": round(rate(a) / rate(s), 4),
        "per_exam": {}, "server": d["model"]["server"],
        "rss_over_s1": None, "acceptance": acceptance(d),
        "gen_tokens": sum(c["gen_tokens"] for r in a.values() for c in r["calls"]),
        "gen_tokens_s1": sum(c["gen_tokens"] for r in s.values() for c in r["calls"]),
        "wall_min": round(sum(r["wall_s"] for r in a.values()) / 60, 2),
    }
    for e in EXAMS:
        ae = {k: r for k, r in a.items() if k[0] == e}
        se = {k: s[k] for k in ae}
        ev = verdict_diff(se, ae)
        out["per_exam"][e] = {"cases": len(ae), "rate": round(rate(ae), 4), "rate_s1": round(rate(se), 4),
                              "ratio": round(rate(ae) / rate(se), 4), "moved": ev["moved"]}
    return out


def bracket():
    p = PROBE / "bracket.jsonl"
    if not p.exists():
        return None
    lines = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    phases = {}
    for x in lines:
        if "_meta" in x:
            phases.setdefault(x["_meta"]["phase"], {})["meta"] = x["_meta"]
        else:
            phases.setdefault(x["phase"], {}).setdefault("rows", {})[(x["exam"], x["case"])] = x
    s1 = by_case(res(S1))
    out = {}
    for ph, v in sorted(phases.items()):
        rows = v["rows"]
        s = {k: s1[k] for k in rows}
        out[ph] = {"cases": len(rows), "passed": sum(r["passed"] for r in rows.values()),
                   "moved_vs_s1": verdict_diff(s, rows)["moved"], "bytes_same_s1": bytes_same(s, rows),
                   "rate": round(rate(rows), 4), "rate_s1_same_cases": round(rate(s), 4),
                   "ratio_s1": round(rate(rows) / rate(s), 4),
                   "server_peak_group_rss_mb": v["meta"]["server"]["peak_group_rss_mb"],
                   "swap_growth_mb": v["meta"]["server"]["swap_growth_mb"]}
    # POST-HOC (not pre-registered, added 10 Dec after N): N on the bracket's 6 cases against the same-day controls,
    # and against bs (the same server with speculation off and --no-async-scheduling, the scheduling N is forced onto)
    nd = res(ARMS["n"])
    if nd:
        nb = {k: v for k, v in by_case(nd).items() if k in phases.get("b0", {}).get("rows", {})}
        if nb:
            out["n_on_bracket"] = {"cases": len(nb), "rate": round(rate(nb), 4)}
            for ph in ("b0", "b1", "bs"):
                if ph in phases:
                    out["n_on_bracket"][f"over_{ph}"] = round(rate(nb) / rate(phases[ph]["rows"]), 4)
    if "b0" in phases and "b1" in phases:
        a, b = phases["b0"]["rows"], phases["b1"]["rows"]
        out["b1_vs_b0"] = {"moved": verdict_diff(a, b)["moved"], "bytes_same": bytes_same(a, b),
                           "rate_ratio": round(rate(b) / rate(a), 4)}
    return out


def derive():
    base = by_case(res(S1))
    got = {"s1": {"rate": round(rate(base), 4), "server": res(S1)["model"]["server"]}}
    g = res(GATE)
    if g:
        gr = by_case(g)
        k = next(iter(gr))
        got["gate"] = {"case": "/".join(k), "passed": gr[k]["passed"], "passed_s1": base[k]["passed"],
                       "bytes_same_s1": bytes_same({k: base[k]}, gr), "acceptance": acceptance(g),
                       "server": g["model"]["server"]}
    for arm, name in ARMS.items():
        d = res(name)
        if d:
            got[arm] = arm_block(d, base)
            got[arm]["rss_over_s1"] = round(got[arm]["server"]["peak_group_rss_mb"]
                                            / got["s1"]["server"]["peak_group_rss_mb"], 4)
    if "n" in got and "n5" in got:
        got["n5_over_n"] = round(got["n5"]["rate"] / got["n"]["rate"], 4)
    got["bracket"] = bracket()
    if "n" in got:
        n = got["n"]
        ratios = [n["per_exam"][e]["ratio"] for e in EXAMS]
        got["kill2_fired"] = n["vs_s1"]["moved"] > 3
        got["kill3_fired"] = all(r < 1.0 for r in ratios)
        got["decider_flip"] = sum(r >= 1.2 for r in ratios) >= 2 and n["vs_s1"]["moved"] <= 3
        got["decider_stays"] = got["kill3_fired"] or got["kill2_fired"]
    return got


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def compare(posted, got):
    fg = flat(got)
    bad = []
    for k, v in posted.items():
        if k not in fg:
            bad.append(f"{k}: posted, not derivable")
            continue
        g = fg[k]
        if isinstance(v, float):
            digits = len(repr(v).split(".")[1]) if "." in repr(v) else 0
            if g is None or round(g, digits) != v:
                bad.append(f"{k}: posted {v}, derives {g if g is None else round(g, digits)}")
        elif g != v:
            bad.append(f"{k}: posted {v!r}, derives {g!r}")
    return bad


# Numbers in the LESSONS row's result column that are structure, not results (exit code 0, 83 cases, 6 bracket cases,
# k = 3 and 5, prompt-lookup 2 to 4, the 3 exams, lane 22's number, operator thresholds).
ALLOW = {"0", "1", "2", "3", "4", "5", "6", "83", "22", "23"}
NUM = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])")


def fmt(v):
    return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)


def row_problems(posted):
    """Every number in the result column of the ngram-spec LESSONS row is a posted value (or structure), and every
    posted number appears in it. Backticked spans (names, paths, ids) are not read as numbers."""
    rows = [x for x in (ROOT / "LESSONS.md").read_text().splitlines() if x.startswith("| ngram-spec-")]
    if len(rows) != 1:
        return [f"expected one ngram-spec row in LESSONS.md, found {len(rows)}"]
    col = rows[0].split(" | ")[2]
    bare = re.sub(r"`[^`]*`", " ", col)
    nums = {fmt(v) for v in posted.values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    bad = [f"row number {n} is not a posted value" for n in NUM.findall(bare) if n not in nums | ALLOW]
    found = set(NUM.findall(bare))
    bad += [f"posted {k} = {fmt(v)} not in the row" for k, v in posted.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and fmt(v) not in found]
    for k, v in posted.items():
        if k.endswith("moved_ids"):
            bad += [f"moved case {i} not in the row" for i in v if f"`{i}`" not in col]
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
