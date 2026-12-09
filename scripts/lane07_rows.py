"""Lane 07 (rented box): every posted number, re-derived from committed files (stdlib only, no Modal, no model).

  python3 scripts/lane07_rows.py            # writes docs/probes/rented-box/summary.json and prints it
  python3 scripts/lane07_rows.py --check    # re-derives; exit 1 if a POSTED value differs or summary.json drifts

Inputs: results/rented-box-{fp8,bf16}.json (vLLM on one Modal L4, concurrency 1), load 0 of
results/champion-e4b-8bit.json (the laptop row), docs/probes/rented-box/{probe-*.json, bytes-per-token.json,
cold.jsonl, prompt-ids-*.json, bracket.jsonl, load.jsonl, ledger.jsonl, billing-*.txt, ecb-usd-eur.csv}.

Definitions (fixed in predictions/rented-box.md, amendment of 8 Dec, before the run):
- p95 per task = nearest rank over one sitting's 83 case walls (the 79th of 83); the case wall is wilco's whole case
  (every call, the re-ask included), client clock, network included;
- cost per 1,000 cases = the container's rate ($/h, the day's `modal billing rates`) x mean case wall x 1000 / 3600;
  EUR at the ECB reference rate of the day;
- "same verdicts" = at most 3 of 83 moved against the laptop row (lane 22's bound);
- bracket decode tok/s = (completion tokens - 1) / (e2e - time to first content chunk), median of 6;
  a candidate's gap smaller than the spread of the two control medians is `no difference shown`;
- ceiling = measured copy bandwidth (median, GB/s) / counted bytes per decode token;
- load round throughput = completion tokens of the round's 8 requests / round wall; a level = median of its 6 rounds;
  cost per 1,000 email-triage cases at a level = rate x (median round wall / 8) x 1000 / 3600.
"""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "docs/probes/rented-box"
OUT = PROBE / "summary.json"
LAPTOP = "champion-e4b-8bit"
ARMS = ("fp8", "bf16")
SAME_BOUND = 3

POSTED = {   # filled after the run from this script's own output; --check re-derives each
    "rate_usd_h": 1.0572, "usd_per_eur": 1.0846, "bandwidth_gbps_median": 233.2, "bandwidth_probes": 11,
    "ceiling_tps_fp8": 43.2, "ceiling_tps_bf16": 24.8,
    "laptop.heldout_total": 41, "laptop.p95": 56.73, "laptop.mean": 22.882,
    "fp8.heldout.email-triage": 16, "fp8.heldout.call-fields": 9, "fp8.heldout.recap": 11, "fp8.heldout_total": 36,
    "fp8.error_rows": 0, "fp8.p50": 12.93, "fp8.p95": 39.23, "fp8.mean": 15.243, "fp8.p95_over_laptop": 0.692,
    "fp8.e2e_gen_tps": 36.51, "fp8.usd_per_1000": 4.48, "fp8.eur_per_1000": 4.13,
    "fp8.vs_laptop.moved": 7, "fp8.vs_laptop.fail_to_pass": 1, "fp8.vs_laptop.pass_to_fail": 6,
    "fp8.first_call_prompt_tokens_same": 83, "fp8.decider.flips": False,
    "bf16.heldout.email-triage": 16, "bf16.heldout.call-fields": 14, "bf16.heldout.recap": 12, "bf16.heldout_total": 42,
    "bf16.error_rows": 0, "bf16.p50": 19.02, "bf16.p95": 59.53, "bf16.mean": 23.076, "bf16.p95_over_laptop": 1.049,
    "bf16.e2e_gen_tps": 24.61, "bf16.usd_per_1000": 6.78, "bf16.eur_per_1000": 6.25,
    "bf16.vs_laptop.moved": 7, "bf16.vs_laptop.fail_to_pass": 4, "bf16.vs_laptop.pass_to_fail": 3,
    "bf16.first_call_prompt_tokens_same": 83, "bf16.decider.flips": False,
    "fp8_vs_bf16.moved": 6, "fp8_vs_bf16.fail_to_pass": 6,
    "bracket.fp8.ctrl1.decode_tps_median": 37.83, "bracket.bf16.cand.decode_tps_median": 25.33,
    "bracket.fp8.ctrl2.decode_tps_median": 37.99, "bracket_verdict.ctrl_spread": 0.16,
    "bracket_verdict.bf16_over_fp8": 0.668, "bracket_verdict.difference_shown": True,
    "share_of_ceiling.fp8.ctrl1": 0.876, "share_of_ceiling.fp8.ctrl2": 0.879, "share_of_ceiling.bf16.cand": 1.021,
    "load.phase0_c1.throughput": 35.2, "load.phase1_c2.throughput": 69.0, "load.phase2_c4.throughput": 110.3,
    "load.phase3_c8.throughput": 212.1, "load.phase4_c1.throughput": 35.4,
    "load.phase0_c1.e2e_p95": 10.8, "load.phase3_c8.e2e_p95": 10.4, "load.phase4_c1.e2e_p95": 10.78,
    "load.phase0_c1.usd_per_1000": 2.499, "load.phase2_c4.usd_per_1000": 0.724, "load.phase3_c8.usd_per_1000": 0.381,
    "load.phase1_c2.answers_differ_from_c1_round0": 5, "load.phase2_c4.answers_differ_from_c1_round0": 2,
    "load.phase3_c8.answers_differ_from_c1_round0": 0,
    "load_c8_over_c1": 6.01, "load_c1_ctrl_spread": 0.2,
    "load_eur_per_1000.phase2_c4": 0.67, "load_eur_per_1000.phase3_c8": 0.35,
    "rtt_min_s": 0.41, "rtt_max_s": 0.6, "bytes_per_token_gb.bf16": 9.4, "bytes_per_token_gb.fp8": 5.4,
    "starts.total": 11, "starts.served": 4, "starts.failed": 3, "starts.respawn": 4,
    "laptop.heldout.email-triage": 16, "laptop.heldout.call-fields": 13, "laptop.heldout.recap": 12,
    "laptop.p50": 18.11, "laptop.e2e_gen_tps": 25.2, "laptop.mlx_gen_tps": 29.3,
    "billing.metered_first": 2.46, "billing.metered_last": 2.38, "billing.billed_last": 0.0,
    "billing.report_sum": 2.37, "ledger_tally_usd": 2.655,
}
COLD = [275.2, 148.0, 179.6]          # posted cold starts, compared as a list


def res(name):
    p = ROOT / "results" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def by_case(d, load=0):
    return {(r["exam"], r["case"]): r for r in d["rows"] if r.get("load", 0) == load}


def nearest_rank(xs, p):
    s = sorted(xs)
    return s[max(1, math.ceil(p / 100 * len(s))) - 1]


def rate_usd_h():
    t = (PROBE / "billing-rates-2026-12-08.txt").read_text()
    g = lambda pat: float(re.search(pat, t).group(1))
    return g(r"Nvidia L4:\s+\$([\d.]+)") + 4 * g(r"CPU:\s+\$([\d.]+)") + 16 * g(r"\n\s+Memory:\s+\$([\d.]+)")


def usd_per_eur():
    rows = list(csv.DictReader((PROBE / "ecb-usd-eur.csv").open()))
    return float(rows[-1]["OBS_VALUE"]), rows[-1]["TIME_PERIOD"]


def heldout(rows):
    out = {}
    for (e, _), r in rows.items():
        if r["split"] == "heldout":
            out[e] = out.get(e, 0) + bool(r["passed"])
    return out


def verdict_diff(a, b):
    assert set(a) == set(b), sorted(set(a) ^ set(b))
    moved = sorted(f"{e}/{c}" for (e, c) in a if a[(e, c)]["passed"] != b[(e, c)]["passed"])
    up = sum(1 for k in a if not a[k]["passed"] and b[k]["passed"])
    return {"cases": len(a), "moved": len(moved), "moved_ids": moved, "fail_to_pass": up,
            "pass_to_fail": len(moved) - up}


def walls(rows):
    w = [r["wall_s"] for r in rows.values()]
    return {"p50": round(nearest_rank(w, 50), 2), "p95": round(nearest_rank(w, 95), 2),
            "mean": round(statistics.fmean(w), 3), "total_min": round(sum(w) / 60, 2)}


def e2e_rate(rows):
    calls = [c for r in rows.values() for c in r["calls"]]
    return sum(c["gen_tokens"] for c in calls) / sum(c["wall_s"] for c in calls)


def jl(name):
    p = PROBE / name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def probes():
    out = {}
    for p in sorted(PROBE.glob("probe-*.json")):
        d = json.loads(p.read_text())
        out.setdefault(d["arm"], []).append(d["median_gbps"])
    return out


def bracket():
    rows = jl("bracket.jsonl")
    tags = {}
    for r in rows:
        tags.setdefault(f"{r['arm']}.{r['tag']}", []).append(r)
    out = {}
    for k, rs in tags.items():
        out[k] = {"n": len(rs), "decode_tps_median": round(statistics.median(x["decode_tps"] for x in rs), 2),
                  "e2e_median_s": round(statistics.median(x["e2e_s"] for x in rs), 2),
                  "ttft_median_s": round(statistics.median(x["ttft_s"] for x in rs), 3),
                  "completion_tokens": sorted({x["completion_tokens"] for x in rs}),
                  "content_hashes": len({x["content_sha256"] for x in rs})}
    return out


def load_table(rate):
    rows = jl("load.jsonl")
    rounds = [r["_round"] for r in rows if "_round" in r]
    reqs = [r for r in rows if "phase" in r]
    out = {}
    ref = {r["case"]: r["content_sha256"] for r in reqs if r["phase"] == 0 and r["round"] == 0}
    for ph in sorted({r["phase"] for r in rounds}):
        rr = [r for r in rounds if r["phase"] == ph]
        q = [r for r in reqs if r["phase"] == ph]
        lvl = rr[0]["level"]
        tp = statistics.median(r["tokens"] / r["wall_s"] for r in rr)
        wall = statistics.median(r["wall_s"] for r in rr)
        out[f"phase{ph}_c{lvl}"] = {
            "level": lvl, "rounds": len(rr), "throughput": round(tp, 1),
            "e2e_p50": round(nearest_rank([x["e2e_s"] for x in q], 50), 2),
            "e2e_p95": round(nearest_rank([x["e2e_s"] for x in q], 95), 2),
            "usd_per_1000": round(rate * wall / len(q) * len(rr) * 1000 / 3600, 3),
            "answers_differ_from_c1_round0": sum(1 for x in q if x["content_sha256"] != ref[x["case"]]),
            "requests": len(q)}
    return out


def derive():
    rate = rate_usd_h()
    usd_eur, eur_day = usd_per_eur()
    lap = by_case(res(LAPTOP))
    bpt = json.loads((PROBE / "bytes-per-token.json").read_text())
    bw = probes()
    bw_all = [x for v in bw.values() for x in v]
    bw_med = statistics.median(bw_all)
    got = {"rate_usd_h": round(rate, 4), "usd_per_eur": usd_eur, "eur_rate_day": eur_day,
           "bandwidth_gbps_median": round(bw_med, 1), "bandwidth_probes": len(bw_all),
           "laptop": {"heldout": heldout(lap), "heldout_total": sum(heldout(lap).values()),
                      "all_pass": sum(r["passed"] for r in lap.values()), **walls(lap)}}
    for arm in ARMS:
        bytes_tok = bpt[f"{arm}_gb"]
        got[f"ceiling_tps_{arm}"] = round(bw_med / bytes_tok, 1)
        d = res(f"rented-box-{arm}")
        if not d:
            continue
        rows = by_case(d)
        w = walls(rows)
        usd = rate * w["mean"] * 1000 / 3600
        vd = verdict_diff(lap, rows)
        ho = heldout(rows)
        got[arm] = {
            "cases": len(rows), "heldout": ho, "heldout_total": sum(ho.values()),
            "all_pass": sum(r["passed"] for r in rows.values()),
            "error_rows": sum(1 for r in rows.values() if "wilco_error" in r),
            "redirected_calls": sum(1 for r in rows.values() for c in r["calls"] if c.get("http_status")),
            **w, "p95_over_laptop": round(w["p95"] / got["laptop"]["p95"], 3),
            "e2e_gen_tps": round(e2e_rate(rows), 2),
            "usd_per_1000": round(usd, 2), "eur_per_1000": round(usd / usd_eur, 2),
            "vs_laptop": vd, "same_verdicts": vd["moved"] <= SAME_BOUND,
            "first_call_prompt_tokens_same": sum(1 for k in rows if rows[k]["calls"] and lap[k]["calls"]
                                                 and rows[k]["calls"][0]["prompt_tokens"]
                                                 == lap[k]["calls"][0]["prompt_tokens"]),
            "decider": {"same_verdicts": vd["moved"] <= SAME_BOUND,
                        "p95_at_most_half": w["p95"] <= got["laptop"]["p95"] / 2,
                        "under_1_eur": usd / usd_eur < 1.0}}
        got[arm]["decider"]["flips"] = all(got[arm]["decider"].values())
    if "fp8" in got and "bf16" in got:
        got["fp8_vs_bf16"] = verdict_diff(by_case(res("rented-box-fp8")), by_case(res("rented-box-bf16")))
    b = bracket()
    if b:
        got["bracket"] = b
        c = [b[k]["decode_tps_median"] for k in ("fp8.ctrl1", "fp8.ctrl2") if k in b]
        if len(c) == 2 and "bf16.cand" in b:
            spread = abs(c[0] - c[1]); gap = abs(b["bf16.cand"]["decode_tps_median"] - statistics.fmean(c))
            got["bracket_verdict"] = {"ctrl_spread": round(spread, 2), "cand_gap": round(gap, 2),
                                      "bf16_over_fp8": round(b["bf16.cand"]["decode_tps_median"] / statistics.fmean(c), 3),
                                      "difference_shown": gap > spread}
        for k, v in b.items():
            arm = k.split(".")[0]
            got[f"share_of_ceiling.{k}"] = round(v["decode_tps_median"] / got[f"ceiling_tps_{arm}"], 3)
    lt = load_table(rate)
    if lt:
        got["load"] = lt
        got["load_c8_over_c1"] = round(lt["phase3_c8"]["throughput"] / statistics.fmean(
            [lt["phase0_c1"]["throughput"], lt["phase4_c1"]["throughput"]]), 2)
        got["load_c1_ctrl_spread"] = round(abs(lt["phase0_c1"]["throughput"] - lt["phase4_c1"]["throughput"]), 1)
        for k in ("phase2_c4", "phase3_c8"):
            got[f"load_eur_per_1000.{k}"] = round(lt[k]["usd_per_1000"] / usd_eur, 2)
    cold = jl("cold.jsonl")
    got["cold_start_s"] = [c["cold_start_s"] for c in cold]
    got["rtt_median_s"] = [c["rtt_median_s"] for c in cold]
    got["rtt_min_s"], got["rtt_max_s"] = round(min(got["rtt_median_s"]), 2), round(max(got["rtt_median_s"]), 2)
    got["bytes_per_token_gb"] = {"bf16": round(bpt["bf16_gb"], 2), "fp8": round(bpt["fp8_gb"], 2)}
    st = json.loads((PROBE / "starts.json").read_text())["starts"]
    probe_utc = sorted(json.loads(p.read_text())["utc"] for p in PROBE.glob("probe-*.json"))
    assert sorted(x["probe_utc"] for x in st) == probe_utc, "starts.json does not list every probe file"
    got["starts"] = {"total": len(st), **{o: sum(1 for x in st if x["outcome"] == o)
                                          for o in ("served", "failed", "respawn")}}
    lapd = res(LAPTOP)
    got["laptop"]["e2e_gen_tps"] = round(e2e_rate(lap), 2)
    got["laptop"]["mlx_gen_tps"] = round(lapd["aggregates"]["gen_tps"], 1)
    t = (PROBE / "billing-after.txt").read_text()
    met = re.findall(r"Metered Cost:\s+([\d.]+)", t); billed = re.findall(r"Billed Cost:\s+\$([\d.]+)", t)
    rep = json.loads(t[t.index("[", t.index("--json, ")):])
    got["billing"] = {"metered_first": float(met[0]), "metered_last": float(met[-1]), "billed_last": float(billed[-1]),
                      "report_sum": round(sum(float(r["cost"]) for r in rep), 2),
                      "report_l4": round(sum(float(r["cost"]) for r in rep if r["resource"] == "L4"), 2)}
    got["ledger_tally_usd"] = round(ledger_tally(rate), 3)
    return got


def ledger_tally(rate):
    secs, open_at = 0.0, None
    for r in jl("ledger.jsonl"):
        if r.get("event") == "up" and open_at is None:
            open_at = r["epoch"]
        elif r.get("event") == "down" and open_at is not None:
            secs += r["epoch"] - open_at; open_at = None
    assert open_at is None, "ledger has an open session"
    return secs / 3600 * rate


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
            bad.append(f"{k}: posted, not derivable"); continue
        g = fg[k]
        if isinstance(v, float):
            digits = len(repr(v).split(".")[1]) if "." in repr(v) else 0
            if round(g, digits) != v:
                bad.append(f"{k}: posted {v}, derives {round(g, digits)}")
        elif g != v:
            bad.append(f"{k}: posted {v!r}, derives {g!r}")
    return bad


def showcase_problems(posted):
    """Every posted number appears, as written, in SHOWCASE.md's lane 07 section (between its heading and the next)."""
    t = (ROOT / "SHOWCASE.md").read_text()
    i = t.find("## Lane 07 rented-box")
    if i < 0:
        return ["no '## Lane 07 rented-box' section in SHOWCASE.md"]
    j = t.find("\n## ", i + 5)
    sec = t[i:j if j > 0 else None]
    return [f"posted {k} = {v} not in the SHOWCASE section" for k, v in posted.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and str(v) not in sec]


# Numbers in the post that are structure, not results (dates, sizes of the setup, counts fixed before the run, versions,
# thresholds copied from the brief or the prediction). Everything else must be a posted value.
ALLOW = {"0", "1", "2", "3", "4", "5", "6", "8", "07", "16", "19", "20", "22", "24", "30", "48", "55", "83", "1,000",
         "2026", "0.34.0", "1.0", "1.8", "3.0", "4.00", "12", "2147483648", "120", "0.40", "0.6", "0.34"}
NUM = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])")


def section(text, start, stop):
    i = text.find(start)
    if i < 0:
        return None
    j = text.find(stop, i + len(start))
    return text[i:j if j > 0 else None]


def reverse_problems(posted):
    """Every number written in the SHOWCASE section and in the LESSONS result column is a posted value or structure.
    Backticked spans (names, paths, ids, commits) and the prediction's own ranges in the LESSONS prediction column are
    not read."""
    vals = set()
    for v in list(posted.values()) + COLD:
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            vals |= {str(v), f"{v:,}", f"{v:.2f}", f"{v:.1f}"} if isinstance(v, float) else {str(v), f"{v:,}"}
    bad = []
    sec = section((ROOT / "SHOWCASE.md").read_text(), "## Lane 07 rented-box", "\n## ")
    rows = [x for x in (ROOT / "LESSONS.md").read_text().splitlines() if x.startswith("| rented-box-fp8")]
    if sec is None or len(rows) != 1:
        return ["the SHOWCASE section or the one LESSONS row is missing"]
    for where, txt in (("SHOWCASE", sec), ("LESSONS result", rows[0].split(" | ")[2])):
        bare = re.sub(r"`[^`]*`", " ", txt)
        bare = re.sub(r"\d{1,2} (?:Nov|Dec) 20\d\d|\d{1,2} (?:Nov|Dec)|\d\d:\d\d", " ", bare)   # dates, clock times
        for n in NUM.findall(bare):
            if n not in vals and n not in ALLOW:
                bad.append(f"{where}: number {n} is not a posted value")
    return sorted(set(bad))


def main():
    got = derive()
    if "--check" in sys.argv:
        bad = compare(POSTED, got) + showcase_problems(POSTED) + reverse_problems(POSTED)
        if got["cold_start_s"] != COLD:
            bad.append(f"cold starts: posted {COLD}, derive {got['cold_start_s']}")
        if not OUT.exists() or json.loads(OUT.read_text()) != json.loads(json.dumps(got)):
            bad.append(f"{OUT.name} differs from what the committed files derive")
        if bad:
            print("MISMATCH:\n  " + "\n  ".join(bad)); return 1
        print(f"ok: {len(POSTED)} posted values re-derived; {OUT.relative_to(ROOT)} matches")
        return 0
    OUT.write_text(json.dumps(got, indent=1) + "\n")
    print(json.dumps(got, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
