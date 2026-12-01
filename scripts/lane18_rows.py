"""Lane 18 (early-exit-settle): re-derive every posted number from the committed rows and results files. The lane's check.

  python3 scripts/lane18_rows.py            # re-derive, compare with docs/probes/early-exit-settle/posted.json; exit 1 on drift
  python3 scripts/lane18_rows.py --write    # first write of posted.json (refuses if it exists)

Stdlib only; no model. Inputs: docs/probes/early-exit-settle/{rows,tokens}.jsonl.gz, results/early-exit-settle.json, lane 04's
results/quant-gemma-4-e2b-it-8bit.json. Also re-checks each row's stored depth / first against its match bits, and the rows
against the tokens file (same ids, same count per call). Definitions: predictions/early-exit-settle.md (stub + 1 Dec notes).
"""
import gzip
import json
import statistics
import sys
from pathlib import Path

D = Path("docs/probes/early-exit-settle")
ROWS, TOKENS, POSTED = D / "rows.jsonl.gz", D / "tokens.jsonl.gz", D / "posted.json"
RUN, BASE = Path("results/early-exit-settle.json"), Path("results/quant-gemma-4-e2b-it-8bit.json")
N, LAST = 35, 34
CK = list(range(3, N, 4))             # 3, 7, ..., 31
LIVE = [l for l in CK if l >= 11]     # TIDE min_layers = 8
NEAR_TIE = 0.375
THR = 0.98


def jl(path):
    with gzip.open(path, "rt") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def depth(m):
    if not (m >> LAST) & 1:
        return N
    l = LAST
    while l > 0 and (m >> (l - 1)) & 1:
        l -= 1
    return l


def first(m):
    return next((l for l in range(N) if (m >> l) & 1), N)


def fire(cos, layers):
    for k, l in enumerate(CK):
        if l in layers and cos[k] is not None and cos[k] > THR:
            return l
    return None


def json_punct(piece):
    s = "".join(piece.split())
    return all(ch in '{}[]:,"' for ch in s)


def r4(x):
    return None if x is None else round(x, 4)


def med(xs):
    return statistics.median(xs) if xs else None


def pool_stats(rs):
    n = len(rs)
    if not n:
        return {"n": 0}
    d = [r["depth"] for r in rs]
    f = [r["first"] for r in rs]
    hist = [0] * (N + 1)
    for x in d:
        hist[x] += 1
    hist_first = [0] * (N + 1)
    for x in f:
        hist_first[x] += 1
    out = {"n": n,
           "median_depth": med(d), "median_first": med(f),
           "oracle_saving_depth": r4(sum(LAST - x for x in d) / N / n),
           "oracle_saving_first": r4(sum(LAST - x for x in f) / N / n),
           "share_depth_ge14": r4(sum(x >= 14 for x in d) / n), "share_depth_ge15": r4(sum(x >= 15 for x in d) / n),
           "share_first_ge14": r4(sum(x >= 14 for x in f) / n),
           "share_depth_eq34": r4(sum(x == 34 for x in d) / n),
           "hist_depth": hist, "hist_first": hist_first,
           "near_tie_share": r4(sum(r["margin"] <= NEAR_TIE for r in rs) / n),
           "median_depth_margin_gt_near_tie": med([r["depth"] for r in rs if r["margin"] > NEAR_TIE])}
    mm = [r for r in rs if r["tf"] != r["id"]]
    out.update({"ref_mismatch": len(mm), "ref_mismatch_share": r4(len(mm) / n),
                "ref_mismatch_max_margin": r4(max((r["margin"] for r in mm), default=None)) if mm else None,
                "ref_mismatch_margin_ge_0_5": sum(r["margin"] >= 0.5 for r in mm),
                "ref_mismatch_margin_gt_near_tie": sum(r["margin"] > NEAR_TIE for r in mm),
                "cos_final_median_by_checkpoint": {str(l): r4(med([r["cf"][k] for r in rs])) for k, l in enumerate(CK)},
                "cos_final_max_by_checkpoint": {str(l): r4(max(r["cf"][k] for r in rs)) for k, l in enumerate(CK)},
                "median_margin": r4(med([r["margin"] for r in rs])),
                "ref_mismatch_seq_lt512": sum(r["seq_pos"] < 512 for r in mm),
                "ref_mismatch_seq_ge512": sum(r["seq_pos"] >= 512 for r in mm),
                "positions_seq_lt512": sum(r["seq_pos"] < 512 for r in rs)})
    for name, key, layers in (("label", "cf", CK), ("label_live", "cf", LIVE), ("calm", "cp", CK), ("calm_live", "cp", LIVE)):
        fl = [(r, fire(r[key], layers)) for r in rs]
        fired = [(r, l) for r, l in fl if l is not None]
        before31 = [(r, l) for r, l in fired if l < 31]
        mis = [(r, l) for r, l in fired if not (r["match"] >> l) & 1]
        mis_b31 = [(r, l) for r, l in before31 if not (r["match"] >> l) & 1]
        out[name] = {"fires": len(fired), "fires_share": r4(len(fired) / n),
                     "fires_before31": len(before31), "fires_before31_share": r4(len(before31) / n),
                     "misfire": len(mis), "misfire_share_of_tokens": r4(len(mis) / n),
                     "misfire_share_of_firings": r4(len(mis) / len(fired)) if fired else None,
                     "misfire_before31": len(mis_b31),
                     "misfire_before31_share_of_those": r4(len(mis_b31) / len(before31)) if before31 else None,
                     "layer_saving": r4(sum(LAST - l for _, l in fired) / N / n),
                     "fire_layers": {str(l): sum(1 for _, x in fired if x == l) for l in CK}}
    return out


def derive():
    rows, toks = jl(ROWS), jl(TOKENS)
    run, base = json.loads(RUN.read_text()), json.loads(BASE.read_text())
    errs = []
    # rows against tokens and their own bits
    by_call = {}
    for r in rows:
        by_call.setdefault((r["exam"], r["case"], r["call"]), []).append(r)
        if r["depth"] != depth(r["match"]) or r["first"] != first(r["match"]):
            errs.append(f"stored depth/first != match bits: {r['exam']}/{r['case']} k={r['k']}")
    for t in toks:
        rr = by_call.get((t["exam"], t["case"], t["call"]), [])
        if [r["id"] for r in sorted(rr, key=lambda r: r["k"])] != t["gen"]:
            errs.append(f"rows ids != tokens ids: {t['exam']}/{t['case']} call {t['call']}")
    if len(by_call) != len(toks):
        errs.append(f"rows cover {len(by_call)} calls, tokens {len(toks)}")
    # load (1) against lane 04 load 0
    b0 = {(r["exam"], r["case"]): r for r in base["rows"] if r["load"] == 0}
    moved = sorted(f"{r['exam']}/{r['case']}" for r in run["rows"] if r["passed"] != b0[(r["exam"], r["case"])]["passed"])
    same_tok = sum([c["gen_tokens"] for c in r["calls"]] == [c["gen_tokens"] for c in b0[(r["exam"], r["case"])]["calls"]]
                   for r in run["rows"])
    agg = run["aggregates"]
    load = {"cases": len(run["rows"]), "verdicts_moved_vs_lane04": len(moved), "moved_ids": moved,
            "per_call_gen_tokens_identical_cases": same_tok,
            "heldout_pass": agg["heldout_majority_pass"], "heldout_n": agg["heldout_n"],
            "calls": sum(len(r["calls"]) for r in run["rows"]),
            "gen_tokens_total": sum(c["gen_tokens"] for r in run["rows"] for c in r["calls"]),
            "peak_memory_gb_max": agg["peak_memory_gb_max"], "gen_tps": r4(agg["gen_tps"])}
    ta = [r for r in rows if r["ch"] in ("thinking", "answer")]
    pools = {"all": rows, "thinking_answer": ta,
             "thinking": [r for r in rows if r["ch"] == "thinking"], "answer": [r for r in rows if r["ch"] == "answer"],
             "marker": [r for r in rows if r["ch"] == "marker"], "end": [r for r in rows if r["ch"] == "end"],
             "json_punct": [r for r in ta if json_punct(r["piece"])],
             "answer_json_punct": [r for r in rows if r["ch"] == "answer" and json_punct(r["piece"])],
             "answer_content": [r for r in rows if r["ch"] == "answer" and not json_punct(r["piece"])]}
    stats = {k: pool_stats(v) for k, v in pools.items()}
    jp = pools["json_punct"]
    stats["json_punct"]["share_depth_le20"] = r4(sum(r["depth"] <= 20 for r in jp) / len(jp)) if jp else None
    a, t, al = stats["answer"], stats["thinking_answer"], stats["all"]
    bands = {
        "median_depth_answer_27_33": 27 <= a["median_depth"] <= 33,
        "median_depth_thinking_24_32": 24 <= stats["thinking"]["median_depth"] <= 32,
        "json_punct_le20_ge_0_60": stats["json_punct"]["share_depth_le20"] >= 0.60,
        "oracle_saving_all_12_30": 0.12 <= al["oracle_saving_depth"] <= 0.30,
        "oracle_saving_answer_5_20": 0.05 <= a["oracle_saving_depth"] <= 0.20,
        "share_ge15_all_ge_0_85": al["share_depth_ge15"] >= 0.85,
        "label_fires_before31_all_0_20": al["label"]["fires_before31_share"] <= 0.20,
        "label_misfire_among_before31_0_05": (al["label"]["misfire_before31_share_of_those"] or 0) <= 0.05,
        "ref_mismatch_0_3pct": al["ref_mismatch_share"] <= 0.03,
        "ref_mismatch_all_margin_lt_0_5": al["ref_mismatch_margin_ge_0_5"] == 0,
    }
    decider = {
        "clause1_saving_ta_ge_25pct": t["oracle_saving_depth"] >= 0.25,
        "clause2_ta_ge15_ge_90pct_as_written": t["share_depth_ge15"] >= 0.90,
        "clause2_ta_ge14_ge_90pct_as_amended": t["share_depth_ge14"] >= 0.90,
        "clause3_label_live_misfire_lt_1pct_of_answer": a["label_live"]["misfire_share_of_tokens"] < 0.01,
        "close_saving_ta_lt_10pct": t["oracle_saving_depth"] < 0.10,
    }
    decider["queue_as_written"] = (decider["clause1_saving_ta_ge_25pct"] and decider["clause2_ta_ge15_ge_90pct_as_written"]
                                   and decider["clause3_label_live_misfire_lt_1pct_of_answer"])
    decider["queue_as_amended"] = (decider["clause1_saving_ta_ge_25pct"] and decider["clause2_ta_ge14_ge_90pct_as_amended"]
                                   and decider["clause3_label_live_misfire_lt_1pct_of_answer"])
    return {"load": load, "stats": stats, "bands": bands, "decider": decider}, errs


def main(argv):
    got, errs = derive()
    if "--write" in argv:
        if POSTED.exists():
            sys.exit(f"refused: {POSTED} exists")
        POSTED.write_text(json.dumps(got, indent=1) + "\n")
        print(f"wrote {POSTED}")
    posted = json.loads(POSTED.read_text())
    if posted != got:
        def walk(a, b, p=""):
            if isinstance(a, dict) and isinstance(b, dict):
                for k in sorted(set(a) | set(b)):
                    yield from walk(a.get(k), b.get(k), f"{p}.{k}")
            elif a != b:
                yield f"{p}: posted {a!r}, rows derive {b!r}"
        errs += list(walk(posted, got))
    s = got["stats"]
    print(f"load: {json.dumps(got['load'])}")
    for k in ("all", "thinking_answer", "thinking", "answer", "answer_content", "answer_json_punct", "json_punct", "marker", "end"):
        x = s[k]
        if not x["n"]:
            continue
        print(f"{k:18s} n={x['n']:6d} depth med {x['median_depth']} first med {x['median_first']} "
              f"saving depth {x['oracle_saving_depth']} first {x['oracle_saving_first']} ge14 {x['share_depth_ge14']} "
              f"ge15 {x['share_depth_ge15']} =34 {x['share_depth_eq34']} near-tie {x['near_tie_share']} "
              f"refmm {x['ref_mismatch']} label(live) fires {x['label_live']['fires_share']} mis/tok "
              f"{x['label_live']['misfire_share_of_tokens']} calm(live) fires {x['calm_live']['fires_share']} mis/tok "
              f"{x['calm_live']['misfire_share_of_tokens']}")
    print("bands:", json.dumps(got["bands"]))
    print("decider:", json.dumps(got["decider"]))
    if errs:
        print(f"DRIFT ({len(errs)}):")
        for e in errs[:40]:
            print("  " + e)
        return 1
    print("check: ok, every posted number re-derives from the rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
