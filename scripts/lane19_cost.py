"""Lane 19 (cost-per-correct): hosted against local per exam, with the review cost per miss at which hosted costs less in total.

No model is loaded or called. Reads committed results files and, read-only, the repo-radar price ledger. Stdlib only (plus the
lab's own stdlib `lab.results.derive`, so pass counts and costs are re-derived from the rows exactly as `lab check` does).

    python3 scripts/lane19_cost.py            # writes docs/probes/cost-per-correct/table.json and table.md
    python3 scripts/lane19_cost.py --check    # re-derives both from the committed results and the ledger rows recorded in
                                              # table.json; exit 1 on any mismatch, 2 when a pair's cases or grader differ

Definitions are the ones fixed in predictions/cost-per-correct.md (commit 1bf2048) before anything was computed:
  r*            = hosted dollars for the exam's cases / dpass (dpass > 0 only): the review cost per miss above which the hosted
                  model costs less in total (local cost left unpriced). An upper bound on the total-cost crossover.
  r*_per_correct = r* * P_local / N: the crossover on dollars per correct answer, local cost left unpriced (read section 4).
  interval      = paired percentile bootstrap over held-out cases on dpass, 10,000 resamples, random.Random(19), one stream per
                  pair in a fixed order; lower = 251st smallest, upper = 9,750th smallest; excludes zero = lower > 0 or upper < 0.
"""
import argparse
import hashlib
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lab.results import derive  # noqa: E402  (stdlib-only module of this lab)

OUT_DIR = os.path.join(ROOT, "docs", "probes", "cost-per-correct")
LEDGER = "/Users/michieldekoninck/code/Michiel-DK/repo-radar/data/prices/ledger.tsv"
HOSTED = {"haiku": "hosted-claude-haiku-5-5", "sonnet": "hosted-claude-sonnet-5-5", "opus": "hosted-claude-opus-5-5"}
LEDGER_IDS = {"haiku": "anthropic/claude-haiku-5.5", "sonnet": "anthropic/claude-sonnet-5.5", "opus": "anthropic/claude-opus-5.5"}
LOCAL = {"champion": "champion-e4b-8bit", "calib4": "calib4-gemma-4-e4b-it-qat-mixed"}
COMPARATOR, BEST_LOCAL = "champion", "calib4"          # pre-registered comparator; the decider's "best local row" (amendment 8)
EXAMS = ["email-triage", "call-fields", "recap"]
METERED_TAG = "(metered 9 Nov)"
B, SEED = 10_000, 19
SWEEP = [0.05, 0.10, 0.25, 0.50, 1.00, 2.00]          # review cost per miss, EUR, compared at parity 1 EUR = 1 USD (amendment 7)
DECIDER_R = 0.50                                      # one minute of review at EUR 30 an hour: our assumption, not a client figure
# The scope job's anchors (stub, 25 Nov), against the champion: dpass and r* rounded to 4 decimals; kill 1 fires on any difference.
ANCHORS = {("haiku", "email-triage"): (3, 0.0004), ("haiku", "call-fields"): (2, 0.0064),
           ("sonnet", "email-triage"): (4, 0.0056), ("sonnet", "call-fields"): (4, 0.0562),
           ("opus", "email-triage"): (4, 0.0137), ("opus", "call-fields"): (1, 0.4368),
           ("haiku", "recap"): (-6, None), ("sonnet", "recap"): (-5, None), ("opus", "recap"): (-6, None)}


class PairMismatch(Exception):
    pass


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def rnd(x):
    return None if x is None else float(f"{x:.10g}")


def load_results(name):
    path = os.path.join(ROOT, "results", name + ".json")
    with open(path) as fh:
        return json.load(fh), sha256_file(path)


def kill1(name, d):
    """Re-derive every aggregate this lane reads from the rows; return the differences against the committed aggregates."""
    got = derive(d["rows"], prices=d.get("prices"))
    keys = [f"{e}.heldout_majority_pass" for e in EXAMS] + ["heldout_majority_pass"]
    if d.get("prices"):
        keys += [f"{e}.cost_usd_per_case" for e in EXAMS] + ["cost_usd_per_case"]
    diffs = []
    for k in keys:
        a, b = got.get(k), d["aggregates"].get(k)
        if a is None or b is None or abs(a - b) > 1e-12:
            diffs.append({"file": name, "key": k, "rederived": a, "committed": b})
    return diffs


def heldout(d):
    """{exam: {case: {"votes": [passed per load], "prompt": [..], "gen": [..]}}} over held-out rows."""
    out = {e: {} for e in EXAMS}
    for r in d["rows"]:
        if r["split"] != "heldout":
            continue
        c = out[r["exam"]].setdefault(r["case"], {"loads": {}, "prompt": 0, "gen": 0, "calls": []})
        c["loads"][r["load"]] = bool(r["passed"])
        c["prompt"] += sum(x["prompt_tokens"] or 0 for x in r["calls"])
        c["gen"] += sum(x["gen_tokens"] or 0 for x in r["calls"])
        c["calls"].extend(r["calls"])
    return out


def majority(case):
    v = list(case["loads"].values())
    return sum(v) > len(v) - sum(v)


def check_pair(h, l, hname, lname):
    if h["wilco"]["pin"] != l["wilco"]["pin"]:
        raise PairMismatch(f"{hname} vs {lname}: wilco pin differs")
    if h["wilco"]["cases_sha256"] != l["wilco"]["cases_sha256"]:
        raise PairMismatch(f"{hname} vs {lname}: cases_sha256 differs")
    hh, ll = heldout(h), heldout(l)
    for e in EXAMS:
        if set(hh[e]) != set(ll[e]):
            raise PairMismatch(f"{hname} vs {lname}: {e} held-out case ids differ")


def ledger_rows(path, recorded=None):
    """Newest date carrying all three ids (or the recorded rows, verified present and unchanged in the live file)."""
    with open(path) as fh:
        lines = [ln.rstrip("\n").split("\t") for ln in fh if ln.strip()]
    head, body = lines[0], lines[1:]
    idx = {k: head.index(k) for k in ("date", "id", "prompt_per_m", "completion_per_m")}
    rows = [{"date": r[idx["date"]], "id": r[idx["id"]], "prompt_per_m": float(r[idx["prompt_per_m"]]),
             "completion_per_m": float(r[idx["completion_per_m"]])} for r in body]
    if recorded is not None:
        missing = [x for x in recorded.values() if x is not None and x not in rows]
        return recorded, missing
    dates = sorted({r["date"] for r in rows}, reverse=True)
    for dt in dates:
        pick = {m: next((r for r in rows if r["date"] == dt and r["id"] == lid), None) for m, lid in LEDGER_IDS.items()}
        if all(pick.values()):
            return pick, []
    newest = dates[0]
    return {m: next((r for r in rows if r["date"] == newest and r["id"] == lid), None) for m, lid in LEDGER_IDS.items()}, []


def exam_cost(cases, prices, n_sits):
    """Dollars per case (one sitting) at a price pair, from the rows' token counts."""
    tot = sum(c["prompt"] * prices[0] / 1e6 + c["gen"] * prices[1] / 1e6 for c in cases.values())
    return tot / (len(cases) * n_sits)


def bootstrap(diffs, rng):
    n = len(diffs)
    sums = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(B))
    return sums[250], sums[9749]


def build(recorded_ledger=None):
    files, shas = {}, {}
    for name in list(HOSTED.values()) + list(LOCAL.values()):
        files[name], shas[name] = load_results(name)
    discrepancies = [x for name, d in files.items() for x in kill1(name, d)]
    for hn in HOSTED.values():
        for ln in LOCAL.values():
            check_pair(files[hn], files[ln], hn, ln)
    ledger_sha = sha256_file(LEDGER)
    led, led_missing = ledger_rows(LEDGER, recorded_ledger)

    H = {m: heldout(files[n]) for m, n in HOSTED.items()}
    L = {m: heldout(files[n]) for m, n in LOCAL.items()}
    sits = {m: files[n]["model"]["loads"] for m, n in HOSTED.items()}

    # Pareto view: accuracy against dollars per case, tokens per case (one sitting), sits and range.
    pareto = []
    for kind, group, names in (("hosted", H, HOSTED), ("local", L, LOCAL)):
        for m, ex in group.items():
            d = files[names[m]]
            nl = d["aggregates"]["n_loads"]
            row = {"row": names[m], "kind": kind, "sits": nl, "single_sit": nl == 1, "exams": {}}
            for e in EXAMS + ["total"]:
                cs = ex[e] if e != "total" else {(x, c): v for x in EXAMS for c, v in ex[x].items()}
                per_load = [sum(c["loads"][i] for c in cs.values()) for i in range(nl)]
                cell = {"n": len(cs), "majority_pass": sum(majority(c) for c in cs.values()),
                        "pass_per_sit": per_load, "range": max(per_load) - min(per_load),
                        "input_tokens_per_case": rnd(sum(c["prompt"] for c in cs.values()) / (len(cs) * nl)),
                        "output_tokens_per_case": rnd(sum(c["gen"] for c in cs.values()) / (len(cs) * nl))}
                if kind == "hosted":
                    p = files[names[m]]["prices"]
                    cell["usd_per_case_metered"] = rnd(exam_cost(cs, (p["input_usd_per_mtok"], p["output_usd_per_mtok"]), nl))
                    lr = led.get(m)
                    cell["usd_per_case_ledger"] = (rnd(exam_cost(cs, (lr["prompt_per_m"], lr["completion_per_m"]), nl))
                                                   if lr else "no ledger row")
                else:
                    cell["usd_per_case"] = "unpriced"
                row["exams"][e] = cell
            pareto.append(row)
    P = {r["row"]: r for r in pareto}

    # Pairs: every hosted row against both local rows, every exam.
    rng = random.Random(SEED)
    pairs = []
    for hm, hn in HOSTED.items():
        for lm, ln in LOCAL.items():
            for e in EXAMS:
                hc, lc = H[hm][e], L[lm][e]
                ids = sorted(hc)
                d = [int(majority(hc[c])) - int(majority(lc[c])) for c in ids]
                lo, hi = bootstrap(d, rng)
                hp, lp, n = P[hn]["exams"][e]["majority_pass"], P[ln]["exams"][e]["majority_pass"], len(ids)
                dp = hp - lp
                cm = P[hn]["exams"][e]["usd_per_case_metered"]
                cl = P[hn]["exams"][e]["usd_per_case_ledger"]
                rstar = rnd(cm * n / dp) if dp > 0 else None
                rstar_l = rnd(cl * n / dp) if dp > 0 and isinstance(cl, float) else None
                pr = {"hosted": hn, "local": ln, "role": "comparator" if lm == COMPARATOR else "best local (decider)",
                      "exam": e, "n": n, "hosted_pass": hp, "local_pass": lp, "dpass": dp,
                      "hosted_single_sit": P[hn]["single_sit"],
                      "hosted_wins": d.count(1), "local_wins": d.count(-1),
                      "ci95": [lo, hi], "excludes_zero": lo > 0 or hi < 0,
                      "hosted_usd_for_exam_metered": rnd(cm * n),
                      "hosted_input_tokens_per_case": P[hn]["exams"][e]["input_tokens_per_case"],
                      "hosted_output_tokens_per_case": P[hn]["exams"][e]["output_tokens_per_case"],
                      "r_star_usd_metered": rstar, "r_star_usd_ledger": rstar_l,
                      "ledger_vs_metered": (rnd(rstar_l / rstar - 1) if rstar and rstar_l is not None else None),
                      "P_local_over_N": rnd(lp / n),
                      "r_star_per_correct_usd_metered": rnd(rstar * lp / n) if rstar else None,
                      "decided_by_construction": dp <= 0 and e == "recap"}
                if sits[hm] and len(sits[hm]) > 1:
                    per = P[hn]["exams"][e]["pass_per_sit"]
                    pr["dpass_per_sit"] = [x - lp for x in per]
                    pr["dpass_sit_span"] = max(per) - min(per)
                # Sweep: total cost per exam at review cost r per miss (parity), local electricity unpriced.
                pr["sweep"] = [{"r_eur": r, "hosted_total": rnd(cm * n + r * (n - hp)), "local_total_plus_unpriced": rnd(r * (n - lp)),
                                "cheaper": ("hosted" if cm * n + r * (n - hp) < r * (n - lp) else "local*")}
                               for r in SWEEP]
                pairs.append(pr)

    # Anchors (kill 1, second half): the stub's numbers against the champion.
    anchor_diffs = []
    for (hm, e), (adp, ar) in ANCHORS.items():
        pr = next(p for p in pairs if p["hosted"] == HOSTED[hm] and p["local"] == LOCAL[COMPARATOR] and p["exam"] == e)
        got_r = None if pr["r_star_usd_metered"] is None else round(pr["r_star_usd_metered"], 4)
        if pr["dpass"] != adp or got_r != ar:
            anchor_diffs.append({"pair": f"{hm} {e}", "anchor": [adp, ar], "got": [pr["dpass"], got_r]})

    # Decider, per exam: hosted becomes the default when r* < 0.50 AND the interval against the best local row excludes zero.
    decider = {}
    for e in EXAMS:
        best = [p for p in pairs if p["exam"] == e and p["local"] == LOCAL[BEST_LOCAL]]
        flips = [p["hosted"] for p in best if p["r_star_usd_metered"] is not None and p["r_star_usd_metered"] < DECIDER_R
                 and p["ci95"][0] > 0]
        comp_only = [p["hosted"] for p in pairs if p["exam"] == e and p["local"] == LOCAL[COMPARATOR]
                     and p["excludes_zero"] and p["dpass"] > 0 and p["hosted"] not in flips]
        decider[e] = {"flips_to_hosted": flips, "default": ("hosted: " + ", ".join(flips)) if flips else "local",
                      "clears_against_comparator_only": comp_only}

    exams_with_crossover = sorted({p["exam"] for p in pairs if p["local"] == LOCAL[COMPARATOR] and p["dpass"] > 0})
    return {
        "lane": "cost-per-correct", "prediction": "predictions/cost-per-correct.md",
        "inputs": {n: {"path": f"results/{n}.json", "sha256": s} for n, s in shas.items()},
        "ledger": {"path": LEDGER, "sha256_at_build": ledger_sha, "rows": led, "missing_from_live_file": led_missing,
                   "tag": "(ledger " + (next(iter(v["date"] for v in led.values() if v), "none")) + ")"},
        "metered_tag": METERED_TAG, "bootstrap": {"resamples": B, "seed": SEED, "lower_rank": 251, "upper_rank": 9750},
        "currency": "hosted in USD; review cost in EUR compared at parity 1 EUR = 1 USD (amendment 7); live rate not checked",
        "kill1_discrepancies": discrepancies, "anchor_discrepancies": anchor_diffs,
        "kill2_fires": len(exams_with_crossover) < 2, "exams_with_crossover_vs_comparator": exams_with_crossover,
        "pareto": pareto, "pairs": pairs, "decider": decider,
    }


def fmt_ci(p):
    return f"[{p['ci95'][0]}, {p['ci95'][1]}]" + (" **excl. 0**" if p["excludes_zero"] else "")


def render(t):
    led_tag = t["ledger"]["tag"]
    out = ["# cost-per-correct: the table", "",
           "Written by `scripts/lane19_cost.py`; `--check` re-derives it. No model loaded or called. Hosted dollars are "
           f"{t['metered_tag']} (the hosted results files' own token counts at their committed list prices) and {led_tag} "
           "(the same tokens at the repo-radar ledger rate). Local dollars: **unpriced** (electricity not metered), never 0. "
           "Tokens per case are per sitting (Haiku: mean over its 3 sits). **single sit** marks a row resting on one sit. "
           "r* = the review cost per miss above which the hosted model costs less in total (local cost left unpriced): an "
           "upper bound on the total-cost crossover, not a cost per correct answer; r*·P_l/N is the per-correct crossover. "
           "A cheap-first cascade is not tested here.", "",
           "## Accuracy against dollars (Pareto view), held-out majority passes", "",
           "| row | sits | email /20 | call /19 | recap /16 | total /55 | $/case " + METERED_TAG + " | $/case " + led_tag +
           " | input tok/case | output tok/case |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t["pareto"]:
        ex = r["exams"]
        cell = lambda e: f"{ex[e]['majority_pass']}" + (f" ({min(ex[e]['pass_per_sit'])}–{max(ex[e]['pass_per_sit'])})"
                                                         if r["kind"] == "hosted" and r["sits"] > 1 else "")
        tot = ex["total"]
        usd_m = f"{tot['usd_per_case_metered']:.5f}" if r["kind"] == "hosted" else "unpriced"
        usd_l = tot.get("usd_per_case_ledger", "unpriced")
        usd_l = f"{usd_l:.5f}" if isinstance(usd_l, float) else usd_l
        sits = f"{r['sits']}" + (" (single sit)" if r["single_sit"] else (" loads" if r["kind"] == "local" else " sits"))
        out.append(f"| `{r['row']}` | {sits} | {cell('email-triage')} | {cell('call-fields')} | {cell('recap')} | {cell('total')} "
                   f"| {usd_m} | {usd_l} | {tot['input_tokens_per_case']:.0f} | {tot['output_tokens_per_case']:.0f} |")
    out += ["", "Hosted ranges in brackets are min–max over sits. Local rows: 3 loads each (0 unstable verdicts across loads, "
            "LESSONS rows), so a load is not a sample.", "",
            "## Pairs: Δpass, its paired 95% bootstrap interval, r*", "",
            "| hosted | local | exam | Δpass (wins/losses) | 95% CI | Haiku per-sit Δ | $ for exam " + METERED_TAG +
            " | in/out tok per case | r* $ " + METERED_TAG + " | r* $ " + led_tag + " | P_l/N | r*·P_l/N $ |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in t["pairs"]:
        short = p["hosted"].replace("hosted-claude-", "").replace("-5-5", "") + (" (single sit)" if p["hosted_single_sit"] else "")
        f = lambda x: "none" if x is None else f"{x:.4f}"
        out.append(f"| {short} | `{p['local']}` ({p['role']}) | {p['exam']} | {p['dpass']:+d} ({p['hosted_wins']}/{p['local_wins']})"
                   f"{' decided by construction' if p['decided_by_construction'] else ''} | {fmt_ci(p)} | "
                   f"{', '.join(f'{x:+d}' for x in p['dpass_per_sit']) if 'dpass_per_sit' in p else '–'} | "
                   f"{p['hosted_usd_for_exam_metered']:.4f} | {p['hosted_input_tokens_per_case']:.0f} / "
                   f"{p['hosted_output_tokens_per_case']:.0f} | {f(p['r_star_usd_metered'])} | {f(p['r_star_usd_ledger'])} | "
                   f"{p['P_local_over_N']:.2f} | {f(p['r_star_per_correct_usd_metered'])} |")
    out += ["", "## Review-cost sweep (total cost per exam, € per miss at parity; `+u` = local electricity, unpriced; `local*` = local is cheaper before u, or tied)", "",
            "| hosted | local | exam | " + " | ".join(f"€{r:.2f}" for r in SWEEP) + " |", "|---|---|---|" + "---|" * len(SWEEP)]
    for p in t["pairs"]:
        short = p["hosted"].replace("hosted-claude-", "").replace("-5-5", "")
        out.append(f"| {short} | {p['local'].split('-')[0]} | {p['exam']} | " +
                   " | ".join(f"{s['cheaper'].split(' ')[0]} ({s['hosted_total']:.2f} vs {s['local_total_plus_unpriced']:.2f}+u)"
                              for s in p["sweep"]) + " |")
    out += ["", "## The €0.50 line (decider: r* < €0.50 AND the interval against the best local row excludes zero)", ""]
    for e, d in t["decider"].items():
        out.append(f"- **{e}**: default **{d['default']}**" +
                   (f"; clears zero against the comparator only: {', '.join(d['clears_against_comparator_only'])} "
                    "(held against the comparator; local stays the default per the decider)" if d["clears_against_comparator_only"] else ""))
    out += ["", f"Kill 1 discrepancies: {len(t['kill1_discrepancies'])}; anchor discrepancies: {len(t['anchor_discrepancies'])}; "
            f"kill 2 fires: {t['kill2_fires']}. Ledger sha256 at build: `{t['ledger']['sha256_at_build']}`.", ""]
    return "\n".join(out)

def _i(x):
    """Signed integer as the prose writes it: +3, 0, −6 (Unicode minus)."""
    return "0" if x == 0 else (f"+{x}" if x > 0 else f"\u2212{-x}")


def _ci(p):
    return "[" + ", ".join(_i(v).lstrip("+") for v in p["ci95"]) + "]"


def _n(x):
    return f"{x:,.0f}"


def prose_problems(t):
    """Every number in the lane 19 LESSONS row and SHOWCASE section, rebuilt from the table and looked up in the text.

    The prose is hand-written; this ties each figure it posts to table.json (a missing fragment is a mismatch)."""
    with open(os.path.join(ROOT, "LESSONS.md")) as fh:
        les = next((ln for ln in fh if ln.startswith("| cost-per-correct ")), "")
    with open(os.path.join(ROOT, "SHOWCASE.md")) as fh:
        sc = fh.read()
    start = sc.find("## Lane 19 cost-per-correct")
    sc = sc[start:sc.find("\n## ", start + 1)] if start >= 0 else ""
    les, sc = les.replace("**", ""), sc.replace("**", "")
    pr = {(p["hosted"].split("-")[2], p["local"].split("-")[0], p["exam"]): p for p in t["pairs"]}
    par = {r["row"].split("-")[2] if r["kind"] == "hosted" else r["row"].split("-")[0]: r for r in t["pareto"]}
    need = {"LESSONS": [], "SHOWCASE": []}
    for (m, loc, e), p in pr.items():
        full = f"{_i(p['dpass'])} ({p['hosted_wins']}/{p['local_wins']}) {_ci(p)}"
        short = f"{_i(p['dpass'])} {_ci(p)}"
        if e == "recap":
            need["SHOWCASE"].append(short)
            continue
        need["SHOWCASE"].append(full)
        need["LESSONS"].append(full if loc == "champion" else short)
        if loc == "champion":
            need["SHOWCASE"].append(f"{p['r_star_usd_metered']:.4f}")
    excl = lambda loc: sum(p["excludes_zero"] for (m, l, e), p in pr.items() if l == loc and e != "recap")
    need["LESSONS"] += [f"{excl('champion')} of 6 exclude zero", f"{excl('calib4')} of 6"]
    h = par["haiku"]["exams"]
    need["LESSONS"] += [f"email {min(h['email-triage']['pass_per_sit'])}\u2013{max(h['email-triage']['pass_per_sit'])} "
                        f"(span {h['email-triage']['range']})",
                        f"call {min(h['call-fields']['pass_per_sit'])}\u2013{max(h['call-fields']['pass_per_sit'])} "
                        f"(span {h['call-fields']['range']})"]
    hin = {par[m]["exams"]["total"]["input_tokens_per_case"] for m in ("haiku", "sonnet", "opus")}
    hout = sorted(par[m]["exams"]["total"]["output_tokens_per_case"] for m in ("haiku", "sonnet", "opus"))
    lin = {par[m]["exams"]["total"]["input_tokens_per_case"] for m in ("champion", "calib4")}
    lout = sorted(par[m]["exams"]["total"]["output_tokens_per_case"] for m in ("champion", "calib4"))
    if len(hin) == 1 and len(lin) == 1:
        need["LESSONS"].append(f"{_n(hin.pop())} / {_n(hout[0])}\u2013{_n(hout[-1])}; local {_n(lin.pop())} / "
                               f"{_n(lout[0])}\u2013{_n(lout[-1])}")
    for m, name in (("haiku", "Haiku"), ("sonnet", "Sonnet"), ("opus", "Opus")):
        c = par[m]["exams"]["total"]
        rng = f" (sits {min(c['pass_per_sit'])}\u2013{max(c['pass_per_sit'])})" if par[m]["sits"] > 1 else " (single sit)"
        need["SHOWCASE"].append(f"{name} {c['majority_pass']}{rng} at ${c['usd_per_case_metered']:.5f}, "
                                f"{_n(c['input_tokens_per_case'])}" + (" in" if m == "haiku" else "") +
                                f" / {_n(c['output_tokens_per_case'])}")
    for m in ("champion", "calib4"):
        c = par[m]["exams"]["total"]
        need["SHOWCASE"].append(f"{m} {c['majority_pass']}")
        need["SHOWCASE"].append(f"{_n(c['input_tokens_per_case'])} / {_n(c['output_tokens_per_case'])}")
    rs = [p["r_star_usd_metered"] for p in t["pairs"] if p["r_star_usd_metered"] is not None]
    rs_email = [p["r_star_usd_metered"] for p in t["pairs"] if p["r_star_usd_metered"] is not None and p["exam"] == "email-triage"]
    probs = [f"{where}: no '{f}'" for where, text in (("LESSONS", les), ("SHOWCASE", sc)) for f in need[where] if f not in text]
    if not (max(rs) <= 0.44 and "$0.44" in sc and max(rs_email) <= 0.02 and "$0.02 or less on email" in sc):
        probs.append("SHOWCASE: the r* bounds ($0.44 overall, $0.02 on email) do not hold or are not posted")
    if any(t["decider"][e]["default"] != "local" for e in EXAMS) or "local stays the default on all" not in sc:
        probs.append("SHOWCASE: the decider line does not match the table")
    return probs, sum(len(v) for v in need.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    jp, mp = os.path.join(OUT_DIR, "table.json"), os.path.join(OUT_DIR, "table.md")
    try:
        if a.check:
            with open(jp) as fh:
                posted = json.load(fh)
            t = build(recorded_ledger=posted["ledger"]["rows"])
            # The ledger gains rows daily: its whole-file sha is provenance, not a check. The recorded rows must still be in it.
            t["ledger"]["sha256_at_build"] = posted["ledger"]["sha256_at_build"]
            live = sha256_file(LEDGER)
            probs = []
            if t["ledger"]["missing_from_live_file"]:
                probs.append(f"ledger rows recorded but not in the live file: {t['ledger']['missing_from_live_file']}")
            if json.dumps(t, sort_keys=True) != json.dumps(posted, sort_keys=True):
                probs.append("table.json differs from its re-derivation")
            with open(mp) as fh:
                if fh.read() != render(t):
                    probs.append("table.md differs from its re-derivation")
            pp, n_frag = prose_problems(t)
            probs += pp
            if t["kill1_discrepancies"] or t["anchor_discrepancies"]:
                probs.append("kill 1: re-derived numbers differ from committed files or anchors (posted as the result)")
            print(f"ledger sha256 now {live} ({'same as' if live == posted['ledger']['sha256_at_build'] else 'moved since'} build); "
                  f"recorded rows present: {not t['ledger']['missing_from_live_file']}")
            for p in probs:
                print("MISMATCH:", p)
            print(f"check: {len(t['pairs'])} pairs, {len(t['pareto'])} rows re-derived, {n_frag} LESSONS/SHOWCASE figures checked; " + ("FAIL" if probs else "ok"))
            return 1 if probs else 0
        t = build()
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(jp, "w") as fh:
            json.dump(t, fh, indent=1, sort_keys=True)
            fh.write("\n")
        with open(mp, "w") as fh:
            fh.write(render(t))
        print(render(t))
        return 0
    except PairMismatch as exc:
        print("REFUSED (pair cases or grader differ):", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
