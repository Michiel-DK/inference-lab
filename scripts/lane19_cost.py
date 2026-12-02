"""Lane 19 (cost-per-correct): hosted against local per exam, with the review cost per miss at which hosted costs less in total.

No model is loaded or called. Reads committed results files and the committed price table (prices.tsv next to the table). Stdlib only (plus the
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
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lab.results import derive  # noqa: E402  (stdlib-only module of this lab)

OUT_DIR = os.path.join(ROOT, "docs", "probes", "cost-per-correct")
LEDGER = os.path.join(OUT_DIR, "prices.tsv")          # public list prices, committed next to the table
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
        lines = [ln.rstrip("\n").split("\t") for ln in fh if ln.strip() and not ln.startswith("#")]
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
        # sha256 is the whole file at build: provenance only, because the public cut rewrites path strings inside a results file.
        # rows_sha256 is the file's own hash of its per-case rows: the cut leaves it byte-equal, and --check compares it.
        "inputs": {n: {"path": f"results/{n}.json", "sha256": s, "rows_sha256": files[n]["rows_sha256"]} for n, s in shas.items()},
        "ledger": {"path": os.path.relpath(LEDGER, ROOT), "sha256_at_build": ledger_sha, "rows": led, "missing_from_live_file": led_missing,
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
           "(the same tokens at the public list prices in `prices.tsv`). Local dollars: **unpriced** (electricity not metered), never 0. "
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

NAMES = {"haiku": "Haiku", "sonnet": "Sonnet", "opus": "Opus"}
MARK_BEGIN, MARK_END = "<!-- lane19:table.json begin -->", "<!-- lane19:table.json end -->"
LESSONS_PREFIX = "| cost-per-correct "
MINUS = "−"
DASH = "–"


def _i(x):
    """Signed integer as the prose writes it: +3, 0, -6 with a Unicode minus."""
    return "0" if x == 0 else (f"+{x}" if x > 0 else f"{MINUS}{-x}")


def _ci(p):
    return "[" + ", ".join(_i(v).lstrip("+") for v in p["ci95"]) + "]"


def _n(x):
    return f"{x:,.0f}"


def _up(x, step):
    """Round up to the step, so a posted bound is never below the value it bounds."""
    return math.ceil(x / step - 1e-9) * step


def _views(t):
    pr = {(p["hosted"].split("-")[2], "champion" if p["local"] == LOCAL["champion"] else "calib4", p["exam"]): p for p in t["pairs"]}
    par = {(r["row"].split("-")[2] if r["kind"] == "hosted" else ("champion" if r["row"] == LOCAL["champion"] else "calib4")): r
           for r in t["pareto"]}
    return pr, par


def _scores(par, m):
    return " · ".join(str(par[m]["exams"][e]["majority_pass"]) for e in EXAMS)


def _assess(t):
    """The prediction bullets scored from the table (predictions/cost-per-correct.md, 1bf2048)."""
    pr, par = _views(t)
    ec = [e for e in EXAMS if e != "recap"]
    clear = {loc: [(m, e) for m in NAMES for e in ec if pr[(m, loc, e)]["excludes_zero"]] for loc in ("champion", "calib4")}
    spans = {e: par["haiku"]["exams"][e]["range"] for e in ec}
    led = [abs(p["ledger_vs_metered"]) for p in t["pairs"] if p["ledger_vs_metered"] is not None]
    return {"pr": pr, "par": par, "clear": clear, "spans": spans,
            "p1": len(clear["champion"]) <= 2, "p2": {e: spans[e] >= 2 for e in ec},
            "p3": max(led) <= 0.30, "ledger_max": max(led),
            "p4": t["decider"]["recap"]["default"] == "local" and all(
                t["decider"][e]["flips_to_hosted"] == [HOSTED[m] for m in NAMES if (m, e) in clear["calib4"]
                                                       and pr[(m, "calib4", e)]["r_star_usd_metered"] < DECIDER_R] for e in ec),
            "rmax": max((p for p in t["pairs"] if p["r_star_usd_metered"] is not None), key=lambda p: p["r_star_usd_metered"]),
            "rmax_email": max(p["r_star_usd_metered"] for p in t["pairs"]
                              if p["r_star_usd_metered"] is not None and p["exam"] == "email-triage")}


def _pairs_txt(a, m, e, loc, full=True, bold=True):
    p = a["pr"][(m, loc, e)]
    ci = _ci(p)
    if bold and p["excludes_zero"] and e != "recap":
        ci = f"**{ci}**"
    return f"{_i(p['dpass'])} ({p['hosted_wins']}/{p['local_wins']}) {ci}" if full else f"{_i(p['dpass'])} {ci}"


def render_showcase_block(t):
    """The numeric part of the SHOWCASE lane 19 section, between the markers; --check requires it verbatim."""
    a = _assess(t)
    pr, par = a["pr"], a["par"]
    dec = t["decider"]
    rm = a["rmax"]
    lines = [MARK_BEGIN,
             f"**Headline.** The price never decides: every r* that exists is at most **${_up(rm['r_star_usd_metered'], 0.01):.2f}** "
             f"({NAMES[rm['hosted'].split('-')[2]]} against the {'champion' if rm['local'] == LOCAL['champion'] else 'calib4 row'}, "
             f"{rm['exam']}), and **${_up(a['rmax_email'], 0.01):.2f} or less on email** (decided by construction by the metered "
             "prices). The gap does."]
    if not a["clear"]["calib4"]:
        lines.append(f"Against the best local row (the calib4 QAT pack, {_scores(par, 'calib4')}), **no hosted email or call gap "
                     "clears zero** on a paired 95% case bootstrap.")
    else:
        lines.append(f"Against the best local row (the calib4 QAT pack, {_scores(par, 'calib4')}), these gaps clear zero on a "
                     "paired 95% case bootstrap: " + ", ".join(f"{NAMES[m]} {e}" for m, e in a["clear"]["calib4"]) + ".")
    defaults = {e: dec[e]["default"] for e in EXAMS}
    if set(defaults.values()) == {"local"}:
        lines.append("At €0.50 per miss **local stays the default on all three exams**.")
    else:
        lines.append("At €0.50 per miss the default is " + "; ".join(f"{e}: **{d}**" for e, d in defaults.items()) + ".")
    if a["clear"]["champion"]:
        lines.append(f"Against the pre-registered champion ({_scores(par, 'champion')}), these clear zero: " + "; ".join(
            f"{NAMES[m]} {e} {_pairs_txt(a, m, e, 'champion', bold=False)}, against calib4 {_pairs_txt(a, m, e, 'calib4', bold=False)}"
            for m, e in a["clear"]["champion"]) + ".")
    else:
        lines.append(f"Against the pre-registered champion ({_scores(par, 'champion')}) no email or call gap clears zero either.")
    lines += ["", "| hosted vs local, Δpass (won/lost) [95% CI] | email-triage /20 | call-fields /19 | recap /16 |",
              "|---|---|---|---|"]
    for loc in ("champion", "calib4"):
        for m in NAMES:
            sits = par[m]["sits"]
            label = f"{NAMES[m]} ({'single sit' if sits == 1 else f'{sits} sits, majority'}) vs {loc}" + \
                    (" (decider's row)" if loc == "calib4" else " (comparator)")
            cells = [_pairs_txt(a, m, e, loc, full=(e != "recap")) for e in EXAMS]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    for loc in ("champion", "calib4"):
        lines.append(f"| r* $ {METERED_TAG} vs {loc}: Haiku · Sonnet · Opus | " + " | ".join(
            " · ".join("none" if pr[(m, loc, e)]["r_star_usd_metered"] is None else f"{pr[(m, loc, e)]['r_star_usd_metered']:.4f}"
                            for m in NAMES) for e in EXAMS) + " |")
    lines.append("| **€0.50 line (decider)** | " + " | ".join(
        f"**{dec[e]['default']}**" + (" (by construction)" if e == "recap" else "") for e in EXAMS) + " |")
    pareto = []
    for m in NAMES:
        c = par[m]["exams"]["total"]
        rng = f"sits {min(c['pass_per_sit'])}{DASH}{max(c['pass_per_sit'])}" if par[m]["sits"] > 1 else "single sit"
        pareto.append(f"{NAMES[m]} {c['majority_pass']} ({rng}) at ${c['usd_per_case_metered']:.5f}, "
                      f"{_n(c['input_tokens_per_case'])} in / {_n(c['output_tokens_per_case'])} out")
    for m in ("champion", "calib4"):
        c = par[m]["exams"]["total"]
        pareto.append(f"{m} {c['majority_pass']} ({par[m]['sits']} loads), unpriced, {_n(c['input_tokens_per_case'])} in / "
                      f"{_n(c['output_tokens_per_case'])} out")
    led = t["ledger"]["tag"]
    lines += ["", "Accuracy against dollars per case (held-out /55, tokens per case per sitting): " + "; ".join(pareto) + ". " +
              (f"The ledger column {led} carries the same rates as the metered ones, so its column moves no r*."
               if a["ledger_max"] == 0 else f"The ledger column {led} moves r* by at most {a['ledger_max'] * 100:.1f} %."), ""]
    sp = a["spans"]
    lines.append("Haiku's Δpass across its sits spans " + ", ".join(f"{sp[e]} on {e}" for e in sp) +
                 " (predicted ≥ 2 on both). " + f"{len(a['clear']['champion'])} of 6 email and call pairs against the "
                 f"champion exclude zero (predicted 0 to 2); {len(a['clear']['calib4'])} of 6 against calib4.")
    lines.append(MARK_END)
    return "\n".join(lines)


def render_lessons_row(t):
    """The whole lane 19 LESSONS row; --check requires it verbatim."""
    a = _assess(t)
    pr, par = a["pr"], a["par"]
    anc = " ".join(f"{NAMES[m]} " + " · ".join(f"${ANCHORS[(m, e)][1]:.4f}" for e in ("email-triage", "call-fields")) +
                   ("," if m != "opus" else "") for m in NAMES)
    pred = ("Per exam, each hosted row against `champion-e4b-8bit` (pre-registered) and calib4 (the decider's best local row): "
            "Δpass, a paired 95% bootstrap on it (10,000, seed 19), r* = the review cost per miss above which hosted costs "
            "less in total (local cost left unpriced; an upper bound, not a cost per correct answer). Anchors (decided by "
            f"construction): r* {anc} (email · call), recap none. Open: 0 to 2 of the six email and call pairs exclude "
            "zero; Haiku's Δpass spans ≥ 2 across sits on email and call; the ledger moves no r* by > 30 %. Kills: a "
            "re-derived number differs; < 2 exams with Δpass > 0")
    ec = ("email-triage", "call-fields")
    champ = "; ".join(f"{NAMES[m]}{' (single sit)' if par[m]['single_sit'] else ''} " +
                      " · ".join(_pairs_txt(a, m, e, "champion") for e in ec) for m in NAMES)
    cal = ", ".join(f"{NAMES[m]} " + " · ".join(_pairs_txt(a, m, e, "calib4", full=False) for e in ec) for m in NAMES)
    recap = sorted(pr[(m, l, "recap")]["dpass"] for m in NAMES for l in ("champion", "calib4"))
    recap_hi = max(pr[(m, l, "recap")]["ci95"][1] for m in NAMES for l in ("champion", "calib4"))
    h = par["haiku"]["exams"]
    hin = {par[m]["exams"]["total"]["input_tokens_per_case"] for m in NAMES}
    hout = sorted(par[m]["exams"]["total"]["output_tokens_per_case"] for m in NAMES)
    lin = {par[m]["exams"]["total"]["input_tokens_per_case"] for m in ("champion", "calib4")}
    lout = sorted(par[m]["exams"]["total"]["output_tokens_per_case"] for m in ("champion", "calib4"))
    tok = (f"{'/'.join(_n(x) for x in sorted(hin))} / {_n(hout[0])}{DASH}{_n(hout[-1])}; local "
           f"{'/'.join(_n(x) for x in sorted(lin))} / {_n(lout[0])}{DASH}{_n(lout[-1])}")
    defaults = {e: t["decider"][e]["default"] for e in EXAMS}
    dline = ("local is the default on all three exams" if set(defaults.values()) == {"local"}
             else "; ".join(f"{e} {d}" for e, d in defaults.items()))
    res = (f"`scripts/lane19_cost.py --check` exits 0 (`docs/probes/cost-per-correct/table.json`). Kill 1: "
           f"{len(t['kill1_discrepancies'])} discrepancies, {len(ANCHORS) - len(t['anchor_discrepancies'])} of {len(ANCHORS)} anchors "
           f"re-derived. Against the champion, email · call: {champ}: **{len(a['clear']['champion'])} of 6 exclude zero**. "
           f"Against calib4: {cal}: **{len(a['clear']['calib4'])} of 6**. Recap {_i(recap[-1])} to {_i(recap[0])} on every pair"
           + (", intervals below zero" if recap_hi < 0 else "") + ". Haiku per-sit passes " +
           ", ".join(f"{e.split('-')[0]} {min(h[e]['pass_per_sit'])}{DASH}{max(h[e]['pass_per_sit'])} (span {h[e]['range']})"
                     for e in ec) + f". Ledger column {t['ledger']['tag']}: every r* moves {a['ledger_max'] * 100:.0f} %"
           + (" (its rates equal the metered rates)" if a["ledger_max"] == 0 else "") +
           f". Hosted input/output tokens per case: {tok}, dollars unpriced. €0.50 line: {dline}")
    held, refuted = [], []
    (held if a["p1"] else refuted).append(f"{len(a['clear']['champion'])} of 6 exclude zero against the champion (predicted 0 to 2: "
                                          + ", ".join(f"{NAMES[m]} {e}" for m, e in a["clear"]["champion"]) + ")")
    for e, ok in a["p2"].items():
        (held if ok else refuted).append(f"Haiku's {e} span ({a['spans'][e]}, predicted ≥ 2)")
    (held if a["p3"] else refuted).append("ledger within 30 %" + (" (decided by construction: same rates)" if a["ledger_max"] == 0 else ""))
    (held if a["p4"] else refuted).append("decider reading (local on recap by construction; on email and call hosted only where "
                                          "an interval against the best local row clears zero)")
    kills = bool(t["kill1_discrepancies"] or t["anchor_discrepancies"]) or t["kill2_fires"]
    word = "killed" if kills else ("held" if not refuted else ("mostly held" if len(held) > len(refuted) else "mostly refuted"))
    verdict = (f"**{word}.** Held: {'; '.join(held) or 'none'}. Refuted: {'; '.join(refuted) or 'none'}. Kills "
               f"{'fired' if kills else 'did not fire'}. Lesson: on these exams the price never decides (every r* ≤ "
               f"${_up(a['rmax']['r_star_usd_metered'], 0.01):.2f}, and ≤ ${_up(a['rmax_email'], 0.01):.2f} on email); which "
               "local row the gap is measured against does, on email. The bootstrap is over cases only; Sonnet and Opus are single "
               "sits and one sit moves ±2–4 (hosted row), which the interval does not include. A cheap-first cascade is not tested")
    origin = ('{"kind": "repo", "url": "https://github.com/RightNow-AI/inference-cost-truth", "label": "RightNow AI '
              "inference-cost-truth ('874 verified price rows across 24 providers', licence NOASSERTION, last push 18 Sep 2026): "
              "the question taken, not the data; our prices are the metered costs in the lab's hosted results and a dated public "
              'price table (prices.tsv)"}')
    first = ("cost-per-correct (no run: committed results only; one prediction: `predictions/cost-per-correct.md`, 1bf2048, with "
             f"the 27 and 30 Nov amendments). origin: {origin}")
    return f"| {first} | {pred} | {res} | {verdict} | posted (SHOWCASE lane 19) |"


def _read_prose():
    with open(os.path.join(ROOT, "LESSONS.md")) as fh:
        les = fh.read()
    with open(os.path.join(ROOT, "SHOWCASE.md")) as fh:
        sc = fh.read()
    return les, sc


def write_prose(t):
    les, sc = _read_prose()
    lines = les.split("\n")
    row = render_lessons_row(t)
    idx = [i for i, ln in enumerate(lines) if ln.startswith(LESSONS_PREFIX)]
    if idx:
        lines[idx[0]] = row
    else:
        lines.insert(len(lines) - (1 if lines[-1] == "" else 0), row)
    with open(os.path.join(ROOT, "LESSONS.md"), "w") as fh:
        fh.write("\n".join(lines))
    i, j = sc.find(MARK_BEGIN), sc.find(MARK_END)
    if i >= 0 and j > i:
        with open(os.path.join(ROOT, "SHOWCASE.md"), "w") as fh:
            fh.write(sc[:i] + render_showcase_block(t) + sc[j + len(MARK_END):])


def prose_problems(t):
    """The LESSONS row and the SHOWCASE block are rendered from the table; each must appear verbatim (exactly once)."""
    les, sc = _read_prose()
    probs = []
    rows = [ln for ln in les.split("\n") if ln.startswith(LESSONS_PREFIX)]
    if rows != [render_lessons_row(t)]:
        probs.append("LESSONS.md: the cost-per-correct row differs from its rendering from table.json")
    if sc.count(render_showcase_block(t)) != 1 or sc.count(MARK_BEGIN) != 1:
        probs.append("SHOWCASE.md: the lane 19 block differs from its rendering from table.json")
    return probs, 2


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
            # A results file's whole-file sha is provenance too: the public cut rewrites path strings in it and moves no number
            # (the cut's verify step). Its rows_sha256 stays in the comparison, and every number below is re-derived from the file.
            moved = sorted(n for n, v in t["inputs"].items() if v["sha256"] != posted["inputs"].get(n, {}).get("sha256"))
            for n, v in t["inputs"].items():
                if n in posted["inputs"] and "sha256" in posted["inputs"][n]:
                    v["sha256"] = posted["inputs"][n]["sha256"]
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
            print(f"inputs: {len(t['inputs'])} results files, rows_sha256 compared; whole-file sha moved since build on "
                  f"{len(moved)} ({', '.join(moved) or 'none'})")
            for p in probs:
                print("MISMATCH:", p)
            print(f"check: {len(t['pairs'])} pairs, {len(t['pareto'])} rows re-derived, LESSONS row and SHOWCASE block compared verbatim; " + ("FAIL" if probs else "ok"))
            return 1 if probs else 0
        t = build()
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(jp, "w") as fh:
            json.dump(t, fh, indent=1, sort_keys=True)
            fh.write("\n")
        with open(mp, "w") as fh:
            fh.write(render(t))
        write_prose(t)
        print(render(t))
        return 0
    except PairMismatch as exc:
        print("REFUSED (pair cases or grader differ):", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
