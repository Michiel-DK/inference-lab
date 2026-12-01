"""Lane 16 (batch-invariance) check: re-derive every posted number from docs/probes/batch-invariance/rows.jsonl.

  python scripts/lane16_rows.py            derive, compare with posted.json, and check the LESSONS row; exit 1 on drift
  python scripts/lane16_rows.py --show     print the derived numbers as JSON (no comparison)
  python scripts/lane16_rows.py --write    write posted.json from the rows (done once, when the numbers are posted)

"Differ in bytes" = the generated token ids differ (prediction, definitions). Arm 2 compares each batched answer with the
same case's solo answer; a case whose SOLO answer made wilco ask again is left out of both counts; a BATCHED answer that made
wilco ask again when the solo did not counts as a verdict difference and is also counted apart. Kill (1) compares the solo
sitting's verdicts with results/dense-gemma-4-e4b-it-4bit.json load 0 (prediction addendum: the floor moved with the pack).
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "probes" / "batch-invariance"
ROWS = OUT / "rows.jsonl"
POSTED = OUT / "posted.json"
FLOOR = ROOT / "results" / "dense-gemma-4-e4b-it-4bit.json"
LESSONS = ROOT / "LESSONS.md"
SITTINGS = ("b4-sh0", "b4-sh1", "b8-sh0", "b8-sh1")
KILL1_MAX_APART = 2
# gate (b)'s swap growth is read from the drive log (not a row field): the line "gate-b: ... delta +113.8)".
GATE_B_SWAP_DELTA_MB = None


def gate_b_swap_delta():
    import re
    m = [re.search(r"gate-b: rc 0 .*delta ([+-][\d.]+)\)", x) for x in (OUT / "drive.log").read_text().splitlines()]
    m = [x for x in m if x]
    return float(m[-1].group(1)) if m else None


def load_rows():
    return [json.loads(x) for x in ROWS.read_text().splitlines() if x.strip()]


def first_departure(a, b):
    """Index (0-based) of the first token at which b leaves a; None when identical."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def derive(rows):
    global GATE_B_SWAP_DELTA_MB
    GATE_B_SWAP_DELTA_MB = gate_b_swap_delta()
    d = {}
    # ---- gates
    gate = [r for r in rows if r["arm"] == "gate"]
    gc = [r for r in gate if r.get("mates") == "gate-c"]
    gb = [r for r in gate if r.get("mates") == "gate-b"]
    d["gate_c_solo_processes"] = len(gc)
    d["gate_c_identical"] = len(gc) == 2 and gc[0]["tokens"] == gc[1]["tokens"]
    d["gate_b_rows"] = len(gb)
    d["gate_b_peak_memory_gb"] = round(max((r["peak_memory_gb"] for r in gb), default=0.0), 2)
    models = sorted({r["model"] for r in rows if r["arm"] in ("arm1", "arm2")})
    d["models"] = models

    # ---- arm 1
    a1 = [r for r in rows if r["arm"] == "arm1"]
    solo = [r for r in a1 if r["path"] == "solo"]
    b1ref = [r for r in a1 if r["path"] == "batch" and r["mates"] == "b1-ref"]
    bat = [r for r in a1 if r["path"] == "batch" and r["mates"] in ("copies", "others")]
    d["arm1_solo"] = len(solo)
    d["arm1_batched"] = len(bat)
    d["arm1_solo_identical"] = len({tuple(r["tokens"]) for r in solo}) == 1 if solo else None
    pool = solo + bat
    d["arm1_completions"] = len(pool)
    d["arm1_distinct"] = len({tuple(r["tokens"]) for r in pool})
    ref = solo[0]["tokens"] if solo else []
    d["arm1_b1ref_n"] = len(b1ref)
    d["arm1_b1ref_equal_solo"] = sum(r["tokens"] == ref for r in b1ref)
    per = {}
    for r in bat:
        k = f"b{r['batch_size']}-{r['mates']}"
        per.setdefault(k, []).append(r)
    d["arm1_per_config"] = {k: {"n": len(v), "distinct": len({tuple(x["tokens"]) for x in v}),
                                "differ_from_solo": sum(x["tokens"] != ref for x in v)}
                            for k, v in sorted(per.items())}
    for m in ("copies", "others"):
        sub = [r for r in bat if r["mates"] == m]
        d[f"arm1_{m}_n"] = len(sub)
        d[f"arm1_{m}_differ_from_solo"] = sum(r["tokens"] != ref for r in sub)
        d[f"arm1_{m}_distinct_incl_solo"] = len({tuple(r["tokens"]) for r in sub} | {tuple(ref)})
    deps = [first_departure(ref, r["tokens"]) for r in bat]
    deps = [x for x in deps if x is not None]
    d["arm1_departures_n"] = len(deps)
    d["arm1_first_departure_min"] = min(deps) if deps else None
    d["arm1_first_departure_max"] = max(deps) if deps else None
    d["arm1_solo_n_tokens"] = solo[0]["n_tokens"] if solo else None
    d["arm1_most_common_count"] = Counter(tuple(r["tokens"]) for r in pool).most_common(1)[0][1] if pool else None

    # ---- arm 2
    a2 = [r for r in rows if r["arm"] == "arm2"]
    s = {(r["exam"], r["case"]): r for r in a2 if r["path"] == "solo"}
    d["arm2_cases"] = len(s)
    reask_solo = {k for k, r in s.items() if r.get("reask")}
    d["arm2_solo_reask"] = len(reask_solo)
    d["arm2_solo_pass"] = sum(bool(r.get("passed")) for r in s.values())
    keep = [k for k in s if k not in reask_solo]
    d["arm2_compared"] = len(keep)
    b1 = {(r["exam"], r["case"]): r for r in a2 if r["mates"] == "b1-ref"}
    d["arm2_b1ref_byte_diff"] = sum(b1[k]["tokens"] != s[k]["tokens"] for k in keep if k in b1)
    d["arm2_b1ref_verdict_diff"] = sum((b1[k].get("reask") or b1[k]["passed"] != s[k]["passed"]) for k in keep if k in b1)
    sit = {}
    all_moved = set()
    for name in SITTINGS:
        b, sh = int(name.split("-")[0][1:]), name.split("-")[1]
        rs = {(r["exam"], r["case"]): r for r in a2 if r["path"] == "batch" and r.get("started_as") == b
              and r["mates"] == sh}
        byte = [k for k in keep if k in rs and rs[k]["tokens"] != s[k]["tokens"]]
        content = [k for k in keep if k in rs and rs[k]["content"] != s[k]["content"]]
        reask_b = [k for k in keep if k in rs and rs[k].get("reask")]
        verdict = [k for k in keep if k in rs and (rs[k].get("reask") or rs[k]["passed"] != s[k]["passed"])]
        all_moved |= set(verdict)
        p2f = sum(1 for k in keep if k in rs and s[k]["passed"] and not rs[k].get("reask") and not rs[k]["passed"])
        f2p = sum(1 for k in keep if k in rs and not s[k]["passed"] and not rs[k].get("reask") and rs[k]["passed"])
        sizes = sorted(Counter(len([x for x in rs.values() if x["batch_index"] == bi])
                               for bi in {x["batch_index"] for x in rs.values()}).items())
        sit[name] = {"n": sum(k in rs for k in keep), "byte_diff": len(byte), "content_diff": len(content),
                     "pass_to_fail": p2f, "fail_to_pass": f2p, "batches": [list(x) for x in sizes],
                     "verdict_diff": len(verdict), "batched_reask": len(reask_b),
                     "pass": sum(bool(rs[k].get("passed")) for k in keep if k in rs),
                     "moved": sorted(f"{e}/{c}" for e, c in verdict)}
    d["arm2_sittings"] = sit
    d["arm2_cases_with_any_verdict_move"] = len(all_moved)
    d["gate_b_swap_delta_mb"] = GATE_B_SWAP_DELTA_MB

    # ---- kills
    floor = json.loads(FLOOR.read_text())
    f0 = {(r["exam"], r["case"]): r for r in floor["rows"] if r["load"] == 0}
    apart = [k for k in keep if k in f0 and bool(f0[k]["passed"]) != bool(s[k]["passed"])]
    d["kill1_floor_compared"] = sum(k in f0 for k in keep)
    d["kill1_floor_apart"] = len(apart)
    d["kill1_floor_apart_cases"] = sorted(f"{e}/{c}" for e, c in apart)
    # lab/metering.py posts stream_generate's generation_tokens, which counts the EOS step on a "stop"; our rows exclude it.
    gt_same = sum(f0[k]["calls"][0]["gen_tokens"] == s[k]["n_tokens"] + (s[k]["finish_reason"] == "stop") for k in keep
                  if k in f0 and len(f0[k]["calls"]) == 1 and not s[k].get("reask"))
    d["kill1_floor_gen_tokens_equal"] = gt_same
    d["kill1_fired"] = (d["arm1_solo_identical"] is False) or d["kill1_floor_apart"] > KILL1_MAX_APART
    d["kill2_fired"] = not any(r.get("nonempty") for r in gate if r["job"] == "gate-a")

    # ---- the decider's flip: a verdict moves between alone and a batch of 8, or > 10% of answers differ in bytes
    b8 = [sit[n] for n in SITTINGS if n.startswith("b8")]
    d["decider_b8_verdict_moves"] = sum(x["verdict_diff"] for x in b8)
    d["decider_max_byte_diff_share"] = round(max((x["byte_diff"] / x["n"] for x in sit.values() if x["n"]), default=0), 4)
    d["decider_flips"] = d["decider_b8_verdict_moves"] > 0 or d["decider_max_byte_diff_share"] > 0.10
    return d


def lessons_row():
    for line in LESSONS.read_text().splitlines():
        if line.startswith("| batch-invariance"):
            return line
    return None


# Strings the posts must carry, built from the derived numbers (so neither post can drift from the rows).
def post_tokens(d):
    S = d["arm2_sittings"]
    c = [S[n]["content_diff"] for n in SITTINGS]
    pc = " · ".join(str(S[n]["pass"]) for n in SITTINGS)
    common = [f"{d['arm1_distinct']} distinct of {d['arm1_completions']}",
              f"first departure at token {d['arm1_first_departure_min']}",
              f"batch-of-1 {d['arm2_b1ref_byte_diff']}/{d['arm2_compared']} bytes",
              f"{d['arm2_cases_with_any_verdict_move']} cases moved",
              f"pass {d['arm2_solo_pass']} solo; {pc} batched",
              f"floor {d['kill1_floor_apart']} apart of {d['kill1_floor_compared']}",
              f"`gen_tokens` equal on {d['kill1_floor_gen_tokens_equal']} of {d['arm2_compared']}"]
    for n in SITTINGS:
        x = S[n]
        common.append(f"{n} {x['byte_diff']}/{x['n']} bytes, {x['verdict_diff']} verdicts "
                      f"({x['pass_to_fail']} pass→fail, {x['fail_to_pass']} fail→pass)")
    lessons = common + [f"{d['arm2_solo_reask']} re-ask",
                        f"most common {d['arm1_most_common_count']}",
                        f"content differs on {min(c)}–{max(c)}",
                        f"copies {d['arm1_copies_distinct_incl_solo']} distinct incl. solo, others "
                        f"{d['arm1_others_distinct_incl_solo']}",
                        f"= solo on {d['arm1_b1ref_equal_solo']} of {d['arm1_b1ref_n']}",
                        f"peak {d['gate_b_peak_memory_gb']} GB, swap {d['gate_b_swap_delta_mb']:+.1f} MB"]
    return {"lessons": lessons, "showcase": common}


def lessons_tokens(d):
    return post_tokens(d)["lessons"]


def showcase_section():
    s = (ROOT / "SHOWCASE.md").read_text()
    if "## Lane 16 batch-invariance" not in s:
        return None
    s = s[s.index("## Lane 16 batch-invariance"):]
    return s[: s.index("\n## ", 5)] if "\n## " in s[5:] else s


def main(argv):
    rows = load_rows()
    d = derive(rows)
    if "--show" in argv:
        print(json.dumps(d, indent=1))
        return 0
    if "--write" in argv:
        POSTED.write_text(json.dumps(d, indent=1) + "\n")
        print(f"wrote {POSTED}")
        return 0
    bad = []
    posted = json.loads(POSTED.read_text())
    for k in sorted(set(posted) | set(d)):
        if posted.get(k) != d.get(k):
            bad.append(f"posted.json {k}: posted {posted.get(k)!r} != rows {d.get(k)!r}")
    row = lessons_row()
    if row is None:
        bad.append("LESSONS.md has no batch-invariance row")
    else:
        for t in lessons_tokens(d):
            if t not in row:
                bad.append(f"LESSONS row lacks {t!r}")
    sc = showcase_section()
    if sc is None:
        bad.append("SHOWCASE.md has no Lane 16 section")
    else:
        for t in post_tokens(d)["showcase"]:
            if t not in sc:
                bad.append(f"SHOWCASE section lacks {t!r}")
    print(f"rows {len(rows)}; arm1 {d['arm1_distinct']} distinct of {d['arm1_completions']}; arm2 sittings "
          + "; ".join(f"{n} {d['arm2_sittings'][n]['byte_diff']}/{d['arm2_sittings'][n]['n']} bytes "
                      f"{d['arm2_sittings'][n]['verdict_diff']} verdicts" for n in SITTINGS)
          + f"; kill1 {d['kill1_fired']}; kill2 {d['kill2_fired']}; decider flips {d['decider_flips']}")
    for b in bad:
        print("DRIFT:", b)
    print("check: ok" if not bad else f"check: {len(bad)} drift(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
