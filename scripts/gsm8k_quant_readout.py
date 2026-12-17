"""Lane gsm8k-quant readout, from the committed rows only (docs/probes/gsm8k-quant/rows/<arm>-sit<k>.jsonl).

  python3 scripts/gsm8k_quant_readout.py [--rows-dir DIR] [--tokens | --no-tokens] [--json OUT]

Prints, per arm-run: flexible-extract and strict-match exact match in percent with the harness's standard error
(sqrt(p(1-p)/(n-1)), lm_eval's mean_stderr) and a Wilson 95% interval; the floor (share of answers the flexible-extract filter
finds a number in, >= 95%); per arm the byte comparison of its sits; the paired differences G - M4, M8 - M4, M8 - G on sit 1
(discordant counts both ways, exact two-sided McNemar p, paired bootstrap 95% interval over questions, 10,000 draws, seed 0);
with --tokens the share of answers that reach 256 tokens (counted with the packs' tokenizer, no model); and the decision
lines of predictions/gsm8k-quant.md in its words. Nothing here loads a model.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsm8k_quant_common as C  # noqa: E402
from gsm8k_quant_compare import compare  # noqa: E402

THEIR_FE = 75.66          # Kurt 2601.14277 Table 6, Q4_0, GSM8K (FE)
KILL_BAND = (72.4, 78.9)  # their number +- 3.28 (prediction, kill clause)
FLOOR = 0.95              # share of answers the flexible-extract filter gives a number
HOLD_AT, CAVEAT_INSIDE = 3.5, 2.4
PAIRS = [("G", "M4"), ("M8", "M4"), ("M8", "G")]
INVALID = "[invalid]"


def harness_se(k: int, n: int) -> float:
    p = k / n
    return math.sqrt(p * (1 - p) / (n - 1)) if n > 1 else float("nan")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p: binomial test of min(b, c) in b + c at 1/2."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(a: list[float], b: list[float], draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of mean(a) - mean(b), resampling questions (pairs) with numpy's default_rng(seed)."""
    import numpy as np
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(draws, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def load_runs(rows_dir: Path) -> dict:
    runs: dict[str, dict[int, list[dict]]] = {}
    for p in sorted(rows_dir.glob("*-sit*.jsonl")):
        m = re.fullmatch(r"(G|M4|M8)-sit(\d+)\.jsonl", p.name)
        if m:
            runs.setdefault(m.group(1), {})[int(m.group(2))] = C.read_rows(p)
    return runs


def arm_run_stats(rows: list[dict]) -> dict:
    n = len(rows)
    kf = sum(int(r["em_flexible"]) for r in rows)
    ks = sum(int(r["em_strict"]) for r in rows)
    found = sum(1 for r in rows if r["flexible_extracted"] != INVALID)
    return {"n": n, "flexible": 100 * kf / n, "flexible_se": 100 * harness_se(kf, n),
            "flexible_wilson": [100 * x for x in wilson(kf, n)], "strict": 100 * ks / n,
            "strict_se": 100 * harness_se(ks, n), "strict_wilson": [100 * x for x in wilson(ks, n)],
            "floor_share": found / n, "floor_ok": found / n >= FLOOR}


def paired(rows_a: list[dict], rows_b: list[dict]) -> dict:
    a = {r["doc_id"]: r for r in rows_a}
    b = {r["doc_id"]: r for r in rows_b}
    ids = sorted(set(a) & set(b))
    xa = [a[i]["em_flexible"] for i in ids]
    xb = [b[i]["em_flexible"] for i in ids]
    only_a = sum(1 for x, y in zip(xa, xb) if x > y)
    only_b = sum(1 for x, y in zip(xa, xb) if y > x)
    lo, hi = paired_bootstrap(xa, xb)
    return {"n": len(ids), "diff": 100 * (sum(xa) - sum(xb)) / len(ids), "a_right_b_wrong": only_a,
            "b_right_a_wrong": only_b, "mcnemar_p": mcnemar_exact(only_a, only_b), "boot95": [100 * lo, 100 * hi],
            "differently_answered_share": (only_a + only_b) / len(ids)}


def size_reading(d: dict) -> str:
    diff, (lo, hi) = d["diff"], d["boot95"]
    if diff >= HOLD_AT and lo > 0:
        return "gap of 3.5 points or more with an interval above 0"
    if diff <= -HOLD_AT and hi < 0:
        return "gap of 3.5 points or more the other way, interval below 0 (no outcome named for this in the decider)"
    if abs(diff) < CAVEAT_INSIDE:
        return "inside ±2.4"
    return "in between: not shown at this n"


def token_share(rows: list[dict], tok) -> float:
    n = sum(1 for r in rows if len(tok.encode(r["answer"], add_special_tokens=False)) >= 256)
    return n / len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows-dir", type=Path, default=C.ROWS_DIR)
    ap.add_argument("--tokens", dest="tokens", action="store_true", default=False,
                    help="count answers reaching 256 tokens with the 4-bit pack's tokenizer (tokenizer only)")
    ap.add_argument("--json", type=Path, help="also write the numbers here")
    a = ap.parse_args(argv)

    runs = load_runs(a.rows_dir)
    if not runs:
        print(f"no rows in {C.rel(a.rows_dir)}")
        return 1
    tok = None
    if a.tokens:
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(C.pack_dir("M4")))
    out: dict = {"arm_runs": {}, "sits": {}, "pairs": {}, "decisions": []}

    print("## Arm-runs (flexible-extract and strict-match exact match, percent of n; ± harness SE; Wilson 95%)")
    for arm in C.ARMS:
        for sit, rows in sorted(runs.get(arm, {}).items()):
            s = arm_run_stats(rows)
            if tok is not None:
                s["share_at_256_tokens"] = token_share(rows, tok)
            out["arm_runs"][f"{arm}-sit{sit}"] = s
            extra = f"; answers reaching 256 tokens {100 * s['share_at_256_tokens']:.2f}%" if tok is not None else ""
            print(f"{arm} sit {sit}: n {s['n']}; flexible {s['flexible']:.2f} ± {s['flexible_se']:.2f} "
                  f"[{s['flexible_wilson'][0]:.2f}, {s['flexible_wilson'][1]:.2f}]; strict {s['strict']:.2f} ± "
                  f"{s['strict_se']:.2f} [{s['strict_wilson'][0]:.2f}, {s['strict_wilson'][1]:.2f}]; floor "
                  f"{100 * s['floor_share']:.2f}% {'ok' if s['floor_ok'] else 'BELOW 95%'}{extra}")

    print("\n## Sits, byte for byte")
    for arm in C.ARMS:
        sits = sorted(runs.get(arm, {}))
        for s1, s2 in zip(sits, sits[1:]):
            r = compare(runs[arm][s1], runs[arm][s2])
            out["sits"][f"{arm}-sit{s1}-vs-sit{s2}"] = r
            print(f"{arm} sit {s1} vs sit {s2}: {r['equal']} of {r['common']} byte-equal, first differing doc id "
                  f"{r['first_differing_doc_id']}, flexible verdicts differ on {r['flexible_verdicts_differ']}")
        if len(sits) < 2:
            print(f"{arm}: {len(sits)} sit(s), nothing to compare")

    print("\n## Paired differences on sit 1 (flexible-extract, points; A - B)")
    for x, y in PAIRS:
        if 1 in runs.get(x, {}) and 1 in runs.get(y, {}):
            d = paired(runs[x][1], runs[y][1])
            d["reading"] = size_reading(d)
            out["pairs"][f"{x}-{y}"] = d
            print(f"{x} - {y}: {d['diff']:+.2f} on n {d['n']}; {x} right and {y} wrong {d['a_right_b_wrong']}, "
                  f"{y} right and {x} wrong {d['b_right_a_wrong']}; exact McNemar p {d['mcnemar_p']:.4g}; paired "
                  f"bootstrap 95% [{d['boot95'][0]:+.2f}, {d['boot95'][1]:+.2f}]; {d['reading']}")
        else:
            print(f"{x} - {y}: not both arms run")

    print("\n## Decision lines (predictions/gsm8k-quant.md, decides:)")
    floors = {arm: all(s["floor_ok"] for k, s in out["arm_runs"].items() if k.startswith(arm + "-"))
              for arm in C.ARMS if runs.get(arm)}
    lines = []
    g = out["arm_runs"].get("G-sit1")
    # the kill clause: G outside the band (or G below its floor) makes every later number "not comparable to Kurt"
    kill = g is not None and not (KILL_BAND[0] <= g["flexible"] <= KILL_BAND[1])
    anchor_lost = kill or (g is not None and not floors.get("G", True))
    if g is None:
        lines.append("(a) G not run: the anchor line is not decided")
    elif not floors.get("G", True):
        lines.append("(a) G below its floor: not measured on this build")
    else:
        inside = KILL_BAND[0] <= g["flexible"] <= KILL_BAND[1]
        miss = g["flexible"] - THEIR_FE
        lines.append(f"(a) their number | ours: Kurt Q4_0 GSM8K FE 75.66 (n 1,319) | G {g['flexible']:.2f} (n {g['n']}), "
                     f"{miss:+.2f} points; " + ("inside 72.4 to 78.9: their cell is reproduced on this laptop within the "
                                                "unpaired band" if inside else
                                                "outside 72.4 to 78.9: their cell is not reproduced on this laptop; every "
                                                "later number reads \"not comparable to Kurt 2601.14277\""))
    for key, label in (("M8-M4", "(b) house rule \"8-bit over 4-bit on mlx-community packs\""),
                       ("G-M4", "(c) quoting a GGUF paper's 4-bit number for the MLX 4-bit pack")):
        d = out["pairs"].get(key)
        arms = key.split("-")
        if d is None:
            lines.append(f"{label}: not both arms run")
            continue
        if not all(floors.get(x, False) for x in arms):
            lines.append(f"{label}: an arm is below its floor: not measured on this build")
            continue
        r = d["reading"]
        if key == "G-M4" and anchor_lost:
            lines.append(f"{label}: {key} {d['diff']:+.2f} [{d['boot95'][0]:+.2f}, {d['boot95'][1]:+.2f}], {r}: G did not "
                         "land on their number, so the paper's 4-bit number may not be quoted for the MLX pack; not "
                         "comparable to Kurt 2601.14277")
            continue
        if key == "M8-M4":
            verdict = {"gap of 3.5 points or more with an interval above 0": "the rule holds on a public set",
                       "inside ±2.4": "the rule's size does not carry over; the README rule gets that caveat in a "
                                      "later pull request of the operator's"}.get(r, "not shown at this n" if r.startswith("in between") else r)
        else:
            verdict = {"inside ±2.4": "G and M4 land within 2.4 points: the paper's 4-bit number may be quoted for the MLX "
                                      "4-bit pack, with the differences listed (quantiser, runtime, backend, tokenizer)",
                       "gap of 3.5 points or more with an interval above 0": "G above M4 by 3.5 or more: the paper's 4-bit "
                                                                              "number may not be quoted for the MLX pack"}.get(
                r, "not shown at this n" if r.startswith("in between") else
                "M4 above G by 3.5 or more: the paper's 4-bit number may not be quoted for the MLX pack")
        tail = " (not comparable to Kurt 2601.14277: the kill clause fired)" if anchor_lost else ""
        lines.append(f"{label}: {key} {d['diff']:+.2f} [{d['boot95'][0]:+.2f}, {d['boot95'][1]:+.2f}], {r}: {verdict}{tail}")
    if kill:
        lines.append("kill clause fired: G outside 72.4 to 78.9")
    for ln in lines:
        print(ln)
    out["decisions"] = lines
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
