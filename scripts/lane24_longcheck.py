"""Lane 24, after the arms: gate (a) repeated on the LONGEST call (call-fields/longcall-support-heldout-2, 8,935 prompt tokens =
5 prefill chunks, 934 generated, positions past 512). The bf16 pack is forced over R's stored row (docs/probes/divergence-vs-exam/
ref-bf16.jsonl.gz) and its argmax and top-16 ids and bits are compared with what R's generation recorded. Read-only on the rows.

  HF_HUB_OFFLINE=1 python scripts/lane24_longcheck.py      # writes docs/probes/divergence-vs-exam/longcheck.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane24_common as L  # noqa: E402
from lab.run import resolve_model  # noqa: E402

CASE = ("call-fields", "longcall-support-heldout-2")
OUT = L.PROBES / "longcheck.json"


def main():
    if OUT.exists():
        sys.exit(f"refused: {OUT} exists")
    r = next(x for x in L.L18.load_jsonl_gz(L.PROBES / "ref-bf16.jsonl.gz") if (x["exam"], x["case"]) == CASE)
    from mlx_lm import load
    model, tok = load(resolve_model(L.PACKS["bf16"])[0])
    f = L.forced_pass(model, tok, r["prompt"], r["gen"])
    ids, bits = L.unb64("I", r["ids"]), L.unb64(r["code"], r["bits"])
    n = r["n"]
    rid = [ids[k * 16:(k + 1) * 16] for k in range(n)]
    rb = [bits[k * 16:(k + 1) * 16] for k in range(n)]
    out = {"case": "/".join(CASE), "prompt_tokens": len(r["prompt"]), "positions": n,
           "positions_past_512": sum(1 for k in range(n) if len(r["prompt"]) + k >= 512),
           "argmax_equal": sum(a == b for a, b in zip(f["argmax"], r["argmax"])),
           "top16_ids_equal": sum(a == b for a, b in zip(f["ids"], rid)),
           "top16_bits_equal": sum(a == b for a, b in zip(f["bits"], rb))}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    return 0 if out["argmax_equal"] == out["top16_ids_equal"] == out["top16_bits_equal"] == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
