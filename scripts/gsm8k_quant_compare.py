"""Lane gsm8k-quant: compare two sits answer by answer (bytes), from their committed rows files.

  python3 scripts/gsm8k_quant_compare.py docs/probes/gsm8k-quant/rows/M4-sit1.jsonl \
      docs/probes/gsm8k-quant/rows/M4-sit2.jsonl

Prints the number of questions whose answers are byte-equal and the first differing doc id. Exit 0 when every answer is
equal and both files hold the same doc ids, 1 otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsm8k_quant_common as C  # noqa: E402


def compare(a_rows: list[dict], b_rows: list[dict]) -> dict:
    a = {r["doc_id"]: r for r in a_rows}
    b = {r["doc_id"]: r for r in b_rows}
    common = sorted(set(a) & set(b))
    differ = [d for d in common if a[d]["answer"].encode("utf-8") != b[d]["answer"].encode("utf-8")]
    prompt_differ = [d for d in common if a[d]["messages_sha256"] != b[d]["messages_sha256"]]
    verdict_differ = [d for d in common if a[d]["em_flexible"] != b[d]["em_flexible"]]
    return {"questions_a": len(a), "questions_b": len(b), "common": len(common), "equal": len(common) - len(differ),
            "differ": len(differ), "first_differing_doc_id": differ[0] if differ else None,
            "prompts_differ": len(prompt_differ), "flexible_verdicts_differ": len(verdict_differ),
            "same_doc_ids": set(a) == set(b)}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    r = compare(C.read_rows(Path(argv[0])), C.read_rows(Path(argv[1])))
    print(f"{Path(argv[0]).name} vs {Path(argv[1]).name}: {r['equal']} of {r['common']} answers byte-equal; "
          f"{r['differ']} differ (first differing doc id: {r['first_differing_doc_id']}); "
          f"flexible-extract verdicts differ on {r['flexible_verdicts_differ']}; prompts differ on {r['prompts_differ']}; "
          f"same doc ids: {r['same_doc_ids']}")
    return 0 if (r["differ"] == 0 and r["same_doc_ids"] and r["prompts_differ"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
