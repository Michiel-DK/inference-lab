"""Lane gsm8k-quant, section 3.4: one prompt for all three arms, proven without a model.

From one recording run of lm_eval against the fake server (its samples file and the server's request log) this writes
`docs/probes/gsm8k-quant/prompts.tsv`: per doc id the sha256 of the messages lm_eval sent, the prompt-token count under the
packs' default chat template (mlx_lm's own tokenizer loader and the call `mlx_lm/server.py` makes, tokenizer only, BOS
included), and the count expected from Ollama for the same text (BOS added by llama.cpp; the night checks it on its smoke).
It also checks: every request carries the same settings, one user message, content already trimmed (the template trims, Ollama
does not), both packs' tokenizers give the same ids, and the Modelfile TEMPLATE's text (simulated here for one user message)
equals the packs' rendering without BOS. Run with the lab's environment (it has mlx_lm):

  python3 scripts/gsm8k_quant_prompts.py --samples <samples_gsm8k_*.jsonl> --requests <req.jsonl>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsm8k_quant_common as C  # noqa: E402

# The system block the packs' template writes when no system message is given (date_string default "26 Jul 2024").
SYSTEM_BLOCK = ("<|start_header_id|>system<|end_header_id|>\n\n"
                "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|>")


def ollama_render(messages: list[dict]) -> str:
    """What the Modelfile TEMPLATE in docs/probes/gsm8k-quant/Modelfile writes (read by hand from its Go template)."""
    out = SYSTEM_BLOCK
    for m in messages:
        out += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
    return out + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--requests", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=C.PROBES / "prompts.tsv")
    ap.add_argument("--summary", type=Path, default=C.PROBES / "prompts-summary.json")
    ap.add_argument("--smoke-doc", type=int, default=0)
    a = ap.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from mlx_lm.utils import load_tokenizer  # tokenizer only; no weights

    samples = {}
    for line in a.samples.read_text().split("\n"):
        if not line.strip():
            continue
        s = json.loads(line)
        samples.setdefault(s["doc_id"], C.sample_messages(s))
    reqs = [json.loads(l) for l in a.requests.read_text().split("\n") if l.strip()]
    settings = {json.dumps({k: v for k, v in r.items() if k not in ("messages", "model")}, sort_keys=True) for r in reqs}
    req_shas = sorted(C.messages_sha(r["messages"]) for r in reqs)
    doc_shas = {d: C.messages_sha(m) for d, m in samples.items()}

    tok4 = load_tokenizer(C.pack_dir("M4"))
    tok8 = load_tokenizer(C.pack_dir("M8"))
    rows, problems = [], []
    for d in sorted(samples):
        msgs = samples[d]
        if [m["role"] for m in msgs] != ["user"]:
            problems.append(f"doc {d}: roles {[m['role'] for m in msgs]}")
        if any(m["content"] != m["content"].strip() for m in msgs):
            problems.append(f"doc {d}: content not trimmed")
        ids4 = tok4.apply_chat_template(msgs, add_generation_prompt=True)
        ids8 = tok8.apply_chat_template(msgs, add_generation_prompt=True)
        if list(ids4) != list(ids8):
            problems.append(f"doc {d}: 4-bit and 8-bit tokenizers differ")
        text = tok4.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        if not text.startswith("<|begin_of_text|>") or ollama_render(msgs) != text[len("<|begin_of_text|>"):]:
            problems.append(f"doc {d}: Modelfile TEMPLATE text differs from the packs' rendering")
        rows.append((d, doc_shas[d], len(ids4)))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        f.write("doc_id\tmessages_sha256\tprompt_tokens_packs\texpected_prompt_tokens_ollama\n")
        for d, sha, n in rows:
            f.write(f"{d}\t{sha}\t{n}\t{n}\n")
    longest = max(rows, key=lambda r: r[2])
    smoke = next(r for r in rows if r[0] == a.smoke_doc)
    rendered = tok4.apply_chat_template(samples[a.smoke_doc], add_generation_prompt=True, tokenize=False)
    # the packs' rendering without its leading BOS: sent raw by `smoke --raw` (each runtime adds one BOS itself)
    (C.PROBES / f"smoke-doc{a.smoke_doc}.json").write_text(
        json.dumps({"doc_id": a.smoke_doc, "messages_sha256": smoke[1], "prompt_tokens_packs": smoke[2],
                    "messages": samples[a.smoke_doc],
                    "rendered_without_bos": rendered[len("<|begin_of_text|>"):]}, ensure_ascii=False, indent=1) + "\n")
    summary = {
        "questions": len(rows),
        "requests_recorded": len(reqs),
        "request_settings": [json.loads(s) for s in sorted(settings)],
        "requests_equal_samples": req_shas == sorted(doc_shas.values()),
        "distinct_message_hashes": len(set(doc_shas.values())),
        "longest_prompt_tokens": longest[2],
        "longest_doc_id": longest[0],
        "longest_plus_256": longest[2] + 256,
        "num_ctx": 4096 if longest[2] + 256 <= 4096 else 8192,
        "smoke_doc_id": a.smoke_doc,
        "smoke_expected_prompt_tokens": smoke[2],
        "tokenizer_from": [C.arm_model_id("M4"), C.arm_model_id("M8")],
        "problems": problems,
    }
    a.summary.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "problems"}, indent=1))
    print(f"problems: {len(problems)}" + ("" if not problems else "\n" + "\n".join(problems[:20])))
    ok = not problems and summary["requests_equal_samples"] and len(settings) == 1 and len(rows) == C.N_QUESTIONS
    print("prompts: ok" if ok else "prompts: NOT ok")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
