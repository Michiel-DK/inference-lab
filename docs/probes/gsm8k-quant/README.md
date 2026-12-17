# docs/probes/gsm8k-quant

Lane gsm8k-quant (prediction `predictions/gsm8k-quant.md`). Part 1 (`lab-inf-gsm8k-quant-1-prep`, 16 Dec 2026) built this with no
model call; part 2 (the GPU night) adds `rows/` and its smoke lines.

| file | what |
|---|---|
| `prompts.tsv` | per GSM8K test doc id: sha256 of the messages lm_eval v0.4.9.2 sends (one user message holding the five shots and the question), the prompt-token count under the packs' default chat template (mlx_lm's tokenizer loader, the call `mlx_lm/server.py` makes, BOS included), and the count expected from Ollama for the same text |
| `prompts-summary.json` | the settings every recorded request carried, longest prompt (1,429 tokens, doc 961), `num_ctx` chosen (4096), the smoke doc's expected count (972), problems found (0) |
| `smoke-doc0.json` | the messages of doc 0, sent by `gsm8k_quant_run.py smoke` |
| `Modelfile` | how `llama31-kurt-q4_0` was registered (FROM the author's file, relative) |
| `ollama-show.txt` | `ollama show` of the registered model: quantization Q4_0, blob sha256 = the file's, template source, BOS flag |
| `env-lm-eval.txt` | how the grader's venv was built, the GSM8K revision in its cache, its `pip freeze` |
| `dry-pass.txt` | the dry pass: all 1,319 questions through the runner against the scripted fake server, and the readout (50.04% = 660/1,319 scripted) |
| `rows/<arm>-sit<k>.jsonl` | (night) per question: doc id, messages sha256, the answer text, both filtered answers, target, both exact-match flags, made from lm_eval's own samples file |

Scripts: `scripts/gsm8k_quant_run.py` (run, smoke), `gsm8k_quant_readout.py`, `gsm8k_quant_compare.py`, `gsm8k_quant_prompts.py`,
`gsm8k_quant_fake_server.py`, `gsm8k_quant_common.py`. Tests: `tests/lab/test_gsm8k_quant_readout.py` (no lm_eval) and
`tests/lab/test_gsm8k_quant_lmeval.py` (drives the real lm_eval against the fake server; skipped without the venv).
