# gsm8k-quant

Lane gsm8k-quant (serving, reader question C2), written 16 Dec 2026 by `lab-inf-gsm8k-quant-1-prep` before any model call: does Kurt's own 4-bit llama.cpp file of Llama-3.1-8B-Instruct land on his GSM8K number on this laptop, and what do the mlx-community 4-bit and 8-bit packs of the same model do on the same 1,319 questions.

origin: {"kind": "paper", "url": "https://arxiv.org/abs/2601.14277", "label": "Kurt, 'Which Quantization Should I Use?' (Table 2 and Table 6): Llama-3.1-8B-Instruct as a Q4_0 GGUF file scores 75.66 ± 1.18 on GSM8K (5-shot, lm_eval v0.4.9.2, flexible-extract), F16 77.63, Q8_0 77.48; the GGUF files are public"}

For the operator (the inference knowledge page's `their number | ours`) and the GPU night `lab-inf-gsm8k-quant-2-night`, which
runs what this lane builds. Step 0's read is `docs/literature-2026-12-16.md` (2601.14277, 2610.31479 and 2604.18566 at [F]); none of
them reports GGUF Q4_0 against MLX 4-bit and 8-bit packs of Llama-3.1-8B on GSM8K, so this is not `published (...)`.

## Prediction

**(i) Arms and settings, fixed now.** One request at a time, `lm_eval` v0.4.9.2 task `gsm8k` unchanged (5-shot, its own sampler and
seeds `0,1234,1234,1234`, `max_tokens` 256, temperature 0, its stop strings), `--apply_chat_template` without
`--fewshot_as_multiturn`, backend `local-chat-completions`:
- **G** (the anchor's cell): the author's `Llama-3.1-8B-Instruct_q4_0.gguf` (revision `7bfe2128e5733c8d2eb7a33175e1bd1f07698409`,
  4,661,216,864 bytes, sha256 `f7ebc346ecc5b4b13b4bcdd8c9ee3913a27dae2495def098babf62694e34d153`, both checked 16 Dec 2026) through
  Ollama 0.40.22, `/v1/chat/completions`, registered as `llama31-kurt-q4_0`.
- **M4** and **M8** (the twist): `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit@241a666d` and `-8bit@142d4280` through `mlx_lm`
  0.31.3's server, `/v1/chat/completions`, from the lab's environment, offline (`HF_HUB_OFFLINE=1`), smallest prompt cache the
  server accepts.
- **The reference prompt** is the packs' own default chat template applied to what `lm_eval` sends (the paper names "the default
  Llama-3.1-8B-Instruct chat template"). The Ollama arm is made to render the same text (section 3.4 of the brief; the result is in
  the `twist:` line and, with the final Modelfile, in the dated amendment below the harness block).

**(ii) The numbers predicted** (written by the scope on 15 Dec 2026 before any run; copied unchanged): flexible-extract exact
match, percent of 1,319: **G 72.0 to 79.0** (their 75.66); **M4 71.0 to 78.0**; **M8 73.5 to 80.0**; **M8 − M4, paired: +0.5 to +4.0
points, unsure whether its interval excludes 0**; **G − M4: −2.0 to +3.0**; strict-match for G 12 to 26 (their 18.95); two sits
byte-equal on M4 and M8 (the lab's solo path repeated on its own exams); on G unsure (on 12 Dec one Ollama call with one seed gave
192, 117 and 69 output tokens in another lab). **Kill clause:** G outside 72.4 to 78.9 (their number ± 3.28, the unpaired 95% band
at n = 1,319 a side) is the finding "their cell is not reproduced on this laptop", and every later number then reads "not
comparable to Kurt 2601.14277"; an arm under its floor reads "not measured on this build".

**(iii) The three lines (R-lane-46).**
- `decides:` (a) the knowledge page's first anchored inference line: does the author's 4-bit file land on 75.66 here (arm G measures
  it); (b) the house rule "8-bit over 4-bit on mlx-community packs": M8 − M4 on the same 1,319 questions (both arms run): 3.5 points
  or more with an interval above 0, the rule holds on a public set; inside ±2.4, the rule's size does not carry over and the README
  rule gets that caveat in a later pull request of the operator's; in between, "not shown at this n"; (c) whether the lab may quote a
  GGUF paper's 4-bit number for its MLX 4-bit pack: G − M4 (both arms run), read with the same thresholds, and with the list of
  differences between the two arms (quantiser, runtime, and any prompt difference left). **Not decided by this run**, since no arm
  runs it: a GGUF 8-bit file, F16, Ollama's own `llama3.1:latest` conversion, any other model or task, tokens a second or energy as a
  claim (wall time is recorded, not posted), a batch.
- `control searched:` the scope's queries and findings (15 Dec 2026, no date limit): arXiv listing, newest first,
  `abs:MLX AND abs:GGUF AND abs:quantization` (2 results: 2609.37916, a tensor compiler; 2604.18566, above),
  `abs:"llama.cpp" AND abs:MLX AND (abs:accuracy OR abs:GSM8K)` (0), `abs:"Apple Silicon" AND abs:quantization AND abs:GSM8K` (0),
  `abs:GGUF AND abs:quantization AND abs:GSM8K` (0); web: "MLX 4-bit vs GGUF Q4 quantization accuracy comparison same model
  benchmark GSM8K" (closest: arXiv 2610.31479, MMLU on another model; no GSM8K pair found) and "mlx-community 4bit versus 8bit
  accuracy loss lm-eval GSM8K Llama-3.1-8B-Instruct" (no direct result; seen in the result list and not read: arXiv 2605.19645,
  2604.19884, 2411.02355). This lane's reading (16 Dec, `docs/literature-2026-12-16.md`): 2610.31479 at [F] has no GSM8K result and
  no Llama-3.1-8B build (Table 18: LFM2.5-8B-A1B on MMLU, GGUF Q4_0 54.0, MLX-W4 53.48, MLX-W8 55.71, ±0.8); 2604.18566 at [F] has no
  GSM8K and no Llama-3.1 (its own 53-item CLD task, 397B+ models, one run each); 2601.14277 at [F] ran no MLX build. What this run
  adds: this model, a generation task, an 8-bit MLX row, per-question pairs, two sits.
- `repeat smoke:` the night's first step: one question three times per arm at the run's own settings, a fresh load each.

**What this cannot say.** Which of quantiser, runtime or backend moves a G − M4 gap (they change together); anything about Kurt's
other cells; another model, task or machine; speed or energy.

## Mechanism

GSM8K with five shots is a multi-step arithmetic task, and Kurt's own sweep shows it is the most format-sensitive of his five
(Q4_0 75.66 and Q5_K_S 75.66 against Q4_K_M 77.41 and Q5_0 79.08, §4.2), so a 4-bit build costs a point or two against 8-bit and
the size of that cost depends on the quantiser, not only on the bits. The mlx-community packs are affine with groups of 64 (an
offset and a scale per 64 weights), which by the paper's own §2.1 argument (finer grouping and an offset reduce error at a fixed
bit width) should sit no worse than Q4_0 (symmetric, 32 weights a block, no offset); hence M4's band starts one point below G's and
G − M4 is centred slightly above 0. M8 against M4 changes only the bits; on the lab's own exams that bought 6 held-out cases of 55
(row `quant-…-llama-3.1-8b-instruct-8bit`), but those exams' rule checks were later found weak and the paper's own Q4_0 → Q8_0 step is
1.82 points, so the predicted gap is small and its interval may cross 0. Repeats: one request at a time on mlx-lm repeated verdicts
and token counts on the lab's exams (rows `champion-e4b-8bit`, `macos15-resit`), and the request carries `seed`, which by
`mlx_lm/server.py` (`_is_batchable` returns False when a seed is set) keeps every request off the batch path that row
`batch-invariance` showed does not repeat; Ollama's runner is not shown to repeat (12 Dec, another lab).

Kill: their ± 3.28 is the unpaired 95% band of the difference between two independent arms of 1,319 (√2 × 1.96 × 1.18 ≈ 3.27; the scope wrote 3.28 and the band 72.4 to 78.9 is kept as written).

**The lab's rule "mlx-lm on this machine only".** `CLAUDE.md` names hosted model calls as what that rule keeps out. Arm G is a second
local runtime (Ollama, which runs llama.cpp), which the rule did not foresee. The operator's go on the night item
(`lab-inf-gsm8k-quant-2-night`) is the go that rule asks for; this lane makes no model call.

## Harness block
anchor: Kurt, arXiv 2601.14277 v1 (11 Jan 2026) [F]; Table 2 and Table 6, row Q4_0, GSM8K flexible-extract exact match 75.66 ± 1.18 (strict-match 18.95 ± 1.08), 5-shot, lm_eval v0.4.9.2 task gsm8k v3; n = 1,319 from the dataset card (the paper prints none); the author's own Q4_0 file (sha256 f7ebc346…d153), GSM8K's own answers, lm_eval's own filter and metric. Not like for like: theirs ran on a Xeon CPU server through a backend the paper does not name, ours runs the same file through Ollama 0.40.22 on an M1 Pro; the weights are the same bytes.
twist: two more rows, the mlx-community 4-bit and 8-bit packs of the same model through mlx-lm 0.31.3. Against the anchor arm this changes the quantiser (affine, group 64, against llama.cpp Q4_0), the runtime, and nothing in the prompt text by construction: the GGUF's embedded chat template and the packs' template are the same bytes (sha256 e10ca381…4b65, read from both on 16 Dec), Ollama's import replaced it with its own template that drops the system block, so the Modelfile's TEMPLATE writes that block ("Cutting Knowledge Date: December 2023 / Today Date: 26 Jul 2024"), the user turn and the assistant header as the packs' template does for lm_eval's one user message, and the runtime adds the BOS token (tokenizer.ggml.add_bos_token true); what is left is that llama.cpp's tokenizer, not the packs' tokenizer, turns that text into tokens, and that Ollama's rendering can only be checked by prompt-token count on the night's smoke (no model call here); the backend (local-chat-completions) may also differ from the paper's, which it does not name. A difference between G and an MLX arm cannot be put down to any one of them. M8 against M4 changes one thing, the bits. Floor per arm: at least 95% of the 1,319 answers give the flexible-extract filter a number; below it the arm reads "not measured on this build".
seen before prediction: the published cells above and Q4_K_M 77.41; the lab's own rows for these two packs on its office exams (31 → 37 of 55 held-out, 14 of 83 verdicts flipped); arXiv 2610.31479 Table 18 (another model, MMLU); arXiv 2411.02355 Table 2 (8B, server packs, GSM8K 8-shot 82.9 against 82.8). No GSM8K score of either MLX pack and no score of this file on this laptop was seen.
answer key: their labels: GSM8K's reference answers, scored by lm_eval v0.4.9.2's own filters and exact_match. No model judge, no person.
set date vs cutoff: GSM8K is public since 2021; Llama 3.1's stated cutoff is December 2023, so the model may have seen the test questions. Contamination check: none; the comparison is between builds of one model, so exposure is the same on every side (the intake's reasoning, not the paper's).
detectable difference: at n = 1,319 and p near 0.76 one arm has a standard error of 1.18 points (95% half-width 2.32). (a) ours against their 75.66, unpaired because their per-question rows are not released: told apart from 3.28 points, seen with 80% power from 4.68: can settle a miss of 4.7 points or more, cannot tell a miss under 3.3 from none. (b) and (c), paired on the same questions: with 10%, 15%, 20% of questions answered differently by the two arms, told apart from 1.71, 2.09, 2.41 points and seen with 80% power from 2.44, 2.99, 3.45 (exact McNemar by simulation: power 0.98 and 0.80 at a 3.5-point gap, 1.00 at the lab's 10.9). Can settle a gap of 3.5 points or more; cannot settle a gap the size of the paper's own Q4_0 to Q8_0 step (1.82 points: power 0.29 to 0.52).
repeats: exact: two sits of all 1,319 questions per arm, compared byte for byte on every answer; where a pair differs, a third sit and the spread of three.

## Origin
origin: {"kind": "paper", "url": "https://arxiv.org/abs/2601.14277", "label": "Kurt, 'Which Quantization Should I Use?' (Table 2 and Table 6): Llama-3.1-8B-Instruct as a Q4_0 GGUF file scores 75.66 ± 1.18 on GSM8K (5-shot, lm_eval v0.4.9.2, flexible-extract), F16 77.63, Q8_0 77.48; the GGUF files are public"}

## Amendment, 16 Dec 2026 (lane `lab-inf-gsm8k-quant-1-prep`, after the build, before any run): the Modelfile and what renders the prompt
No number above changes. This note records section 3.4 of the brief; it was written after the prediction commit and before any
model call.

**What renders arm G's prompt.** `ollama show llama31-kurt-q4_0` reads `template source gguf_chat_template` both for the plain
import (`FROM <file>` only) and after the TEMPLATE below was added. By Ollama's source at tag v0.40.22 (`server/images.go`,
`selectedTemplateSource` and the `PreferChatTemplate` rule near line 902; `docs/openapi.yaml` line 651: "`gguf_chat_template` (the
runner renders the GGUF's embedded jinja)"), the runner prefers the GGUF's embedded jinja template when it has more capabilities than
the Go TEMPLATE (it has tools; ours has none) and `OLLAMA_GO_TEMPLATE` is not set (it is not, on the server running today). That
embedded template has the same sha256 as the packs' (`e10ca381…4b65`, read from both files on 16 Dec). So, by source and not yet by
a call, arm G renders the same template as M4 and M8, date block included, and the Go TEMPLATE below is a fallback that writes the
same text (checked against the packs' rendering on all 1,319 prompts by `scripts/gsm8k_quant_prompts.py`, a simulation of the Go
template read by hand). The `twist:` line's "the Modelfile's TEMPLATE writes that block" is therefore true only for that fallback;
its conclusion ("nothing in the prompt text by construction") stands either way. The plain import's own Go template (shown by
`ollama show --modelfile`) drops the system block; it would not have matched.

**BOS.** The embedded template writes `{{- bos_token }}` and the file says `tokenizer.ggml.add_bos_token true`. Whether the runner
then holds one BOS or two cannot be read without a call. Expected `usage.prompt_tokens` for the smoke question (doc 0) is **972**
(the packs' count with one BOS, `docs/probes/gsm8k-quant/prompts.tsv`); 973 on a fresh load would mean a doubled BOS, which is then a
prompt difference to list in the report. Compare on the first call after a fresh load only (a warm runner may reuse cached prefix
tokens and report fewer).

**Prompt facts from the recording** (`lm_eval` against the fake server, all 1,319, offline): every request carries
`max_tokens` 256, `temperature` 0.0, `seed` 1234, `stop` ["Question:", "</s>", "<|im_end|>"] (lm_eval "Cannot determine EOS string",
so no fourth stop); one user message per question (five shots and the question in one turn), content already trimmed; 1,319
distinct prompts; longest 1,429 tokens (doc 961), so `num_ctx` 4096 holds it plus 256.

**The Modelfile** (`docs/probes/gsm8k-quant/Modelfile`; `ollama create llama31-kurt-q4_0 -f Modelfile`; Ollama gave id
`fcc5fd456402`, quantization Q4_0, blob sha256 `f7ebc346ecc5b4b13b4bcdd8c9ee3913a27dae2495def098babf62694e34d153` = the file's):

```
FROM ./Llama-3.1-8B-Instruct_q4_0.gguf
TEMPLATE """<|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

<|eot_id|>
{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>

{{ .Content }}<|eot_id|>
{{- end }}<|start_header_id|>assistant<|end_header_id|>

"""
PARAMETER stop <|start_header_id|>
PARAMETER stop <|end_header_id|>
PARAMETER stop <|eot_id|>
PARAMETER num_ctx 4096
PARAMETER temperature 0
PARAMETER repeat_penalty 1.0
PARAMETER draft_num_predict 0
```

Why each parameter (Ollama `docs/modelfile.mdx` at v0.40.22, quoted): the three `stop` lines are those of the installed
`llama3.1:latest`. `num_ctx`: "Sets the size of the context window used to generate the next token. (Default: 2048)"; 2048 would
hold the longest prompt plus 256 (1,685) too, 4096 is the brief's floor. `temperature`: "(Default: 0.8)", and the file's own
metadata carries `general.sampling.temp` 0.6 (read from the GGUF header; Ollama reads it as generation defaults): not neutral, so
pinned to 0 (each request also sends 0.0). `repeat_penalty`: "(Default: 1.0, disabled)": neutral by the docs, pinned anyway because it
acts before the greedy pick. `draft_num_predict`: "Set to 0 to disable speculative drafting": no draft model here, pinned to 0.
Left at their defaults because they are neutral at temperature 0 (the greedy token always survives them): `top_k` "(Default: 40)",
`top_p` "(Default: 0.9)" (the file's `general.sampling.top_p` is also 0.9), `min_p` "(Default: 0.0)". `seed` comes with each request
(1234). Context size cannot be set through the OpenAI endpoint: "The OpenAI API does not have a way of setting the context size for a
model" (`docs/api/openai-compatibility.mdx`), hence the Modelfile.

**MLX arms.** `mlx_lm/server.py` (0.31.3) builds the prompt with `tokenizer.apply_chat_template(messages, add_generation_prompt=True)`;
the server is started with `--prompt-cache-size 0`, which argparse accepts and which `LRUPromptCache.insert_cache` (`models/cache.py`)
evicts at once (`len(self._lru) > self.max_size`), so no KV cache is reused between questions. Requests carry `seed`, so
`_is_batchable` (`server.py` line 686: `... and args.seed is None`) is False and each request takes the sequential
`stream_generate` path, never `BatchGenerator`. The body's model is `default_model`, which the server maps to its `--model`.
