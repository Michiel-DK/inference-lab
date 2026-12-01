# early-exit-settle

Lane 18 (stub written 25 Nov 2026 by the scope job `labs-tech-scope-2026-11-25-second-pass`; this file committed 1 Dec 2026 by
the lane, before any model is loaded): where a 2B Gemma's generated tokens settle through the plain logit lens, and an upper bound
on the share of **layers** a perfect per-token exit rule could skip. Reader question C2, lab path (no client claim, no speed claim),
publish level. It measures no speed and changes no output: every layer runs on every token.

origin: {"kind": "paper", "url": "https://arxiv.org/abs/2603.21365", "label": "RightNow AI, TIDE: Token-Informed Depth Execution for Per-Token Early Exit in LLM Inference (22 Mar 2026); repo RightNow-AI/TIDE (Apache-2.0): routers at every 4th layer trained on cosine_sim(layer_l, last) > 0.98, exit at router score > 0.85, A100 only (README read 25 Nov 2026)"}

**Environment, recorded before the load (1 Dec 2026).** macOS 27.2.1, mlx 0.32.2, mlx-lm 0.31.3 (the `requirements.txt` pins),
Apple M1 Pro 16 GB. Snapshot `mlx-community/gemma-4-e2b-it-8bit@03dcf209` = lane 04's `model.snapshot` in
`results/quant-gemma-4-e2b-it-8bit.json`. Wilco at the pin through the clone `.claude/worktrees/wilco-pin-62fcd449`. Swap before the
run: 1,114 MB of 2,048 MB used (`sysctl vm.swapusage`); the 2 GB stop is growth over the value at the start of each script.

## Amendment of 27 Nov 2026 (copied unchanged from the lane brief, before this commit)

**Amendment (27 Nov 2026, operator decision `lab-inf-17-lit-early-exit-cost-amend18`, A: amend).** Lane 17's full read
(`docs/literature-2026-11-26-early-exit-cost.md` in this lab, the section that sets lane 18 against the papers) asks for these changes. Make them
openly: copy this paragraph into the prediction file as a dated note above the stub, before the prediction commit. (1) Call the
cosine arm "TIDE's convergence label", not an exit rule. (2) Post both settle layers from the one pass: first-agree and
prediction-depth. (3) The KV boundary is layer 14. (4) Live checkpoints start at layer 11. (5) Say "layers", never "compute"
or a speed claim. Use the read's own wording where it gives one; where the read and this paragraph differ, the read wins and the
report says so.

## Amendment of 30 Nov 2026 (operator, on merging inference-lab #19: "merge, corrected"), applied 1 Dec 2026 before this commit

Section 3 of `docs/literature-2026-11-26-early-exit-cost.md` was read in full. Every concrete change is applied here; the stub
below is kept word for word, and where it and this note differ, **this note wins** (the read's wording, as the 27 Nov note asks).
The read and the 27 Nov paragraph do not disagree on any point.

1. **TIDE's "98–99% of tokens exit early" is not a saving.** It is a count of exits at TIDE's last checkpoint, which is the last
   layer (L31 of 32), so it skips no layer (read §2.1, Table 5). Nothing in this lane is set beside it, or beside CALM's 1.53
   layers or ×5.2, or LayerSkip's speedups (read §6, "May not").
2. **The cosine arm is named "TIDE's convergence label (oracle version)".** `cos(h_l, h_34) > 0.98` at a checkpoint is the
   *training label* of TIDE's routers (`calibrate.py:89-100`), not TIDE's exit rule (router probability > 0.85, `runtime.py:174`,
   with `min_layers = 8`), and not CALM's hidden-state saturation (cosine to the *previous* layer, CALM §3.5). Wherever the stub
   says "TIDE label", "TIDE's cosine rule" or "mis-exit", read "the convergence label fires" and "a firing whose lens top-1 differs
   from the final top-1". The operator's third decider clause ("TIDE's cosine rule exits on a different top-1 token for under 1%
   of answer tokens") is evaluated on that label and reported as such.
   **CALM-style arm added (descriptive):** at the same checkpoints, `cos(h_l, h_{l-1}) > 0.98` (CALM's saturation measure with
   TIDE's threshold; CALM calibrates its own thresholds, so this is not CALM's rule either). Band: **unsure.** Direction guessed
   from CALM's own Table 2 ("often falls bellow the static baseline"): it fires earlier than the convergence label and its firings
   disagree with the final top-1 more often. Posted with the label's numbers, no decider rides on it.
3. **KV boundary is layer 14** (read §2.7, `gemma4_text.py:183, 434-442`): layers 0–14 own the 15 caches; sliding layers 15–34
   read layer 13's KV and full-attention layers read layer 14's. A token whose settle layer is **14 or later** leaves no KV hole.
   The stub's band "settled at layer 15 or later: at least 85%" stays the pre-registered number and is scored as written; the
   share at **14 or later** is posted beside it (it is ≥ the share at 15 by construction). The operator's decider is evaluated
   **both** as written (≥ 90% at 15) and as amended (≥ 90% at 14); neither replaces the other in the report.
4. **Checkpoints.** TIDE's spacing on 35 layers gives 3, 7, 11, 15, 19, 23, 27, 31. **Live** checkpoints (TIDE's `min_layers = 8`)
   are **11, 15, ..., 31**; 3 and 7 are posted as extra. On 35 layers the last checkpoint (31) is not the last layer (34), so on
   this model the label is not trivially true at the last checkpoint, unlike TIDE's three models. "Fires before layer 31" = at a
   checkpoint ≤ 27; posted for all checkpoints (3..27) and for live ones (11..27).
5. **"Oracle saving" is a share of layers**, (34 − settle) / 35, an upper bound. Never "compute" (layers 15–34 have a
   double-width MLP and no K/V projection, so a layer is not an equal share of FLOPs) and never speed (no layer is skipped).
6. **Two settle layers from the one pass.** **Prediction depth** (tuned lens §5.4, measured here with the *plain* logit lens) = the
   stub's "settle layer": smallest l from which the lens top-1 equals the final top-1 at every layer l..34. **First-agree**
   (CALM §3.3.1's oracle) = smallest l at which the lens top-1 equals the final top-1, whatever later layers do. First-agree ≤
   prediction depth by construction. The stub's bands apply to prediction depth; first-agree has **no band** (posted
   descriptively).
7. **Lens and its bias.** The lens is the plain logit lens through the model's own head: `embed_tokens.as_linear(norm(h_l))`, the
   tied embedding and the final RMSNorm; softcap is monotone and does not change top-1. A model not trained for early exit is
   biased at intermediate layers through the final head (tuned lens §2, Figure 3: 4 to 5 bits of KL on GPT-Neo 2.7B; LayerSkip
   Table 1), so the plain lens **understates** early agreement and every settle layer here is an upper bound on lateness. No [F]
   source gives the size of that bias on a Gemma; none is claimed.

**Operational definitions fixed before the run (not in the stub; they fill what it left open).**
- **Channels**, per generated token, from the tokenizer's `think_start` / `think_end` at runtime and the state machine of
  `lab/metering.py:split_thinking`: `thinking` (inside the thought channel), `answer` (outside it), `marker` (the start and end
  marker tokens themselves), `end` (the stop token on a `stop` call). "Answer and thinking tokens together" (the decider's pool)
  = `thinking ∪ answer`; `marker` and `end` are counted apart and are in "all generated tokens".
- **JSON punctuation and whitespace**: an answer-or-thinking token whose decoded text, with whitespace removed, is empty or
  consists only of the characters `{ } [ ] : , "`.
- **Final-layer margin**: top-1 minus top-2 of the **softcapped** final logits (the distribution the model samples from), in
  nats; near-tie = margin ≤ 0.375 (LESSONS "spec" row).
- **Teacher-forced pass** = prompt ids plus generated ids, fed in chunks of 2,048 through `make_prompt_cache` (the same prefill
  step `stream_generate` uses), calling the language model's own `__call__`; reference mismatches are also posted split at
  position < 512 and ≥ 512 into the call's sequence, to show a sliding-window fault if there were one.

**What is posted if the prediction holds or fails alike.** Per channel: median and histogram of both settle layers, oracle saving,
the share settled at ≥ 14 and ≥ 15, reference mismatches with their margins, the label's firing and disagreement rates, the CALM-style
arm's; the decider's three clauses as written and as amended.

## Prediction

> # early-exit-settle
>
> Lane 18, written 25 Nov 2026 by the scope job `labs-tech-scope-2026-11-25-second-pass`, before any model was loaded. Reader question
> C2. Origin: the object in the brief.
>
> ## Prediction
> **What runs.** (1) One greedy load of the 8-bit e2b over the 83 cases of the three exams (train and held-out), the lab's own adapter
> and prompt, temperature 0, recording every generated token id, thinking and answer channels split as `split_thinking` does.
> (2) Per case, one teacher-forced forward pass over prompt plus the recorded output, with each decoder layer wrapped to record its
> output `h`. At every generated position and every layer l (0..34): the lens logits `embed_tokens.as_linear(norm(h_l))` (softcap is
> monotone, so top-1 is unaffected and it is skipped), their top-1 id, and `cos(h_l, h_34)`. A token's **settle layer** is the
> smallest l from which the lens top-1 equals the teacher-forced layer-34 top-1 at every layer up to 34 (the reference is the
> teacher-forced pass, not the generated id: a multi-token forward is not the single-token decode's arithmetic on these packs, LESSONS
> "spec" row). **Reference mismatches** = positions where the teacher-forced layer-34 top-1 differs from the generated id, counted and
> posted with their final-layer margin; predicted 0% to 3% of positions, all at margins under 0.5 nats. **Oracle saving** = mean over tokens of
> (34 − settle) / 35. **TIDE label** at checkpoints l = 3, 7, ..., 31: exit at the first checkpoint with cos > 0.98; a **mis-exit** is
> an exit whose lens top-1 differs from the final top-1.
> **Numbers (the scope job's guesses, all unsure):**
> - Median settle layer: answer tokens 27 to 33; thinking tokens 24 to 32; JSON punctuation and whitespace at or below 20 for at
>   least 60% of them.
> - Oracle saving over all generated tokens: 12% to 30%; on answer tokens alone: 5% to 20%.
> - Settled at layer 15 or later (the KV-shared block): at least 85% of tokens.
> - TIDE's label fires before layer 31 on 0% to 20% of tokens (the residual stream of a Gemma grows, so cosine to the last layer stays
>   low until late); among those exits, mis-exits on 0% to 5%.
> **Kills.** (1) The wrapped model's last-layer logits are not identical to the stock model's on the gate case: the instrument is
> broken; nothing is posted but that. (2) The greedy load's verdicts differ from `results/quant-gemma-4-e2b-it-8bit.json` on any of
> 83 cases: the post is the moved count and its cause, no settle table (LESSONS row "champion-e4b-8bit": greedy repeats were
> identical across processes, so a move is a finding about the runtime, not noise).
> **What this cannot say.** Nothing about speed (no layer is skipped), nothing about a trained router (the oracle is perfect by
> definition), nothing about an answer after a real exit (a skipped layer changes later tokens' context; this lane reads only the
> full-depth run). The plain lens understates early agreement (tuned-lens row, lane 17), so settle layers are an upper bound on
> lateness. One model, one pack, one runtime.

No "unsure" in the stub is filled: no committed results file settles a settle layer, a margin or a cosine (lane 04's file holds
verdicts and token counts only). Lane 04's per-call `gen_tokens` (load 0) is the reference the recorded token ids are counted
against.

## Mechanism

> Format tokens are predictable from the prompt and settle early; content tokens (a label, a name, a number) are decided late. Gemma 4
> E2B's last 20 layers read earlier layers' KV and write none, so a token that leaves at layer 15 or later leaves no hole a later token
> would read; before layer 15 it would. That is the reason an exit rule might be cheaper to build on this architecture than on TIDE's
> models, and the reason the lane reports the share past layer 15.

Amended per note 3: the boundary with no hole is **layer 14** (layer 14 is the last full-attention cache owner; a token that ran
it has written every entry layers 15–34 read). The stub's "15" is safe and one layer conservative.

**Decider (operator, as briefed), restated for scoring.** Queue a real early-exit lane when, on thinking ∪ answer tokens: oracle
saving (prediction depth) ≥ 25% AND ≥ 90% settle at ≥ 15 (as written; ≥ 14 as amended) AND the convergence label fires with a
lens top-1 different from the final top-1 on < 1% of answer tokens. Close early exit when the oracle saving is < 10%. Between the
two, the report says which clause held and the operator decides.
