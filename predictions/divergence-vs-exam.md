# divergence-vs-exam

Lane 24, written 9 Dec 2026 by the scope job `ls-followup-companies-tech-scope-2026-11-24`, before any model was loaded. Lane serving,
reader question C2. Origin: the object in the brief. Committed 10 Dec 2026 by `lab-inf-24-divergence-vs-exam`, still before any model
was loaded; the stub below is unchanged (no committed results file settles any of its "unsure" numbers: no row of this lab holds a
log-probability).

origin: {"kind": "inbox", "url": "https://fireworks.ai/research/llm-quantization-quality-kl-divergence", "label": "a smaller version of Fireworks' own tech: 'How Fireworks evaluates quantization precisely and interpretably' (1 Aug 2024), read in full 24 Nov 2026"}

**Environment, recorded before any load (10 Dec 2026).** macOS 27.2.1, Apple M1 Pro 16 GB, mlx 0.32.2 / mlx-lm 0.31.3 (the
`requirements.txt` pins). Snapshots in the Hugging Face cache: `gemma-4-e2b-it-bf16@fb0b166b`, `-8bit@03dcf209`, `-4bit@23876752`
(the `model.snapshot` of the three committed results files). Wilco at the pin `62fcd449` through a read-only pin clone
(`verify_pin()` returned `[]`). Swap at lane start: used 390.69 MB.

**Literature (step 0).** `docs/literature-2026-11-24.md` source 6 (Fireworks, [F]) and source 10 (Dutta et al. 2407.09141, [F,
definitions and headline]), and its sections 5 and 6. Fireworks' "< 0.007" is their rule of thumb ("we generally see that KL
divergence of < 0.007 results in high-quality deployments"), with no table behind it: it is set beside our numbers as their words,
never as a pass mark for our packs. Dutta's "flips" count correct → incorrect only and are not our "verdict differs".

## Prediction
**Names.** *Rejection*: at a generated position, the scored pack's top token is not the reference's token (Fireworks' word).
*Divergence*: KL(reference ‖ scored pack) in nats at a generated position, over the reference's top 16 tokens, both renormalised
(their recipe; they do not state the direction, this is ours). *Verdict differs*: the exam's pass or fail for a case is not the same
for two packs, in the committed results, load 0.

**Arms.** mlx 0.32.2 / mlx-lm 0.31.3, cached files only, temperature 0, one fresh process per arm. (R) one greedy load of
`mlx-community/gemma-4-e2b-it-bf16` over the 83 cases through the lab's own sit loop, with the token ids and, per generated position,
the top 16 log-probabilities recorded. (Q8) `gemma-4-e2b-it-8bit` and (Q4) `gemma-4-e2b-it-4bit`, each forced over R's prompts and
R's tokens one token at a time through the library's own generation loop (a sampler that returns R's next token whatever the pack
prefers), recording at every position the pack's log-probabilities on R's top 16 and its own top 16; Q4 also on Q8's top 16, so
8-bit against 4-bit can be read along the same path. No exam is re-sat for the quantised packs: their verdicts are the committed ones.

**Numbers (the scope job's guesses; unsure on all of them, no row of this lab has a log-probability in it).**
- R gives the committed 16-bit verdicts on 83 of 83 cases and the same per-call token counts on at least 80.
- Mean divergence over generated positions: 8-bit 0.0005 to 0.006, 4-bit 0.03 to 0.25, the 4-bit at least 10 times the 8-bit. So the
  8-bit sits under Fireworks' 0.007 and the 4-bit over it, while 7 of 83 verdicts differ for the pack under the line.
- Rejection rate: 8-bit 0.5 to 3 %, 4-bit 6 to 20 %. Cases with no rejection at all: 8-bit 0 to 10 of 83, 4-bit 0 to 2.
- Per case, the mean divergence over all generated positions as a score for "verdict differs": AUC 0.55 to 0.75 for the 4-bit against
  the 16-bit (11 of 83 differ) and for the 4-bit against the 8-bit (16 of 83), 0.45 to 0.70 for the 8-bit against the 16-bit (7 of 83).
  The decider does not flip; chance that it does, about 1 in 7. Bootstrap, 10,000 resamples of cases, seed 24, 95 % interval.
- Secondary, posted either way: the same AUC on answer-channel positions only, and on the count of rejections.

**Decider (from the brief).** Admission of a new local pack flips from "every new quantised pack sits the exam" to "a divergence
check first, the exam only above the line" only when the per-case divergence of the 4-bit pack separates the cases whose verdict
differs with AUC ≥ 0.80 and a bootstrap lower bound above 0.60, against the 16-bit reference AND against the 8-bit, and the 8-bit
comparison points the same way (AUC above 0.5). Otherwise the divergence number is posted beside the exam as a description, never
as a gate.

**Kills.** (1) R's verdicts differ from `results/quant-gemma-4-e2b-it-bf16.json` load 0 on more than 3 of 83: the reference is not the
committed one, no divergence is set against the committed exam, the post is the moved cases. (2) Forcing is not generation: on the
gate, a pack forced over its own tokens does not return its generation-time top-16 log-probabilities exactly; then that floor is
measured on all 83 cases for the 16-bit and posted, and any pack whose mean divergence is under 10 times the floor is "not resolved".
(3) Divergence does not rank the 4-bit further from the 16-bit than the 8-bit: the rebuild is wrong or a pack is mislabelled; post
that and stop.

**What this cannot say.** Which pack is better: a distance has no direction, and the exam puts the 8-bit above its reference. Nothing
about the e4b the flows use (its 16-bit pack does not fit this machine), about GGUF packs under Ollama (the flow arm of lane 10 did
not carry the bit-width rule over), about Fireworks' own quantisation levels or their MMLU row. One model family, 83 cases, 7, 11
and 16 differing verdicts: the intervals are wide and a count is not a rate.

## Mechanism
Fireworks' argument: a task score is noisy, so measure the distribution directly, on the reference's own tokens. Here the exam is
not noisy on a re-run (0 of 83 unstable on every pack), yet the 8-bit and the 16-bit disagree on 7 verdicts: a verdict turns on a
few near-tied tokens early in a long answer, and after the first rejection the pack's own free run leaves the reference's path,
which a forced pass never follows. So divergence along the reference's path should order the packs by distance (kill 3) and should
tell only loosely which cases flip. A case with no rejection is the exception: its free run is the reference's text, token for
token, so its verdict cannot differ. Dutta et al. (2407.09141, [F]) report flips of "up to 13.6%" with accuracy near unchanged and a
rank correlation of 0.981 between KL and flips across models on MMLU: across packs, not per case.
