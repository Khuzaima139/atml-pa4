# Task 3 protocol: draft-model distillation for speculative decoding

Fixed on 2026-11-28, before any Task 3 model output exists. Later rules are added as dated amendments (AM1, AM2, ...), each committed alone before the code that uses it. Sources: docs/ATML_PA4.txt (Task 3 section), data release external/atml-pa4-datasets at commit 6a0a9ec, model revisions in data_lock/local_source_revisions.json.

## 1. Settings fixed by the manual
- Target and teacher: Qwen2.5-1.5B-Instruct, FP16, frozen. Draft and student: Qwen2.5-0.5B-Instruct, FP16 frozen backbone, LoRA r=8, alpha=16, dropout 0 on q_proj, k_proj, v_proj, o_proj; FP32 adapters and optimizer states.
- Seeds 6304 and 6305; methods off-policy and on-policy; each run starts from the original student.
- Quota per run: 40,000 teacher-scored response tokens (30,000 mathematics, 10,000 short form). Caps: 192 mathematics, 32 short form. Temperature 1, top-p 1.
- AdamW, LR 3e-4, weight decay 0.01; FP16 autocast with dynamic gradient scaling; unscale before clipping; global norm 1.0; microbatch 1; one update per 256 scored tokens; KL normalised by supervised tokens per update.
- Loss: forward KL(p_teacher || q_student) over the full vocabulary at every supervised response prefix.
- Held-out: 120 prompts (60 GSM8K test, 60 short form: 30 familiar templates, 30 shifted templates). Gamma in {2, 4}, two paired repetitions. Speed benchmark cap 64, EOS-aware. Answer-quality caps 512 mathematics, 32 short form. Fixed-64 diagnostic on 24 mathematics prompts, EOS ignored for timing only.
- Sampler test: three-symbol Markov toy, length 3, 100,000 fixed-seed sequences, all expected counts >= 10, correct sampler not rejected at p < 0.01, residual-replaced-by-p sampler rejected at p < 0.01, joint-sequence probabilities shown.

## 2. Decisions
D1. Prefix banks (i) teacher and (ii) original_draft are produced by our own committed generator. The release script (external/atml-pa4-datasets/scripts/setup_data.py, --prefix-banks, lines 106-150) raises ValueError at generate(generator=...) under transformers 4.57.1, and it merges the models' generation_config (repetition_penalty 1.1), which is not the temperature-1, top-p-1 law of the manual and would make banks (i) and (iii) differ by construction. Our generator keeps everything else from the release script: the 120 held-out prompts (60 GSM8K test questions as GSM8K-{order:04d}, 60 short_test inputs), a single user message with the chat template, one generation per prompt and bank with at most 192 new tokens, seed 6304 + 10007*j (+0 teacher, +123 original_draft) for prompt index j, positions drawn with random.Random(f"PA4-banks-v1:6304:{pid}:{bank}") in bins (1,16,8), (17,32,8), (33,64,16), (65,192,16) as min(n, available) sorted positions, and position p storing the prefix seq[:p-1]. Recorded as a deviation.
D2. Bank (iii) exact_spec_original_gamma4 is produced by our exact speculative sampler with the original student at gamma 4, same prompts and position scheme as D1, seed 6304 + 10007*j + 456. It is generated only after the toy test, the negative control and the cache, bonus, EOS and cap tests pass and results/task3/sampler_check.json is committed, and after the real-model preflight passes.
D3. All sampling (teacher collection, on-policy rollouts, banks, speculative decoding, target-only reference, standalone evaluation) uses one shared function: fp32 softmax of logits / 1.0 over all 151,936 rows, no top-k, no top-p filtering, no repetition penalty, torch.multinomial with an explicit torch.Generator per sequence. model.generate is not used for sampling. Batch size 1 everywhere, so no padding exists.
D4. Input format: the chat template with add_generation_prompt=True and no explicit system message, so the template's default Qwen system message is present for every model and condition. Identical for teacher and student (token IDs verified identical on all 920 prompts).
D5. EOS: generation stops at the first token in {151645, 151643}. The EOS token is part of the response; the position that predicts it is supervised and scored. A response that hits its cap has exactly cap response tokens and termination reason "cap".
D6. Vocabulary: KL, TV, greedy agreement and sampling use all 151,936 lm_head rows of both models.
D7. Training schedule (both methods, per training seed s): each category (mathematics 500, short form 300) has its own permutation drawn with seed s, cycled in that order, reusing prompts after exhaustion. Each presentation takes the next prompt from the category with the smaller fraction of its quota filled (mathematics on ties). A category stops when its quota is met; the response that crosses a quota is scored only up to the quota and recorded as truncated. On-policy and off-policy runs with the same seed use the identical schedule.
D8. Off-policy collection: one frozen teacher collection shared by both seeds, generated before training with collection seed 6304: one response per mathematics prompt (K=1) and 16 per short-form prompt (K=16), response k of prompt i with a rollout seed derived deterministically from (6304, prompt ID, k). The n-th presentation of prompt i in a run uses response (i, n mod K); any wrap-around is recorded. Stored per response: source ID, k, rollout seed, response token IDs, termination reason, length.
D9. On-policy rollouts: generated by the current student (adapters active, no gradient, eval mode) when the presentation starts, temperature 1, top-p 1, caps 192 and 32, rollout seed derived deterministically from (training seed, presentation index). Stored as in D8 plus the index of the last completed update.
D10. Update rule: supervised positions are consumed in schedule order and every update contains exactly 256 scored positions, except the final update of 40,000 - 156 x 256 = 64 positions. A response whose positions cross an update boundary is split; its remaining positions are recomputed with the updated student in the next update. 157 updates per run. Skipped updates are detected from a drop in the gradient scale or a non-finite clip norm after unscaling and recorded with their index; they still consume their positions.
D11. Training data: all 500 GSM8K training IDs and all 300 short-form training examples, including the 4 duplicate inputs, used as given. The 3 shifted test templates never enter training.
D12. LoRA: peft==0.22.0 in the Mac and Kaggle requirements, torchao uninstalled on Kaggle, peft default initialisation (B = 0) under torch seed = training seed. The adapter after update 157 is the only checkpoint evaluated; no checkpoint selection.
D13. Fixed-64 diagnostic: the 60 GSM8K test IDs in manifest order, permuted with numpy default_rng(6304), the first 24 kept, saved as task3/fixed64_ids.json and committed before any held-out output exists.
D14. Own-student banks: one per trained student (4 banks), generated by that run's merged final draft with the D1 prompts and position scheme, seed 6304 + 10007*j + 1000 + r for runs r = 1..4 (off-policy 6304, off-policy 6305, on-policy 6304, on-policy 6305), producing checkpoint recorded. All five drafts (original and the 4 trained) are evaluated on all 7 banks with identical prefix IDs.
D15. Speed benchmark: per (prompt, repetition) one sampling seed shared by all drafts and the target-only run. Each speculative run has an adjacent target-only run on the same prompt and seed (immediately before in repetition 1, immediately after in repetition 2). Draft order is rotated by a 5 x 5 Latin square over prompts and recorded. 3 warm-up generations per model before timing. Merged drafts are primary; one unmerged adapter (off-policy seed 6304) is timed separately.
D16. Rounds near the cap: a round proposes k = min(gamma, r) tokens, r the remaining allowance; tokens beyond the cap or after EOS are discarded, and the bonus token is skipped when it would exceed the cap.
D17. Standalone accuracy: each of the five drafts generates with D3 sampling at caps 512 and 32, two repetitions, seeds shared across drafts. Mathematics extraction: the number after "####" if present, else the last number in the response, commas removed. Short form: exact match after stripping whitespace, plus per-template format compliance by a regex derived from each template's instruction. Extractor and regexes are committed with one scorer identifier, checked to accept 100% of gold answers, before any model output exists. Unextractable and truncated responses stay in every count.
D18. Uncertainty: paired percentile bootstrap over prompts, 10,000 resamples, seed 6304; repetitions averaged within a prompt first; each training seed reported separately.
D19. Qualitative selections, chosen by rule from committed outputs: (a) aligned prefix-level disagreements: in each workload group (mathematics, familiar, shifted), on bank (i), the 2 positions with the largest TV difference between on-policy and off-policy (seed 6304) and the 2 with the largest TV reduction from the original to off-policy seed 6304, with the top-5 tokens of each model; (b) matched continuations: for gamma 4, repetition 1, original draft, in each workload group the prompt with the median measured speedup and the prompt with the lowest, shown for all five drafts and the target-only run.
D20. Merged versus unmerged check: max abs logit difference on the first 4 mathematics and first 4 short-form prompts of the seed-6304 schedule, per run.

## 3. Metric definitions
- Proposed: draft tokens generated in a round (k). Examined: proposals that underwent the acceptance test (accepted + 1 if a rejection occurred). Accepted/examined and accepted/proposed are pooled over rounds per condition.
- Mean accepted prefix per verification: accepted proposals / verification passes.
- Target passes per output token: verification passes / output tokens, excluding prefill (reported separately).
- Draft forward passes: every draft forward call, including catch-up feeds after full acceptance.
- Per-round time decomposition (CUDA-synchronised): draft proposal, target verification, acceptance and residual sampling, cache rollback or advancement. Prefill and remaining host time reported separately.
- Isolated decode cost: one-token decode step of each model at context lengths 64, 128, 256 and 512, 5 warm-up and 20 timed repetitions; target verification passes over gamma + 1 tokens at the same lengths.
- c: draft step time / target step time (medians, matched context length). v_gamma: target verification-pass time / target step time. alpha_hat: accepted/examined per condition. S_hat from the manual's formula with these; break-even alpha solved numerically on [0, 1], or "none".
- Measured S_gamma: per-prompt target-only time / speculative time (paired), plus tokens per second.
- Bank metrics per position: forward KL, reverse KL, TV, expected acceptance 1 - TV, greedy agreement; token-weighted means with the same denominators for every draft.
- Consistency check (i) versus (iii): per prompt, mean target entropy over saved positions, mean original-draft 1 - TV, response length and EOS within 64; bootstrap over prompts of the (iii) minus (i) difference.
- Deployment break-even: total distillation cost (teacher collection, rollouts, teacher scoring and training, merging) divided by the measured per-request time saved, against the original draft and against target-only; "none" if no saving.

## 4. Construction facts (not findings)
- CF1. All runs have 157 updates by D10; any difference is skipped updates only.
- CF2. Expected acceptance equals 1 - TV by identity.
- CF3. Banks (i) and (iii) follow the same law; a systematic gap indicates an implementation or evaluation problem.
- CF4. Speculative outputs follow the target law for every draft; speculative output quality is never used to rank drafts.
- CF5. accepted <= examined <= proposed; target passes per output token >= 1/(gamma+1).
- CF6. Short-form responses are short: bins [33,64] and the 65-192 bank hold mostly or only mathematics. Every bin reports its n; empty cells stay empty.
- CF7. The 64-token cap truncates most mathematics responses (52 of 60 gold solutions are longer), so EOS effects in the speed benchmark come mainly from short form.
- CF8. With B = 0 at initialisation every student equals the original before update 1.
- CF9. Off-policy seeds share one collection; their differences come from schedule order and LoRA initialisation only.
- CF10. Resolution: 60 items per domain (1 item = 1.67 pp), 30 per short-form template group (3.33 pp).

## 5. Predictions with rivals
Verdict rule: supported if the predicted direction holds for both training seeds and the paired 95% bootstrap interval excludes 0 for both (for the original draft alone, its single interval); contradicted if the opposite holds under the same rule; otherwise inconclusive.
- P1. Both distilled drafts have lower forward KL and higher 1 - TV than the original on bank (i). Rival: no change, because 40,000 tokens of attention-only LoRA cannot move the next-token distribution measurably.
- P2. The on-policy minus off-policy difference in 1 - TV is larger on student-produced banks (bank (ii) and the own-student banks) than on bank (i). Rival: the difference is the same on every bank, because 0.5B and 1.5B Instruct prefixes are similar enough that prefix source does not matter.
- P3. The gain in 1 - TV over the original is smaller on shifted short-form templates than on familiar ones. Rival: equal gains, because what is learned is not template-specific.
- P4. In speculative trajectories, acceptance at proposal depth >= 2 (given earlier acceptance) exceeds depth-1 acceptance, so the i.i.d. alpha model with depth-1 alpha underpredicts the mean accepted prefix. Rival: acceptance is independent of depth.
- P5. Measured c >= 0.5 on the T4 at batch 1, and the original draft's measured S_4 < 1. Rival: c < 0.5 and S_4 > 1.
- P6. Measured S_gamma is below S_hat_gamma for every draft and gamma. Rival: |S - S_hat| / S_hat < 5%.
- P7. For every draft, S_2 >= S_4. Rival: S_4 > S_2 for the distilled drafts, because higher acceptance makes longer proposals pay.

## 6. Order of work
1. Sampler, toy test, negative control, cache, bonus, EOS and cap tests (CPU), committed.
2. Real-model preflight (Kaggle).
3. Banks (i), (ii), then (iii); task3/fixed64_ids.json and the scorer committed before any held-out evaluation.
4. Teacher collection, the four training runs, merging and merged-versus-unmerged checks.
5. Own-student banks, bank evaluation, speed benchmark, fixed-64 diagnostic, standalone accuracy.
6. Analysis from committed results only.

## AM1 (2026-11-28, before any real-model run)
- Preflight pass rule: for both models in FP16, max abs logit difference <= 0.25 and max TV <= 0.01 between split-prefill and full forward and between crop-and-reforward and fresh forward, on the first 2 GSM8K and first 2 short-form training prompts extended by up to 32 sampled tokens, with cache lengths checked after every speculative round.
- If a residual is all zero the sampler falls back to p and records it; this event has probability zero under exact arithmetic and is counted in every run.
- Learning rate: constant 3e-4 for all 157 updates (the manual specifies no schedule or warm-up).
- Held-out guard: a committed hash list of the 120 held-out prompts; training and collection processes refuse to load any listed item and record every held-out file open in their run JSON.
- Own-student banks (D14) are generated in the same notebook as training, right after each run's merge.

## AM2 (2026-11-28, after the first notebook 1 preflight, before any bank, training or evaluation output)
- Observed on Kaggle (T4, FP16): split-prefill versus full forward gave max abs logit difference 0.395 and max TV 0.0467 (target) and 0.18 and 0.0499 (draft), with argmax agreement 0.995; crop-and-reforward and speculative-cache checks gave max TV <= 0.0071 and correct cache lengths. The AM1 FP16 bound (0.25, 0.01) was set without real-model data and is replaced.
- Equivalence is established in FP32: the same four comparisons for both models with max abs logit difference <= 0.01 and max TV <= 0.001, plus the cache-length check. Failure stops the notebook.
- FP16 (the precision of every experiment) is checked for gross errors only: max TV <= 0.1 and argmax agreement >= 0.98 on every comparison, plus the cache-length check. Max and mean abs logit difference, max and mean TV and argmax agreement are recorded for both precisions and reported as the numerical difference between FP16 kernel paths.
- The speculative bank and every later stage require a preflight record whose FP32 and FP16 rules both pass.

## AM3 (2026-11-28, after notebook 1 version 3 stopped at the commit check in setup, before any FP32 model output exists)
- Notebook 1 version 3 stopped in setup because it was built with an abbreviated commit hash; no model was loaded. The notebook builder requires a full 40-character commit hash.
- Each preflight bound sits between the numerical-noise scale and the bug scale with a margin on both sides. A position or cache error changes logits by whole units, gives max TV in the tenths and changes the argmax on a large fraction of rows.
- FP32 equivalence: max abs logit difference <= 0.05 and max TV <= 0.001 on every comparison. The AM2 bound of 0.01 was set about one order of magnitude above an FP32 noise level that had not been measured.
- FP16 gross-error bound: max TV <= 0.2 and argmax agreement >= 0.9 on every comparison. Observed FP16 noise (AM2): max TV 0.050, argmax agreement 0.995. The speculative-cache comparison has one row per speculative round, a few dozen rows per model, so each near-tie argmax flip moves agreement by several points; 0.9 tolerates a few near-tie flips and still fails any systematic error.
- Unchanged: the cache-length check, the gate (both precisions must pass before the speculative bank and every later stage), the recorded statistics. Preflight identifier t3-preflight-v3.

## AM4 (2026-11-28, after notebook 1 completed, before any bank-evaluation, speed, diagnostic or standalone output exists)
Settles the evaluation details that the manual and D13 to D20 leave open.
- Bank evaluation: per bank and model, one FP16 forward over the prompt and the full saved response; at each saved position p the next-token logits after seq[:p-1]; FP32 log-softmax over all 151,936 rows; forward KL, reverse KL, TV, 1 - TV and greedy agreement of each draft against the target, the target entropy, and the top-5 token IDs and probabilities of the target and of every draft. All five drafts on all seven banks with identical positions.
- Seeds: for held-out index j and repetition r in {1, 2}: speed benchmark and unmerged timing 6304 + 10007*j + 2000 + r; fixed-64 diagnostic 6304 + 10007*j + 3000 + r; standalone accuracy 6304 + 10007*j + 4000 + r. Each seed is shared by both gamma values, all drafts and the target-only runs of that item and repetition.
- Speed benchmark order: repetition 1, then 2; within a repetition, items in manifest order; for item j the gamma order is (2, 4) when j + r is even and (4, 2) otherwise, and the draft order is row j mod 5 of the cyclic Latin square L[i][k] = (i + k) mod 5 over (original, off_policy_6304, off_policy_6305, on_policy_6304, on_policy_6305). Each speculative run has its own target-only run immediately before it in repetition 1 and immediately after it in repetition 2. The target and all five merged drafts stay loaded on one GPU; the other GPU is idle during every timing phase.
- Warm-up: before each timing phase, 3 target-only generations and 3 speculative generations at gamma 4 per draft on the first 3 GSM8K training items, cap 64; their times are recorded with the load times as warm setup.
- Memory: the peak-memory counter is reset before every timed run; recorded are allocated bytes before the run, peak allocated during it and the parameter bytes of the models the run uses. Reported peak memory = parameter bytes of the models used + (peak - allocated before).
- Fixed-64 diagnostic: the 24 IDs of task3/fixed64_ids.json, all five drafts, gamma 2 and 4, two repetitions, with the speed benchmark's order and adjacency rules; EOS is not a stopping token, so every run returns exactly 64 tokens. Timing only.
- Unmerged adapter: off_policy_6304 through the peft wrapper on the FP16 base, adapter in its saved dtype, eval mode; every held-out item, gamma 2 and 4, both repetitions, paired with the merged off_policy_6304 draft on the same seed, merged first when j + r is even; no target-only run in this phase.
- Isolated decode costs: context = the first GSM8K training item's templated tokens followed by the response tokens of the teacher collection's mathematics responses in collection order, truncated to L in {64, 128, 256, 512}; one-token step with L tokens in the cache; verification pass of gamma + 1 tokens (gamma 2 and 4) with L tokens in the cache; 5 warm-up and 20 timed repetitions, medians; for the target, the original draft, the four merged drafts and the unmerged adapter. c and v_gamma for S_hat use L = 128; every length is reported. Parameter counts of the target, the draft and the LoRA adapter are recorded.
- Standalone accuracy: each of the five drafts alone, D3 sampling, caps 512 (mathematics) and 32 (short form), two repetitions, scored with t3-scorer-v1; stored per response: token IDs, text, termination, extracted answer, correctness and format compliance.
- Notebook 2 repeats the real-model preflight under the AM3 rules in its own session as the gate before any timing.

## AM5 (2026-11-29, after the speed-benchmark results were seen; post hoc)
- The Section 3 measured speedup (per-prompt target-only time / speculative time) assumes both runs return the same number of tokens. Under EOS-aware sampling the speculative and the target-only run draw different responses, which differ in length when either ends at EOS (mostly short form), so the time ratio mixes speed with output length, and the mean of per-pair ratios is pulled up by pairs with a short speculative output. Observed: at gamma 2 the time ratio averages 1.05 to 1.08 while the speculative runs have higher mean latency and about 0.90 times the target-only tokens per second.
- The manual (Step 6) asks for per-prompt throughput ratios. Added: measured throughput ratio per prompt = (speculative output tokens / speculative time) / (target-only output tokens / target-only time), repetitions averaged within a prompt first, mean over prompts with the D18 bootstrap, and the pooled tokens-per-second ratio. The fixed-64 diagnostic, where both runs return exactly 64 tokens, is the length-matched reference.
- The committed time ratio stays in every table. P5, P6 and P7 verdicts are reported under the committed time ratio (the pre-registered verdicts) and, labelled post hoc, under the throughput ratio; neither replaces the other.
- Standalone accuracy and format compliance are also tabulated per template family (a breakdown, no new metric).
