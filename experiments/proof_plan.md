# Does communicating a checked quotation help coreference decisions?

This experiment follows the earlier feedback study. Freeze scripts, hypotheses and sample before any new predictions. Never tune on these cases. The task remains linking one marked mention to any earlier mention of the same entity, or returning zero for a first mention. Mention detection is outside the study.

## Evidence and comparisons

[Choi et al., NeurIPS, §§2–3](https://proceedings.neurips.cc/paper_files/paper/2025/file/934252acd87f254d5d4672fbde283bd2-Paper-Conference.pdf#page=3) motivate a voting control. [Du et al., ICML, §2](https://proceedings.mlr.press/v235/du24e.html) motivate sharing proposals. [Khan et al., ICML, appendix A.6](https://arxiv.org/pdf/2402.06782#page=17) motivate evidence ablations. Adapt the source [strict quote match](https://github.com/ucl-dark/llm_debate/blob/f9c71d16e08bac1d30757511c5c7d231f34b4afc/web/backend/services/parser.py) to JSON. Reject an empty normalized string as evidence. Never remove or correct an answer based on quote presence.

All conditions use Qwen3.5 9B (DeepInfra BF16) through isolated Ouroboros calls. Same task instruction in Russian without genre cue, no examples. Each receives the same indexed prefix, all earlier mentions, the target and up to 320 following characters. No earlier cluster assignments. Seed requested 42, temperature 0, reasoning off, strict response schemas, up to 256 generated tokens per call. Equal call caps do not imply equal realized tokens. Retain response and usage logs.

First two calls are shared. One directly answers. Another independently gives a reason, counterargument, quotation and answer. A third call by the final reader uses an identical instruction with one of five messages. The order is permuted by SHA-256 for each case.

1. Blind, no earlier conclusions.
2. Numbers only.
3. Numbers and arguments.
4. Numbers, arguments and quotation.
5. As above with a Boolean flag for normalized substring presence in the unmarked source text.

Each nonblind arm takes three calls. The blind response serves both as a single-call control and the third voter beside the first two independent answers. Vote by exact address including zero. If all three differ, evaluate a uniform random choice analytically, averaging correctness over the three addresses. This avoids a tie-breaking preference. All other systems use the actual unmodified answer. A failed or malformed output invalidates the affected arm including a vote if one voter fails. Count it as zero credit, keep the denominator. A nonempty quote absent from the document is a valid model output. Only transport errors are retried. Do not change the model or the sample in response to scores.

## Sampling

RuCoCo v1.0.0 and native English GUM CoNLL at 1d999e5a0327ecb83015007774f6a9be23ecbc41. Keep GUM files with public tokens, excluding Reddit and the separate GENTLE collection. Exclude all previously selected RuCoCo documents. Draw 120 distinct documents per corpus and four targets each. Supplement: six previously unused positions from each of the same twelve laboratory texts. No old target, including pilot targets, may reappear. Exclude only position one, documents too short for the design and one reserved position per document. Seeded hash as in proof_data.py. Three reserved positions per corpus serve as technical pilots and never enter scoring.

## Locked analysis

Primary outcome is verified reader minus the expected three-voter score, equally averaged across the two fresh corpora (960 targets). Use paired differences, 50,000 document bootstrap replicates separately by corpus with seeds 42, 43, 44. Two-sided percentile interval at 95%. Report both corpora regardless of sign. Claim consistent positive effects only if the two Bonferroni-adjusted intervals (97.5% each) both have positive lower endpoints. The laboratory data are descriptive only. No pooled inference with earlier series.

Secondary contrasts in order: verified versus arguments, verified versus unverified quote, quote versus arguments, arguments versus numbers, numbers versus blind, verified versus blind, verified versus direct and reviewer. Report all signs. The first two secondary contrasts ask about the added value of evidence and of verification, separately from the primary policy comparison. Intervals for these are descriptive. Report actual counts of valid calls, positives for quote match, case-level first/repeat performance and logical tokens. No causal claim from comparisons restricted to matched or unmatched quotes. This design tests one model, one inference pass and marked positions.
