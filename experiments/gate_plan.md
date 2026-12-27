# Does the proposed antecedent help identify a repeated mention?

This follow-up was motivated by excess first-mention predictions under adversarial review. No earlier target is evaluated again. Keep the previous trial in the record regardless of this outcome.

[Wiseman et al., §§4.1–4.2](https://aclanthology.org/P15-1137.pdf#page=4) separate anaphoricity detection and antecedent ranking in pretraining. Adapt these as inference roles using one frozen model. On **each** input, ask for the best earlier address under the hypothesis that one exists. No model gets gold anaphoricity. Ask a second role whether there is any earlier mention of this entity. Return the shared proposed address if yes and zero otherwise. [Du et al., §2](https://proceedings.mlr.press/v235/du24e.html) motivate communicating a prediction to another role. Test just one directed edge at inference. This does not reproduce either complete method.

* Direct baseline as in the review experiment.
* Blind: decide presence independently, combine with the shared candidate.
* Linked: decide presence with access to the proposed ID, combine in exactly the same way. Only the ID (or an indication that it is hidden) changes. Counterbalance the order by hash.

The complete index, common Russian instructions, original text up to 320 characters after the target, model, route, seed, sampling parameters, validity and failure rules are inherited from [the review protocol](feedback_plan.md). Both main conditions use two logical calls, without a revision or a retry of model errors. Invalid proposals fail both conditions. Every earlier marked mention is eligible. No examples, gold repair, trained verifier or rule for ranking candidates. The single-call policy is descriptive. The paired contrast isolates visibility of an intermediate prediction within this decomposition.

Use 12 lab documents × 20 new targets excluding both earlier manifests, 60 unused RuCoCo documents × 4 and the remaining 40 LitBank documents × 6. Reserve two additional pilot targets per corpus. Disjoint external documents, lab texts reused. Hash ordering and eligibility as before with an independent salt. No filtering by label. All three corpora receive equal weight.

Primary endpoint: mean of within-corpus paired accuracy differences, linked minus blind. Use 50,000 paired document bootstrap replicates within each corpus as in feedback_score.py. Report a two-sided percentile interval at 95%, external-only average, all three differences and simultaneous Bonferroni intervals (98.33% each). A consistently positive finding requires all three adjusted lower bounds above zero. Report both variants against direct separately, first and repeat accuracy, gains and losses, failures and actual token use. This is a follow-up hypothesis, not a replacement primary analysis of the earlier experiment. No sequential selection of further versions based on these scores.
