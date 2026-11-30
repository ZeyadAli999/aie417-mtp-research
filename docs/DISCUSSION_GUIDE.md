# Instructor discussion guide

**What did we build?** Two versions of the same pretrained DistilGPT2. Base NTP predicts the next token. Standard MTP also predicts the token two positions ahead, with a small extra transformation and the same vocabulary projection. Both are scored on next-token prediction.

**How did we avoid a misleading comparison?** We matched starting weights, train order, token count, update count, precision and evaluation targets. Each loss averages only over its own valid positions. Padding can have the same ID as EOS, so the code uses sequence lengths to distinguish them. The model sees only causal context, and the target shift is applied once. Tests checked those rules, the auxiliary gradient paths, and whether training resumes exactly on a tiny model.

**What happened?** On 245,511 validation targets, NTP reached perplexity 47.96 versus 48.33 for MTP. Top-1 accuracy was 34.42% versus 34.32%. NTP got 237 additional tokens correct. Both improved from 90.10 perplexity. These are measured results for one seed, one model and one dataset. The overall elapsed times were influenced by checkpoint I/O, so the active optimizer loop is the fairer timing comparison. See the [results and figures](../results/phase1/README.md).

**Why try GA-MTP?** The randomly initialized second head began with loss 48.7367 while the primary loss was 5.0578. A large loss does not show whether the auxiliary gradient points against the primary gradient or whether its norm is large. The proposal measures those quantities at the output of the shared transformer and adjusts the auxiliary weight at each update.

**What does the controller do?** It uses a cosine to assess direction. It sets the auxiliary weight to zero when the cosine is negative, and scales down the auxiliary contribution when its gradient norm is too large relative to the primary norm. It detaches the scalar weight so there is no extra differentiation through the decision itself. It still needs two head-to-hidden diagnostic gradient calculations, followed by the ordinary weighted backward pass.

**Could it fail?** Yes. A hidden-space direction may not agree with the direction in parameter space. The tied embedding/output matrix has gradient paths the diagnostic does not see. The controller could shut off useful auxiliary learning too often or cost more time than it saves. GA-MTP may finish behind both baselines.

**What is the next fair test?** On Kaggle, rerun all principal variants with the same device type, validated precision, and package configuration. Use seeds 417, 418, and 419 where resources permit. Compare the full method with alignment-only and magnitude-cap-only variants. Report the seed-by-seed perplexity difference from Standard MTP, time, memory, cosine and weight distributions, and the fraction of zero weights. Read the [evaluation plan](PHASE2_PROTOCOL.md).

**Likely follow-up questions**

- *Did matching tokens match compute?* No. Standard MTP calculates a second prediction and loss, and GA-MTP would also calculate diagnostic gradients.
- *Did this reproduce the ICML paper?* No. That work motivated parallel horizon prediction. Our setting fine-tunes a small pretrained model and uses a linear second head.
- *Did the experiment prove harmful gradient interference?* No. Phase 1 did not measure cosine or the separate hidden-gradient norms.
- *Why use validation rather than test?* Validation is used for development and the controlled comparison. Test remains reserved until settings and selection rules are frozen.
- *Why not quote Kaggle timing or quota?* Phase 1 ran locally. Kaggle access, quota, precision support and timing still need separate verification.
