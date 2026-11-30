# Research proposal: Gradient-Aligned Multi-Token Prediction

## Motivation and research questions

Phase 1 compared Base NTP with Standard MTP using identical pretrained DistilGPT2 weights and a matched WikiText-2 fine-tuning budget. Each variant completed 19,015 updates over 2,393,698 training input tokens. On full validation (245,511 next-token targets), Base NTP reached perplexity 47.96 and 34.42% top-1 accuracy. Standard MTP reached 48.33 and 34.32%. The difference was small and comes from one seed on one dataset. See the [completed comparison and traces](../results/phase1/README.md).

At the first Standard MTP update, the next-token loss was 5.0578 and the second-token loss was 48.7367. The second head begins with a random projection on top of the pretrained backbone. The loss disparity motivates measuring gradient direction and magnitude. It cannot establish either a large auxiliary gradient or gradient conflict on its own.

1. Does an adaptive auxiliary weight reduce next-token validation perplexity relative to Standard MTP at a matched data and update budget?
2. How often do the two losses disagree in hidden space, and how often does the controller suppress the auxiliary loss?
3. How much of the change comes from alignment versus magnitude capping, and what memory and time do the extra gradient calculations cost?

## Proposed objective

Let $h \in \mathbb{R}^{B\times T\times d}$ be the shared final hidden tensor. Preserve the existing horizon-specific valid-token means $L_1$ and $L_2$. Compute $g_i=\nabla_h L_i$, flattening the tensors over the same batch, time, and feature coordinates for the following reductions. Positions excluded by a head's mask contribute zero to that head's gradient. With $a=\lVert g_1\rVert_2$, $b=\lVert g_2\rVert_2$, and $\lambda_{\max}=0.5$, define

$$
\begin{aligned}
c &= \frac{\langle g_1,g_2\rangle}{ab}, \qquad
A=\max(0,c), \\
M &= \min\left(1,\frac{a}{\lambda_{\max}b+\epsilon}\right), \\
\lambda_t &= \lambda_{\max} A M, \\
L &= L_1+\operatorname{stop\_gradient}(\lambda_t)L_2 .
\end{aligned}
$$

Use FP32 for the norm and inner-product reductions and clamp the computed cosine to $[-1,1]$ for round-off. Set $\epsilon=10^{-12}$ for the FP32 controller. If either norm is at most $\epsilon$, set $\lambda_t=0$ and record cosine as undefined. If only the auxiliary head has zero valid targets, skip its diagnostic and backpropagate the primary loss alone. If the primary head has no valid targets, skip the optimizer update and log it under the existing data policy. Treat nonfinite gradient or loss values as numerical failures and record them separately from valid zero weights. In exact arithmetic the magnitude cap ensures $\lambda_t b\le a$ in hidden space.

### Proposed gradient computation

Use two vector-Jacobian products of the unweighted, token-normalized losses with respect to the same final hidden tensor. In PyTorch, request only $h$ as an input to each `autograd.grad` call, retain the forward graph for the final backward, and use `create_graph=False`. This restricts the diagnostic gradients to the head-to-hidden paths and avoids two model-sized parameter-gradient vectors. Reduce detached diagnostic tensors in FP32. Use one ordinary backward through the original weighted loss after detaching the scalar coefficient. Keep the tied embedding/output matrix trainable in that final backward. Under FP16, test that diagnostic gradients remain numerically valid before freezing the precision policy. Casting an already underflowed tensor to FP32 does not restore information.

### Relationship to prior work and limitations

[Gloeckle et al.](https://proceedings.mlr.press/v235/gloeckle24a.html) motivate predicting several future tokens from a shared trunk with separate horizon heads and a shared output projection. Our second head is a single linear transformation of a pretrained DistilGPT2 representation. Their independent heads use transformer layers.

[Chen et al.](https://proceedings.mlr.press/v80/chen18a.html) motivate monitoring gradient magnitudes at a shared location. GradNorm learns loss weights in relation to gradient norms and relative task training rates. Our cap is a deterministic bound using a ratio at the final hidden tensor, with no learned weights or training-rate target.

[Du et al.](https://arxiv.org/abs/1812.02224) motivate using the positive part of gradient cosine to weight auxiliary learning. Our controller evaluates alignment in representation space and adds a magnitude cap. Results or convergence arguments for parameter-space gradients do not transfer automatically to this adaptation.

Hidden-space alignment is a proxy. The backbone Jacobian can change the geometry of gradients, and the tied vocabulary matrix receives direct gradients that bypass $h$ as well as input-embedding gradients through the trunk. Low alignment can suppress auxiliary learning even when it would help over subsequent updates. The diagnostic passes add training time and may increase peak memory. GA-MTP may fail to beat either baseline. These are open questions for the [Phase 2 protocol](PHASE2_PROTOCOL.md).
