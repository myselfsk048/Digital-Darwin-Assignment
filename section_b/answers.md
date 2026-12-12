# Section B – Written answers

Model: hidden size `d = 2048`, 28 layers, 16 query heads, 8 key/value heads, head size `128`, MLP size `6144`,
LoRA `r = 16`, `alpha = 32` on q, k, v, o, gate, up, down (no biases).

## Q1. Trainable LoRA parameters per layer and in total

A LoRA adapter on a linear layer `W (out × in)` adds two matrices: `A (r × in)` and `B (out × r)`.
So it adds **r · (in + out)** parameters (no bias → nothing else).

First, the real shapes of the seven projections:

| Projection | in | out | why |
|---|---|---|---|
| q_proj | 2048 | 16 heads × 128 = **2048** | one query vector per query head |
| k_proj | 2048 | 8 heads × 128 = **1024** | grouped-query attention: only 8 key/value heads |
| v_proj | 2048 | 8 × 128 = **1024** | same as k |
| o_proj | 16 × 128 = **2048** | 2048 | concatenated heads back to the hidden size |
| gate_proj | 2048 | **6144** | MLP up-projection (gate branch) |
| up_proj | 2048 | **6144** | MLP up-projection |
| down_proj | **6144** | 2048 | MLP down-projection |

LoRA parameters with r = 16:

| Projection | r · (in + out) | = |
|---|---|---|
| q_proj | 16 · (2048 + 2048) = 16 · 4096 | **65,536** |
| k_proj | 16 · (2048 + 1024) = 16 · 3072 | **49,152** |
| v_proj | 16 · (2048 + 1024) = 16 · 3072 | **49,152** |
| o_proj | 16 · (2048 + 2048) = 16 · 4096 | **65,536** |
| gate_proj | 16 · (2048 + 6144) = 16 · 8192 | **131,072** |
| up_proj | 16 · (2048 + 6144) = 16 · 8192 | **131,072** |
| down_proj | 16 · (6144 + 2048) = 16 · 8192 | **131,072** |

- Attention part: 65,536 + 49,152 + 49,152 + 65,536 = 229,376
- MLP part: 3 × 131,072 = 393,216
- **Per layer = 229,376 + 393,216 = 622,592**
- **Total = 28 × 622,592 = 17,432,576 trainable parameters (about 17.4 M)**

Check: I built exactly this architecture on PyTorch's `meta` device (no memory used), wrapped it with
`peft.get_peft_model(LoraConfig(r=16, lora_alpha=32, target_modules=[q,k,v,o,gate,up,down]))` and counted the parameters
with `requires_grad`: 622,592 per layer and 17,432,576 in total, identical to the hand calculation.

## Q2. Scaling factors

- LoRA scaling factor: **alpha / r = 32 / 16 = 2**. The update added to a layer is `ΔW·x = (alpha/r) · B·A·x = 2 · B·A·x`.
- rsLoRA (rank-stabilised LoRA) factor: **alpha / √r = 32 / √16 = 32 / 4 = 8**.

rsLoRA divides by √r instead of r so that the size of the update does not shrink as the rank grows. With the plain factor
`alpha/r` a larger rank makes the update smaller and learning slows down; with `alpha/√r` learning stays stable at larger ranks.
At r = 16 the rsLoRA update is therefore 4 times larger (8 vs 2) than the standard one for the same alpha.

## Q3. Why divide the attention scores by √d_k?

A score is `s = q · k = Σ_{i=1..d_k} q_i k_i`. If the entries of q and k are independent, zero-mean and have unit variance:

- `Var(q_i k_i) = E[q_i²] · E[k_i²] = 1 · 1 = 1`
- the `d_k` terms are independent, so variances add: `Var(q·k) = d_k`
- therefore `std(q·k) = √d_k`

For head size `d_k = 128`: **std(q·k) = √128 ≈ 11.31**.

Why it matters: softmax is applied to these scores. With a standard deviation of about 11, the differences between scores are
several units, so softmax becomes almost one-hot (one key gets ≈ 1, the rest ≈ 0). In that region the softmax gradient
`p(1 − p)` is almost 0, so learning stalls. Dividing by √d_k brings the standard deviation back to `11.31 / 11.31 = 1`,
whatever the head size, which keeps the softmax in a range where gradients are healthy.

Numerical check (simulation, 200,000 random pairs, d_k = 128): empirical std of `q·k` = 11.29 (theory 11.31); after dividing by √128 it is 0.998.
For 64 random keys, the average largest softmax probability is 0.86 without scaling (almost one-hot) and 0.11 with scaling.
(`scratch.py` applies exactly this scaling; the test `test_scaling_by_sqrt_head_dim` checks it.)

## Q4. Why is B initialised to zero, and what does `merge_and_unload()` do?

**Zero-initialised B.** The adapter output is `ΔW·x = (alpha/r) · B · A · x`.
- With `B = 0`, `ΔW = 0`, so at step 0 the model is exactly the pretrained model: same outputs, same loss. Training starts from a
  good point, and the adapter cannot damage the pretrained knowledge with random noise at the start.
- `A` is initialised randomly (Kaiming-uniform), not with zeros. This matters: the gradient for `B` is `∂L/∂B ∝ (∂L/∂y)(A x)ᵀ`, which is
  non-zero because `A x ≠ 0`, so `B` starts learning right away. The gradient for `A` is `∝ Bᵀ(∂L/∂y)xᵀ`, which is zero at the very first step
  (because `B = 0`) and grows as `B` becomes non-zero. If both matrices were zero, both gradients would be zero and nothing would ever be learned;
  if both were random, the model would start with a random perturbation.

**`merge_and_unload()`.** For every layer that has a LoRA adapter it computes
`W_merged = W + (alpha/r) · B · A` (a full `out × in` matrix; the product `B·A` has rank at most r), writes it into the base weight,
and then removes (unloads) the LoRA wrapper modules. The result is an ordinary model with the original architecture and no extra
parameters, so inference has no additional latency, and it can be saved/shared as a normal model. The cost: after merging, the adapter
can no longer be switched off or swapped separately, and with an fp16 (or 4-bit quantised) base the merge introduces a small rounding error.
`predict.py` uses it so that generation with the fine-tuned model is as fast as with the base model.
