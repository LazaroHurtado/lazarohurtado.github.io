---
title: "SO(2) Equivariance for RoPE QK-Normalization"
date: 2026-12-13
description: "A geometric look at QK normalization, RoPE shift invariance, and gamma-tied SO(2) equivariant normalization."
---

While recently re-familiarizing myself with rotary positional embedding (RoPE[^rope]) I was stumped by the intuitive meaning behind its use. It is clear that relative positional embedding provides some bias during training for the ordering of tokens in both causal and bidirectional masks, so an orthogonal operation that supports $R(m)^\top R(n)=R(n-m)$ makes sense to me. What I struggled with was how each $\theta_i$ frequency associated with the $(q_i, q_{i+d/2})$ pair doesn't lead to a loss of semantic meaning for the $q$ vector (same would go for $k$ vector). This confusion was relieved after learning that modern techniques separate (or learn) the semantic meaning from the relative position, most notably is Decoupled RoPE by DeepSeek[^deepseek-v2]. From this exploration and confusion came another avenue of investigation, the effects of learnable norms on RoPE from a geometric perspective.

> **Note:** The investigation and discussion were conducted with Gemini 4 Neon, which caught the issue of learnable normalization with RoPE. Nonetheless, this blog is entirely written through my own keystrokes

## Preliminaries

### RoPE

Rotary positional embedding partitions each attention head $q, k \in \mathbb{R}^d$ vectors into $K = d/2$ independent 2D vectors. The paper does neighboring pairing $(q_{2i}, q_{2i+1})$, but in practice midpoint pairing is more common $(q_i, q_{i+d/2})$. Each pair is rotated by $m\theta_i$ as defined by $R_m^{(i)}$:

$$
R_m^{(i)} = \begin{bmatrix}
\cos(m\theta_i) & -\sin(m\theta_i) \\
\sin(m\theta_i) & \cos(m\theta_i)
\end{bmatrix}
$$

where $m$ is the token's position in the sequence and $\theta_i = b^{-2i/d}$ with $b$ being a hyper-parameter. Since $R$ is orthogonal, the attention dot product becomes

$$
\langle R_mq, R_nk \rangle = q^\top (R_m^\top R_n)k = q^\top R_{n-m} k
$$

### QK-Norm

The typical normalization applied to $q,k$ is RMSNorm[^rmsnorm], which has a learnable scalar $\gamma$, defined as:

$$
q_\text{norm} = \gamma \ \odot \ \hat{q}
\newline
\newline
\hat{q} = \frac{q}{\text{RMS}(q)}
\newline
\newline
\text{RMS}(q) = \sqrt{\frac{1}{d}\sum_j q_j^2 + \epsilon}
$$

with $\epsilon$ being a hyper-parameter. The key detail is that RMSNorm learns an independent scalar for each element. For a given 2D vector pair, it is scaled by the matrix $\Gamma_i = \text{diag}(\gamma_i, \gamma_{i+d/2}) = \text{diag}(a, b)$. Whenever $a \ne b$ then RoPE's circular 2D plane stretches into an axis-aligned ellipse.

## Pre-RoPE vs Post-RoPE Normalization

Where QK-Normalization occurs changes how RoPE affects positional encoding.

### Pre-RoPE QK-Norm

Normalizing before RoPE leads to the attention score

$$
\langle R_m \Gamma q, R_n \Gamma k \rangle = q^\top (\Gamma R_{n-m} \Gamma) k
$$

implying that translation invariance is preserved but the operator changes from a scaled rotation to an elliptic bilinear form:

$$
\Gamma R_{n-m} \Gamma = \Gamma R_\delta \Gamma = \begin{bmatrix}
a^2\cos(\delta\theta_i) & -ab\sin(\delta\theta_i) \\
ab\sin(\delta\theta_i) & b^2\cos(\delta\theta_i)
\end{bmatrix}
$$

> **Note:** In reality $q,k$ have their own $\Gamma$ but for brevity we set $\Gamma_q = \Gamma_k = \Gamma$, nonetheless the results remain the same

### Post-RoPE QK-Norm

Normalizing after RoPE has a much more significant impact

$$
\langle \Gamma R_m q, \Gamma R_n k \rangle = q^\top (R_m^\top \Gamma^2 R_n) k \tag{1}
$$

with $\Gamma^2 = \text{diag}(a^2, b^2)$.

We can decompose $\Gamma^2$ into its isotropic and traceless components:

$$
\Gamma^2 = \frac{a^2 + b^2}{2}I + \frac{a^2 - b^2}{2}Z
$$

where $Z = \text{diag}(1, -1)$, an x-axis reflection matrix.

Expanding the matrix multiplication in Eq(1) leads us to

$$
R_m^\top \Gamma^2 R_n =
\frac{a^2 + b^2}{2}R_{n-m} + \frac{a^2 - b^2}{2}R_m^\top ZR_n \tag{2}
$$

This still gives us a relative term, $R_{n-m}$, but there is some bias with the second term. Given that $Z$ is a reflection matrix, we can write $ZR_n = R_{-n}Z$, which results in $R_m^\top ZR_n = R_{-(m+n)}Z$, an absolute position leak!

Leading us to the following theorem for learnable scaling parameter normalization methods:

> **Theorem:** Post-RoPE QK-Norm is translation invariant iff $a^2 = b^2 \implies |\gamma_i| = |\gamma_{i+d/2}|$ for every 2D pair in $q,k$.

## Open Models Analysis

### Pre-RoPE

Naturally, we might ask ourselves if during training the model learns $\gamma_i \approx \gamma_{i+d/2}$ on its own. We audit the $q_\text{norm}, k_\text{norm}$ for Qwen3-{0.6, 1.7, 4, 8}B[^qwen3] and OLMo-2-1B[^olmo2], which all employ pre-RoPE normalization.

We measure two metrics for every 2D pair:

1. Pairwise relative difference: Measures the difference between both axis scaling parameters, with $0\%$ being a circle and $100\%$ having one axis $3\times$ larger than the other: $$2 (|a-b|)/(|a| + |b|)$$
2. Ellipse aspect ratio ($\kappa$): Measures how stretched the 2D circle becomes, with $1.0$ being a circle and anything greater being an oval: $$\max(|a|, |b|) / \min(|a|, |b|)$$

We also split the pairs in frequency bands derived from $\theta_i$; Fast $i=0\dots20$, mid $i=21\dots41$, slow $i=42\dots63$. This will help us pinpoint where distortion accrues.

$$
\begin{array}{lrrrr}
\hline
\textbf{Model} & q \ \textbf{ Med Diff } (\kappa) & k \ \textbf{ Med Diff } (\kappa) & k \ \textbf{ Diff (Fast / Mid / Slow)} & k \ \ p_{90}\,\kappa \\
\hline
\textbf{Qwen3-0.6B} & 13.8\%\ (1.15\times) & \mathbf{30.1\%\ (1.35\times)} & \mathbf{92.5\%} \;/\; 26.7\% \;/\; 11.2\% & \mathbf{132.3\times} \\
\textbf{Qwen3-1.7B} & 13.1\%\ (1.14\times) & \mathbf{30.0\%\ (1.35\times)} & \mathbf{89.1\%} \;/\; 28.2\% \;/\; 11.2\% & \mathbf{88.1\times} \\
\textbf{Qwen3-4B} &  8.3\%\ (1.09\times) & \mathbf{16.7\%\ (1.18\times)} & \mathbf{48.8\%} \;/\; 12.5\% \;/\;  6.9\% & \mathbf{14.5\times} \\
\textbf{Qwen3-8B} &  8.2\%\ (1.09\times) & \mathbf{17.5\%\ (1.19\times)} & \mathbf{46.9\%} \;/\; 13.0\% \;/\;  7.1\% & \mathbf{12.4\times} \\
\textbf{OLMo-2-1B} &  7.2\%\ (1.07\times) & \mathbf{ 9.6\%\ (1.10\times)} & \mathbf{31.6\%} \;/\; 11.2\% \;/\;  2.8\% & \mathbf{2.53\times} \\
\hline
\end{array}
$$

The table above shows the median pairwise relative difference and its $\kappa$ ratio for $q,k$ while also showing the median pairwise relative difference frequency bands and p90 $\kappa$ for $k$. There are two main takeaways from these results:

- During training the $\gamma$ variables do not self-symmetrize, as shown by the p50 relative difference being above $0\%$ for all models and $\kappa > 1\times$.
- Anisotropy is more prevalent in the faster frequency bands, with a decay in relative difference as frequency slows

### Post-RoPE

For post-RoPE normalization we can ask ourselves how much of an effect does $((a^2-b^2)/2)R_{-(m+n)}Z$ have in logit-space compared to pre-RoPE and $\gamma$-tied normalization?

In our experiment we take 4 input sequences of length 512, compute their attention logit, then shift all position IDs by a constant $S \in \{1,5,17,64,256,1024,4096\}$, and compute their attention logit again. Since all tokens were shifted by $S$ their relative positions remain the same, so true relative attention should produce $\Delta \text{logit} = 0$, any non-zero value would be due to the absolute position leak in Eq(2).

We trained a $\sim38$M parameter Qwen3 like model with RMSNorm post-RoPE as well as an SO(2) equivariant RMSNorm technique that we call $\gamma$-tied. This model was trained on the TinyStories[^tinystories] dataset for $\sim49$M tokens. Once trained we calculate the logit delta based on this baseline sequence's logits and the logits once it is shifted by $S$.

![Mean attention logit delta across all eight layers under position shifts, comparing pre-RoPE, post-RoPE, and gamma-tied normalization.](../../images/rope-qk-normalization-logit-delta.png)

The figure above shows the mean logit delta across all 8 layers of our model. It is clear that absolute positional leakage is non-zero, which breaks shift invariance in our model even for the same tokens. The pre-RoPE and $\gamma$-tied normalization all show near zero logit delta, with noise introduced due to TF32 matmuls.

## SO(2) Equivariant Normalization

We now introduce our $\gamma$-tied normalization technique, which remains translation invariant pre and post RoPE. The fix is straightforward, which is to ensure that $a = b$ when using learnable scaling parameters during normalization. This guarantees that $R_mf(q) = f(R_mq)$ for any 2D rotation matrix $R_m$. In practice, this means the weight vector for RMSNorm needs half the parameters than normal, $\gamma \in \mathbb{R}^{d/2}$, but when calling `F.rms_norm` we concatenate the weight vector to get back to the original shape, $\text{concat}(\gamma, \gamma) \in \mathbb{R}^d$, under midpoint pairing.

From here, we ask if this is even necessary. We can agree that translation invariance is an explicit bias we should enforce, but what if the elliptical bilinear form gives the model more expressivity? For this we take the same model as before and evaluate its validation NLL on 512 and 2048 (4 times longer than what it was trained on) sequence lengths across two seeds.

$$
\begin{array}{lrr}
\hline
\textbf{Arm} & \textbf{Val @ 512} & \textbf{Val @ 2048 } (4\times) \\
\hline
\text{Pre-RoPE Untied}            & 1.7987 \pm 0.0004          & 1.9084 \\
\text{Post-RoPE Untied}           & 1.7987 \pm 0.0006          & 1.9023 \\
\textbf{Pre-RoPE }\boldsymbol{\gamma}\textbf{-tied}  & \mathbf{1.7976 \pm 0.0003} & \mathbf{1.8897} \\
\textbf{Post-RoPE }\boldsymbol{\gamma}\textbf{-tied} & \mathbf{1.7975 \pm 0.0001} & \mathbf{1.8910} \\
\hline
\end{array}
$$

As we can see above $\gamma$-tied normalization does provide a training advantage in terms of NLL at the $\sim38$M scale. Nonetheless, we are unsure if this pattern remains at larger scales.

## Conclusion

Overall we prove that pre and post RoPE QK normalization changes the rotation into an elliptic bilinear form for pre-RoPE and adds an absolute position leak term that breaks translation invariance for post-RoPE. To remediate these effects at either the pre or post stages, we introduce an SO(2) equivariant normalization technique called $\gamma$-tied, which anchors all learnable scaling parameters to their 2D pairs. We also show that $\gamma$-tied outperforms existing pre and post RoPE untied normalization in terms of NLL but do not verify that the pattern holds at $>38$M parameter scale.

## References

[^rope]: [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
[^deepseek-v2]: [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434).
[^rmsnorm]: [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).
[^qk-norm]: [Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442).
[^qwen3]: [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).
[^olmo2]: [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656).
[^tinystories]: [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759).
