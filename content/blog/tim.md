---
title: "Train-inference mismatch in RL post-training"
date: 2026-12-05
description: "Where train-inference mismatch comes from and how importance sampling and score-centering address it"
---

It is fairly common to have two copies of a model during post-training, these copies are called the trainer and generator. The trainer will undergo normal training rhythms by computing teacher-forcing loss and updating its weights. On the other hand, the generator is a copy of the trainer's current (or previous) weights and it's optimized for inference to generate new sequences. This separation leads to subtle differences in log probabilities that causes instability during training, this difference is known as the train-inference mismatch, or TIM for short. In this blog we will explore a typical post-training scenario, derive where the mismatch comes from, and discuss two popular remediations: importance sampling and score-centering. This blog is accompanied by a repo that reproduces this TIM phenomenon and its results are discussed at the end.

Throughout this blog I will assume you are familiar with core RL jargon and formulations. If any notation or terminology feels unfamiliar then I recommend Nathan's RLHF book, specifically [the RL chapter](https://rlhfbook.com/c/06-policy-gradients) or conversing with an LLM. Nonetheless, I will make my best effort to derive results from first principles.

## Post-training with GRPO

We start with GRPO[^grpo] on an RLVR environment as an example. This setup is a critic free RL algorithm in an outcome based environment.

RLVR means that our environment has an easy to verify reward, usually through the use of a deterministic verifier. Verifiers include a math equivalence checker, unit tests, or compiler. Since we mentioned an outcome based environment, this reward $r$ only comes at the end of a model's rollout.

Critic free means GRPO doesn't require a value network to determine how good a state is, instead it computes how advantageous a rollout is based on a group baseline. The key words there are advantage, rollout, and group.

- Group: We obtain a group by running inference on an input prompt $G$ times
- Rollout: A rollout is the fully completed sequence
- Advantage: How we calculate whether one rollout is better than another in the same group $G$

GRPO computes its advantage based on the rewards of the group's rollouts, so the advantage of rollout $i$ would be
$$
A_i = \frac{r_i - \text{avg}(r_1,\dots,r_G)}{\text{std}(r_1,\dots,r_G)}
$$
This builds the intuition of why we need two copies of our models. Inference is expensive, on a compute and time basis, so it is best to optimize our model for inference to speed up training time or increase GPU utilization when generating these group rollouts. For these reasons, a second copy of our model is maintained and used by an inference engine (vLLM, SGLang, etc.) for inference specific optimizations (kernels, kv-cache, parallelism, lower precision), which differs from what training requires.

## Train-Inference Mismatch

### RL's Goal

The overall goal of RL is to increase the expected reward over all possible trajectories (this is synonymous with rollouts for LLMs):
$$
\mathbb{E}_{\tau \sim p_\theta}[R(\tau)]=\int p_\theta(\tau)R(\tau)d\tau
$$
where $p_\theta$ is chain rule of probabilities over states and actions
$$
p_\theta(\tau) = d_0(s_0)\prod_{t=0}^{T-1} P(s_{t+1}|s_t,a_t) \pi_\theta(a_t|s_t) \tag{1}
$$
where $d_0(s_0)$ is the probability of starting in state $s_0$ and $\tau=(s_0,a_0,\dots,s_T)$ is a sequence of state-action pairs. The action is selected by our model's policy $\pi_\theta$ given its current state $s_t$, for LLMs we can consider $\pi_\theta(\cdot|s_t)$ as the next token probability distribution given input prefix $s_t$.

Through Monte-Carlo estimation (MCE) we can approximate the intractable equation above based on $B$ trajectory samples, which is what we use during training
$$
\mathbb{E}_{\tau \sim p_\theta}[R(\tau)] \approx \frac{1}{B}\sum_{b=1}^B R(\tau_b)
$$
But this raises an issue, how can we compute gradients with respect to our model's parameters $\theta$ if our MCE doesn't even include $\theta$?
$$
\nabla_\theta \mathbb{E}_{\tau \sim p_\theta}[R(\tau)] \approx \nabla_\theta \frac{1}{B}\sum_{b=1}^B R(\tau_b) = 0 \text{ (not good!)}
$$

### Log-derivative Trick

Let's take a step back and consider what the expectation looks like when we take the gradient:
$$
\nabla_\theta \mathbb{E}_{\tau \sim p_\theta}[R(\tau)] = \int \nabla_\theta p_\theta(\tau) R(\tau)d\tau
$$
From this, we can use a simple log-derivative trick by recalling that
$$
\nabla_\theta \log p_\theta(\tau) = \frac{\nabla_\theta p_\theta(\tau)}{p_\theta(\tau)} \implies \nabla_\theta p_\theta(\tau) = p_\theta(\tau) \nabla_\theta \log p_\theta(\tau)
$$
Using this, we can rewrite the expectation gradient as
$$
\nabla_\theta \mathbb{E}_{\tau \sim p_\theta}[R(\tau)] = \int \nabla_\theta p_\theta(\tau) R(\tau)d\tau = \int p_\theta(\tau) \nabla_\theta \log p_\theta(\tau) R(\tau) d\tau = \mathbb{E}_{\tau \sim p_\theta}[\nabla_\theta\log p_\theta(\tau)R(\tau)]
$$
Now this gives us a way forward to use MCE during training!
$$
\nabla_\theta \mathbb{E}_{\tau \sim p_\theta}[R(\tau)] = \mathbb{E}_{\tau \sim p_\theta}[\nabla_\theta\log p_\theta(\tau)R(\tau)] \approx \frac{1}{B}\sum_{b=1}^B \nabla_\theta\log p_\theta(\tau_b)R(\tau_b)
$$
We can go one step further now and simplify $\nabla_\theta\log p_\theta(\tau_b)$ using the definition of $p_\theta(\tau)$ (left as an exercise to the reader) to arrive at the common notation
$$
\nabla_\theta \mathbb{E}_{\tau \sim p_\theta}[R(\tau)] =
\mathbb{E}_{\tau\sim p_\theta}[R(\tau)\sum_{t=0}^{T-1} \nabla_\theta\log\pi_\theta(a_t | s_t)] \tag{2}
$$

### The Mismatch

Recall that we use two model copies under GRPO, we denote the trainer's distribution as $p_\theta$ and the generator's distribution as $q_\theta$. Due to inference engines using different kernels/precision from the trainer, it is not always the case that $p_\theta = q_\theta$. In fact, under asynchronous RL training it might be the case that the generator has stale parameters from a couple of steps ago, $p_\theta \ne q_{\theta'}$

Before we pinpoint the mismatch it is worth mentioning that our MCE must include the gradient with respect to $p_\theta$, this is required for training such that we can step on our optimizer and update our model's weights on the trainer.

What changes is $\mathbb{E}_{\tau \sim p_\theta}[\nabla_\theta\log p_\theta(\tau)R(\tau)]$, the trajectory no longer reliably comes from $p$, and instead it becomes $\mathbb{E}_{\tau \sim q_{\theta'}}[\nabla_\theta\log p_\theta(\tau)R(\tau)]$. This is finally where the train-inference mismatch comes from. If we blindly assume that $p_\theta = q_{\theta'}$ then our training run will become unstable over time.

An intuition of what leads to instability can be built by looking at what happens to rare tokens when doing RL on LLMs. A rare token with probability near zero leads to a larger gradient update than a confident token (log-softmax gradient is $1-p(v)$), but rarely occurs under $p$. If the generator, $q$, assigns a higher probability to tokens the trainer considers rare then these large updates become more common than expected. These subtle differences are enough to compound over time and derail training.

## Importance Sampling

Luckily for us, there is a simple trick to offset this mismatch. Importance sampling lets us compute the expectation under a target distribution based on sampling from a different distribution
$$
\mathbb{E}_p[f(x)] = \mathbb{E}_q[w(x)f(x)] = \mathbb{E}_q[\frac{p(x)}{q(x)}f(x)]
$$
where $w$ is the importance weight. This is equivalent to sampling under $p$ since
$$
\mathbb{E}_q[\frac{p(x)}{q(x)}f(x)] = \int q(x)\frac{p(x)}{q(x)}f(x)dx = \int p(x)f(x)dx = \mathbb{E}_p[f(x)]
$$

Using this technique we can rewrite our expectation under $p_\theta$ as an expectation under $q_{\theta'}$
$$
\nabla_\theta \mathbb{E}_{\tau \sim q_{\theta'}}[\frac{p_\theta(\tau)}{q_{\theta'}(\tau)}R(\tau)] \approx \frac{1}{B}\sum_{b=1}^B \frac{p_\theta(\tau_b)}{q_{\theta'}(\tau_b)} \nabla_\theta\log p_\theta(\tau_b)R(\tau_b)
$$
for an unbiased estimator of $\nabla_\theta \mathbb{E}_{\tau \sim p_\theta}[R(\tau)]$ and stable training! Using Eq. $(1)$ we can see that this importance weight is equal to
$$
\frac{p_\theta(\tau_b)}{q_{\theta'}(\tau_b)} = \prod_{t=0}^{T-1}\frac{\pi_\theta(a_t|s_t)}{q_{\theta'}(a_t|s_t)}
$$
Although we get an unbiased estimator we open the door for exploding or vanishing variance on large trajectories, so in practice we use the ratio of a single time step. When combined with Eq. $(2)$, we arrive at a biased but much more well behaved estimate
$$
\mathbb{E}_{\tau\sim q_{\theta'}}[R(\tau)\sum_{t=0}^{T-1} \frac{\pi_\theta(a_t|s_t)}{q_{\theta'}(a_t|s_t)} \nabla_\theta\log\pi_\theta(a_t | s_t)] \approx
\frac{1}{B}\sum_{b=1}^B R(\tau_b) \sum_{t=0}^{T-1} \frac{\pi_\theta(a_t|s_t)}{q_{\theta'}(a_t|s_t)} \nabla_\theta\log\pi_\theta(a_t | s_t)
$$
If you are paying careful attention some alarms might have triggered when looking at $\frac{\pi_\theta(a_t|s_t)}{q_{\theta'}(a_t|s_t)}$, because what if the generator's token probability is near zero and this fraction explodes? This is a fair question and in practice we inject some bias by clipping the upper bound of this importance weight to $\min(\frac{\pi_\theta(a_t|s_t)}{q_{\theta'}(a_t|s_t)}, C)$ where $C \in [2.0, 5.0]$[^tis]. Another solution is masking out tokens whose ratios are outside a safety band during training[^icepop].

## Score-centering

Score centering[^score-centering] takes a different route where instead of rewriting the expectation to be under $p_\theta$ it tries to offset the mismatch, or drift as they call it.

The toy example used in the score centering paper is when the reward is a constant $R(\tau) = R$. Under this environment there is no clear learning signal so there should be no learning at all. This is represented by
$$
\mathbb{E}_{\tau\sim p_\theta}[Rs(\tau)] =
R\int p_\theta(\tau)s(\tau) d\tau =
R \int \nabla_\theta p_\theta(\tau) d\tau =
R \nabla_\theta \int p_\theta(\tau) d\tau =
0
$$
Where $s(\tau)=\nabla_\theta\log p_\theta(\tau)$. This however, does not hold when sampling under $q$
$$
\mathbb{E}_{\tau\sim q_{\theta'}}[Rs(\tau)] =
R\int q_{\theta'}(\tau)s(\tau) d\tau \ne 0
$$
We can study the expectation using the covariance identity, resulting in a unique perspective
$$
\mathbb{E}_{q_{\theta'}}[R(\tau)s(\tau)] =
\underbrace{\mathbb{E}_{q_{\theta'}}[R(\tau)]\mathbb{E}_{q_{\theta'}}[s(\tau)]}_{\text{drift}} + \underbrace{\text{Cov}_q(R(\tau), s(\tau))}_{\text{signal}}
$$
It is the drift term that is only present under $q_{\theta'} \ne p_\theta$. Thus, our goal is clear, remove the drift to counteract the train-inference mismatch. The solution is also straightforward, offset by the expected score, hence the name score centering. If we offset $s(\tau)$ by its expectation then we isolate the signal term without any drift:
$$
\tilde{s}(\tau) = s(\tau) - \mathbb{E}_{q_{\theta'}}[s(\tau)]
$$
$$
\mathbb{E}_{q_{\theta'}}[R(\tau)\tilde{s}(\tau)] =
\mathbb{E}_{q_{\theta'}}[R(\tau)]\mathbb{E}_{q_{\theta'}}[\tilde{s}(\tau)] + \text{Cov}_q(R(\tau), \tilde{s}(\tau)) =
\text{Cov}_q(R(\tau), s(\tau))
$$
due to the linearity of expectations and covariance being translation invariant.

Let's jump into the world of LLMs, where each action is selecting the next token from the model's vocabulary. This allows us to define the score centering as
$$
\tilde{s}_t(y_t|y_{< t}) = \nabla_\theta\log p_\theta(y_t | y_{< t}) - \sum_{v\in V}q_{\theta'}(v|y_{< t})\nabla_\theta\log p_\theta(v | y_{< t})
$$
for a given prefix $y_{< t}$ and fixed time step $t$ by manipulating Eq. $(2)$. This plays nicely since it's computable for all prefixes $y_{< t}, t \in \{0,\dots,T-1\}$ in a rollout and the vocabulary size is known. Therefore, score centering is tractable.

However, notice that this requires the generator's probabilities for every token in the vocabulary at every prefix. For a vocabulary size of 128k and a sequence length of 10k tokens that is 1.28B probabilities to manage, and if using bf16 data type then it consumes $\sim2.56$GB of memory! This gets expensive and slows down training significantly when you multiply this by the batch size or sequences get longer. A workaround is to track just the top 128 tokens per prefix per rollout and use the trainer's token probabilities for the remaining tokens as an estimate.

## Reproducing TIM

In this section we will go over some results from a disaggregated and asynchronous RL environment. Our base model is `Qwen2.5-0.5B-Instruct` on the GSM8K dataset. We will use Ray for managing the actors for the trainer and generator, and the weight sync between the two with NCCL. We remediate TIM with importance sampling ($C=2.0$) and leave score-centering as an exercise to the reader. If you want to explore the full code base feel free to do so here [`lazarohurtado/tim`](https://github.com/lazarohurtado/tim)

The repo forces TIM by keeping the generator on FP8 and syncing its weights with the trainer every two optimizer steps, so a maximum of 1 step staleness. This ensures that within 1k steps we observe TIM, while IS remains stable.

For any RL environment the main metric is reward, the hope is that the model eventually learns how to act within the environment and maximize its reward. [In the repo we give a reward](https://github.com/LazaroHurtado/tim/blob/f40453df5749529d48041c33644359625876d001/trainer.py#L41-L54) of $0.1$ for correct formatting and $1.0$ for the correct answer to the math problem. Overlaying the reward curves (EMA-smoothed) for raw TIM and IS weighted TIM is evidence that without handling the mismatch model training becomes unstable late into training. Notice how steps 1-750 didn't show any issues in training until the sharp drop around 850.

![EMA-smoothed reward curves comparing raw TIM and importance-sampling-weighted TIM](../../images/tim-reward.svg)

Another metric I track in the repo is mismatch, $|\log\pi_\theta(y_t|y_{< t}) - \log q_{\theta'}(y_t|y_{< t})|$, for the average, p50, p90, p99, and max. The most dramatic curve is the p99, which shows signs of instability long before the reward curve collapses, starting around step 270.

![p99 mismatch curves comparing raw TIM and importance-sampling-weighted TIM](../../images/tim-mismatch-p99.svg)

Finally, the last pair of curves worth showing is the mean length of each sequence. As training destabilizes the model outputs junk tokens or rambles non-stop until its context length is reached, this has a direct impact on training. Here we can see that at the same time the reward curve collapsed, the mean length spiked and neared the $4096$ context length limit!

![Mean completion length curves comparing raw TIM and importance-sampling-weighted TIM](../../images/tim-mean-length.svg)

## Conclusion

I hope this blog was helpful in understanding the origins of TIM and common ways we adjust for it to ensure we don't spend compute+hours on training runs that eventually become unstable. It is increasingly common to do post-training in an asynchronous and disaggregated manner so being aware of TIM and ensuring that your framework is handling it is vital!

## References

[^grpo]: [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300).
[^tis]: [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl).
[^icepop]: [Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model](https://arxiv.org/abs/2510.18855).
[^score-centering]: [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807).
