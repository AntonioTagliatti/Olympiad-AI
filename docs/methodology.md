# Methodology

This document specifies the pipeline precisely enough to re-implement it. Each section points to the module that implements it. Where the v1 runs (the ones behind the reported results) differ from the current code, the difference is marked **v1**.

Notation: $`x`$ is a problem, $`y`$ a completion, $`a^\star(x)`$ the gold answer, and $`\hat a(y)`$ the answer extracted from $`y`$ (or $`\varnothing`$ if none can be extracted). $`\pi_\theta`$ is the policy, $`\pi_{\text{ref}}`$ the frozen reference model.

## 1. Task

AIMO answer format: each problem has a single integer answer in $`\mathcal A = \{0,\dots,99999\}`$. Correctness is decidable by string match after normalization, so the reward needs no learned reward model and no human labels. This is reinforcement learning with verifiable rewards (RLVR).

## 2. Data

**Source.** The `cot` split of NVIDIA OpenMathReasoning: about 3.2M long chain-of-thought solutions to about 306k AoPS problems, with several solutions per problem.

**Filtering** (`data/filters.py`). A row is kept iff

1. `problem_type == "has_answer_extracted"` (the gold answer comes from the source, not from model votes),
2. `problem`, `generated_solution` and `expected_answer` are all non-empty,
3. `expected_answer` is a single integer token in $`\mathcal A`$ (so `"x=42"`, `"3/4"` and `"1,000"` are rejected).

### 2.1 Heuristic quality score

An LLM judge over millions of rows was out of budget, so each solution $`s`$ gets a cheap score (`data/quality.py`):

```math
S(s) = 45\,\mathbb 1[\text{aligned}] + 20\max\left(0,\,1-\tfrac{c}{3}\right) + 15\min\left(1,\,\tfrac{\kappa}{2}\right) + 10\,\mathbb 1[120 \le |s| \le 2200] + 10\max\left(0,\,1-\tfrac{\rho}{0.35}\right)
```

- **aligned**: the last integer in $`s`$ equals $`a^\star`$
- $`c`$: number of contradictions, meaning single-letter variables reassigned to a different integer plus occurrences of *actually / wait / I was wrong / correction / contradiction*
- $`\kappa`$: step connectives (*therefore, thus, hence, so, because, then, implies*) per 100 whitespace tokens
- $`|s|`$: length in characters
- $`\rho = 1 - \frac{\#\text{unique word 3-grams}}{\#\text{word 3-grams}}`$: repetition

The score $`S\in[0,100]`$ is bucketed into a rating where 1 is best:

```math
r(s) = \operatorname{clip}\big(11 - \operatorname{round}(S/10),\ 1,\ 10\big)
```

A rating of $`r\le 3`$ requires $`S\ge 75`$. That is impossible without answer alignment, because the other terms sum to at most 55. Length is only 10 points, so long solutions can still rate 1-3.

### 2.2 Experiments and splits

| Pipeline | Rows | Quality band | Split (train/val/val2/test) | Old config name |
|---|---|---|---|---|
| SFT V1 | 100k | none | 80/10/–/10 (as reported) | `exp2` |
| SFT V2, exp1 | 50k | $`r\in[1,3]`$ | 70/10/10/10 | `exp1` |
| SFT V2, exp3 | 50k | $`r\in[1,10]`$ | 70/10/10/10 | `exp3` |

The V1 mining configs nevertheless read a `val2` split of `splits/100000`.

**Problem-level split** (`data/filters.py::split_by_problem`). Let $`\mathcal P`$ be the set of unique stripped problem texts in the selected rows. Shuffle $`\mathcal P`$ with a seeded RNG (seed 42), cut it into consecutive blocks by the split fractions, and assign each *row* to the block that contains its problem. Since there are several solutions per problem, a row-level split would leak test problems into training. `tests/test_filters.py` pins split membership to the v1 implementation.

**Roles**: train → SFT; val → SFT eval loss and early stopping; val2 → failure mining (GRPO prompts); test → final evaluation.

## 3. Prompt and answer format

```
{system prompt}\n\nProblem:\n{problem}\n\nSolution:\n{reasoning}\nFINAL_ANSWER: {answer}<eos>
```

The system prompt is in [`prompts.py`](../src/olympiad_ai/prompts.py). `<eos>` is new in v2; **v1** did not append it (see [postmortem A6](postmortem.md#a6-sft-v2-collapsed-accuracy)).

**Extraction** ([`answers.py`](../src/olympiad_ai/answers.py)). $`\hat a(y)`$ is the integer from the **last** match of `FINAL_ANSWER:\s*([0-9]{1,5})\b`. If there is no match, it falls back to the last standalone 1-5 digit integer. The result is normalized (strip `+`, commas and leading zeros) and rejected if it falls outside $`\mathcal A`$. SFT, mining, rewards, evaluation and inference all share this one parser. **v1**: the GRPO reward used its own parser, which took the *first* tag and accepted any number of digits.

## 4. Supervised fine-tuning ([`training/sft.py`](../src/olympiad_ai/training/sft.py))

For a sequence $`z = (p, y)`$ of prompt tokens $`p`$ and completion tokens $`y`$, the loss is the token-averaged negative log-likelihood over completion positions only:

```math
\mathcal L_{\text{SFT}}(\theta) = -\frac{1}{\sum_{z\in\mathcal B}|y|}\sum_{z\in\mathcal B}\ \sum_{t=1}^{|y|} \log \pi_\theta\left(y_t \mid p,\, y_{<t}\right)
```

Prompt positions get label $`-100`$. Sequences are right-truncated at $`L_{\max}`$, which is 2048 for Qwen3-8B and 1024 for DeepSeek-Math-7B.

**QLoRA.** The base weights are frozen in 4-bit NF4 with double quantization and bf16 compute. Each adapted projection $`W\in\mathbb R^{d\times k}`$ is reparameterized as

```math
W' = W + \frac{\alpha}{r} BA,\qquad B\in\mathbb R^{d\times r},\ A\in\mathbb R^{r\times k},\quad r=16,\ \alpha=32
```

on the $`q, k, v, o`$, gate, up and down projections, with dropout 0.05. Only $`A`$ and $`B`$ are trained.

**Optimization.** AdamW with learning rate $`\eta = 1.80\times10^{-5}`$, 50 warmup steps, effective batch size 8 (1 × 8 accumulation), 1 epoch. Early stopping uses val loss (patience 3, evaluated every 500 steps), and the best checkpoint is restored.

**Hyperparameter search** ([`training/tune.py`](../src/olympiad_ai/training/tune.py)). Optuna TPE over $`\eta\in[10^{-5}, 5\times10^{-5}]`$ (log scale), gradient accumulation $`\in\lbrace 4,8,16\rbrace`$, $`L_{\max}\in\lbrace 1024,1536,2048\rbrace`$ and warmup $`\in\lbrace 10,50,100\rbrace`$. The objective was pass@1 on 100 problems (or maj@8 on 50). v1 most likely scored it on the test split ([postmortem A7](postmortem.md#a7-the-learning-rate-was-selected-on-the-test-split)); v2 scores it on `val`.

## 5. Failure mining ([`evaluation/mine.py`](../src/olympiad_ai/evaluation/mine.py))

For each val2 problem $`x`$, sample $`k=8`$ completions $`y_1,\dots,y_k\sim\pi_\theta(\cdot\mid x)`$ with $`T=0.7`$, top-$`p`$ 0.95 and 512 new tokens. Let $`V`$ be the set of parseable samples, $`\hat a_{\text{maj}}`$ the plurality answer over $`V`$, and

```math
\text{agree}(x) = \frac{\max_a \left|\lbrace i\in V:\hat a(y_i)=a\rbrace\right|}{|V|},\qquad
\text{valid}(x) = \frac{|V|}{k}
```

Problem $`x`$ is **mined** iff any of these holds:

```math
\underbrace{\hat a_{\text{maj}}\neq a^\star}_{\text{majority wrong}}\ \lor\ \underbrace{\text{agree}(x)<0.5}_{\text{low agreement}}\ \lor\ \underbrace{\text{valid}(x)<0.5}_{\text{low format validity}}\ \lor\ \underbrace{V=\varnothing}_{\text{no valid extraction}}
```

This targets the RL budget at problems the model does not already solve reliably. The cap was 150 problems for V2, 450 for the large Qwen run, and 250 for V1.

## 6. GRPO ([`training/grpo.py`](../src/olympiad_ai/training/grpo.py), [`training/rewards.py`](../src/olympiad_ai/training/rewards.py))

**Reward.** The sum of three verifiable terms:

```math
R(y) = \underbrace{\begin{cases} +1 & \hat a(y)=a^\star\\ 0 & \hat a(y)\ \text{wrong}\\ -1 & \hat a(y)=\varnothing\end{cases}}_{\text{correctness}}
+\ \underbrace{0.2\,(2\,\mathbb 1[\text{tag}(y)]-1)}_{\text{format}}
+\ \underbrace{0.1\,(2\,\mathbb 1[\hat a(y)\neq\varnothing]-1)}_{\text{range}}
```

This gives five reward levels: $`1.3`$ (correct, tagged), $`0.9`$ (correct via fallback), $`0.3`$ (wrong, tagged), $`-0.1`$ (wrong via fallback), $`-1.3`$ (no answer).

**Objective.** For each prompt $`x`$, sample a group of $`G`$ completions, compute rewards $`r_1,\dots,r_G`$ and group-normalized advantages

```math
\hat A_i = \frac{r_i - \operatorname{mean}(r_{1:G})}{\operatorname{std}(r_{1:G}) + 10^{-4}}
```

then maximize

```math
\mathcal J(\theta) = \mathbb E\left[\frac1G\sum_{i=1}^G\frac1{|y_i|}\sum_{t=1}^{|y_i|}\Big(\min\big(\rho_{i,t}\hat A_i,\ \operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big) - \beta\, D_{i,t}\Big)\right]
```

Here $`\rho_{i,t}=\pi_\theta(y_{i,t}\mid x,y_{i,<t})\,/\,\pi_{\theta_{\text{old}}}(y_{i,t}\mid x,y_{i,<t})`$, and $`D_{i,t} = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1`$ is the per-token KL estimator, with $`\beta = 0.04`$. With one optimization step per generation batch, $`\rho\equiv1`$ and the clip is inactive. $`\pi_{\text{ref}}`$ is the starting checkpoint (SFT).

**Settings.** $`G=2`$, max completion 256 tokens, max prompt 384, $`\eta = 5\times10^{-6}`$, effective batch size 4, 1 epoch, bf16 LoRA (same shape as SFT), TRL `GRPOTrainer`.

### 6.1 Two consequences of G = 2

**The advantage is sign-only.** Take $`G=2`$ with the unbiased std. If $`r_1\neq r_2`$, then $`\operatorname{std}=|r_1-r_2|/\sqrt2`$, so $`\hat A_{1,2}=\pm 1/\sqrt2`$ *regardless of the reward gap*. The reward magnitudes only matter through their ordering. "Correct vs. wrong" and "tagged vs. untagged, both wrong" produce the same update size.

**Many groups carry no signal.** If $`r_1=r_2`$, then $`\hat A=0`$ and the group contributes only the KL term. With $`q_c`$ the probability that a completion falls into reward class $`c`$,

```math
\Pr[\text{zero-variance group}] = \sum_c q_c^2 \ \ge\ p^2 + (1-p)^2
```

for binary correctness with per-sample accuracy $`p`$. Mined problems have low $`p`$ by construction. At $`p=0.1`$, at least 82% of groups give no policy gradient, and two *different* wrong answers both score $`0.3`$. A 256-token cap that truncates the answer line pushes $`q_{-1.3}`$ up further. See [postmortem A3](postmortem.md#a3-the-grpo-setup-gave-a-weak-learning-signal).

## 7. Evaluation ([`evaluation/evaluate.py`](../src/olympiad_ai/evaluation/evaluate.py), [`evaluation/metrics.py`](../src/olympiad_ai/evaluation/metrics.py))

All models are scored on the same $`n=50`$ problems: the first 50 of the test split of `splits/100000`.

| Metric | Definition |
|---|---|
| pass@1 | share of problems whose greedy completion (512 new tokens) has $`\hat a = a^\star`$ |
| maj@8 | share of problems where the plurality answer over 8 samples ($`T=0.7`$, top-$`p`$ 0.95) equals $`a^\star`$ |
| format validity | share of completions with $`\hat a\neq\varnothing`$ |
| agreement | mean over problems of $`\text{agree}(x)`$ as defined in §5 |

**Uncertainty.** For $`k`$ successes out of $`n`$, with $`\hat p=k/n`$ and $`z=1.96`$, the 95% Wilson interval is

```math
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}
```

At $`n=50`$ it is roughly ±12 points around 0.3.

**Paired comparison.** Two models scored on the same problems should be compared on the discordant pairs: $`b`$ problems solved only by model A and $`c`$ solved only by model B. The exact McNemar test gives

```math
p = \min\Big(1,\ 2\sum_{i=0}^{\min(b,c)}\binom{b+c}{i}2^{-(b+c)}\Big)
```

For a 6-problem net gain, $`p=0.031`$ at $`(b,c)=(0,6)`$, $`0.070`$ at $`(1,7)`$ and $`0.109`$ at $`(2,8)`$. v1 stored only aggregates, so $`b`$ and $`c`$ are unknown. v2 writes per-problem predictions (`evaluation_problems_<label>.jsonl`) so the test can be run.
