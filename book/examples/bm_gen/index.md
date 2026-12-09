# Scoring Boltzmann-machine augmentation

This example explains how a **Boltzmann machine (BM)** can be used to augment a small
set of latent representations, and how the resulting candidates are evaluated by an
**external domain scorer**. It is a concept page, a small runnable code skeleton, and a **self-contained notebook**
(`scoring_demo.ipynb`) that executes on every build. No cached external results are
published: all numbers shown in the notebook are synthetic, generated at build time from
a fixed seed and a clearly labelled mock scorer.

```{note}
The score discussed here is **not** computed by the BM. The BM contributes candidate
samples; the score comes from a task-specific predictor supplied by the user. Keeping
these two roles separate is the central design point of this example.
```

## Why an external scorer?

A BM is trained to model the distribution of the training data. Its energy function says
how *typical* a sample is under that distribution — not how *useful* the sample is for
the downstream task. For tasks such as molecular or sequence design, usefulness is
measured by a separate predictor (for example, a classifier trained on experimental or
simulation data). We therefore need a two-stage loop:

1. **Generate** diverse candidates from a BM trained on the current data set.
2. **Score** those candidates with the external predictor.
3. **Select** the top-scoring candidates and add them to the training set.
4. **Repeat** for a small number of rounds.

This is data augmentation driven by a model of the data distribution and steered by a
task-specific objective.

## The loop

Let $Z_0$ be the initial set of $n$ binary latent vectors of dimension $d$. For each
round $r$:

$$
\begin{aligned}
\mathrm{BM}_r &\leftarrow \mathrm{train}(Z_r) \\
\tilde{Z}_r &\leftarrow \mathrm{sample}(\mathrm{BM}_r),\quad \text{deduplicated} \\
s_r &\leftarrow \mathrm{score}(\tilde{Z}_r) \\
Z_{r+1} &\leftarrow \mathrm{topk}(\tilde{Z}_r, s_r)
\end{aligned}
$$

The initial round also scores three reference groups to establish a baseline:

- **origin** — the training latent vectors themselves;
- **gradient-optimised** — continuous optimised vectors, binarised (a strong baseline);
- **random** — random binary vectors of the same size (a no-model control).

Comparing against *both* a strong baseline and a random control is what makes the claim
"augmentation helps" meaningful.

## Avoiding selection bias

If the same predictor is used both to select candidates and to report the final score,
the reported gain is inflated by **selection bias**. Two safeguards are built into the
example:

- **Held-out predictor folds**: select on one fold, report on a different fold that was
  never used for selection.
- **Diversity metrics**: measure pairwise Hamming distance and novelty relative to the
  training set, so that a gain obtained by collapsing onto a single mode is visible.

```{note}
Reported values in the source material were tied to an unreleased sampling component and
were therefore **excluded** from this site. [PLACEHOLDER: re-run the full loop with a
released sampler, locked environment, and fixed seed, then publish verified metrics.]
```

## Code and notebook

- `scoring_demo.ipynb` — runnable augmentation loop with synthetic data and a mock scorer;
  re-executed on every build (`execution_mode: force`), no cached outputs committed.
- `scoring.py` — sequence primitives and the external-scorer protocol.
- `metrics.py` — diversity and novelty metrics computed on the visible layer.

All three are self-written, dependency-light (`numpy`, `torch`, `matplotlib`), and contain
no company-internal paths, codenames, or cached numbers.

```{literalinclude} scoring.py
:language: python
:linenos:
```

```{literalinclude} metrics.py
:language: python
:linenos:
```

The notebook is registered as a subsection in `_toc.yml` ("Runnable synthetic demo").
Its outputs are produced during the build, not stored in the repository.
