# Tutorial 1 — Generative Modeling with a Fully Connected Boltzmann Machine

## Why a full Boltzmann machine?

A restricted Boltzmann machine (RBM) only connects visible units to hidden units. A **fully connected Boltzmann machine (BM)** also allows visible–visible and hidden–hidden couplings, so it can represent arbitrary pairwise correlations between positions. That matters when the data are short biological sequences: the correlation between two positions is often the signal we want to regenerate.

The application in this tutorial is **small-sample sequence augmentation**: learn the distribution of a small set of high-scoring sequences and sample new ones that preserve its statistics, reducing the data-scarcity bottleneck in aptamer / RNA selection.

```{mermaid}
flowchart LR
    D[Small sequence set\n100 x 128 binary] --> T[Train full BM\n128 visible / 32 hidden]
    T --> S[Block-Gibbs sampling\nnew candidate sequences]
    S --> E[External domain scorer\nscore is NOT from the BM]
    E --> K[Keep top-k candidates]
    K -.->|next round| T
```

## Energy model

The BM assigns an energy to a joint configuration $(v, h)$:

$$
E(v,h) = -\sum_{i<j} W_{ij}^{(v)} v_i v_j - \sum_{i<j} W_{ij}^{(h)} h_i h_j - \sum_{i,j} W_{ij} v_i h_j - \sum_i b_i v_i - \sum_j c_j h_j
$$

and the probability of a visible vector is the marginal $p(v)=\sum_h e^{-E(v,h)}/Z$. The partition function $Z$ is intractable, which is why training relies on sampling rather than exact likelihood.

## Training objective

The tutorial combines two terms:

$$
\mathcal{L} = \alpha \, D_{\mathrm{KL}} + (1-\alpha)\, \mathcal{L}_{\mathrm{NCL}}, \qquad \alpha = 0.5
$$

- **Positive phase**: clamp a data sample and use `condition_sample()` to obtain hidden and visible configurations consistent with that sample.
- **Negative phase**: run unconstrained `sample()` from the model to obtain fantasy samples.
- $D_{\mathrm{KL}}$ pushes the model distribution toward the data; the non-contrastive term (NCL) stabilises learning when the positive phase is only partially observed.

An Adam optimiser with a cosine schedule and warm-up is used. The original implementation parallelises the positive phase with shared-memory workers.

## Sampling and evaluation

After training, block-Gibbs sampling generates candidates. Duplicates are removed, and a **principal-component projection** is used to check whether the generated cloud covers the original data manifold. Crucially, the quality score used to rank candidates comes from a **separate domain scorer** — the BM itself does not know which sequences are "good". This separation is the central design point of the example.

```{note}
The teaching notebook in the **Notebooks** part reproduces this loop with synthetic binary data and a clearly labelled mock scorer. No experimental numbers or figures from the source slides are copied here; all values are generated at build time from a fixed seed.
```

## Where to go next

- **Example page** → `Examples / BM generation` for the code structure of the real project.
- **Runnable notebook** → `Notebooks / Tutorial 1 — BM augmentation`.
- **Full code walkthrough** → [KPP tutorial: BM generation](https://kaiwu-pytorch-plugin.readthedocs.io/en/latest/source/getting_started/tutorials/bm_generation.html).
