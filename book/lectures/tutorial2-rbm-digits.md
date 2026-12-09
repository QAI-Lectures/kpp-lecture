# Tutorial 2 — Feature Learning with Restricted Boltzmann Machines

This tutorial covers the RBM part of the original "RBM & DBN" session. The DBN extension is intentionally out of scope for this first release.

## Task

Classify handwritten digits from `sklearn.load_digits()` (8×8 = 64 pixels, 1,797 images). The raw pixels are a weak feature representation; an RBM is trained **unsupervised** to learn a hidden representation, which is then fed to a linear classifier.

```{mermaid}
flowchart LR
    X[64-d digits] --> A[4-way shift\naugmentation]
    A --> R[Train RBM\n64 -> hidden]
    R --> H[Hidden features]
    H --> P[Pipeline:\nfeatures + LogisticRegression]
    X -.raw pixels.-> B[Baseline classifier]
    P --> C[Test accuracy]
    B --> C
```

## Why an RBM helps

An RBM is a bipartite energy model with visible units $v$ and hidden units $h$ and energy

$$
E(v,h) = -v^\top W h - b^\top v - c^\top h .
$$

Training by contrastive divergence adjusts $W$ so that the hidden units become a compact code for the input distribution. Because this is done without labels, the resulting representation often separates classes better than the raw pixels — the classifier sees features rather than intensities.

## Training loop

1. Augment the 64-dimensional digit vectors by four translations.
2. Fit an `RBMRunner`-style estimator: alternate a **positive phase** (data-driven hidden probabilities) and a **negative phase** (reconstructed samples via a sampler).
3. Transform the data into hidden features.
4. Fit a `LogisticRegression` on those features and compare against a raw-pixel baseline.

The sampler can be switched (e.g. classical simulated annealing or a hardware sampler) without changing the surrounding pipeline — the model interface is identical.

## What to look for

- The **learned weights** can be visualised as small stroke-like filters, showing that the RBM captured pen-stroke structure.
- A **confusion matrix** on the test set shows where the learned features help and where they do not.
- The comparison is deliberately a small, reproducible teaching experiment: exact accuracy values are produced by the notebook at build time, not copied from the source material.

```{note}
The multi-layer DBN section of the original session is excluded from this release. Only the single-layer RBM feature-learning path is reproduced.
```

## Where to go next

- **Example page** → `Examples / RBM digits` for the code structure.
- **Runnable notebook** → `Notebooks / Tutorial 2 — RBM digits`.
- **Full code walkthrough** → [KPP tutorial: RBM classification](https://kaiwu-pytorch-plugin.readthedocs.io/en/latest/source/getting_started/tutorials/rbm_classification.html).
