# Example — RBM Digits

This example is adapted from the open-source KPP `example/rbm_digits/` project. It is the code companion to **Tutorial 2**. The DBN extension of the original session is out of scope here.

## What the code does

A restricted Boltzmann machine is trained without labels on digit vectors, then used as a feature extractor for a linear classifier.

```python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 64-d digit vectors, optionally augmented by four translations
X, y = load_digits(return_X_y=True)

# RBMRunner is a sklearn-compatible estimator: fit() trains the RBM,
# transform() returns the hidden-unit features.
model = Pipeline([
    ("rbm", RBMRunner(n_components=64, n_iter=20)),
    ("clf", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
```

```{note}
`RBMRunner` above stands for the upstream `RestrictedBoltzmannMachine` wrapper. The snippet is a teaching skeleton; the runnable notebook implements the same idea with a self-contained NumPy RBM.
```

## Artefacts to inspect

- **Learned weights** — small stroke-like filters over the 8×8 grid.
- **Confusion matrix** — shows which digit pairs the learned features confuse.
- **Baseline comparison** — the same classifier trained on raw pixels.

No cached accuracy values or figures are copied from the source material. The notebook produces its own numbers at build time.

## Where to go next

- **Lecture** → `Lectures / Tutorial 2 — RBM feature learning`.
- **Runnable notebook** → `Notebooks / Tutorial 2 — RBM digits`.
- **Full source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).
