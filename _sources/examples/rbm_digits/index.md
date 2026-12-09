# RBM digits

This page explains the code called by the quick-start page. It follows the upstream
`example/rbm_digits` project. The DBN extension is not part of this release.

## Project layout

```text
_rbm/
  rbm_digits.py       RBMRunner: data, training, feature extraction, plots
  rbm_classifier.py   train_classifier(): Pipeline and raw-pixel baseline
```

## RBMRunner architecture

`RBMRunner` is a scikit-learn-compatible estimator: it inherits `TransformerMixin` and
`BaseEstimator` and implements `fit`, `transform`, and `load_data`.

- `__init__` selects the sampler. `use_cim=False` uses
  `SimulatedAnnealingOptimizer(alpha=0.999, size_limit=100)`; the CIM branch is retained but
  not executed here.
- `load_data()` splits the digits first, then augments **only the training set** by four
  translations. `MinMaxScaler` is fitted on augmented training data and applied to the
  untouched test set.
- `fit()` builds `RestrictedBoltzmannMachine(n_visible, n_components)`, then for each batch
  calls `get_hidden()` for the positive phase and `sample(sampler)` for the negative phase.
  The objective is `rbm.objective(x, s)` plus weight and bias decay.
- `transform()` calls `rbm.get_hidden()` and returns the columns after `num_visible`, i.e.
  the hidden-unit features.

Core update:

```python
x = rbm.get_hidden(x)
s = rbm.sample(self.sampler)
w_weight_decay = 0.02 * torch.sum(rbm.quadratic_coef**2)
b_weight_decay = 0.05 * torch.sum(rbm.linear_bias**2)
objective = rbm.objective(x, s) + w_weight_decay + b_weight_decay
objective.backward()
opt_rbm.step()
```

## Two ways to use it

Direct feature extraction:

```python
runner = RBMRunner(n_components=128, learning_rate=0.1, batch_size=32, n_iter=6)
runner.fit(X_train)
H_train = runner.transform(X_train)
```

Pipeline with a downstream classifier:

```python
logistic = LogisticRegression(C=500.0, max_iter=1000, random_state=42)
classifier = Pipeline(steps=[("rbm", runner), ("logistic", logistic)])
classifier.fit(X_train, y_train)
```

`train_classifier()` runs that pipeline and also fits a raw-pixel logistic regression on
the same split, so the printed accuracies compare learned features against the original
64-dimensional input.

## Artefacts to inspect

- `plot_weights()` shows the learned `quadratic_coef` as 8x8 filters.
- `plot_confusion_matrix()` shows errors of the RBM-feature classifier.
- The raw-pixel baseline is the control, not a second model trained on hidden features.

## Where to go next

- **Explanation** → `Concepts / RBM feature learning`.
- **Runnable code** → `Quick start / RBM digits`.
- **Upstream source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).

Code excerpts are derived from QBoson upstream sources under Apache-2.0.
