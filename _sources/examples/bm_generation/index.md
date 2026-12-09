# Boltzmann machine generation

This page explains the code that the quick-start page calls. It follows the upstream
`example/bm_generation` project from `kaiwu-pytorch-plugin-collaboration-clean` and keeps
the experimental helpers intact for this release.

## What is vendored

```text
_bm/
  trainer.py, saver.py, data_loader.py   official BM training stack
  data_input/z_128_100.npy              initial 100 x 128 binary sequences
  augment_score/run_augment_score.py    GARDN-SANDSTORM scoring chain
  opt_bench/                            worker/sampler comparison and iteration helpers
  opt_bench/vendor/                     C++ kernel sources for fastSA
```

The GARDN checkout is not vendored. It is selected with the `GARDN_REPO` environment
variable. If `BM_PRIOR_NPZ` is absent, the earlier-chain comparison is explicitly skipped.

## Training worker and BM trainer

`make_worker(arm, seed)` maps a name to a solver that implements `solve(ising_matrix)`:

```python
def make_worker(arm, seed):
    if arm == "sa":
        return kw.classical.SimulatedAnnealingOptimizer(...)
    if arm == "fastsa":
        from optimizers import FastSAOptimizer
        return FastSAOptimizer(...)
    if arm == "gibbs":
        return GibbsSolver(size_limit=10, num_steps=100, rand_seed=seed)
    raise ValueError(arm)
```

The same worker object is used in the positive phase (`condition_sample`) and the
negative phase (`bm.sample`). `Trainer.train()` runs the official 101-step recipe with
batch size 15, learning rate 0.02, weight decay 0.01, and `alpha=0.5`, `beta=10`.

## Sampling and metrics

Each trained model is sampled with its own worker and with Gibbs, 1000 raw solutions per
combination. Duplicates are removed with `np.unique`. The helper metrics answer different
questions:

- `pairwise_hamming`: diversity of a candidate set;
- `cluster_count`: whether high scores come from many modes or one collapsed mode;
- `novelty_to_train`: minimum Hamming distance to the original training set.

## How GARDN-SANDSTORM scoring works

`ScoreChain` in `augment_score/run_augment_score.py` reproduces the discriminator chain
from the GARDN-SANDSTORM repository. A binary vector `z` is decoded into a 137-nt sequence
by the generator, converted to one-hot features together with a contact map, and passed
to fold-specific discriminators. The reported score is `prediction_output_0`, the
predicted ON value.

Fold 93 is the **selection fold**: `argsort(-s93)[:top_k]` chooses the next training set.
Fold 74 never participates in selection and is used only to test whether the gain
transfers to a held-out discriminator. This distinction is why a fold-93 increase alone
is not evidence of a real improvement.

## Iteration helper

`opt_bench/run_iter.py` chains the single-round recipe:

```python
for r in range(1, IT_ROUNDS + 1):
    model = train_on(train_z, save_path, seed=10 + r)
    z, x = sample_unique(model, seed=100 + r)
    s93 = it_chain.on_value(z, fold="93")
    keep = np.argsort(-s93)[:IT_TOP_K]
    train_z = z[keep].copy()
```

Round 1 reuses the fastSA checkpoint produced by the single-round comparison; rounds 2 and
3 retrain on the previous top-100 set. The loop records pool means, top-100 means on both
folds, Hamming distance, cluster count, novelty and overlap with the previous round.

## Where to go next

- **Explanation** → `Concepts / Fully connected Boltzmann machines`.
- **Runnable code** → `Quick start / Boltzmann machine generation`.
- **Upstream source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).

Code excerpts are derived from QBoson upstream sources under Apache-2.0.
