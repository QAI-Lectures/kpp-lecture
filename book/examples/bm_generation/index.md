# Example — BM Generation

This example is adapted from the open-source KPP `example/bm_generation/` project. It is the code companion to **Tutorial 1**. The published page contains only the structural skeleton and short, self-written excerpts: no cached scores, no internal paths, no unpublished sampler code.

## Project layout

```text
bm_generation/
  trainer.py        # training loop: cosine warm-up, positive/negative phases
  data_loader.py    # load binary sequence vectors
  saver.py          # checkpoint helpers
  (notebook)        # train_bm / sample_bm workflow
```

## Training loop (excerpt)

The core update combines a KL term and a non-contrastive term, with an Adam optimiser and a warm-up cosine schedule:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
scheduler = CosineScheduleWithWarmup(optimizer, warmup_steps, total_steps)

for step in range(total_steps):
    # positive phase: clamp a data sample, condition the model on it
    pos = model.condition_sample(data_batch)
    # negative phase: free-running sample from the model
    neg = model.sample()

    kl = kl_divergence(pos, neg)
    ncl = non_contrastive_loss(pos, data_batch)
    loss = alpha * kl + (1.0 - alpha) * ncl

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
```

```{note}
The excerpt above is a simplified teaching skeleton, not the verbatim upstream file. It omits the multi-process shared-memory worker management of the original trainer.
```

## Sampling workflow

1. Load a trained checkpoint.
2. Run block-Gibbs sampling to produce candidate vectors.
3. Remove duplicate candidates.
4. Project the candidate cloud with PCA together with the original data to check manifold coverage.
5. Rank candidates with a **domain scorer external to the BM**.

```{warning}
The external scoring chain (external model repositories, fold-specific discriminators and their cached scores) is deliberately **not** reproduced here. The runnable notebook uses a clearly labelled **mock scorer** instead; no published number on this site is an experimental result.
```

## Where to go next

- **Lecture** → `Lectures / Tutorial 1 — BM generation`.
- **Runnable notebook** → `Notebooks / Tutorial 1 — BM augmentation`.
- **Full source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).
