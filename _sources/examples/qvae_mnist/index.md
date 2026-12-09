# Example — QVAE MNIST

This example is adapted from the open-source KPP `example/qvae_mnist/` project. It is the code companion to **Tutorial 3**. Only the generation and representation-learning path is covered; the anomaly-detection and single-cell case studies are out of scope for this release.

## Model components

```python
# Discrete latent variable with a trainable Boltzmann-machine prior
encoder = BasicEncoder(...)      # x -> q(z|x), Bernoulli z + Exponential zeta
decoder = BasicDecoder(...)      # (z, zeta) -> reconstructed x
prior   = BoltzmannMachine(...)  # energy over latent codes

# Q-ELBO: reconstruction + kl_beta * (BM energy of positive vs negative codes)
loss = reconstruction_loss + kl_beta * bm_energy_gap(q_pos, q_neg)
```

## Two-phase training

1. Train the VAE with `q.detach()` so gradients flow to the encoder/decoder but not back into the prior update.
2. Update the BM prior on detached latent codes so it learns the aggregate latent distribution.
3. Repeat. Sampler choice (classical SA or hardware) does not change this interface.

## Downstream diagnostics

- **Latent features** `q` fed to an MLP classifier.
- **t-SNE** projection to inspect class separation.
- **Reconstruction quality** and generated samples.

```{warning}
No cached FID, accuracy or t-SNE figures are copied from the source material. Those values are bound to untracked output directories in the upstream project and cannot be reproduced from a clean checkout. All numbers on this teaching site are generated at build time by the runnable notebook with a self-contained setup.
```

## Where to go next

- **Lecture** → `Lectures / Tutorial 3 — Q-VAE on MNIST`.
- **Runnable notebook** → `Notebooks / Tutorial 3 — QVAE MNIST`.
- **Full source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).
