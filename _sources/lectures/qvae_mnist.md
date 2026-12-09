# Q-VAE on MNIST

## Core idea

A standard variational autoencoder places a Gaussian prior over a continuous latent variable. The **Q-VAE** replaces it with a trainable **Boltzmann-machine prior** over a *discrete* latent variable. The latent space therefore has an energy interpretation, and the prior can be sampled with a classical solver without changing the surrounding pipeline.

The discrete latent follows the DVAE++ construction: a Bernoulli variable $z$ smoothed by an exponential variable $\zeta$, giving a relaxed but still discrete code.

## Q-ELBO objective

$$
\mathcal{L}_{\text{Q-ELBO}}
=
\mathbb{E}_{q(z\mid x)}[\log p(x\mid z)]
-
\beta\,
\bigl(E_{\text{BM}}(z^{+})-E_{\text{BM}}(z^{-})\bigr).
$$

The KL term is not an analytic Gaussian KL. It is estimated by comparing the BM energy of positive latent codes produced by the encoder against negative codes drawn from the BM prior.

## Two-phase training

1. **VAE phase** — train encoder and decoder with the reconstruction term and the BM-energy term.
2. **BM phase** — update the BM prior on latent codes detached from the encoder, so the prior learns the aggregate latent distribution rather than chasing each batch.

The example records the training curve, reconstruction quality and a t-SNE view of the latent space. It then extracts latent features and trains an MLP classifier, and also runs the same workflow through the end-to-end pipeline.

## Downstream use

Latent features `q` (or `zeta`) can be fed to an MLP classifier. The `get_full_pipeline()` helper wraps Q-VAE training, feature extraction and classifier training into a single scikit-learn-style estimator.

## Where to go next

- **Code walkthrough** → `Code walkthroughs / QVAE MNIST`.
- **Runnable notebook** → `Quick start / QVAE MNIST`.
- **Upstream source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).
