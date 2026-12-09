# Tutorial 3 — Q-VAE on MNIST

## Core idea

A standard variational autoencoder uses a Gaussian prior over a continuous latent variable. The **Q-VAE** in this tutorial replaces it with a trainable **Boltzmann-machine prior** over a *discrete* latent variable. The result is a model whose latent space has an energy interpretation and whose prior can be sampled with either classical or hardware samplers without changing the surrounding pipeline.

The discrete latent follows the DVAE++ construction: a Bernoulli variable $z$ smoothed by an exponential variable $\zeta$, giving a relaxed but still discrete code.

```{mermaid}
flowchart LR
    X[Image] --> E[Encoder]
    E --> Q[Discrete latent z, zeta]
    Q --> D[Decoder]
    D --> Xr[Reconstruction]
    Q --> BM[BM prior:\nenergy of positive/negative codes]
    BM --> KL[KL-like term]
    Xr --> REC[Reconstruction loss]
    REC --> OBJ[Q-ELBO]
    KL --> OBJ
```

## Q-ELBO objective

$$
\mathcal{L}_{\text{Q-ELBO}} = \underbrace{\mathbb{E}_{q(z\mid x)}[\log p(x\mid z)]}_{\text{reconstruction}}
\;-\;
\beta \, \underbrace{\bigl(\text{energy}_{\text{BM}}(z^{+}) - \text{energy}_{\text{BM}}(z^{-})\bigr)}_{\text{KL-like term using BM energies}}
$$

The KL term is not an analytic Gaussian KL. It is evaluated by comparing the BM energy of positive latent codes (encoder outputs) against negative codes drawn from the BM. This is why the prior is called *energy-based*: sampling the prior is a Boltzmann-machine problem.

## Two-phase training

1. **VAE phase** — train encoder/decoder with the reconstruction term and the BM-energy KL.
2. **BM phase** — update the BM prior on latent codes detached from the encoder (`q.detach()`), so the prior learns the aggregate latent distribution rather than chasing each batch.

Representative configuration from the source tutorial: `dist_beta = 10`, `kl_beta = 1e-6`, `num_latent_units = 64`.

## Downstream use

Latent features $q$ can be fed to an MLP classifier. The tutorial also uses t-SNE to visualise whether the learned latent space separates digit classes, and reports reconstruction quality. These are teaching diagnostics rather than benchmark claims: the notebook generates its own values at build time.

```{note}
The anomaly-detection and single-cell case studies that appear elsewhere in the source material are **not** part of this tutorial page. This release covers Q-VAE on MNIST as generation and representation learning only.
```

## Where to go next

- **Example page** → `Examples / QVAE MNIST` for the model code structure.
- **Runnable notebook** → `Notebooks / Tutorial 3 — QVAE MNIST`.
- **Full code walkthrough** → [KPP tutorial: Q-VAE on MNIST](https://kaiwu-pytorch-plugin.readthedocs.io/en/latest/source/getting_started/tutorials/qvae_mnist.html).
