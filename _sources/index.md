# Preface

Welcome to **Quantum AI Lectures (KPP)**, a teaching site built on the open-source
[Kaiwu-PyTorch-Plugin (KPP)](https://github.com/qboson/kaiwu-pytorch-plugin) project.
This release presents three worked examples:

- **Fully connected Boltzmann machine**: small-sample sequence augmentation with a trained
  BM, several worker/sampler configurations, an external domain scorer, and a three-round
  top-k loop.
- **Restricted Boltzmann machine**: unsupervised feature learning on handwritten digits,
  followed by a linear classifier on the learned hidden features. The DBN extension is out
  of scope.
- **Q-VAE on MNIST**: a discrete latent variable with a trainable Boltzmann-machine prior,
  two-phase training, reconstruction and latent diagnostics, and a downstream classifier.

The book has four parts: **Concepts** (short explanations), **Code walkthroughs** (what the
notebook code actually calls), **Quick start** (the executable notebooks), and **Datasets**
(reserved for future content).

## What is actually run

The quick-start pages are built from the upstream example code, not from synthetic
replacements. They use the real datasets, real KPP model classes and the real solver
interfaces. The BM example keeps its worker/sampler comparison and its external scoring
chain; the RBM example uses `RBMRunner` inside and outside a scikit-learn `Pipeline`; the
Q-VAE example trains the encoder/decoder and BM prior, extracts features, and trains the
downstream classifier.

Each notebook was executed once at full configuration with fixed seeds. The displayed
values come from that recorded run; no result figure or number is copied from the source
slides. Setup and plotting cells are hidden in the rendered pages, while cells that carry
a teaching point remain visible.

## Kaiwu SDK license and classical solvers

KPP uses the Kaiwu SDK for both classical simulated annealing (SA) and quantum CIM
execution. The quick-start notebooks use the classical path. The notebooks inline the
upstream `example/license_activate.py` helper: it reuses a locally cached license when one
is available, and otherwise prompts interactively for credentials.

Before running a notebook locally:

1. Use a supported Python version and install KPP with its SDK. The version matrix and
   installation commands are in the
   [installation guide](https://github.com/QBoson/kaiwu-pytorch-plugin/blob/main/docs/source/getting_started/installation.md).
2. Set the environment variables `USER_ID` and `SDK_CODE` if you do not have a cached
   license. Never hardcode them in a notebook or commit them to a repository.
3. Alternatively run the interactive helper once from the repository root:
   `python example/license_activate.py`. To check an existing cache, use
   `python example/license_activate.py --verify-only`.
4. The notebooks call `kw.license.init(...)` through the inlined helper. A valid cache
   makes execution non-interactive.

SA is the classical solver used throughout this site. It is also the recommended
development backend before consuming QPU quota. `use_cim=True` switches to
`CIMOptimizer`, which requires separate device access and is not used in the published
runs.

## Source and attribution

Material on this site is derived from the open-source
[Kaiwu-PyTorch-Plugin (KPP)](https://github.com/qboson/kaiwu-pytorch-plugin) project.
Upstream source and documentation carry the following notice:

> Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.  
> SPDX-License-Identifier: Apache-2.0

KPP is distributed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0);
the upstream `LICENSE` and `NOTICE` files remain the authoritative attribution for any code
or text carried over from that project. This teaching site is an educational derivative.

## Scope of this release

- **English only** — no Chinese master or bilingual pages.
- **No slide figures or cached slide numbers** are reproduced.
- **No credentials** are stored in this repository.
- The BM example retains its upstream scoring chain and optimisation utilities; a later
  pass will separate the teaching skeleton from the experimental helpers.

## References

- [Kaiwu SDK documentation](https://kaiwu-sdk-docs.qboson.com/) — SDK and sampler reference.
- [Kaiwu-PyTorch-Plugin documentation](https://kaiwu-pytorch-plugin.readthedocs.io/) — API reference and extended walkthroughs.
- [KPP pull requests](https://github.com/qboson/kaiwu-pytorch-plugin/pulls) — upstream development.

## Table of Contents

```{tableofcontents}
```
