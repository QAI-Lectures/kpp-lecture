# Preface

Welcome to **Quantum AI Lectures (KPP)**, a hands-on teaching site for quantum machine
learning in the QAI-Lectures org. This first release focuses narrowly on two foundations:

- **Boltzmann machines and restricted Boltzmann machines** — energy-based models, the
  Boltzmann distribution, partition functions, contrastive divergence and Gibbs sampling.
- **Q-VAE for anomaly detection** — a quantum variational autoencoder scored by free
  energy, with energy-supervised training and threshold-based evaluation.

Theory is collected in **Lectures**, runnable material in **Examples**, and small
self-contained data in **Datasets**. These three parts are the reserved structure of the
site and are populated incrementally.

## Why these foundations?

- **Energy-based modelling** gives one language for expressing a probability distribution
  through a scalar energy function, and for connecting generative models with
  optimization.
- **Boltzmann machines** make sampling the central computational primitive. Contrastive
  divergence and block-Gibbs sampling show how a model can be trained when the partition
  function is intractable, and why quantum samplers are studied as an alternative.
- **Variational autoencoders** turn the same energy view into a representation-learning
  objective. The Q-VAE example uses free energy both as a training signal and as an
  anomaly score, linking the generative and discriminating sides of the course.

Jupyter Book keeps theory and code side by side: every concept can be opened, modified and
re-run by the reader.

## Source and attribution

Material on this site is derived from the open-source
[Kaiwu-PyTorch-Plugin (KPP)](https://github.com/qboson/kaiwu-pytorch-plugin) project.
Upstream source and documentation carry the following notice:

> Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.  
> SPDX-License-Identifier: Apache-2.0

KPP is distributed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0); the upstream `LICENSE`
and `NOTICE` files remain the authoritative attribution for any code or text carried over
from that project. This teaching site is an educational derivative and is not affiliated
with or endorsed by QBoson.

## Scope of this release

- **English only** — translations and a Chinese master are out of scope for v1.
- **Placeholders are intentional.** Pages marked *coming soon* are self-written stubs;
  no QBoson-derived lecture text has been migrated yet.
- **No cached experimental results are published.** The runnable example under
  *Examples → Scoring Boltzmann-machine augmentation* generates all of its numbers at
  build time from a fixed seed and a clearly labelled **mock** scorer. It demonstrates the
  mechanics of the augmentation loop, not a scientific result.
- **No SDK, licence-activation, credential or internal-path material** is reproduced. The
  external scoring chain and any unpublished sampler work are deliberately excluded.

## How this book is built

The site is a Jupyter Book v1 project. `book/_config.yml` sets `execute: cache` as the
general notebook policy; the synthetic demo overrides it with per-notebook
`execution_mode: force` so its outputs are regenerated on every build. The published HTML
is served from the `gh-pages` branch.

## Table of Contents

```{tableofcontents}
```
