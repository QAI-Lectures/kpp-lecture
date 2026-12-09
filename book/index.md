# Preface

Welcome to **Quantum AI Lectures (KPP)**, a teaching site built on the open-source
[Kaiwu-PyTorch-Plugin (KPP)](https://github.com/qboson/kaiwu-pytorch-plugin) project. This
first release reproduces the three hands-on tutorials from the KPP course:

- **Tutorial 1 — Fully connected Boltzmann machine**: small-sample sequence augmentation
  with a full BM, conditioned positive phase, free-running negative phase, and an external
  domain scorer.
- **Tutorial 2 — Restricted Boltzmann machine**: unsupervised feature learning on
  handwritten digits and a linear classifier on the learned hidden features. The DBN
  extension is out of scope for this release.
- **Tutorial 3 — Q-VAE on MNIST**: a discrete latent variable with a trainable
  Boltzmann-machine prior, two-phase Q-ELBO training, and representation diagnostics.

The book is organised into four parts: **Lectures** (concept pages), **Examples** (code
structure of the upstream examples), **Notebooks** (self-contained runnable demonstrations),
and **Datasets** (reserved for future content).

## How this book is built

The site is a Jupyter Book v1 project. `book/_config.yml` sets `execute: cache` as the
general notebook policy; each teaching notebook overrides it with per-notebook
`execution_mode: force`, so its outputs are regenerated on every build. The notebooks use
synthetic data with fixed seeds and, where a domain scorer would be needed, a clearly
labelled **mock** function. No cached outputs are committed to the repository, and no
numerical or figure material is copied from the source slides. All displayed values are
produced at build time in the locked build environment.

Code is hidden by default on teaching pages: setup and plotting cells carry the
`hide-input` tag, while the cells that carry the key idea remain visible. Step-by-step
code walkthroughs belong on the documentation site (links below).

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

- **English only** — translations and a Chinese master are out of scope.
- **No cached experimental results** are published. Every number shown in a notebook is
  generated at build time from a fixed seed and synthetic data.
- **No unpublished material** — the external scoring chain, the DBN extension, the
  anomaly-detection and single-cell case studies, and any sampler work awaiting official
  release are deliberately excluded.
- **No SDK, licence-activation or credential material** is reproduced.

## References

- [Kaiwu SDK documentation](https://kaiwu-sdk-docs.qboson.com/) — the SDK and sampler
  reference used by the upstream examples, including installation and hardware backends.
- [Kaiwu-PyTorch-Plugin documentation](https://kaiwu-pytorch-plugin.readthedocs.io/) — the
  full API reference and the step-by-step code walkthroughs for all three tutorials.
- [KPP pull requests](https://github.com/qboson/kaiwu-pytorch-plugin/pulls) — upstream
  development, upcoming sampler releases and changes that are not yet in this teaching
  site.

## Table of Contents

```{tableofcontents}
```
