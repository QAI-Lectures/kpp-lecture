# Quantum AI Lectures — KPP

A Jupyter Book v1 lecture site for the QAI-Lectures org. This repository is an example
instance created from the `QAI-Lectures/template-site` GitHub template.

## Layout

- `book/` — main book root (`_config.yml`, `_toc.yml`, `index.md`, `assets/`, `_static/`,
  `lectures/`, `examples/`, `datasets/`, `references.bib`)
- `drafts/` — independent second book
- `deploy.sh` — `jupyter-book build` + `ghp-import`
- `requirements.txt` — pinned Jupyter Book **v1** stack

`book/_static/custom.css` keeps the placeholder navbar logo at a compact height. Replace
`book/assets/logo.png` with the course mark when one is available.

## Content

- `book/lectures/` — theory pages; still placeholders in this release.
- `book/examples/bm_gen/` — scoring concept page plus a runnable, synthetic demo notebook.
  All notebook values are generated at build time; no cached experimental results are
  published.
- `book/datasets/` — reserved, currently a placeholder.

## Source and attribution

Material on this site is derived from the open-source
[Kaiwu-PyTorch-Plugin (KPP)](https://github.com/qboson/kaiwu-pytorch-plugin) project:

> Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.  
> SPDX-License-Identifier: Apache-2.0

KPP is distributed under the Apache License 2.0; the upstream `LICENSE` and `NOTICE` files
are the authoritative attribution for any code or text carried over from that project.

## Build locally

```bash
python -m pip install -r requirements.txt
jupyter-book build book/                      # local check
bash deploy.sh                                # publishes to gh-pages
```

Published site: <https://qai-lectures.github.io/kpp-lecture/>.
