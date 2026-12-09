# QAI-Lectures site template

A course-agnostic Jupyter Book v1 site skeleton matching
[Math4ML](https://healthml.github.io/Math4ML/)'s layout. This repository is marked as a
GitHub **template**; use *Use this template* to create a new lecture site.

The default branch holds **only self-written and placeholder content** — no course-derived
material. Add course content on `main` (or a dedicated content branch) in the new repo.

## Layout

- `book/` — main book root (`_config.yml`, `_toc.yml`, `index.md`, `assets/`, `lectures/`,
  `examples/`, `datasets/`, `references.bib`)
- `drafts/` — independent second book
- `deploy.sh` — `jupyter-book build` + `ghp-import`
- `requirements.txt` — pinned Jupyter Book **v1** stack

## Placeholders to replace in each new instance

| File | Placeholder | Example (`kpp-lecture`) |
|---|---|---|
| `book/_config.yml` | `title: Quantum AI Lectures — <COURSE>` | `Quantum AI Lectures — KPP` |
| `book/_config.yml` | `repository.url: .../ <REPO>` | `https://github.com/QAI-Lectures/kpp-lecture` |
| `book/_config.yml` | `repository.branch` | `main` or `kpp-content` |
| `book/_config.yml` | `html.baseurl: .../ <REPO>/` | `https://qai-lectures.github.io/kpp-lecture/` |
| `drafts/_config.yml` | `baseurl: .../ <REPO>/drafts/` | `.../kpp-lecture/drafts/` |
| `book/assets/logo.png` | placeholder image | official course mark |

## Reuse

`kpp-lecture` is the first example instance. The same skeleton is intended to be reused
for `ml`, `quantum_ml`, `qml`, `qc`, `qec`, and other lecture series; do not hard-code
KPP-specific values here.

## Build locally

```bash
python -m pip install -r requirements.txt
bash deploy.sh   # publishes to gh-pages; for a local check run: jupyter-book build book/
```

Architecture decisions and the terminology baseline live in the WorkBuddy build workspace
(`kpp-site-build/`), not in this template.
