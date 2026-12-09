# Quantum AI Lectures — \<COURSE\>

A reusable Jupyter Book site template for the QAI-Lectures org. The default branch holds
**no course-derived content** — only self-written and placeholder pages. Real lectures
and examples are added on a dedicated content branch (or directly on `main`, if the
course has no copyright-sensitive material).

The layout follows [Math4ML](https://healthml.github.io/Math4ML/): a `book/` book root,
an independent `drafts/` book, reserved `examples`/`datasets` parts, and `execute: cache`.

`kpp-lecture` is the first **example instance** of this template. The template itself is
course-agnostic and is intended to be reused for `ml`, `quantum_ml`, `qml`, `qc`, `qec`,
and other lecture series — do not hard-code KPP-specific values here.

The top-left `logo` in `_config.yml` points to `assets/logo.png`, a **placeholder** asset
that must be replaced before a course goes public.

```{tableofcontents}
```
