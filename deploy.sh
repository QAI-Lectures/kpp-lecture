#!/usr/bin/env bash
# Math4ML-parity local deploy. Run from the repo root.
set -euo pipefail
jupyter-book clean book/
jupyter-book build book/
ghp-import -n -p -f book/_build/html
