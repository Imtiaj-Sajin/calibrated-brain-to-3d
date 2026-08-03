#!/usr/bin/env bash
# Regenerate the tables from results/*.json, then build manuscript/main.pdf.
# Four passes: pdflatex -> bibtex -> pdflatex x2, so refs and citations settle.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> regenerating tables from results/"
python scripts/build_manuscript_tables.py

cd manuscript
echo "==> pdflatex (1/3)"
pdflatex --enable-installer -interaction=nonstopmode main.tex > /dev/null
echo "==> bibtex"
# bibtex exits non-zero on mere warnings (e.g. an incomplete entry), which would
# otherwise abort the build under `set -e`. Surface them, then carry on.
bibtex main > /dev/null || true
if grep -qi "warning--" main.blg; then
  echo "   bibtex warnings:"
  grep -i "warning--" main.blg | sed 's/^/     /'
fi
echo "==> pdflatex (2/3)"
pdflatex --enable-installer -interaction=nonstopmode main.tex > /dev/null
echo "==> pdflatex (3/3)"
pdflatex --enable-installer -interaction=nonstopmode main.tex > /dev/null

# Font-shape substitutions are benign; only real undefined refs/citations matter.
unresolved=$(grep -i "undefined" main.log | grep -vi "font shape" | sort -u || true)
if [ -n "$unresolved" ]; then
  echo "!! unresolved references remain:"
  printf '%s\n' "$unresolved" | sed 's/^/     /'
fi
echo "==> built $(pwd)/main.pdf ($(du -h main.pdf | cut -f1))"
