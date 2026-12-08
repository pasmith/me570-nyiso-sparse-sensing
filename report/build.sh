#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

REPORT_MD="${1:-final-report.md}"
HEADER_TEX="${2:-pandoc-header.tex}"
OUT_PDF="${3:-${REPORT_MD%.md}.pdf}"

if [[ ! -f "$REPORT_MD" ]]; then
  echo "Error: Markdown file '$REPORT_MD' not found." >&2
  exit 1
fi

if [[ ! -f "$HEADER_TEX" ]]; then
  echo "Error: Header/template file '$HEADER_TEX' not found." >&2
  exit 1
fi

CSL=/usr/local/texlive/2026/texmf-dist/tex/latex/citation-style-language/styles/ieee.csl

# Automatically switch to single-column geometry when using a single-column header
LAYOUT_ARGS=()
if [[ "$HEADER_TEX" == *"single"* ]]; then
  LAYOUT_ARGS+=(-V fontsize=10pt)
else
  LAYOUT_ARGS+=(-V geometry:margin=0.7in -V classoption=twocolumn -V fontsize=10pt)
fi

pandoc "$REPORT_MD" \
  -H "$HEADER_TEX" \
  --lua-filter=chit.lua \
  --citeproc --csl "$CSL" --bibliography refs.bib \
  --pdf-engine=xelatex \
  "${LAYOUT_ARGS[@]}" \
  -o "$OUT_PDF"
echo "wrote $OUT_PDF"
