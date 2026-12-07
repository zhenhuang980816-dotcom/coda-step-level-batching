#!/bin/bash
# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-06
# Numbers of Tables I to III and Figs. 3 to 7 from paper_results/ (CPU, a few minutes), or from new runs with
# the same layout: RESULTS=results bash run/paper.sh. FONT must point to a Times New Roman TrueType file.
#   FONT=/path/to/times.ttf bash run/paper.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
RESULTS=${RESULTS:-paper_results}
case "$RESULTS" in /*) ;; *) RESULTS="$ROOT/$RESULTS" ;; esac
FONT=${FONT:?set FONT to a Times New Roman .ttf file}
P="$OUT/paper"
mkdir -p "$P/figures" "$P/prototype/full/real" "$P/prototype/r2/real"
SHA=$( (sha256sum sim/policies/coda.py 2>/dev/null || shasum -a 256 sim/policies/coda.py) | cut -d' ' -f1)
# numbers of Tables I to III and of the text
(cd sim && "$PY" numbers_table.py --main "$RESULTS/simulation/main" --px "$RESULTS/simulation/sweeps" --job paper \
    --sha "$SHA" --out "$P/numbers.md")
# Figs. 4 to 7, compared with the stored plotted data (only the "source" notes may differ)
(cd sim && "$PY" plot_figs.py --main "$RESULTS/simulation/main" --px "$RESULTS/simulation/sweeps" --font "$FONT" \
    --out "$P/figures" --job paper --ref "$ROOT/paper_results/figures/figdata.json")
# Fig. 3 from the prototype runs (stored uncompressed in paper_results/, read compressed by g3_fig8.py)
for m in full r2; do
    S="$RESULTS/prototype/$m"
    if [ -f "$S/summary.json" ]; then
        cp "$S/summary.json" "$P/prototype/$m/"
        for f in "$S"/real/*.json "$S"/real/*.json.gz; do
            [ -e "$f" ] || continue
            case "$f" in *.gz) cp "$f" "$P/prototype/$m/real/" ;; *) gzip -c "$f" > "$P/prototype/$m/real/$(basename "$f").gz" ;; esac
        done
    fi
done
(cd prototype && "$PY" g3_fig8.py --full "$P/prototype/full" --r2 "$P/prototype/r2" \
    --timing ../data/timing_v100_s4.json --font "$FONT" --out "$P/figures" --ref "$ROOT/paper_results/figures/fig8_data.json")
