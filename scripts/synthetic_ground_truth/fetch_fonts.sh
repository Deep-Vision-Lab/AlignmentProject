#!/usr/bin/env bash
# Download the OFL-licensed fonts used for rendering, pinned to one google/fonts commit, and
# freeze the variable fonts to static weights. Needs network access and fonttools.
# Usage: bash scripts/synthetic_ground_truth/fetch_fonts.sh [DESTINATION]
set -euo pipefail
OUT="${1:-DataSet/synthetic_fonts}"
BASE="https://raw.githubusercontent.com/google/fonts/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl"
mkdir -p "$OUT/variable"
get() { [[ -s "$OUT/$2" ]] || curl -sfL --retry 3 --max-time 60 "$BASE/$1" -o "$OUT/$2"; }
get amiri/Amiri-Regular.ttf Amiri-Regular.ttf
get scheherazadenew/ScheherazadeNew-Regular.ttf ScheherazadeNew-Regular.ttf
get lateef/Lateef-Regular.ttf Lateef-Regular.ttf
get "notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf" variable/NotoNaskhArabic.ttf
get "notokufiarabic/NotoKufiArabic%5Bwght%5D.ttf" variable/NotoKufiArabic.ttf
for name in amiri scheherazadenew lateef notonaskharabic notokufiarabic; do get "$name/OFL.txt" "OFL-$name.txt"; done
freeze() { [[ -s "$OUT/$3" ]] || python -m fontTools.varLib.instancer "$OUT/variable/$1" wght="$2" --static -q -o "$OUT/$3"; }
freeze NotoNaskhArabic.ttf 400 NotoNaskhArabic-Regular.ttf
freeze NotoKufiArabic.ttf 700 NotoKufiArabic-Bold.ttf   # BookC is written with heavy strokes
ls -1 "$OUT"/*.ttf
