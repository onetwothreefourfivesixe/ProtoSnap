#!/bin/bash
# Score one line model the same way as every other, for comparing a fine-tuned model with run 6.
#   bash line_segmentation/eval/evaluate_model.sh <weights/model.pt> <name>
# Writes under output/line_segmentation/model_eval/<name>/ and prints three blocks:
#   1. eBL test faces, line detection (infer.py --split test + evaluate_lines.py): recall, precision, count agreement
#   2. eBL test faces, pairing with the truth transliteration (evaluate_pairing_ebl.py, with --hints segmentation)
#   3. held-out CDLI priority tablets: line counts against their ATF and lines paired (cdli_pairing_summary.py)
# Run from the repo root. Steps 2-3 reuse segment_images.py with the same settings as the dataset run.
set -eo pipefail
W="$1"; NAME="$2"
[ -f "$W" ] && [ -n "$NAME" ] || { echo "usage: $0 <weights/model.pt> <name>"; exit 1; }
PY="${PY:-.venv/bin/python}"
OUT=output/line_segmentation/model_eval/$NAME; mkdir -p "$OUT"
FACES=tablet_data/ebl_tablets/faces/faces.csv
CDLI=tablet_data/cdli_priority_located
LIST="data/priority_located_no_online_text - priority_located_no_online_text.csv"; UNTIL=P588174
EBLP=output/line_segmentation/pairing_ebl

echo "== 1. eBL test faces: line detection"
$PY -m line_segmentation.linemodel.infer --weights "$W" --faces "$FACES" --out "$OUT/ebl_lines" --method unet --split test > "$OUT/ebl_lines.log" 2>&1
$PY -m line_segmentation.eval.evaluate_lines --faces "$FACES" --pred "$OUT/ebl_lines" | tee "$OUT/ebl_lines_eval.txt" | tail -15

echo "== 2. eBL test faces: pairing with the transliteration"
[ -f "$EBLP/faces.csv" ] || $PY -m line_segmentation.eval.evaluate_pairing_ebl --write-inputs "$EBLP"
$PY -m line_segmentation.segment.segment_images --list "$EBLP/faces.csv" --hints "$EBLP/hints.csv" --weights "$W" \
    --out "$OUT/ebl_pairing_seg" > "$OUT/ebl_pairing_seg.log" 2>&1
$PY -m line_segmentation.eval.evaluate_pairing_ebl --seg "$OUT/ebl_pairing_seg/lines.json" | tee "$OUT/ebl_pairing.txt"

echo "== 3. held-out CDLI tablets"
$PY -m line_segmentation.segment.segment_images --list "$CDLI/pseudo_labels/test_photos.csv" --root . \
    --hints "$CDLI/hints.csv" --views auto --orient auto --crops --overlays 1000 --weights "$W" \
    --out "$OUT/cdli_test_seg" > "$OUT/cdli_test_seg.log" 2>&1
$PY -m line_segmentation.report.pair_cdli_atf --list "$LIST" --until $UNTIL --seg "$OUT/cdli_test_seg/lines.json" \
    --manifest "$CDLI/manifest.csv" --out "$OUT/cdli_test_pairs" > /dev/null
$PY -m line_segmentation.eval.cdli_pairing_summary --split "$CDLI/pseudo_labels/split.csv" \
    run6_hints="$CDLI/line_dataset_hints/sides.csv" "$NAME=$OUT/cdli_test_pairs/sides.csv" | tee "$OUT/cdli_test.txt"
