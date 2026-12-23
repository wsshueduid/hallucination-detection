#!/usr/bin/env bash
# Execute from the repository root. Set PYTHON and JAMES_PYTHON to environment executables.
set -euo pipefail
PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-cuda}
CACHE=${CACHE:-cache}
OUTPUT=${OUTPUT:-outputs/full}
MODE=${1:-scores}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false
case "$MODE" in
  scores)
    "$PYTHON" -m experiments.main.run --mode scores --method all --output "$OUTPUT"
    exit ;;
  fit)
    "$PYTHON" -m experiments.main.run --mode fit --device "$DEVICE" --method all --cache "$CACHE" --output "$OUTPUT"
    exit ;;
  replay|fresh) ;;
  *) echo "Usage: bash scripts/run_all.sh scores|fit|replay|fresh" >&2; exit 2 ;;
esac
: "${VLM:?Set VLM to the local LLaVA model directory}"
: "${COCO:?Set COCO to the directory containing val2014}"
: "${JLIST:?Set JLIST to the frozen JAMES checkpoint directory}"
: "${JAMES_PYTHON:?Set JAMES_PYTHON to the second environment executable}"
inputs=()
if [[ "$MODE" == fresh ]]; then
  if [[ ! -f "$OUTPUT/captions.json.gz" ]]; then
    "$PYTHON" -m common.generation --model-path "$VLM" --data-root "$COCO" --device "$DEVICE" --output "$OUTPUT/captions.json.gz"
  fi
  "$PYTHON" -m datasets.COCO.prepare --model-path "$VLM" --data-root "$COCO" \
      --captions "$OUTPUT/captions.json.gz" --output "$OUTPUT/mentions.csv"
  inputs=(--captions "$OUTPUT/captions.json.gz" --mentions "$OUTPUT/mentions.csv")
fi
shared=(--device "$DEVICE" --cache "$CACHE" "${inputs[@]}")
"$PYTHON" -m experiments.main.run --mode extract --method standard --model-path "$VLM" --data-root "$COCO" "${shared[@]}"
"$JAMES_PYTHON" -m experiments.main.run --mode extract --method JAMES --model-path "$VLM" --data-root "$COCO" --jlist-path "$JLIST" "${shared[@]}"
"$PYTHON" -m experiments.main.run --mode fit --method all --output "$OUTPUT" "${shared[@]}"
