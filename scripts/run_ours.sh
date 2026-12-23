#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python}" -m experiments.main.run --method ONP --mode "${1:-scores}" \
  --device "${DEVICE:-cpu}" --cache "${CACHE:-cache}" --output "${OUTPUT:-outputs/onp}" "${@:2}"
