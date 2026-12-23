#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-python}
"$PYTHON" -m reproducibility.check
"$PYTHON" -m reproducibility.smoke
"$PYTHON" -m unittest discover -s tests
"$PYTHON" -m experiments.main.run --mode scores --method all --output outputs/verification
