#!/usr/bin/env bash
# Lance toute la partie Red Team (hors second framework et hors Docker).
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_generate_traces.py
python scripts/02_assistant_ia.py
python scripts/03_adversarial.py
echo "Terminé. Résultats dans results/"
