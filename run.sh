#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "Jebi Hackathon 2026 - Grupo 03"
echo "Raiz del repo: $ROOT"

required=("inputs/shovel_left.mp4" "inputs/shovel_right.mp4")
for f in "${required[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: Falta archivo requerido: $f"
    exit 2
  fi
done
if [[ ! -f inputs/imu_data.csv ]] && [[ ! -f inputs/imu_data.npy ]]; then
  echo "ERROR: Falta IMU en inputs/ (se requiere imu_data.csv o imu_data.npy)"
  exit 2
fi

echo "Inputs:"
ls -la inputs/

if [[ ! -d ".venv" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    python3 -m venv .venv
  else
    python -m venv .venv
  fi
fi

if [[ -x ".venv/bin/python" ]]; then
  VPY=".venv/bin/python"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
  VPY=".venv/Scripts/python.exe"
else
  echo "ERROR: No se encontro el interprete del venv en .venv/"
  exit 3
fi

"$VPY" -m pip install -q -U pip
"$VPY" -m pip install -q -r requirements.txt

EXTRA_ARGS=()
if [[ "${JEBI_QUIET:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--quiet)
fi
# Vision solo derecha (mas rapido): EXTRA_ARGS+=(--camera right)
# Si la correlacion de alineacion es baja, prueba offset manual (segundos):
# EXTRA_ARGS+=(--video-offset-s 2.63)
# Filtrar segmentos absurdos (duracion en s): EXTRA_ARGS+=(--min-segment-s 5 --max-segment-s 60)
"$VPY" -m solution.main --inputs "inputs" --outputs "outputs" "${EXTRA_ARGS[@]}"

echo "Outputs generados:"
ls -la outputs/
echo "Done."
