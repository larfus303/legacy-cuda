#!/usr/bin/env bash
# build-k80-llamacpp.sh, Version 1.1 (Stand 2026-12-19)
# Baut llama.cpp (Commit 7a7142b) fuer Tesla K80 / Kepler sm_37 mit CUDA 11.4.
#
# Aufruf:  ./build-k80-llamacpp.sh LLAMA_ORDNER PATCH_DATEI [WEITERE_PATCHES ...]
#          (1.1: mehrere Patches, Reihenfolge wie angegeben; zusaetzlich wird llama-quantize gebaut)
# Anpassbar ueber Umgebungsvariablen:
#   CUDA_PFAD   Ordner des CUDA-11.4-Toolkits   (Standard: /usr/local/cuda-11.4)
#   HOST_CXX    C++-Compiler fuer nvcc          (Standard: g++-10)
#   ARCH        Zielarchitektur                 (Standard: 37, also sm_37)
#   JOBS        parallele Uebersetzungen        (Standard: Kerne minus 2)
# Das Skript loescht nichts und installiert nichts. Es schreibt nur in LLAMA_ORDNER/build-k80.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,14p' "$0"; exit 1; }
REPO=$(cd "$1" && pwd); shift
PATCHES=(); for P in "$@"; do PATCHES+=("$(realpath "$P")"); done
CUDA_PFAD=${CUDA_PFAD:-/usr/local/cuda-11.4}; HOST_CXX=${HOST_CXX:-g++-10}; ARCH=${ARCH:-37}
KERNE=$(nproc); JOBS=${JOBS:-$(( KERNE > 4 ? KERNE - 2 : KERNE ))}
LOG="$REPO/build-k80.log"

# 1. Voraussetzungen pruefen, bevor etwas geaendert wird
NVCC="$CUDA_PFAD/bin/nvcc"
[ -x "$NVCC" ] || { echo "nvcc nicht gefunden: $NVCC"; exit 1; }
"$NVCC" --version | grep -q 'release 11\.' || { echo "CUDA 11.x noetig. Ab CUDA 12 fehlt Kepler ganz."; exit 1; }
HOST=$(command -v "$HOST_CXX") || { echo "$HOST_CXX fehlt (Ubuntu: sudo apt install g++-10)"; exit 1; }
cd "$REPO"
STAND=$(git rev-parse --short=7 HEAD)
[ "$STAND" = 7a7142b ] || echo "Hinweis: Commit $STAND statt 7a7142b, der Patch passt vielleicht nicht"

# 2. Patches einsetzen, jeder ganz oder gar nicht
for PATCH in "${PATCHES[@]}"; do
  if git apply --reverse --check "$PATCH" 2>/dev/null; then echo "Schon drin: $(basename "$PATCH")"
  elif git apply --check "$PATCH"; then git apply "$PATCH"; echo "Eingesetzt: $(basename "$PATCH")"
  else echo "Passt nicht: $(basename "$PATCH"), ab hier nichts mehr geaendert"; exit 1; fi
done

# 3. Bauen mit niedriger Prioritaet, damit der Rechner (z. B. SSH) bedienbar bleibt
echo "Baue fuer sm_$ARCH mit $JOBS Prozessen, Protokoll: $LOG"
if nice -n 15 cmake -B build-k80 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON \
     -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_HOST_COMPILER="$HOST" > "$LOG" 2>&1 &&
   nice -n 15 cmake --build build-k80 -j "$JOBS" --target llama-server llama-bench test-backend-ops llama-quantize >> "$LOG" 2>&1
then echo "BUILD OK: $REPO/build-k80/bin"
else
  echo "FEHLGESCHLAGEN, die ersten Fehler:"
  grep -aE '\): error|: error:|fatal error|undefined reference|CMake Error' "$LOG" | sort -u | head -20 || true
  exit 1
fi
