#!/bin/bash
# k80-umsortiert-test.sh, Version 1.2 (Stand 2026-12-23)
# Baut und prueft den Hausmeister-Patch kepler-umsortiert-7a7142b.patch (umsortierte Q4_0-Schattenkopie fuer Kepler)
# in einer EIGENEN Kopie, der Standard-Build ($K80_SRC) bleibt unberuehrt.
# 1.2: keine festen Pfade mehr, siehe Abschnitt Pfade.
# 1.1: Zielordner als 2. Argument (Standard ${K80_SRC}-um), Messung mit auto/2x4/4x8, zum Vergleich auch ein
#      vorhandener frueherer Bau (3. Argument, z. B. ein Bau mit Patch v1).
#
# Ablauf:
#   1. Kopie $K80_SRC -> Zielordner (ohne build-Ordner), Patch einsetzen, bauen (wie build-k80-llamacpp.sh 1.1)
#   2. Abnahme gegen die CPU: test-backend-ops MUL_MAT und MUL_MAT_ID
#        a) GGML_CUDA_KEPLER_REPACK=2  (Testbetrieb: neuer Rechenweg wird auch in den Tests benutzt)
#        b) GGML_CUDA_KEPLER_REPACK=0  (Gegenprobe: alter Weg)
#   3. Tempo beim Schreiben (llama-bench, tg128) fuer 1,7B und 7B Q4_0, je ohne Patch-Weg (0) und mit 2x4 / 4x4 / 4x8
#
# Aufruf auf bodo:  bash k80-umsortiert-test.sh PATCHDATEI [ZIELORDNER] [VERGLEICHSBAU] 2>&1 | tee /tmp/umsortiert.txt
# Voraussetzungen: K80-B (Karte 2) frei, 671B aus. Dauer: Bau ~15 min, Tests ~10 min, Messung ~10 min.
# Loescht nichts. Gibt keine Dateinamen aus ausser den eigenen Ordnern.
set -uo pipefail
VERSION="1.2 (2026-12-23)"
# Pfade: werden aus einer lokalen Datei gelesen, die NICHT im Repo liegt (Standard $HOME/.config/legacy-cuda/pfade.sh,
# anderer Ort ueber LEGACY_CUDA_PFADE). Vorlage: scripts/pfade.sh.beispiel. Benoetigt:
#   K80_SRC        llama.cpp-Klon mit Kepler-Patch (gebaut in $K80_SRC/build-k80)
#   MODELL_KLEIN   kleines Testmodell Q4_0 (z. B. Qwen3-1.7B)
#   MODELL_GROSS   grosses Testmodell Q4_0 (z. B. Qwen2.5-7B)
PFADE=${LEGACY_CUDA_PFADE:-$HOME/.config/legacy-cuda/pfade.sh}
[ -r "$PFADE" ] && . "$PFADE"
: "${K80_SRC:?K80_SRC nicht gesetzt - siehe scripts/pfade.sh.beispiel}"
: "${MODELL_KLEIN:?MODELL_KLEIN nicht gesetzt - siehe scripts/pfade.sh.beispiel}"
: "${MODELL_GROSS:?MODELL_GROSS nicht gesetzt - siehe scripts/pfade.sh.beispiel}"

PATCH=$(realpath "${1:?Aufruf: bash k80-umsortiert-test.sh PATCHDATEI}")
QUELLE=$K80_SRC
ZIEL=${2:-${K80_SRC}-um}
VERGLEICH=${3:-}
KARTE=2
CUDA_PFAD=/usr/local/cuda-11.4; NVCC=$CUDA_PFAD/bin/nvcc; HOST=$(command -v g++-10)
M17=$MODELL_KLEIN
M7=$MODELL_GROSS
echo "k80-umsortiert-test.sh $VERSION | $(date '+%F %T') | Patch sha256 $(sha256sum "$PATCH" | cut -c1-16)"

# --- 1. Kopie und Bau --------------------------------------------------------------------------------------------
[ -d "$QUELLE/.git" ] || { echo "ABBRUCH: $QUELLE ist kein git-Klon"; exit 1; }
[ -e "$ZIEL" ] && { echo "ABBRUCH: $ZIEL existiert schon - bitte selbst umbenennen (nichts wird ueberschrieben)"; exit 1; }
rsync -a --exclude '/build*/' "$QUELLE/" "$ZIEL/"
cd "$ZIEL"
git apply --check "$PATCH" || { echo "ABBRUCH: Patch passt nicht auf den Stand von $QUELLE"; exit 1; }
git apply "$PATCH" && echo "Patch eingesetzt"
LOG="$ZIEL/build-k80.log"
if nice -n 15 cmake -B build-k80 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON \
     -DCMAKE_CUDA_ARCHITECTURES=37 -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_HOST_COMPILER="$HOST" > "$LOG" 2>&1 &&
   nice -n 15 cmake --build build-k80 -j "$(( $(nproc) - 2 ))" --target llama-server llama-bench test-backend-ops >> "$LOG" 2>&1
then echo "BUILD OK"
else
  echo "BUILD FEHLGESCHLAGEN, erste Fehler:"
  grep -aE '\): error|: error:|fatal error|undefined reference|CMake Error' "$LOG" | sort -u | head -25
  exit 1
fi
B=$ZIEL/build-k80/bin
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$KARTE

# --- 2. Abnahme gegen die CPU ------------------------------------------------------------------------------------
for modus in 2 0; do
  for op in MUL_MAT MUL_MAT_ID; do
    printf "test-backend-ops %-10s REPACK=%s: " "$op" "$modus"
    GGML_CUDA_KEPLER_REPACK=$modus timeout 1800 "$B/test-backend-ops" -b CUDA0 -o "$op" 2>&1 | grep -E "tests passed|FAIL" | sort | uniq -c | head -5
  done
done

# --- 3. Tempo beim Schreiben -------------------------------------------------------------------------------------
for name in "1.7B:$M17" "7B:$M7"; do
  echo; echo "== ${name%%:*} Q4_0, Schreiben 128 Token (tg128), 3 Wiederholungen"
  for v in "0:auto:$B" "1:auto:$B" "1:2x4:$B" "1:4x8:$B" ${VERGLEICH:+"1:4x8:$VERGLEICH/build-k80/bin"}; do
    IFS=: read -r rp cfg bin <<< "$v"
    r=$(GGML_CUDA_KEPLER_REPACK=$rp GGML_CUDA_KEPLER_REPACK_CFG=$cfg timeout 600 "$bin/llama-bench" -m "${name#*:}" \
        -ngl 99 -p 0 -n 128 -r 3 -o md 2>/dev/null | grep tg128 | awk -F'|' '{print $(NF-1)}' | xargs)
    if [ "$rp" = 0 ]; then lbl="alter Weg (Patch heute)"
    elif [ "$bin" = "$B" ]; then lbl="neu: umsortiert $cfg"
    else lbl="Vergleichsbau: $cfg"; fi
    printf "  %-30s %s tok/s\n" "$lbl" "${r:-Fehler}"
  done
done
echo; echo "FERTIG $(date '+%T')"
