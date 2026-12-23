#!/bin/bash
# messe-einlesen.sh, Version 1.1 (Stand 2026-12-23)
# 1.1: keine festen Pfade mehr, siehe Abschnitt Pfade
# Zerlegt das EINLESEN (Prefill) auf der K80 fuer den Hausmeister: Wohin geht die Zeit, wenn ein neuer
# Stoerschrieb (mehrere tausend Token) eingelesen wird? Beide Modelle liegen ganz auf der Karte (-ngl 99).
#
# Teil A (llama-bench, ohne Profiler): Einlese-Tempo bei 512 bis 8192 Token, mit und ohne Flash-Attention.
#   Faellt das Tempo mit der Laenge stark ab, frisst die Aufmerksamkeit ueber den langen Text die Zeit.
#   Bleibt es fast gleich, dominieren die Matrixrechnungen der Gewichte (cuBLAS bzw. Entpacken).
# Teil B (nvprof, nur 7B, 4096 Token): Zeitanteile der einzelnen GPU-Kernel (Top 20).
#
# Aufruf auf bodo:  bash messe-einlesen.sh 2>&1 | tee /tmp/einlesen.txt
# Voraussetzungen: K80-B (Karte 2) frei, 671B-Modell aus. Dauer etwa 15 Minuten. Gibt keine Dateinamen aus.
set -uo pipefail
VERSION="1.1 (2026-12-23)"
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

KARTE=2
BENCH=$K80_SRC/build-k80/bin/llama-bench
NVPROF=/usr/local/cuda-11.4/bin/nvprof
M17=$MODELL_KLEIN
M7=$MODELL_GROSS
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$KARTE
export GGML_CUDA_DISABLE_GRAPHS=1                                 # fuer saubere Profiler-Zuordnung, beim Einlesen ohne Einfluss

echo "messe-einlesen.sh $VERSION | $(date '+%F %T')"
[ -x "$BENCH" ]  || { echo "ABBRUCH: llama-bench fehlt im Standard-Build"; exit 1; }
[ -x "$NVPROF" ] || { echo "ABBRUCH: nvprof fehlt"; exit 1; }
[ -r "$M17" ] && [ -n "$M7" ] && [ -r "$M7" ] || { echo "ABBRUCH: Testmodell nicht gefunden"; exit 1; }
FREI=$(nvidia-smi -i $KARTE --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$FREI" -ge 9000 ] || { echo "ABBRUCH: auf Karte $KARTE nur $FREI MiB frei"; exit 1; }

# Flash-Attention-Schreibweise der Version erkennen (aeltere: 0/1, neuere: off/on)
if "$BENCH" --help 2>&1 | grep -qE -- "-fa.*(on|off)"; then FA="off,on"; else FA="0,1"; fi

for name in "1.7B:$M17" "7B:$M7"; do
  echo; echo "===== Teil A: ${name%%:*} Q4_0, Einlesen 512..8192 Token, Flash-Attention $FA"
  timeout 900 "$BENCH" -m "${name#*:}" -ngl 99 -b 2048 -ub 2048 -t 16 -fa "$FA" \
    -p 512,1024,2048,4096,8192 -n 0 -r 2 -o md 2>&1 | grep -E "^\|"
done

echo; echo "===== Teil B: 7B Q4_0, 4096 Token, Flash-Attention an, Kernel-Zeitanteile (nvprof)"
LOG=$(mktemp)
FA_AN=${FA#*,}
timeout 900 "$NVPROF" --unified-memory-profiling off --print-gpu-summary --log-file "$LOG" \
  "$BENCH" -m "$M7" -ngl 99 -b 2048 -ub 2048 -t 16 -fa "$FA_AN" -p 4096 -n 0 -r 1 -o md > /dev/null 2>&1
# Nur die GPU-Kernel-Tabelle: Anteil, Gesamtzeit, Aufrufe, Name (gekuerzt auf 90 Zeichen)
awk '/GPU activities:/{f=1} f' "$LOG" | sed -E 's/^ *GPU activities: *//' | head -n 22 | cut -c1-150
rm -f "$LOG"
echo; echo "FERTIG $(date '+%T')"
