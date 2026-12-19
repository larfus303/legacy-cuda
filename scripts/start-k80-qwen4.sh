#!/usr/bin/env bash
# start-k80-qwen4.sh, Version 1.1 (Stand 2026-12-19)
# Startet Qwen4-35B-A3B mit MTP auf EINER Haelfte einer Tesla K80. Ende mit Strg+C.
#
# Aufruf:  ./start-k80-qwen4.sh LLAMA_ORDNER MODELL.gguf
# Anpassbar ueber Umgebungsvariablen:
#   KARTE     Nummer laut nvidia-smi            (Standard: erste gefundene K80)
#   PORT      Port auf 127.0.0.1                (Standard: 8090)
#   KONTEXT   Laenge des Gespraechs in Token    (Standard: 4096, nur dieser Wert ist gemessen)
#   THREADS   CPU-Threads                       (Standard: 16, gemessen auf Xeon E5-2699 v4)
#   MTP       1 = an, 0 = aus                   (Standard: 1)
#   GRAPHS    1 = an, 0 = aus                   (Standard: 1)
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,13p' "$0"; exit 1; }
SERVER="$1/build-k80/bin/llama-server"; MODELL=$2
PORT=${PORT:-8090}; KONTEXT=${KONTEXT:-4096}; MTP=${MTP:-1}; GRAPHS=${GRAPHS:-1}
THREADS=${THREADS:-16}
[ -x "$SERVER" ] || { echo "llama-server nicht gefunden: $SERVER"; exit 1; }
[ -r "$MODELL" ] || { echo "Modell nicht lesbar: $MODELL"; exit 1; }

# Karte bestimmen. PCI_BUS_ID sorgt dafuer, dass CUDA gleich zaehlt wie nvidia-smi.
KARTE=${KARTE:-$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' '/K80/ {print $1; exit}')}
[ -n "$KARTE" ] || { echo "Keine K80 gefunden. Karte mit KARTE=... angeben."; exit 1; }
FREI=$(nvidia-smi -i "$KARTE" --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$FREI" -ge 5000 ] || { echo "Nur $FREI MiB auf Karte $KARTE frei, noetig sind etwa 4200 plus Reserve"; exit 1; }
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then echo "Port $PORT ist belegt, bitte PORT=... setzen"; exit 1; fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$KARTE"
if [ "$GRAPHS" = 0 ]; then export GGML_CUDA_DISABLE_GRAPHS=1; else unset GGML_CUDA_DISABLE_GRAPHS; fi
ZUSATZ=(); [ "$MTP" = 0 ] || ZUSATZ=(--spec-type draft-mtp --spec-draft-n-max 1)
echo "Karte $KARTE, $THREADS Threads, Kontext $KONTEXT, MTP $MTP, Graphs $GRAPHS: http://127.0.0.1:$PORT"
# -ncmoe 40: alle MoE-Experten rechnet die CPU. per_layer_token_embd: grosse Tabelle bleibt im RAM.
# -b/-ub 2048: lange Eingaben doppelt so schnell eingelesen, Text-Tempo unveraendert (gemessen 19.12.2026).
exec "$SERVER" -m "$MODELL" -ngl 99 -ncmoe 40 -ot per_layer_token_embd=CPU -fa on -np 1 \
  -c "$KONTEXT" -b 2048 -ub 2048 -t "$THREADS" --host 127.0.0.1 --port "$PORT" ${ZUSATZ[@]+"${ZUSATZ[@]}"}
