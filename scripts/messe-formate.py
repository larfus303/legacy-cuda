#!/usr/bin/env python3
"""messe-formate.py, Version 1.0 (Stand 2026-12-20)
Vergleicht mehrere Zahlenformate (GGUF-Dateien) desselben Modells auf der K80, mit und ohne MTP.

Aufruf:   python3 messe-formate.py LLAMA_SERVER MODELL1.gguf MODELL2.gguf ... --karte 2 [--threads 16] [--runden 2]
          Das ERSTE Modell ist die Referenz fuer den Textvergleich (am besten das genaueste, z. B. Q5_K_M).
Ablauf:   Je Modell und Einstellung (MTP aus/an) startet ein eigener llama-server auf einem freien Port, mit
          denselben Schaltern wie scripts/start-k80-qwen4.sh v1.1 (Experten auf der CPU, -b/-ub 2048).
          Dann: eine Frage zum Warmlaufen (nicht gewertet), drei gemessene Fragen (je 256 Token, Temperatur 0),
          eine lange Eingabe (~2000 Token) fuer das Einlese-Tempo. Danach wird der Server beendet.
          Jede zweite Runde laeuft in umgekehrter Reihenfolge, damit Aufwaermeffekte sich ausgleichen.
Ausgabe:  Ladezeit, Text-Tempo, Einlese-Tempo, Trefferquote MTP, belegter Grafikspeicher, Temperatur,
          am Ende Mittelwerte und ein grober Textvergleich gegen das erste Modell (gleiche Antworten,
          Anzahl gleicher Anfangszeichen). Der Textvergleich ist nur ein Hinweis, kein Qualitaetsmass.
Protokoll des jeweils laufenden Servers: /tmp/messe-formate-<pid>.log
Gibt keine Dateinamen ausser den uebergebenen Modellnamen aus.
"""
import argparse, json, os, socket, subprocess, sys, tempfile, time, urllib.request

VERSION = "1.0 (2026-12-20)"
FRAGEN = ["Schreibe eine Python-Funktion, die Primzahlen bis n berechnet, mit Kommentaren.",
          "Erklaere in einem laengeren Text, wie ein Transformator funktioniert.",
          "Erzaehle eine kurze Geschichte ueber einen Imker im Spreewald."]
# Lange Eingabe fuer das Einlese-Tempo: ein Absatz, 25-mal wiederholt (~2000 Token). Prompt-Cache ist dafuer aus.
ABSATZ = ("Ein Leistungstransformator besteht aus einem geblechten Eisenkern und mindestens zwei Wicklungen. "
          "Die Primaerwicklung erzeugt einen magnetischen Wechselfluss, der in der Sekundaerwicklung eine Spannung "
          "induziert. Verluste entstehen durch Wirbelstroeme, Hysterese und den ohmschen Widerstand der Wicklungen. ")
LANG = "Fasse den folgenden Text in einem Satz zusammen:\n" + ABSATZ * 25

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("server", help="Pfad zu llama-server (K80-Build mit Kepler-Patch)")
p.add_argument("modelle", nargs="+", help="GGUF-Dateien; das erste ist die Referenz")
p.add_argument("--karte", default="2", help="Nummer laut nvidia-smi (Standard 2 = K80-B)")
p.add_argument("--ncmoe", default="40"); p.add_argument("--threads", default="16")
p.add_argument("--runden", type=int, default=2)
a = p.parse_args()
LOG = os.path.join(tempfile.gettempdir(), f"messe-formate-{os.getpid()}.log")

def name(pfad):
    """Kurzname fuer die Ausgabe: Teil nach dem letzten Bindestrich, z. B. Q4_K_M."""
    b = os.path.basename(pfad)
    return b[:-5].split("-")[-1] if b.endswith(".gguf") else b

def smi(feld):
    r = subprocess.run(["nvidia-smi", "-i", a.karte, f"--query-gpu={feld}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return r.stdout.strip() or "?"

def messe(modell, mtp):
    """Ein Durchgang fuer ein Modell. Liefert ein dict mit Messwerten oder None, wenn der Server nicht laeuft."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.karte)
    env.pop("GGML_CUDA_DISABLE_GRAPHS", None)                      # CUDA-Graphs an, wie im Startskript

    def hole(pfad, daten=None, warten=900):
        r = urllib.request.Request(f"http://127.0.0.1:{port}{pfad}", json.dumps(daten).encode() if daten else None,
                                   {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=warten) as x:
            return json.load(x)

    bef = [a.server, "-m", modell, "-ngl", "99", "-ncmoe", a.ncmoe, "-ot", "per_layer_token_embd=CPU", "-fa", "on",
           "-np", "1", "-c", "4096", "-b", "2048", "-ub", "2048", "-t", a.threads,
           "--host", "127.0.0.1", "--port", str(port)]
    if mtp:
        bef += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]
    with open(LOG, "w") as log:
        start = time.time()
        srv = subprocess.Popen(bef, env=env, stdout=log, stderr=log)
        try:
            while True:                                            # bis 15 Minuten aufs Laden warten
                if srv.poll() is not None or time.time() - start > 900:
                    return None
                try:
                    hole("/health", warten=2); break
                except OSError:
                    time.sleep(1)
            laden = time.time() - start
            tok = ms = vor = ok = 0; texte = []
            for i, f in enumerate([FRAGEN[0]] + FRAGEN):           # Durchgang 0 nur zum Warmlaufen
                r = hole("/v1/chat/completions", {"messages": [{"role": "user", "content": f}],
                                                  "max_tokens": 256, "temperature": 0})
                if i == 0:
                    continue
                t, n = r["timings"], r["choices"][0]["message"]
                tok += t["predicted_n"]; ms += t["predicted_ms"]
                vor += t.get("draft_n", 0); ok += t.get("draft_n_accepted", 0)
                texte.append((n.get("reasoning_content") or "") + (n.get("content") or ""))
            r = hole("/v1/chat/completions", {"messages": [{"role": "user", "content": LANG}], "max_tokens": 1,
                                              "temperature": 0, "cache_prompt": False})
            t = r["timings"]
            e = dict(laden=laden, text=tok / ms * 1000, ein=t["prompt_n"] / t["prompt_ms"] * 1000,
                     ein_n=t["prompt_n"], quote=(ok / vor if vor else None), texte=texte,
                     vram=smi("memory.used"), grad=smi("temperature.gpu"))
            treffer = f"{e['quote']:.2f}" if vor else " -  "
            print(f"{name(modell):>8} | MTP {'an ' if mtp else 'aus'} | Laden {laden:4.0f} s | Text {e['text']:5.1f} tok/s"
                  f" | Einlesen {e['ein']:6.1f} tok/s ({e['ein_n']} Tok.) | Treffer "
                  f"{treffer}"
                  f" | {e['vram']} MiB | {e['grad']} Grad", flush=True)
            return e
        except (OSError, KeyError, ValueError, ZeroDivisionError) as x:
            print("Fehler:", type(x).__name__, x); return None
        finally:
            if srv.poll() is None:
                srv.terminate()
                try:
                    srv.wait(60)
                except subprocess.TimeoutExpired:
                    srv.kill(); srv.wait()
            time.sleep(3)

# --- Vorpruefung -------------------------------------------------------------------------------------------
print(f"messe-formate.py {VERSION} | Karte {a.karte} ({smi('name')}) | {a.threads} Threads | {a.runden} Runden")
if not os.access(a.server, os.X_OK):
    sys.exit(f"llama-server nicht ausfuehrbar: {a.server}")
for m in a.modelle:
    if not os.access(m, os.R_OK):
        sys.exit(f"Modell nicht lesbar: {name(m)}")
frei = smi("memory.free")
if not frei.isdigit() or int(frei) < 5000:
    sys.exit(f"Auf Karte {a.karte} sind nur {frei} MiB frei - laeuft dort schon etwas?")

# --- Messung -----------------------------------------------------------------------------------------------
folge = [(m, mtp) for m in a.modelle for mtp in (0, 1)]
erg = {}
for r in range(a.runden):
    print(f"\n##### Runde {r + 1} von {a.runden}")
    for k in (folge if r % 2 == 0 else folge[::-1]):
        e = messe(*k)
        if e is None:
            sys.exit(f"Server lief nicht ({name(k[0])}, MTP {k[1]}). Protokoll: {LOG}")
        erg.setdefault(k, []).append(e)

# --- Auswertung --------------------------------------------------------------------------------------------
mw = lambda k, f: sum(x[f] for x in erg[k]) / len(erg[k])
print("\nMittelwerte ueber alle Runden")
print(f"{'Format':>8} | {'Text ohne MTP':>13} | {'Text mit MTP':>12} | {'Einlesen':>8} | {'Treffer':>7} | Laden")
for m in a.modelle:
    q = [x["quote"] for x in erg[m, 1] if x["quote"] is not None]
    print(f"{name(m):>8} | {mw((m, 0), 'text'):9.1f} t/s | {mw((m, 1), 'text'):8.1f} t/s | {mw((m, 0), 'ein'):4.0f} t/s"
          f" | {(sum(q) / len(q) if q else 0):7.2f} | {mw((m, 0), 'laden'):3.0f} s")

ref = erg[a.modelle[0], 0][-1]["texte"]
def anfang(x, y):
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    return n
print(f"\nTextvergleich ohne MTP gegen {name(a.modelle[0])} (gleiche Antworten von {len(FRAGEN)}; gleiche Anfangszeichen je Frage)")
for m in a.modelle[1:]:
    t = erg[m, 0][-1]["texte"]
    print(f"{name(m):>8} | {sum(x == y for x, y in zip(t, ref))} gleich | " + " / ".join(str(anfang(x, y)) for x, y in zip(t, ref)))
for m in a.modelle:
    t0, t1 = erg[m, 0][-1]["texte"], erg[m, 1][-1]["texte"]
    print(f"{name(m):>8} | mit und ohne MTP gleich: {sum(x == y for x, y in zip(t0, t1))} von {len(FRAGEN)}")
print("FERTIG")
