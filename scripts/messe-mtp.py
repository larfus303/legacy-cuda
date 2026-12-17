#!/usr/bin/env python3
"""messe-mtp.py, Version 1.0 (Stand 2026-12-17)
Misst die Textausgabe von llama-server mit und ohne MTP sowie mit und ohne CUDA-Graphs.

Aufruf:   python3 messe-mtp.py LLAMA_SERVER MODELL.gguf --karte 2 [--ncmoe 40] [--threads 22] [--runden 2]
Ablauf:   Je Einstellung startet ein eigener Server auf einem freien Port, beantwortet eine Frage zum
          Warmlaufen und drei gemessene Fragen (je 256 Token, Temperatur 0) und wird wieder beendet.
Ausgabe:  Tokens pro Sekunde, Trefferquote der MTP-Vorhersagen, belegter Speicher, Textvergleich.
"""
import argparse, json, os, socket, subprocess, sys, tempfile, time, urllib.request
FRAGEN = ["Schreibe eine Python-Funktion, die Primzahlen bis n berechnet, mit Kommentaren.",
          "Erklaere in einem laengeren Text, wie ein Transformator funktioniert.",
          "Erzaehle eine kurze Geschichte ueber einen Imker im Spreewald."]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("server"); p.add_argument("modell")
p.add_argument("--karte", default="0", help="Nummer laut nvidia-smi")
p.add_argument("--ncmoe", default="40"); p.add_argument("--threads", default=str(max(1, (os.cpu_count() or 2) // 2)))
p.add_argument("--runden", type=int, default=2)
a = p.parse_args()
LOG = os.path.join(tempfile.gettempdir(), f"messe-mtp-{os.getpid()}.log")

def smi(feld):
    r = subprocess.run(["nvidia-smi", "-i", a.karte, f"--query-gpu={feld}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return r.stdout.strip() or "?"
def messe(graphs, mtp):
    """Ein Durchgang. Liefert (tok/s, Texte) oder None, wenn der Server nicht laeuft."""
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.karte)
    env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    if not graphs: env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    def hole(pfad, daten=None, warten=900):
        r = urllib.request.Request(f"http://127.0.0.1:{port}{pfad}", json.dumps(daten).encode() if daten else None, {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=warten) as x: return json.load(x)
    bef = [a.server, "-m", a.modell, "-ngl", "99", "-ncmoe", a.ncmoe, "-ot", "per_layer_token_embd=CPU", "-fa", "on", "-np", "1",
           "-c", "4096", "-b", "256", "-ub", "256", "-t", a.threads, "--host", "127.0.0.1", "--port", str(port)]
    if mtp: bef += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]
    with open(LOG, "w") as log:
        srv = subprocess.Popen(bef, env=env, stdout=log, stderr=log)
        try:
            ende = time.time() + 900                       # bis 15 Minuten aufs Laden warten
            while True:
                if srv.poll() is not None or time.time() > ende: return None
                try: hole("/health", warten=2); break
                except OSError: time.sleep(1)
            tok = ms = vor = ok = 0; texte = []
            for i, f in enumerate([FRAGEN[0]] + FRAGEN):   # Runde 0 nur zum Warmlaufen
                r = hole("/v1/chat/completions", {"messages": [{"role": "user", "content": f}], "max_tokens": 256, "temperature": 0})
                if i == 0: continue
                t, n = r["timings"], r["choices"][0]["message"]
                tok += t["predicted_n"]; ms += t["predicted_ms"]; vor += t.get("draft_n", 0); ok += t.get("draft_n_accepted", 0)
                texte.append((n.get("reasoning_content") or "") + (n.get("content") or ""))
            v = tok / ms * 1000
            print(f"Graphs {'an ' if graphs else 'aus'} | MTP {'an ' if mtp else 'aus'} | {v:5.1f} tok/s | Trefferquote "
                  f"{f'{ok / vor:.2f}' if vor else ' -  '} | {smi('memory.used')} MiB | {smi('temperature.gpu')} Grad", flush=True)
            return v, texte
        except (OSError, KeyError, ValueError) as e: print("Fehler:", type(e).__name__, e); return None
        finally:
            if srv.poll() is None:
                srv.terminate()
                try: srv.wait(60)
                except subprocess.TimeoutExpired: srv.kill(); srv.wait()
            time.sleep(2)

erg, text = {}, {}
folge = [(0, 0), (1, 0), (0, 1), (1, 1)]
for r in range(a.runden):                                  # jede zweite Runde rueckwaerts, gegen Aufwaermeffekte
    for k in folge if r % 2 == 0 else folge[::-1]:
        e = messe(*k)
        if e is None: sys.exit(f"Server lief nicht, Protokoll: {LOG}")
        erg.setdefault(k, []).append(e[0]); text[k] = e[1]
m = {k: sum(v) / len(v) for k, v in erg.items()}
print("\nMittelwerte")
for k in folge: print(f"  Graphs {'an ' if k[0] else 'aus'}, MTP {'an ' if k[1] else 'aus'}: {m[k]:5.1f} tok/s ({100 * (m[k] / m[0, 0] - 1):+.0f} %)")
for n, x in (("ohne MTP", 0), ("mit MTP", 1)):
    print(f"Antworten {n} mit und ohne Graphs gleich: {sum(p == q for p, q in zip(text[0, x], text[1, x]))} von {len(FRAGEN)}")
