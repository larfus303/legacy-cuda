#!/usr/bin/env python3
"""messe-cache.py, Version 1.0 (Stand 2026-12-21)
Misst fuer den Hausmeister, wie viel der Zwischenspeicher fuer einen langen festen Systemtext bringt.

Frage: Ein Agent schickt bei jeder Anfrage denselben langen Systemtext (Rolle, Werkzeuge, Regeln) plus eine kurze
neue Nachricht. Ohne Zwischenspeicher liest das Modell jedes Mal alles neu ein. llama-server kann (a) den Anfang
im laufenden Betrieb wiederverwenden und (b) den Zustand auf die Platte schreiben und nach einem Neustart laden.

Aufruf:   python3 messe-cache.py LLAMA_SERVER MODELL.gguf [MODELL2.gguf ...] --karte 2 [--token 4000] [--systemtext DATEI]
          --systemtext: echte Textdatei des Hausmeisters. Ohne sie wird ein Ersatztext aus Regelsaetzen
          gebaut, der ungefaehr --token Token lang ist (nur fuer die Zeitmessung, Inhalt egal).
Ablauf je Modell (ganz auf der Karte, -ngl 99):
  1  kalt:          Server frisch, Systemtext + Frage 1          -> alles wird eingelesen
  2  warm:          gleicher Server, Systemtext + Frage 2        -> nur die neue Frage sollte eingelesen werden
  3  speichern:     Zustand von Platz 0 auf die Platte schreiben (/slots/0?action=save)
  4  Neustart:      Server beenden und neu starten (wie nach einem Neustart von bodo)
  5  geladen:       Zustand laden (/slots/0?action=restore), dann Systemtext + Frage 3
  6  ohne Laden:    Server frisch, Systemtext + Frage 3          -> Vergleich zu 5
Ausgabe: je Schritt eingelesene Token, Einlesezeit, Zeit bis zur fertigen Antwort (32 Token), Dateigroesse.
Ablage der Zustandsdateien: /tmp/messe-cache-slots/ (wird am Ende geloescht). Gibt keine Dateinamen aus.
"""
import argparse, json, os, shutil, socket, subprocess, sys, tempfile, time, urllib.request

VERSION = "1.0 (2026-12-21)"
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("server"); p.add_argument("modelle", nargs="+")
p.add_argument("--karte", default="2"); p.add_argument("--token", type=int, default=4000)
p.add_argument("--systemtext", default=None); p.add_argument("--threads", default="16")
a = p.parse_args()
LOG = os.path.join(tempfile.gettempdir(), f"messe-cache-{os.getpid()}.log")
SLOTS = os.path.join(tempfile.gettempdir(), "messe-cache-slots")

if a.systemtext:
    SYSTEM = open(a.systemtext, encoding="utf-8").read(); QUELLE = "echter Systemtext"
else:                                                   # Ersatztext: nummerierte Regeln, ~10 Token je Zeile
    SYSTEM = "Du bist der Hausmeister des Servers. Halte dich an diese Regeln:\n" + "".join(
        f"Regel {i}: Pruefe Dienst {i % 37}, melde Abweichungen knapp und aendere nichts ohne Freigabe.\n"
        for i in range(1, a.token // 18 + 1)); QUELLE = f"Ersatztext ~{a.token} Token"
FRAGEN = ["Wie ist der Zustand der Platten?", "Laeuft die Sicherung?", "Ist die Temperatur der K80 normal?"]

def smi(feld):
    r = subprocess.run(["nvidia-smi", "-i", a.karte, f"--query-gpu={feld}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return r.stdout.strip() or "?"

class Server:
    """Startet llama-server ganz auf der Karte, mit Ablageordner fuer Zustandsdateien."""
    def __init__(self, modell):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.karte)
        bef = [a.server, "-m", modell, "-ngl", "99", "-fa", "on", "-np", "1", "-c", str(max(8192, a.token + 2048)),
               "-b", "2048", "-ub", "2048", "-t", a.threads, "--slot-save-path", SLOTS, "--host", "127.0.0.1", "--port", str(self.port)]
        self.log = open(LOG, "w"); start = time.time()
        self.p = subprocess.Popen(bef, env=env, stdout=self.log, stderr=self.log)
        while True:
            if self.p.poll() is not None or time.time() - start > 600:
                raise RuntimeError(f"Server startet nicht, Protokoll: {LOG}")
            try:
                self.hole("/health", warten=2); break
            except OSError:
                time.sleep(1)
        self.laden = time.time() - start
    def hole(self, pfad, daten=None, warten=900):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{pfad}", json.dumps(daten).encode() if daten is not None else None,
                                   {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=warten) as x:
            return json.load(x)
    def frage(self, f):
        start = time.time()
        r = self.hole("/v1/chat/completions", {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f}],
                                               "max_tokens": 32, "temperature": 0, "cache_prompt": True})
        t = r["timings"]; return t["prompt_n"], t["prompt_ms"] / 1000, time.time() - start
    def ende(self):
        if self.p.poll() is None:
            self.p.terminate()
            try: self.p.wait(60)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.log.close(); time.sleep(3)

def zeile(name, n, ein, ges):
    print(f"  {name:<12} | eingelesen {n:5d} Token | Einlesen {ein:6.2f} s | Antwort fertig nach {ges:6.2f} s", flush=True)

print(f"messe-cache.py {VERSION} | Karte {a.karte} ({smi('name')}) | {QUELLE} | Systemtext {len(SYSTEM)} Zeichen")
if not os.access(a.server, os.X_OK): sys.exit(f"llama-server nicht ausfuehrbar: {a.server}")
frei = smi("memory.free")
if not frei.isdigit() or int(frei) < 5000: sys.exit(f"Auf Karte {a.karte} sind nur {frei} MiB frei - laeuft dort schon etwas?")
for m in a.modelle:
    name = os.path.basename(m)[:-5] if m.endswith(".gguf") else "Modell"
    name = name.split("-")[-1] if "-" in name else name
    print(f"\n== Modell {name}")
    shutil.rmtree(SLOTS, ignore_errors=True); os.makedirs(SLOTS)
    try:
        s = Server(m); print(f"  Laden {s.laden:.0f} s | {smi('memory.used')} MiB")
        s.frage("Hallo")                                     # Warmlaufen der Karte mit kurzem Text, ohne Systemtext-Cache-Wirkung
        s.hole("/slots/0?action=erase", {})
        zeile("1 kalt", *s.frage(FRAGEN[0]))
        zeile("2 warm", *s.frage(FRAGEN[1]))
        t0 = time.time(); s.hole("/slots/0?action=save", {"filename": "hausmeister.bin"}); t_save = time.time() - t0
        groesse = os.path.getsize(os.path.join(SLOTS, "hausmeister.bin")) / 1e6
        print(f"  3 speichern  | {t_save:.2f} s | Datei {groesse:.0f} MB")
        s.ende()
        s = Server(m); t0 = time.time(); s.hole("/slots/0?action=restore", {"filename": "hausmeister.bin"}); t_rest = time.time() - t0
        print(f"  4 Neustart   | Server bereit nach {s.laden:.0f} s, Zustand geladen in {t_rest:.2f} s")
        zeile("5 geladen", *s.frage(FRAGEN[2]))
        s.ende()
        s = Server(m); zeile("6 ohne Laden", *s.frage(FRAGEN[2])); s.ende()
    except (OSError, KeyError, ValueError, RuntimeError) as x:
        print("Fehler:", type(x).__name__, x)
        try: s.ende()
        except Exception: pass
shutil.rmtree(SLOTS, ignore_errors=True)
print("\nFERTIG")
