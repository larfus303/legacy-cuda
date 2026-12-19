# Aktuelles llama.cpp mit Qwen4 und MTP auf der Tesla K80

Version 1.1, Stand 2026-12-19 (Nachtrag in Abschnitt 12b). Gemessen mit llama.cpp Commit `7a7142b20f01` (1.1.1-dev, 4. Dezember 2026).

**Kurz gesagt:** Eine Tesla K80 von 2014 kann mit einem aktuellen llama.cpp ein modernes MoE-Modell mit 35 Milliarden Parametern ausführen. Eine Hälfte der Karte und ein Xeon schaffen zusammen rund **20 Token pro Sekunde**. Nötig sind CUDA 11.4 und ein kleiner Patch.

| Schritt | Tempo | Gegenüber dem Ausgangswert |
|---|---|---|
| Qwen4 auf der K80 mit SGEMM-Patch | 15,4 tok/s | – |
| zusätzlich CUDA-Graphs | 16,8 tok/s | +9 % |
| zusätzlich MTP, ohne Graphs | 19,0 tok/s | +23 % |
| **MTP und CUDA-Graphs zusammen** | **20,2 tok/s** | **+31 %** |

## Inhalt

1. [Für wen das ist](#1-für-wen-das-ist)
2. [Begriffe](#2-begriffe)
3. [Voraussetzungen](#3-voraussetzungen)
4. [Schnellstart](#4-schnellstart)
5. [Was der Patch ändert](#5-was-der-patch-ändert)
6. [Einstellungen und warum](#6-einstellungen-und-warum)
7. [Messwerte](#7-messwerte)
8. [Warum MTP auf der K80 hilft](#8-warum-mtp-auf-der-k80-hilft)
9. [Verbreitete Irrtümer](#9-verbreitete-irrtümer)
10. [Fehler und Lösungen](#10-fehler-und-lösungen)
11. [Was nicht getestet ist](#11-was-nicht-getestet-ist)
12. [Selbst nachmessen](#12-selbst-nachmessen)
13. [Quellen und Dank](#13-quellen-und-dank)

## 1. Für wen das ist

Für alle, die eine Tesla K80 besitzen und damit neue Modelle nutzen möchten. Der SGEMM-Teil des Patches zielt auf alle Kepler-Karten unter Compute Capability 5.0. Getestet ist nur die K80 (3.7).

Die Anleitung lohnt sich vor allem, wenn die Karte schon da ist. Wer neu kauft, bekommt mit jüngeren Karten deutlich mehr: Eine RTX 3090 schaffte im selben Rechner mit demselben Modell 67 bis 71 tok/s.

## 2. Begriffe

| Begriff | Bedeutung |
|---|---|
| Kepler, sm_37, CC 3.7 | Bauart der K80. Compiler und Programme wählen danach den passenden Code. |
| Die / Hälfte | Eine K80 besteht aus zwei getrennten Grafikchips mit je rund 11,4 GB nutzbarem Speicher. `nvidia-smi` zeigt sie als zwei Karten. |
| MoE, Experten | Das Modell besteht aus vielen Teilnetzen, von denen pro Token nur wenige rechnen. Sie lassen sich gut auf die CPU auslagern. |
| MTP | Multi-Token Prediction. Ein kleiner Zusatz im Modell rät das nächste Token voraus, das Hauptmodell prüft es gleich mit. |
| Trefferquote | Anteil der geratenen Token, die das Hauptmodell bestätigt |
| CUDA-Graphs | Eine Folge von Rechenschritten wird einmal aufgezeichnet und dann am Stück abgespielt. Das spart Startaufwand auf der CPU. |
| cuBLAS, SGEMM | Nvidias Bibliothek für Matrizen und ihre Funktion für 32-Bit-Zahlen |

## 3. Voraussetzungen

| Was | Getestet | Hinweis |
|---|---|---|
| Karte | Tesla K80, eine Hälfte | Die Karte hat keine eigenen Lüfter und braucht einen kräftigen Luftstrom |
| Treiber | 470.256.02 | Die 470er-Reihe ist die letzte, die Kepler unterstützt |
| CUDA-Toolkit | 11.4 (`nvcc` 11.4.152) | **CUDA 12 geht nicht**, dort fehlt Kepler |
| Compiler für `nvcc` | g++ 10.5.0 | Der neuere Systemcompiler scheiterte, siehe Abschnitt 10 |
| CMake | 3.28 | |
| CPU | Xeon E5-2699 v4, 22 Kerne | Sie rechnet alle Experten, ist also entscheidend fürs Tempo |
| Arbeitsspeicher | 256 GB DDR4-2400 | Für das Modell sollten mindestens 50 GB frei sein |
| Modell | `Qwen4-35B-A3B-Q5_K_M.gguf` von `bartowski/Qwen4-35B-A3B-GGUF`, 43,1 GB | Die Datei muss den MTP-Teil enthalten |

Der Treiber 470 unterstützt auch die RTX 3090. Beide Karten können zusammen in einem Rechner arbeiten.

## 4. Schnellstart

Alle Befehle laufen auf dem Rechner mit der K80.

**Schritt 1: Compiler installieren.** Der Standard-Compiler des Systems bleibt unverändert.

```bash
sudo apt install g++-10 cmake git
```

**Schritt 2: Beide Projekte holen** und den getesteten Stand von llama.cpp einstellen.

```bash
git clone https://github.com/larfus303/legacy-cuda
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout 7a7142b
```

**Schritt 3: Patchen und bauen.** Das Skript prüft zuerst Toolkit, Compiler und Patch. Passt etwas nicht, bricht es ab, ohne den Code zu ändern.

```bash
legacy-cuda/scripts/build-k80-llamacpp.sh llama.cpp \
  legacy-cuda/patches/ggml/kepler-komplett-7a7142b.patch \
  legacy-cuda/patches/ggml/kepler-mmvq-7a7142b.patch
```

Der zweite Patch ist die Kepler-Abstimmung aus Abschnitt 12b (seit 19.12.2026, rund +10 bis +38 % beim Text). Ohne ihn läuft alles wie vorher, nur langsamer.

Liegt CUDA woanders, hilft `CUDA_PFAD=/pfad/zu/cuda-11.4` vor dem Befehl. Am Ende muss `BUILD OK` stehen.

**Schritt 4: Rechenprüfung.** Sie vergleicht die K80 mit der CPU. `CUDA_VISIBLE_DEVICES` ist die Nummer der K80 laut `nvidia-smi`.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
llama.cpp/build-k80/bin/test-backend-ops test -b CUDA0 -o MUL_MAT_ID
llama.cpp/build-k80/bin/test-backend-ops test -b CUDA0 -o MUL_MAT
```

Keine Zeile darf `FAIL` enthalten. `not supported` ist in Ordnung: Diese Fälle übernimmt die CPU.

**Schritt 5: Starten.** Das Skript sucht die erste K80 selbst.

```bash
legacy-cuda/scripts/start-k80-qwen4.sh llama.cpp /pfad/zu/Qwen4-35B-A3B-Q5_K_M.gguf
```

Danach ist die Oberfläche unter `http://127.0.0.1:8090` erreichbar, nur vom selben Rechner aus. Eine bestimmte Karte wählt `KARTE=2` vor dem Befehl. Beendet wird mit Strg+C.

## 5. Was der Patch ändert

`patches/ggml/kepler-komplett-7a7142b.patch` enthält drei unabhängige Änderungen.

### 5.1 cuBLAS auf Kepler (`ggml-cuda.cu`), zwingend

**Problem:** llama.cpp ruft für Stapel von Matrizen `cublasGemmStridedBatchedEx` und `cublasGemmBatchedEx` auf. Auf Kepler antwortet cuBLAS mit `CUBLAS_STATUS_ARCH_MISMATCH`, und das Programm bricht ab.

**Lösung, nur für Karten unter CC 5.0:**

- `cublasSgemmStridedBatched` und `cublasSgemmBatched` ersetzen die beiden `Ex`-Aufrufe.
- Gerechnet wird immer mit 32 Bit, auch wenn Gewichte in F16 oder BF16 vorliegen.
- K-Quants, die nicht zusammenhängend im Speicher liegen, werden stückweise umgewandelt. Dafür gab es keinen Umwandler.

Für einzelne Matrizen benutzt llama.cpp schon selbst `cublasSgemm`. Deshalb ist dieser Patch kleiner als sein Vorgänger aus PR #30338. Auch die Umleitung weg von MMQ ist nicht mehr nötig: Der neue Stand wählt MMQ auf Kepler von sich aus nicht.

### 5.2 CUDA-Graphs auf Kepler (`ggml-cuda.cu`), für mehr Tempo

llama.cpp schaltet CUDA-Graphs für alle Karten vor Volta ab. Der Patch nimmt Kepler davon aus. Maxwell und Pascal bleiben unverändert. Abschalten lassen sich Graphs jederzeit ohne Neubau mit `GGML_CUDA_DISABLE_GRAPHS=1`.

Die Idee stammt aus dem Projekt ollama37, siehe Abschnitt 13.

### 5.3 Eine Zeile für CUDA 11.4 (`mmq-few.cu`), nur für neuere Karten

Beim Bauen für die RTX 3090 (sm_86) meldet `nvcc` 11.4 `expression must have a constant value`. Aus `if constexpr (unaligned)` wird deshalb `if (unaligned)`. Für einen reinen K80-Build ist das nicht nötig, es stört aber auch nicht.

## 6. Einstellungen und warum

```text
-ngl 99 -ncmoe 40 -ot per_layer_token_embd=CPU -fa on -b 256 -ub 256 -t 22
--spec-type draft-mtp --spec-draft-n-max 1
```

| Einstellung | Warum |
|---|---|
| `-ncmoe 40` | Alle Experten rechnet die CPU. Das ist hier gleich schnell wie eine Aufteilung, belegt aber nur rund 4 GB auf der Karte. |
| `-ot per_layer_token_embd=CPU` | Eine grosse Nachschlagetabelle des Modells bleibt im Arbeitsspeicher |
| `-fa on` | Flash Attention war auf der K80 leicht schneller |
| `--spec-draft-n-max 1` | Bei 2 sinkt die Trefferquote auf 0,50 und der Gewinn auf 4 % |
| `-t 22` | Entspricht den physischen Kernen dieser CPU. Das Startskript ermittelt den Wert selbst. |
| `-b 256 -ub 256` | So wurde gemessen. Grössere Werte können das Einlesen langer Fragen beschleunigen, das ist für Qwen4 nicht getestet. Für Modelle, die ganz auf der K80 liegen, gilt der Rat aus der [älteren Messung](kepler-cublas-arch-mismatch.md): `-ub` nicht unter 512. |
| eine Hälfte statt zwei | Beide zusammen waren langsamer, siehe Abschnitt 7 |

**Bedienbarkeit:** Nutzt der Server alle Kerne, können andere Dienste wie SSH träge werden. Dann hilft ein kleinerer Wert, zum Beispiel `THREADS=20`. Wie viel Tempo das kostet, ist nicht gemessen.

## 7. Messwerte

**Verfahren:** Je Einstellung ein frischer Server, eine Frage zum Warmlaufen, dann drei Fragen auf Deutsch mit je 256 Token bei Temperatur 0. Angegeben ist nur die Textausgabe, nicht das Einlesen der Frage. Kontext 4096. Auf der RTX 3090 lief während der K80-Messungen ein anderer Dienst im selben Rechner.

### 7.1 MTP und CUDA-Graphs

K80-Hälfte B, `-ncmoe 40`, Flash Attention an, jede Einstellung zweimal:

| Graphs | MTP | Lauf 1 | Lauf 2 | Trefferquote | Speicher |
|---|---|---|---|---|---|
| aus | aus | 15,4 | 15,4 | – | 3354 MiB |
| an | aus | 16,8 | 16,8 | – | 3520 MiB |
| aus | an | 19,0 | 19,0 | 0,78 | 3973 MiB |
| **an** | **an** | **20,3** | **20,2** | 0,78 | 4150 MiB |

Die Antworten waren mit und ohne Graphs Zeichen für Zeichen gleich, 3 von 3 ohne MTP und 3 von 3 mit MTP. Die Karte erreichte 71 °C.

### 7.2 Flash Attention und Anzahl der Vorhersagen

K80-Hälfte B, `-ncmoe 28`, ohne Graphs, je ein Lauf:

| MTP | Flash Attention an | Flash Attention aus |
|---|---|---|
| aus | 15,4 | 15,0 |
| `n-max 1` | 18,8 (Trefferquote 0,74) | 18,0 (0,72) |
| `n-max 2` | 16,0 (0,50) | nicht gemessen |

### 7.3 Verteilung zwischen Karte und CPU

MTP `n-max 1`, Flash Attention an, ohne Graphs, je ein Lauf:

| Aufteilung | Tempo | Speicher auf Hälfte B |
|---|---|---|
| Hälfte B, 28 Schichten auf der CPU | 18,8 | 10789 MiB |
| Hälfte B, 34 Schichten auf der CPU | 19,2 | 7525 MiB |
| Hälfte B, alle 40 auf der CPU | 18,9 | 3973 MiB |
| beide Hälften, 14 auf der CPU, `-ts 27,13` | 16,6 | 8337 MiB |

Die ersten drei Werte sind praktisch gleich. Bei zwei Hälften kommt die Übergabe dazwischen hinzu. Hälfte A war ausserdem wegen ihrer Temperatur auf 110 W begrenzt, Hälfte B auf 175 W. Mit zwei gleich gut gekühlten Hälften kann das Ergebnis anders ausfallen.

### 7.4 Vergleich mit anderen Karten

| Karte | ohne MTP | MTP `n-max 1` | Gewinn |
|---|---|---|---|
| Tesla K80, eine Hälfte, ohne Graphs | 15,4 | 19,0 | +23 % |
| RTX 3090, 12 Schichten auf der CPU | 67,4 | 71,0 | +5 % |
| P106-090, fremde Messung | 15,56 | 19,45 | +25 % |

Die P106-Werte stammen von einem anderen Nutzer mit anderer Quantisierung (IQ4_XS) und anderem Rechner. Sie taugen nur als grober Vergleich.

### 7.5 Rechenprüfung mit `test-backend-ops`

| Rechenschritt | OK | falsch | nicht unterstützt |
|---|---|---|---|
| MUL_MAT | 2846 | 0 | 521 |
| MUL_MAT_ID | 1100 | 0 | 211 |
| GATED_DELTA_NET | 95 | 0 | 4 |
| FLASH_ATTN_EXT | 4467 | 0 | 1588 |
| SOFT_MAX | 242 | 0 | 0 |
| ROPE | 715 | 0 | 20 |
| GET_ROWS | 240 | 0 | 24 |
| CONT | 92 | 0 | 0 |
| CPY | 287 | 0 | 357 |

Ohne den Patch brachen MUL_MAT und MUL_MAT_ID mit `CUBLAS_STATUS_ARCH_MISMATCH` ab. Ihre Zahlen gelten mit SGEMM-Patch. Die übrigen Schritte wurden vor dem Patch geprüft, alle vor der Freigabe der CUDA-Graphs. Diese ist über die gleichen Antworten in Abschnitt 7.1 geprüft.

## 8. Warum MTP auf der K80 hilft

Normalerweise rechnet das Modell pro Durchgang ein Token. Mit `n-max 1` rechnet es zwei: das sichere und ein geratenes. Bei einer Trefferquote von 0,78 entstehen so im Schnitt 1,78 Token pro Durchgang.

Es lohnt sich nur, wenn zwei Token zusammen deutlich weniger kosten als zwei einzelne. Ein Vorversuch mit einem 4,4-GB-Modell (Q4_K_M), ganz auf der K80 und mit einem älteren llama.cpp, zeigte genau das:

| Token pro Durchgang | Tempo | Dauer gegenüber einem Token |
|---|---|---|
| 1 | 11,50 tok/s | 1,00 |
| 2 | 18,67 tok/s | 1,23 |
| 3 | 20,69 tok/s | 1,67 |

Vom rechnerischen Gewinn bleibt in der Praxis weniger übrig. Das Raten selbst kostet Zeit, und die CPU profitiert vermutlich weniger von doppelten Durchgängen. Auf der RTX 3090 blieben wohl deshalb nur 5 %.

Auf einer Tesla P100 berichtet ein anderer Nutzer sogar von einem Verlust durch MTP. Das Ergebnis hängt also stark von Karte, Verteilung und Programmstand ab. Im Zweifel selbst messen, siehe Abschnitt 12.

## 9. Verbreitete Irrtümer

| Annahme | Was stimmt |
|---|---|
| „Das neue llama.cpp hat Kepler entfernt.“ | Der Code baut für sm_37 ohne Änderung. `GGML_CUDA_CC_PASCAL 600` ist nur die kleinste benannte Konstante, keine Untergrenze. |
| „Man braucht CUDA 12.“ | CUDA 11.4 reicht. Mit CUDA 12 geht es auf der K80 gar nicht. |
| „Kein `nvcc` im PATH heisst: kein CUDA.“ | Oft liegt es unter `/usr/local/cuda-11.4/bin/nvcc`. CMake braucht nur den vollen Pfad. |
| „Beide Hälften sind doppelt so schnell.“ | Hier waren sie zusammen langsamer als eine. |
| „Kleinere Quantisierungen haben kein MTP.“ | Das hängt von der einzelnen Datei ab, nicht von der Quantisierung. |

## 10. Fehler und Lösungen

| Meldung | Ursache | Lösung |
|---|---|---|
| `CUBLAS_STATUS_ARCH_MISMATCH` | cuBLAS-Aufruf, den Kepler nicht kennt | Patch einsetzen und neu bauen |
| `attribute "__malloc__" does not take arguments` in `stdio.h` | `nvcc` 11.4 mit zu neuem g++ | `-DCMAKE_CUDA_HOST_COMPILER=g++-10`. Einen Build-Ordner aus einem gescheiterten Versuch nicht weiterverwenden. |
| `mmq-few.cu: expression must have a constant value` | `nvcc` 11.4 und neuer Code für sm_80 und höher | Ist im Patch enthalten |
| `extended character ... is not valid` in einer CUDA-Datei | Die Datei im Toolkit ist beschädigt | Mit dem Original von NVIDIA vergleichen und ersetzen |
| `unknown pre-tokenizer type: 'qwen4'` | llama.cpp ist zu alt für Qwen4 | Neueren Stand bauen |
| `model doesn't contain MTP layers` | Der Modelldatei fehlt der MTP-Teil | Andere Datei laden oder mit `MTP=0` starten |
| `couldn't bind HTTP server socket` | Port belegt | `PORT=...` ändern |
| `out of memory` | Zu wenig Speicher auf der Karte | Kleinerer Kontext, `-ncmoe 40` beibehalten |
| Es rechnet die falsche Karte | CUDA zählt anders als `nvidia-smi` | `CUDA_DEVICE_ORDER=PCI_BUS_ID` setzen |

Das CUDA-Paket lässt sich auspacken, ohne etwas zu installieren: mit der Option `--extract=/absoluter/pfad`. Das ist praktisch, um einzelne Dateien zu vergleichen. Den Treiber 470 dabei nicht anfassen.

## 11. Was nicht getestet ist

- Kontext über 4096 Token. Auf der Karte ist bei `-ncmoe 40` noch viel Platz, gemessen ist es aber nicht.
- Andere Kepler-Karten wie K40, K20 oder Quadro-Modelle
- Maxwell- und Pascal-Karten (M40, P40, P100)
- Tempo beim Einlesen langer Fragen
- Bilder und Videos als Eingabe
- Andere Modelle mit CUDA-Graphs auf diesem Stand
- Neuere llama.cpp-Stände als `7a7142b`. Am 17. Dezember 2026 passte der Patch auf den damals neuesten Stand `80ca635e1` schon nicht mehr unverändert.
- Dauerbetrieb über viele Stunden

Rückmeldungen mit Karte, Treiber, Commit und Messwerten sind willkommen, am besten als Issue.

## 12. Selbst nachmessen

`scripts/messe-mtp.py` misst alle vier Kombinationen aus MTP und CUDA-Graphs. Die zweite Runde läuft in umgekehrter Reihenfolge, damit das Aufwärmen keine Einstellung bevorzugt.

```bash
python3 legacy-cuda/scripts/messe-mtp.py llama.cpp/build-k80/bin/llama-server \
  /pfad/zu/Qwen4-35B-A3B-Q5_K_M.gguf --karte 2 --threads 22
```

Während der Messung sollte sonst nichts Grosses auf CPU und Karte laufen. Rechne mit 15 bis 30 Minuten.

## 12b. Nachtrag 19.12.2026: Kepler-Abstimmung des Matrix-Vektor-Kernels

Eine Profilmessung mit `nvprof` zeigte: Beim Schreiben von Text verbringt die K80 rund 60 % der Zeit im Kernel `mul_mat_vec_q`, und der ist auf Kepler **rechengebunden**, nicht speichergebunden (61 GB/s von möglichen 130–160 GB/s, häufigster Wartegrund „Recheneinheiten voll“). llama.cpp lässt auf Kepler jeden Block nur eine Matrixzeile rechnen. Mit vier Zeilen pro Block liest ein Block die Eingangswerte einmal und nutzt sie viermal, das spart genau die knappen Befehle.

Der Patch `patches/ggml/kepler-mmvq-7a7142b.patch` fügt dafür einen eigenen Eintrag `MMVQ_PARAMETERS_KEPLER` in `ggml/src/ggml-cuda/mmvq.cu` ein (nach dem Muster des vorhandenen Eintrags für den Jetson Orin): 4 Zeilen pro Block bei 1 Token und bei 2–4 Token (MTP-Prüfung). Er wird zusammen mit dem Kepler-Patch eingesetzt, siehe Schritt 3.

| Messung auf einer K80-Hälfte (175 W) | ohne Patch | mit Patch |
|---|---|---|
| Qwen2.5-7B Q4_0, Text | 16,1 tok/s | **22,2 tok/s** (+38 %) |
| Qwen2.5-7B Q4_K_M, Text | 12,2 tok/s | **16,3 tok/s** (+34 %) |
| Qwen4-35B-A3B, ohne MTP | 16,1 tok/s | **19,0 tok/s** (+18 %) |
| Qwen4-35B-A3B, mit MTP | 19,5 tok/s | **rund 21 tok/s** (+9 %) |

Rechenprüfung mit dem Patch: `test-backend-ops` MUL_MAT 2845/2845 und MUL_MAT_ID 1099/1099. Das Einlesen ändert sich nicht. Bei Qwen4 ist der Gewinn kleiner, weil die Experten auf der CPU rechnen.

Weitere Ergebnisse desselben Abends:
- **`-b 2048 -ub 2048`** liest lange Eingaben doppelt so schnell ein (125 statt 60 tok/s), das Text-Tempo bleibt gleich. Das Startskript nutzt das jetzt.
- **16 Threads** sind auf dem Xeon E5-2699 v4 am günstigsten (Standard im Startskript, mit `THREADS=` änderbar).
- **Leistungsgrenze:** 175 W statt 149 W bringt kleinen Modellen +12 %, Qwen4 nichts. 110 W halbiert das Tempo.
- **Kein Gewinn** brachten: fester Arbeitstakt 875 MHz (Autoboost erreicht ihn ohnehin), der 2024 entfernte Rechenweg DMMV (auf Kepler bis 4× langsamer), ein eigener Gleitkomma-Kernel (nicht besser als vier Zeilen pro Block).
- **PCIe prüfen:** Auf dem Messrechner lief der Steckplatz der K80 wegen einer BIOS-Einstellung nur mit PCIe 2.0. Prüfen mit `cat /sys/bus/pci/devices/<Adresse>/max_link_speed` entlang der Kette bis zur CPU.

**Wichtig: Den K80-Build (sm_37) nie auf einer neueren Karte starten.** Er liefe dort über die Nachübersetzung des Treibers ohne Warnung, aber mit den Kepler-Rechenwegen und entsprechend langsam. Für jede Kartengeneration einen eigenen Build verwenden oder alle Generationen in `CMAKE_CUDA_ARCHITECTURES` aufführen.

Alle Zahlen, Messaufbauten und Zwischenschritte: [messberichte/k80-messabend-2026-12-19.md](messberichte/k80-messabend-2026-12-19.md).

## 13. Quellen und Dank

- Erster Kepler-Patch und Vorgeschichte: [llama.cpp PR #30338](https://github.com/ggml-org/llama.cpp/pull/30338) und [kepler-cublas-arch-mismatch.md](kepler-cublas-arch-mismatch.md)
- Idee und erste Messungen zu CUDA-Graphs auf Kepler: [ollama37 PR #577](https://github.com/dogkeeper886/ollama37/pull/577)
- Umweg für `mmq-few.cu`: [llama.cpp Issue #32847](https://github.com/ggml-org/llama.cpp/issues/32847)
- P106-Messung: [llama.cpp Diskussion #15013](https://github.com/ggml-org/llama.cpp/discussions/15013)
- P100 mit Qwen4 und MTP: [qwen4-p100](https://github.com/doteyeso-ops/qwen4-p100)

Der Patch ändert Code von llama.cpp und steht wie dieser unter der MIT-Lizenz.

### Versionen der Dateien

| Datei | Version | Stand |
|---|---|---|
| `docs/k80-qwen4-mtp.md` | 1.1 | 2026-12-19 |
| `scripts/build-k80-llamacpp.sh` | 1.1 | 2026-12-19 |
| `scripts/start-k80-qwen4.sh` | 1.1 | 2026-12-19 |
| `scripts/messe-mtp.py` | 1.0 | 2026-12-17 |
| `patches/ggml/kepler-komplett-7a7142b.patch` | 1.0 | 2026-12-17 |
| `patches/ggml/kepler-mmvq-7a7142b.patch` | 1.0 | 2026-12-19 |
| `docs/messberichte/k80-messabend-2026-12-19.md` | 1.2 | 2026-12-19 |
