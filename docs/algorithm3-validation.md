# Algorithmus 3: Validierung und CPU-Laufzeiten

Die [Intervallerweiterung hat einen eigenen Validierungsbericht](update-interval-validation.md);
die folgenden Laufzeiten sind keine Messungen für k>1.

## Update: schneller Fixed-Pfad

`meta="fixed"` verwendet jetzt den nativen Torch-Base-Optimizer (lokaler Lion),
ohne Traces/Meta-Zustand. Die bisherigen Messwerte weiter unten und das
verlinkte JSON dokumentieren den Stand **vor** dieser Änderung und sind für
fixed nicht mehr aktuell. Adaptive Regeln behalten ihre Mathematik bei.

Nach der Änderung: Non-JAX-Suite **628 bestanden, 17 übersprungen,
63 Subtests bestanden** (33,17 s), einschließlich nativer Torch-Vergleiche für
SGD/SGDm/RMSprop/AdamW, Lions Skalarregel, fehlender/Nullgradienten,
Checkpoint-Fortsetzung, Konfigurationswechsel, dtype-Konversion und atomarer
Ablehnung beschädigter Zustände. Separater CPU-JAX-Lauf: **35 bestanden**
(3,82 s). Basis-Lint und `git diff --check` bestanden.

Zusätzlicher lokaler Optimizer-only-Mikrobenchmark gegen `d62b1d4`:
Torch 2.8.0+cpu, float32, ein Thread, 128 Tensoren à 256 Elemente,
scalar-Blöcke, feste dichte Gradienten, Decay 0,01, fünf Warm-up-Schritte,
`torch.utils.benchmark.Timer.blocked_autorange(min_run_time=.3)`.
Median in µs/Schritt; Zustandselemente zählen nur Base-Tensoren nach Warm-up.

| Base | Vorher (µs) | Nachher (µs) | Verhältnis | Zustandselemente vorher → nachher |
| --- | ---: | ---: | ---: | ---: |
| SGD | 2712,5 | 457,8 | 5,92× | 98304 → 0 |
| SGDm | 3187,5 | 985,7 | 3,23× | 98304 → 32768 |
| RMSProp | 4442,4 | 1908,6 | 2,33× | 98304 → 32896 |
| AdamW | 5204,5 | 2705,8 | 1,92× | 98304 → 65664 |
| Lion | 4195,0 | 1685,4 | 2,49× | 98304 → 32768 |

Dies misst Implementierungen mit bewusst unterschiedlichen Baseregeln, keine
äquivalenten Trainingskurven oder allgemeine End-to-end-Beschleunigung.
Keine erneute vollständige Zeitmessung des historischen Benchmarkrasters und
keine GPU-/AMP-Validierung für den neuen Fixed-Pfad.

## Herkunft und Umfang (ursprüngliche Validierung)

Branch `feat/algorithm3`, Worktree `../MetaOptimize-algorithm3`, Ausgangscommit
`main` = `d962726a7fdb4215661809c96c625fae680ed38b`. Keine Übernahme von Code aus
dem Composable-Worktree; uncommittete Änderungen im ursprünglichen Worktree
wurden nicht verwendet. Ausgangspunkt der Mathematik/Block- und Fehlgradienten-
Semantik sind die bestehenden Experiment-HF-Implementierungen, überprüft gegen
Algorithmus 3 und Anhang (57). Die bestätigte alte Moment-Zeitordnung und alle
Ergänzungen sind in der [Spezifikation](algorithm3.md) festgehalten.

## Ausgeführte Tests

Referenzlauf: Python 3.13.5, Torch 2.8.0+cpu, pytest 9.2.0, Linux x86_64.
Vorhandener externer Interpreter: `/tmp/metaopt-composable-venv/bin/python`;
das ist ausschließlich die gemeinsam nutzbare Paketumgebung, kein Import aus
dem gleichnamigen Entwicklungs-Worktree. Der neue Code wird aus diesem
Algorithm3-Worktree importiert; historische Quellen ausschließlich per `git show`.

Befehle ab Worktree-Wurzel mit dieser Umgebung:

- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -rs --ignore=tests/test_jax_optimizer.py`
  → **622 bestanden, 17 übersprungen, 63 Subtests bestanden**, 31,14 s.
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python -m pytest -q -rs tests/test_jax_optimizer.py`
  → **35 bestanden**, 4,32 s (separater Prozess).
- `python -m build` → Wheel und sdist **0.2.0 erfolgreich**.
  Wheel separat außerhalb des Repositorys entpackt: neuer Export, fehlender
  alter Export und ein echter SGD/fixed-Schritt erfolgreich geprüft.
- `python -m ruff check --isolated --select E4,E7,E9,F meta_optimize/optimizer.py meta_optimize/__init__.py tests/test_package_optimizer.py tests/test_algorithm3_benchmark.py benchmarks/algorithm3_cpu.py`
  → bestanden; dies ist ein Basis-Lintcheck, kein Claim über fremde globale Stilregeln.
- `git diff --check` → bestanden.

Die 17 Skips sind 16 von den historischen Experimenten nicht angebotene Paare
und ein CUDA-Transporttest mangels CUDA. **Kein unterstütztes Paar der neuen
API wird übersprungen.** Der finale Non-JAX-Lauf mit einem CPU-Thread meldet
keine Warnungen. Ein vorläufiger Lauf ohne gesetzte Thread-Umgebung hatte 40
Python-`fork`/Multithreading-DeprecationWarnings; sie wurden nicht unterdrückt.

Neue Tests prüfen insbesondere:

- Handwerte für alle fünf Base- und vier Meta-Regeln mit vorbesetzten Momenten:
  alte gegen neue Moment-Richtung, tatsächliches Delta inklusive Decay,
  Trace-Kontraktion, altes alpha und altes h für z.
- Vier Schritte unabhängiger Python-Skalarrechnung für alle **20 Paare**;
  Startup von AdamW/Meta-Adam und gedruckter Bias-Index t.
- Alle Paare mit scalar/layerwise/positiven Blockgrößen im Training sowie
  exakter Save/Load-Fortsetzung ohne Aliasing.
- Fehlende erste/mittlere/letzte Gradienten, eingefrorene inaktive Blöcke,
  Nullgradienten, globaler statt lokaler Bias-Zähler nach inaktiven Schritten.
- Nicht implementierte Modi vor Generator-Konsum, Parameter-/Zustands- oder
  Gradientenänderungen, auch beim Laden und nach Manipulation der Modusattribute.
- Ungültige Konfigurationen, sparse Gradienten, defekte Checkpoints,
  dtype-Konversion, saubere Imports und manuelles Backward/zero_grad-Protokoll.
- Benchmark-Smoke einschließlich aller gemessenen Paare, beider Blockarten,
  beider Messarten, identischer Wiederholungsergebnisse und gepinnter Baselines.
  CI lädt deshalb Git-Historie (`fetch-depth: 0`).

## Benchmark reproduzieren

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/algorithm3_cpu.py --cpu 2 --output benchmarks/results/algorithm3-cpu.json`

`--cpu 2` nur verwenden, wenn CPU 2 im lokalen Affinitätsbereich liegt;
sonst eine verfügbare CPU wählen oder den Parameter weglassen. Der Benchmark
benötigt einen Git-Checkout samt historischem Commit, keine Datendownloads.
`--baseline` ist standardmäßig auf obigen vollständigen SHA gepinnt, nicht auf
den beweglichen Branch-Namen. Keine alten Klassen werden erneut im Paket
exportiert. Quellen-Hashes, Konfigurationen, Rohzeiten und Endverluste stehen in
[algorithm3-cpu.json](../benchmarks/results/algorithm3-cpu.json).

Versuchsaufbau:

- Intel Core i7-1165G7 @ 2.80GHz, Linux 7.2.6, logische CPU 2, Torch float32,
  ein Compute- und ein Interop-Thread, deterministische Torch-Operationen.
- Seed 1729; acht vorab erzeugte synthetische Batches, zyklisch wiederverwendet.
  Initialgewichte, Batches und Seed sind für alle Implementierungen identisch.
- `tiny`: MLP 32→32→32→8 mit ReLU, 2.376 Parameter, Batch 16.
  `wide`: MLP 128→512→512→16 mit ReLU, 336.912 Parameter, Batch 64.
  Jeweils sechs Parametertensoren: scalar ein, layerwise sechs Ratenblöcke.
- 20 Warm-up-Schritte, danach 100 gemessene Schritte, **fünf Wiederholungen**.
  Jede Wiederholung startet mit frischem Modell und Optimizer; Warm-up-Zustand
  wird anschließend weitergeführt. Reihenfolge der Implementierungen wird je
  Wiederholung deterministisch gemischt. Gesamter Benchmark: **134,29 s**.
- Optimizer-only: vorab am gleichen Initialmodell berechnete Gradienten;
  Gradientenzuweisung nicht im Timer. Somit trotz verschiedener Gewichtspfade
  exakt derselbe Gradient-Workload. Kein Forward/Backward im Messbereich.
- Training: gemeinsames `model.zero_grad(set_to_none=True)` + Forward + MSE +
  Backward + Optimizer. Keine Datenbeschaffung, Initialisierung oder Auswertung
  im Timer. Hier unterscheiden sich bei anderer Mathematik auch die späteren
  Gradienten; dies ist beabsichtigt und NICHT mit reinem Implementierungsaufwand
  gleichzusetzen. Python-Aufruf-/Timer-Overhead ist enthalten.
- Gemeinsame Konfiguration: alpha0=eta=0,001, gamma=0,9999, b1=c1=0,9,
  b2=meta_b2=0,999, meta_b1=0,99, meta_c1=0,9, Base-Decay=0,01, Meta-Decay=0.
  Bei fixed ist eta=0. Die alte Paketklasse wird nur für AdamW/Lion und
  AdamW/fixed (über eta=0) gemessen, nicht für erfundene kompatible Paare.
- Historische Epsilon-Konventionen bleiben unverändert: HF `sqrt(v_hat+1e-10)`,
  Paket/neue API `sqrt(v_hat)+1e-8`. Gleiche Benutzereinstellungen bedeuten
  deshalb bei RMSProp ebenfalls keine exakt identischen Gleichungen.

## Mathematik zuerst

Im float64-Vergleich nach vier vorgegebenen, wechselnden Gradienten:

- SGDm/Lion und Lion/Lion stimmen zwischen neuer API und HF mathematisch
  überein. Beobachtete maximale Gewichtsabweichung: **0** für beide Blockarten.
- AdamW/Lion: neue API gegen HF etwa **0,002616**, gegen Paket etwa
  **0,000614** maximale Gewichtsabweichung. Zeitordnung, Normalisierung,
  Trace und Meta-Lion-Timing unterscheiden sich. Auch fixed beseitigt den
  Unterschied der Adam-Baseregel nicht.
- SGD/RMSProp und RMSProp/RMSProp unterscheiden sich allein schon wegen
  Epsilon; beobachtete Abweichungen etwa 2e-11 bis 1,6e-10 sind klein, nicht null.

Nur die ersten beiden Paare erlauben hier eine Interpretation als
Implementierungsvergleich gleicher HF-Gleichungen. Die anderen Zahlen sind
**Laufzeitvergleiche unterschiedlicher Algorithmen**, keine isolierten Speedups.
Fünf Wiederholungen haben jeweils exakt identische Endverluste und
Gewichtssummen; dies prüft Wiederholbarkeit, nicht gleiche Trainingskurven
zwischen unterschiedlichen Algorithmen oder Konvergenzqualität.

## Gemessene Zeiten

Median der fünf Wiederholungsmittel in **µs pro Schritt**. A = neue API,
HF = Experiment-HF aus main, P = alte Paketklasse. `—` = nicht angeboten.
Alle fünf Rohwerte sowie Min/Max stehen im JSON; keine Messwerte entfernt.

| Modell / Blöcke | Base / Meta | Optimizer A / HF / P (µs) | Training A / HF / P (µs) |
| --- | --- | ---: | ---: |
| tiny / scalar | SGD / RMSProp | 172.7 / 186.6 / — | 402.2 / 424.0 / — |
| tiny / scalar | SGDm / Lion | 200.4 / 232.9 / — | 405.2 / 454.0 / — |
| tiny / scalar | RMSProp / RMSProp | 290.5 / 325.1 / — | 533.3 / 534.6 / — |
| tiny / scalar | AdamW / Lion | 323.6 / 334.5 / 367.2 | 507.5 / 527.0 / 547.2 |
| tiny / scalar | AdamW / Adam | 331.6 / 337.9 / — | 560.2 / 550.3 / — |
| tiny / scalar | AdamW / fixed | 299.4 / 269.2 / 340.8 | 514.8 / 490.3 / 572.5 |
| tiny / scalar | Lion / Lion | 268.4 / 298.6 / — | 488.8 / 514.0 / — |
| tiny / layerwise | SGD / RMSProp | 277.1 / 195.6 / — | 493.7 / 418.1 / — |
| tiny / layerwise | SGDm / Lion | 304.4 / 261.5 / — | 489.5 / 440.2 / — |
| tiny / layerwise | RMSProp / RMSProp | 378.3 / 314.0 / — | 617.0 / 520.7 / — |
| tiny / layerwise | AdamW / Lion | 425.4 / 348.2 / 494.5 | 664.4 / 560.6 / 708.5 |
| tiny / layerwise | AdamW / Adam | 444.5 / 333.5 / — | 662.1 / 528.9 / — |
| tiny / layerwise | AdamW / fixed | 314.9 / 283.9 / 460.6 | 525.2 / 480.1 / 672.6 |
| tiny / layerwise | Lion / Lion | 340.5 / 297.5 / — | 548.3 / 493.3 / — |
| wide / scalar | SGD / RMSProp | 572.7 / 1306.4 / — | 1788.9 / 2677.4 / — |
| wide / scalar | SGDm / Lion | 719.8 / 1964.2 / — | 2105.6 / 3402.8 / — |
| wide / scalar | RMSProp / RMSProp | 1226.4 / 1823.5 / — | 3816.6 / 3459.2 / — |
| wide / scalar | AdamW / Lion | 2675.6 / 2575.0 / 1872.4 | 4696.3 / 4217.4 / 4635.9 |
| wide / scalar | AdamW / Adam | 2702.7 / 2671.0 / — | 4401.3 / 4213.6 / — |
| wide / scalar | AdamW / fixed | 2773.7 / 2445.5 / 1939.0 | 4657.8 / 4177.7 / 4991.1 |
| wide / scalar | Lion / Lion | 1444.5 / 2740.9 / — | 4424.3 / 3970.7 / — |
| wide / layerwise | SGD / RMSProp | 720.9 / 1420.9 / — | 2145.2 / 3112.8 / — |
| wide / layerwise | SGDm / Lion | 817.2 / 1958.5 / — | 2161.3 / 3447.6 / — |
| wide / layerwise | RMSProp / RMSProp | 1295.9 / 1749.5 / — | 3776.3 / 3360.9 / — |
| wide / layerwise | AdamW / Lion | 2740.6 / 2677.4 / 1917.2 | 4509.5 / 3974.0 / 4413.1 |
| wide / layerwise | AdamW / Adam | 2866.9 / 2612.8 / — | 4659.3 / 4180.4 / — |
| wide / layerwise | AdamW / fixed | 2756.0 / 2492.4 / 2003.7 | 4523.3 / 4087.7 / 4771.1 |
| wide / layerwise | Lion / Lion | 1355.1 / 2554.1 / — | 4298.1 / 4138.8 / — |

Keine pauschale Beschleunigung: z.B. wide/scalar SGDm/Lion ist in diesem Lauf
sowohl im Optimizer als auch im Training schneller als HF; tiny/layerwise
SGDm/Lion dagegen langsamer. wide/AdamW ist im isolierten Schritt langsamer
als die alte Paketklasse, bei zugleich anderer Mathematik. Ein schnellerer
isolierter Lion-Schritt garantiert hier keinen schnelleren Trainingsschritt.

Streuung ist relevant: wide/scalar SGDm/Lion A-Optimizer 677,7–735,7 µs,
HF 1915,7–2102,6 µs; A-Training 2083,5–2124,9 µs, HF 3235,3–3693,1 µs.
Bei wide/layerwise AdamW/fixed lag A-Training zwischen 4482,0 und 9272,0 µs
(Median 4523,3). Ein gepinnter Thread isoliert weder CPU-Frequenz noch das
Hostsystem; dies ist ein reproduzierbarer Mikrobenchmark, keine belastbare
Aussage zu universellen Prozentgewinnen. Keine Performance-Testschwellen.

## Verbleibende Einschränkungen

Keine Voll-Paper-Reproduktion, GPU-/AMP-/NCCL-/Multi-Device-Prüfung oder
Konvergenzstudie; nur synthetische CPU-Modelle und ein fester Seed. Alle 20
Paare sind funktional getestet, sieben repräsentative Paare zeitlich gemessen.
Kein Hessian, keine andere Approximation, keine Misch-dtypes, keine nativen
Scheduler/Trainer. Historische Experimente/JAX wurden nicht mathematisch
migriert. Alte Checkpoints brauchen einen bewussten Model-only-Warmstart.

Der adaptive Kern hält der Einfachheit halber je Parameter m/v/h auch für
Regeln, die nicht alle Momente brauchen. Der neue fixed-Pfad hält dagegen nur
den benötigten nativen Base-Zustand und berechnet keinen Trace.
Keine foreach/fused-Kernel, Compiler, separate Paarklassen oder neue Abhängigkeit.
Nicht endliche Trainingsgradienten oder extreme Meta-Raten werden nicht
repariert; beta kann ohne Clamp über-/unterlaufen. Niedrige Präzision ist
insbesondere wegen Epsilon und Momentenstart nicht validiert.
