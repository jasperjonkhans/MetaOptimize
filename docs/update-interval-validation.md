# Updateintervall: Umsetzung und Validierung

## Integration in feat/algorithm3

Beim Merge bleibt der neuere native `meta="fixed"`-Pfad erhalten: keine Traces,
Snapshots oder Meta-Zustände; `update_interval` hat dort keinen Effekt. Die
Intervall-Skalarorakel prüfen deshalb die 15 adaptiven Base-/Meta-Paare.
Trace-Tests mit konstanter Lernrate verwenden `meta="Lion", meta_stepsize=0`;
zusätzlich werden unveränderte native Fixed-Schritte und Checkpoints geprüft.
Die ursprünglichen Messwerte und Paarzahlen unten beschreiben den Stand vor
Zusammenführung mit dem nativen Fixed-Pfad.

Validierung des zusammengeführten Stands mit demselben Interpreter:
Non-JAX-Suite **759 bestanden, 17 übersprungen, 63 Subtests bestanden** (35,33 s);
Basis-Lint der betroffenen Python-Dateien und `git diff --check` bestanden.
Die separate JAX-Suite scheiterte bei der Sammlung, weil die bereits vor dem
Merge lokal gelöschte `meta_optimize/MetaOptimize_AdamW_Lion_hg_jax.py` fehlt.
Diese lokale Löschung wurde weder zurückgesetzt noch in den Merge aufgenommen.

## Ausgangsstand und Zeitordnung

Worktree: `/home/jjonkhans/Code/MetaOptimize__worktrees/update-interval`, Branch
`feat/update-interval`. Mit Zustimmung wurde der uncommittete Algorithmus-3-Stand
aus `MetaOptimize-algorithm3` kopiert; dessen Dateien blieben unverändert.
Der letzte Commit `d962726` allein enthält dagegen die historische Paketklasse
mit einer anderen Trace-Injektion und ist nicht die mathematische Basis.

Vor der Änderung geprüft: `_base_update` verwendet bereits
`h_next = gamma*(1-weight_decay*alpha)*h + Delta_w`, mit dem vollständigen
signierten Gewichtsschritt inklusive Decay. Die Voraussetzung der gewünschten
Intervallformel ist daher erfüllt.

Bestätigte Grenzzeitordnung für durchgehend aktive Parameter: am k-ten Aufruf
`H(k-1)` und den aktuellen Gradienten am selben Modellstand für das Signal
verwenden, dann Base-Update mit alter Rate, gespeicherte Spur über die volle
k-Schritt-Bewegung rekonstruieren, zuletzt die unveränderte Meta-Regel anwenden.
Details, Fehlgradienten-Semantik und Gleichungen: [Spezifikation](algorithm3.md#updateintervall-k).

Zwischen Grenzen bleiben Trace und Meta-Zustand unverändert. Für k>1 wird ein
zusätzlicher Gewichtssnapshot pro Parameter und ein Zähler gespeichert, keine
Updatefolge. Die zusätzliche Tensorgröße wächst nicht mit k. Für k=1 bleibt
sogar der ursprüngliche direkte Rechenpfad ohne Snapshot erhalten.

Der übernommene Arbeitsstand hatte acht fehlschlagende Modusprüfungstests:
`step()` und `zero_grad()` fehlten die dokumentierten `_validate_modes`-Aufrufe.
Diese beiden Prüfungen wurden ergänzt; die redundante zweite Konstruktorprüfung
entfernt. Gültige Update-Regeln sind davon unberührt.

## Tests

Umgebung: Python 3.13.5, Torch 2.8.0+cpu, pytest 9.2.0; Interpreter
`/tmp/metaopt-composable-venv/bin/python`. Das ist nur die vorhandene Paketumgebung;
der getestete Quellcode stammt aus dem neuen Worktree.

Ausgeführte Befehle ab Worktree-Wurzel, `python` bezeichnet diesen Interpreter:

- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -rs --ignore=tests/test_jax_optimizer.py --tb=short`
  → 754 bestanden, 17 übersprungen, 63 Subtests bestanden; 33,45 s.
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu python -m pytest -q -rs tests/test_jax_optimizer.py --tb=short`
  → 35 bestanden; 4,27 s, separater Prozess.
- `python -m ruff check --isolated --select E4,E7,E9,F meta_optimize/optimizer.py tests/test_update_interval.py`
  → bestanden.
- `git diff --check` → bestanden.

Die 17 Skips betreffen 16 in historischen Experimenten nicht angebotene Paare
und einen CUDA-Test ohne verfügbare CUDA-Hardware.

`tests/test_update_interval.py` deckt insbesondere ab:

- Unabhängige skalare Orakel für alle 20 Base-/Meta-Paare, k=1, 2, 4 und mehrere
  Intervalle, mit echten Lossgradienten am aktuellen Modellstand.
- Meta-Signal vor Base-Update; alte Lernrate bis einschließlich Grenzschritt;
  eingefrorene Trace/Meta-Zustände zwischen Grenzen und fortgesetzte alte Spur.
- Geometrische Faktoren für a=1, nahe 1, a=0 und negative a, gerade/ungerade k.
- Exakte Übereinstimmung mit Einzelschritt-Traces bei gleichmäßiger Bewegung;
  bitgleiche Base-Gewichte und Momente bei festgehaltener Meta-Regel.
- Scalar-, layerwise- und explizite Blöcke mit fehlenden Gradienten, ausstehenden
  Bewegungen in aktuell inaktiven Parametern und wechselnden Blockraten.
- Tatsächliches `torch.save`/`torch.load` mitten im Intervall für alle 20 Paare,
  bitgleiche Fortsetzung, keine Checkpoint-Aliase und alte Algorithmus-3-Checkpoints.
- Ungültige Intervalle, atomare Ablehnung beschädigter Intervalldaten und sparsamer
  Gradienten, beschränkte Zustandsgröße und fehlende Autograd-Verbindungen.

Zusätzlich wurde ein einmaliger Differenztest gegen eine **vor der Änderung
gesicherte Kopie** von `meta_optimize/optimizer.py` ausgeführt: 120 Kombinationen
(20 Paare × drei Blocklayouts × float32/float64), je 17 Aufrufe mit vorbesetzten
Momenten/Traces und wechselnden fehlenden Gradienten. Bei k=1 waren Gewichte und
sämtliche Optimizer-Zustände **bitgleich**; lediglich das neue Konfigurationsfeld
`update_interval` wurde beim Schemaabgleich ausgenommen.

## Grenzen

Keine GPU-/AMP-Prüfung, neue Laufzeitmessung oder Konvergenzstudie für k>1.
Die Gleichverteilungsformel ist bei ungleichmäßigen Gewichtsschritten bewusst
eine Approximation, keine exakte Rekonstruktion der ursprünglichen Schrittfolge.
Historische Experimenttrainer und JAX wurden nicht um die Intervalloption erweitert.
