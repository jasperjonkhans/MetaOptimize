# Optionales Lernen eines Loss-ε

Diese experimentelle Erweiterung lernt neben den Block-Lernraten einen globalen,
positiven **Loss-Hyperparameter** ε. Er ist unabhängig vom unveränderten
`eps=1e-8` zur numerischen Stabilisierung von Adam/RMSProp. Es handelt sich nicht
um eine im Paper evaluierte PPO-Variante und nicht um einen Reward-Hypergradienten.

## Interface

`MetaOptimize(..., epsilon0=None, epsilon_lr=None)`:

- `epsilon0=None` deaktiviert die Erweiterung vollständig; der bisherige
  `loss.backward(); optimizer.step()`-Pfad bleibt erhalten.
- `epsilon0>0` aktiviert einen globalen ε-Skalar. `optimizer.epsilon` liefert den
  aktuellen differenzierbaren Tensor auf Modell-dtype/device.
- `epsilon_lr=None` übernimmt die vorhandene Meta-Lernrate `meta_stepsize`.
  Eine explizite endliche Rate `>=0` steuert ausschließlich ε; `0` friert ε ein.
- `step()` liefert jetzt immer `{"eps": ...}`: ohne Erweiterung `None`, sonst
  einen positiven, differenzierbaren 0-D-Tensor für den **nächsten** Schritt.
  Zum Logging darf man `result["eps"].detach().item()` verwenden; für den nächsten
  Loss nicht in einen Python-Float umwandeln.

Im aktivierten Modus berechnet `step(loss=loss)` selbst Modellgradienten und
benötigte gemischte Ableitungen. **Kein vorheriges `backward()`**: der Lossgraph
muss noch verfügbar sein. Gradienten werden ersetzt, nicht akkumuliert. Beispiel
mit einem einfachen differenzierbaren Loss (kein PPO-Beispiel):

```python
import torch
from meta_optimize import MetaOptimize

model = torch.nn.Linear(3, 1)
optimizer = MetaOptimize(model.parameters(), base="AdamW", meta="Lion",
                         epsilon0=0.2, epsilon_lr=None)
epsilon = optimizer.epsilon
for _ in range(4):
    optimizer.zero_grad()
    prediction = model(torch.ones(4, 3))
    loss = (prediction - epsilon).square().mean()
    result = optimizer.step(loss=loss)
    epsilon = result["eps"]
```

Alle Modellparameter müssen Gradienten erlauben; der skalare Loss muss im
adaptiven Modus vom **aktuellen** ε-Tensor abhängen. Fehlende Modellgradienten
frieren den jeweiligen Modell-/ε-Sensitivitätszustand ein. Ein Loss ohne aktive
Modellparameter zählt keinen Schritt. `meta="fixed"` unterstützt das gleiche
Loss-Interface, hält aber ε und die Lernrate konstant und berechnet keine
gemischten Ableitungen.

Adaptive Baseregeln: SGD, SGDm, RMSProp, AdamW mit ihrer unveränderten Zeitordnung
(alte Momente für SGDm/AdamW). Base-Lion wird für diese Erweiterung abgelehnt:
`sign` hätte fast überall Ableitung null. **Meta-Lion bleibt unterstützt**, ebenso
Meta-Adam und Meta-RMSProp. Die unveränderten Optimizer-Grenzen gelten weiterhin.

## Indirektes Meta-Signal und HF-Sensitivität

Gelernt wird `b=log(epsilon)`; die Meta-Regel aktualisiert `b` mit
`epsilon_lr`. Es gibt keine künstliche obere ε-Grenze und keine NaN/Inf-Reparatur.
Wie bei den Lernraten können divergente Trainingssignale auch ε über-/unterlaufen
lassen. Die Positivität gilt für darstellbare Log-Raum-Updates.

Vor dem Modellupdate gilt:

- `g = d loss / d w`, bei festgehaltenem aktuellem ε;
- `q = epsilon * d² loss / (d w d epsilon)`;
- `z_epsilon = sum(eps_h * g)` über aktuell aktive Modellparameter.

`z_epsilon` verwendet ausschließlich die **alte** Gewichtssensitivität. Der
direkte Term `d loss / d epsilon` wird **nicht** als Meta-Ziel verwendet. Sonst
würde beispielsweise der PPO-Clip-Loss ε einseitig vergrößern. Der aktuelle
Trainingsloss liefert ein kausales indirektes Signal über frühere Modellupdates;
es ist kein separater Validierungs-/Reward-Loss.

Zusätzlich zu den bisherigen Zuständen werden je Parameter `eps_h`, `eps_m`,
`eps_v` gehalten. Mit alten Moment-Sensitivitäten `S_m,S_v`:

- `S_m_next = gamma*b1*S_m + (1-b1)*q` für SGDm/AdamW;
- `S_v_next = gamma*b2*S_v + 2*(1-b2)*g*q` für RMSProp/AdamW;
- `eps_h_next = gamma*(1-weight_decay*alpha)*eps_h - alpha*D_b(direction)`.

`D_b(direction)` differenziert die tatsächlich verwendete Baseregel: SGD nutzt
`q`, SGDm nutzt `gamma*S_m`, AdamW die alten, RMSProp die aktuellen zweiten
Momente samt Bias-Korrektur und numerischem `eps`. Bei einem Null-Zweitmoment
wird die Wurzelableitung als null definiert. Nicht benötigte Moment-Sensitivitäten
bleiben null. Weight Decay ist im Kontraktionsfaktor enthalten.

Diese HF-Erweiterung ignoriert weiterhin den Gewicht-Hessian sowie
Rückkopplungen durch die Meta-/Block-Lernraten-Dynamik; die direkten gemischten
Loss-Ableitungen werden dagegen benötigt. Sie ist nicht die vollständige
allgemeine MetaOptimize-Jacobian-Rekursion und kostet zusätzliche Autograd-Arbeit.
Es bleibt kein Autograd-Graph zwischen Schritten erhalten. Bei `update_interval=k`
laufen diese Sensitivitäten jeden aktiven Basisschritt weiter; ε und sein
Meta-Zustand ändern sich nur an den bestehenden k-Grenzen. Der zusätzliche
Speicher ist unabhängig von k.

Checkpoints enthalten auch ε-Konfiguration, Log-ε, Meta-Momente und
Sensitivitäten. Laden validiert sie atomar und konvertiert dtype/device.
Algorithmus-3-Checkpoints ohne die optionalen ε-Felder bleiben ladbar und
deaktivieren ε-Adaption. Wie bisher sind Modellgewichte und RNG nicht enthalten.

## PPO-Anbindung

Die Implementierung `MetaClipPPO` liegt im separaten Research-Repository unter
`src/algorithms/meta_clip_ppo.py`; sie übernimmt Rollout/GAE/Minibatches von PPO.
Der Optimizer besitzt die anfängliche ε-Konfiguration; nach jedem Minibatch wird
das zurückgegebene `eps` übernommen. Gewöhnliches PPO behält hartes Clipping.

Hartes Clipping hat fast überall verschwindende gemischte Modell-/ε-Ableitungen.
Die bestätigte Variante ersetzt den ausgewählten Surrogat-Ratio daher durch eine
stabile glatte Näherung mit Temperatur `T=clip_smoothing>0`, Standard `0.02`:

- Vorteil `A>=0`: `1+epsilon - T*softplus((1+epsilon-ratio)/T)`;
- Vorteil `A<0`: `1-epsilon + T*softplus((ratio-1+epsilon)/T)`.

Der Policy-Loss ist `-mean(A * selected_ratio)`. Für `T -> 0` nähert er sich dem
harten PPO-Surrogat; das Signal konzentriert sich auf die Clip-Grenzen und kann
weit davon entfernt numerisch verschwinden. Das Verfahren ist eine bewusste
Änderung des Loss, keine Behauptung verbesserter Lernkurven.

Die Research-venv bleibt absichtlich auf ihrer bisherigen editierbaren
MetaOptimize-Quelle. Für Integrationstests aus deren `dev`-Root ohne Änderung
von Installation oder Lockfile:

```sh
PYTHONPATH="../../../MetaOptimize__worktrees/adaptive-epsilon:$PWD" \
MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python -m unittest discover -s tests -p 'test*ppo.py' -v
```

## Prüfungen

`tests/test_adaptive_epsilon.py` prüft unter anderem diskontierte Sensitivitäten
gegen finite Differenzen für Losses ohne Gewicht-Hessian (SGD/SGDm/RMSProp/AdamW,
`gamma=1` und `0.7`, Intervalle 1 und 3), Meta-Regeln/-Timing, beide ε-Richtungen,
keinen direkten ε-Abstieg, eingefrorenes ε, mehrere LR-Blöcke, fehlende Gradienten,
Checkpoint-Resume/Legacy-Load und fehlerhafte Eingaben. Allgemeine nichtlineare
Losses haben bewusst nur die HF-Näherung, nicht die exakte finite Differenz.

CPU-Prüfung mit Python 3.14.7 und Torch 2.15.0: 374 fokussierte Optimizer-Tests
bestanden, ein CUDA-Test übersprungen; alle 16 PPO-/MetaClipPPO-Tests bestanden,
einschließlich echter Integration.

Die vollständige MetaOptimize-Suite: 781 bestanden, 40 übersprungen, 63 Subtests
bestanden und ein Fehler in `test_worker_python_numpy_and_torch_seeds`.
Python 3.14 verwendet `forkserver`; die lokal definierte Test-Dataset-Klasse ist
nicht pickelbar. Derselbe Fehler wurde im unveränderten ursprünglichen Worktree
reproduziert. Die vollständige Research-Suite: 51 bestanden, ein bereits in deren
README dokumentierter Sweep-Ausgabeformat-Fehler
(`test_configs_printed_before_events_and_explicit_records`). Beide liegen
außerhalb dieser Änderung und wurden nicht repariert.

Keine Trainingskampagne, Cloud-Jobs oder Reward-Verbesserung untersucht.
