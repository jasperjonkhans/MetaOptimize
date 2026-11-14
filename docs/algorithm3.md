# MetaOptimize: Algorithmus 3 (2x2, Hessian-free)

Die einzige öffentliche PyTorch-Paketklasse ist `from meta_optimize import
MetaOptimize`. Sie ersetzt `MetaOptimize_AdamW_Lion_hg` ohne Alias oder zweite
öffentliche PyTorch-API. Ausgangspunkt sind die HF-Experimente aus `main`
(`d962726`), insbesondere `codes/MetaOptimize/cifar10/Optimizers/HF.py`, nicht
der Composable-Worktree. Experimenttrainer und die separate historische
JAX-Transformation bleiben unverändert; sie implementieren NICHT diese neue API.

Referenz: [Sharifnassab et al., ICML 2025, Algorithmus 3, S. 6 und
Anhang A.3.1, Gleichung (57)](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sharifnassab25a/sharifnassab25a.pdf).

## API und Grenzen

`MetaOptimize(params, *, base="AdamW", meta="Lion", approximation="2x2",
hessian_free=True, alpha0=1e-3, meta_stepsize=1e-3,
stepsize_blocks="scalar", gamma=0.9999, b1=0.9, b2=0.999, c1=0.9,
meta_b1=0.99, meta_b2=0.999, meta_c1=0.9, weight_decay=0, eps=1e-8)`

- Base: `SGD`, `SGDm`, `RMSProp`, `AdamW`, `Lion` (Groß-/Kleinschreibung beachten).
- Meta: `RMSProp`, `Adam`, `Lion`, `fixed`; adaptive Regeln teilen den Algorithmus-3-Kern.
  `fixed` delegiert stattdessen an den Base-Optimizer (siehe unten).
- Nur `approximation="2x2"` und `hessian_free=True`. Andere Werte werfen
  `NotImplementedError`, im Konstruktor sogar vor Konsum des Parameter-Iterators.
  `step`, `zero_grad` und Laden prüfen ebenfalls vor Änderungen.
- `b1`/`meta_b1` sind EMA-Koeffizienten ρ; `b2`/`meta_b2` sind λ.
  `c1`/`meta_c1` steuern Lions Mischung aus ALTem Moment und aktuellem Signal.
  Nicht benötigte Koeffizienten werden validiert, beeinflussen aber die Regel nicht.
- Blöcke: `scalar`, `layerwise` (ein Block pro Parametertensor) oder positive
  Tensor-Anzahlen, z.B. `[2, 4]`. Keine semantische Layer-Erkennung.
- Manuelles Protokoll: `zero_grad()`, Forward, `loss.backward()`, `step()`.
  Kein implizites Backward, kein Gradient-Löschen in `step`.
  `zero_grad(set_to_none=False)` setzt vorhandene Gradienten auf null.
- Dense reelle Tensoren mit gemeinsamem dtype/device. Sparse-Gradienten werden
  vor jeder Änderung abgelehnt. `grad=None` friert Gewicht, Decay und Zustand
  dieses Parameters ein; ein Nullgradient ist dagegen aktiv. Vollständig
  inaktive Blöcke frieren ihren Meta-Zustand ein.
- Globaler Zähler `t`: zählt Aufrufe mit mindestens einem vorhandenen Gradienten,
  wie bei Experiment-HF, nicht separat je Parameter/Block. Bei dichten Updates
  identisch zum gedruckten Schleifenzähler. Ausgelassene Gradienten sind eine
  definierte Erweiterung, keine Paper-Aussage.
- `get_learning_rates()` liefert die Raten für den nächsten Schritt je Block.
  Das Auslesen kann ein GPU-Gerät synchronisieren; `step()` liest keine CPU-Raten.
- Kein `torch.optim.Optimizer`, Scheduler, Closure, dynamische Gruppen,
  automatisches AMP/GradScaler-Protokoll oder HVP/Autograd zweiter Ordnung.
  CPU float32/float64 sind getestet; GPU und niedrige Präzision nicht zugesichert.

## Fixed: nativer Base-Optimizer ohne Meta-Aufwand

Bei `meta="fixed"` bleibt `MetaOptimize` ein dünner Wrapper. `base_optimizer`
ist `torch.optim.SGD` (SGD), `torch.optim.SGD(momentum=b1)` (SGDm),
`torch.optim.RMSprop(alpha=b2, eps=eps)` oder
`torch.optim.AdamW(betas=(b1,b2), eps=eps)`, jeweils mit `lr=alpha0` und
`weight_decay`. Torch liefert keinen Lion: dafür gibt es einen kleinen lokalen
`torch.optim.Optimizer` mit Mischung `c1`, Moment-EMA `b1` und entkoppeltem Decay.

Es werden weder Traces noch Meta-Zustände oder `dot(h,g)` berechnet; Base-Momente
entstehen nur bei Bedarf durch den zugrundeliegenden Optimizer. Alle Blöcke
teilen dieselbe Rate; `get_learning_rates()` meldet sie weiterhin je Block.
`step`, `zero_grad` und Checkpoints bleiben über den Wrapper verfügbar.

Das ist bewusst eine andere Baseregel als beim adaptiven Algorithmus 3:
AdamW nutzt aktuelle Momente und aktualisiert Gewichte schon beim ersten Schritt;
SGDm nutzt Torch-Momentum statt verzögerter normalisierter EMA, RMSprop hat keine
Bias-Korrektur. SGD/SGDm/RMSprop verwenden Torch-typisch gekoppeltes Weight Decay,
AdamW/Lion entkoppeltes. Bias-Uhren richten sich nach dem nativen Optimizer.
`meta_stepsize=0` mit einer adaptiven Meta-Regel behält dagegen den bisherigen
Algorithmus-3-Pfad und seine Mathematik bei.

## Verbindliche Zeitordnung und Gleichungen (adaptive Meta-Regeln)

Alle Momente und Traces starten bei null, `beta=log(alpha0)`, erster Aufruf `t=1`.
Im Folgenden stehen `m,v,h,M,V,beta,w` für die **alten** Werte. `g` ist der
aktuelle Gradient, `a=exp(beta)`, `eta=meta_stepsize`, `k=weight_decay`.

Algorithmus 3 schreibt `m[t+1]`/`v[t+1]` fort, verwendet in den Richtungen jedoch
`m[t]`/`v[t]`. Das gilt ausdrücklich auch für AdamW und Meta-Adam; Anhang (57)
hat dieselbe alte Zeitordnung. Die gewählte, vom Auftraggeber bestätigte
Interpretation ist **wörtlich**, nicht das stillschweigende Ersetzen durch
übliche aktuelle Adam-Momente. Der Bias-Index bleibt das gedruckte `t`, nicht
`t-1`. Somit ist dies trotz des Namens nicht `torch.optim.AdamW`.

Base-Momente bei SGDm/Lion/AdamW: `m_next = b1*m + (1-b1)*g`.
Bei AdamW/RMSProp: `v_next = b2*v + (1-b2)*g²`.

| Base | Richtung d |
| --- | --- |
| SGD | `g` |
| SGDm | `m` (alt!) |
| Lion | `sign(c1*m + (1-c1)*g)` |
| AdamW | `[m/(1-b1^t)] / [sqrt(v/(1-b2^t)) + eps]` (beide alt!) |
| RMSProp | `g / [sqrt(v_next/(1-b2^t)) + eps]` |

Gemeinsamer Kern pro aktivem Block:

1. `z = sum(<h,g>)` über aktive Mitglieder **vor** Trace-Änderungen bestimmen.
2. Tatsächlicher Schritt: `Delta_w = -a*(d+k*w)`, `w_next = w+Delta_w`.
3. HF-Trace: `h_next = gamma*(1-k*a)*h + Delta_w`.
4. Meta-Update auf `beta` anhand von `z`; neue Rate erst beim nächsten Schritt.

Meta-Momente bei Lion/Adam: `M_next = meta_b1*M + (1-meta_b1)*z`.
Bei Adam/RMSProp: `V_next = meta_b2*V + (1-meta_b2)*z²`.

| Meta | beta_next |
| --- | --- |
| Lion | `beta - eta*sign(meta_c1*M + (1-meta_c1)*z)` |
| Adam | `beta - eta*[M/(1-meta_b1^t)]/[sqrt(V/(1-meta_b2^t))+eps]` |
| RMSProp | `beta - eta*z/[sqrt(V_next/(1-meta_b2^t))+eps]` |

Der Minus-Schritt im Meta-Update gehört zum vorzeichenbehafteten Trace. Ein
positiver Gradient mit negativem Trace kann die Lernrate erhöhen. Decay ist
Teil von `Delta_w`, NICHT nur des Kontraktionsfaktors. Meta-Decay wird nicht
angeboten: Algorithmus 3 enthält ihn nicht.

### Explizite Ergänzungen zum Paper

- Das Paper druckt kein Epsilon. Hier liegt `eps>0` **außerhalb** der Wurzel
  des bias-korrigierten zweiten Moments, auf Base- und Meta-Ebene. Ohne diese
  Ergänzung wäre der erste alte Adam-Moment-Schritt `0/0`. Der erste AdamW-
  und SGDm-Gewichtsschritt besteht daher nur aus Decay; ohne Decay bleibt das
  Gewicht stehen. Meta-Adam adaptiert ebenfalls verzögert. Die alten
  Zeitindizes werden nicht durch die Stabilisierung verändert.
- SGD und RMSProp im adaptiven Pfad sowie der separate fixed-Modus werden als Erweiterungen angeboten; die gedruckte
  Algorithmus-3-Tabelle enthält nur SGDm/Lion/AdamW bzw. Lion/Adam.
  SGD nutzt den aktuellen Gradienten. RMSProp übernimmt die aktuelle,
  bias-korrigierte Zweitmoment-Konvention von Experiment-HF (mit geändertem
  Epsilon). Es ist nicht die voreingestellte unkorrektierte PyTorch-RMSprop-Regel.
- Nullinitialisierung aller Momente und die oben beschriebene erste Iteration
  sind explizit; keine versteckte Vorlauf-Gradientenberechnung.
- Keine Clamps von beta, keine NaN/Inf-Reparatur: divergente Trainingssignale
  können Raten über-/unterlaufen lassen. Checkpoints mit nicht darstellbaren
  Raten/Zuständen werden beim Laden zurückgewiesen.

## Abgleich mit den historischen Implementierungen

Die vollständigen alten Gleichungen bleiben als
[historische Spezifikation](optimizer-variants.md) nachlesbar.

| Aspekt | Paketklasse auf main | Experiment-HF auf main | Neue API |
| --- | --- | --- | --- |
| Adam erste Momente | aktuell, normalisiert/bias-korrigiert | aktuell, unnormalisiert, keine erste Bias-Korrektur | alt, normalisierte EMA, Bias-Index t |
| Adam zweite Momente | aktuell | aktuell | alt |
| Epsilon | `sqrt(v_hat)+1e-8` | `sqrt(v_hat+1e-10)` | `sqrt(v_hat)+eps` |
| SGDm / Lion Base | nicht angeboten | altes Moment | altes Moment |
| Trace-Injektion | positiver normierter Gradient, ohne Momentum/Decay-Schritt | negatives vollständiges Delta | vollständiges signiertes Delta wie Paper/HF |
| Meta-Lion | neues Moment, positives beta-Inkrement | altes Moment, negatives Inkrement | altes Moment, negatives Inkrement |
| Meta-Adam | nicht angeboten | aktuelles unnormalisiertes Moment | altes normalisiertes Moment, bias-korrigiert |
| Meta-Decay | nicht angeboten | optional auf beta | nicht angeboten |
| Bias-Zähler | pro aktivem Parameter | global aktiv | global aktiv |
| Meta-dtype | beta float32, M ggf. höher | Modell-dtype | Modell-dtype |

Bei Experiment-HF AdamW ist der Faktor relativ zum üblichen korrigierten
aktuellen ersten Moment `(1-b1^t)/(1-b1)`. Die Korrektur dieses Faktors allein
stellt noch keine Paper-Gleichheit her: auch die Zeitordnung unterscheidet sich.
Lion/Lion und SGDm/Lion stimmen bei gleichem dtype, Decay und ohne Meta-Decay
mathematisch mit HF überein (bis auf Rundungsreihenfolge). Adam-Paare nicht.

## Migration und Zustände

Imports und Konstruktor auf `MetaOptimize(..., base="AdamW", meta="Lion")`
umstellen. Das ist eine mathematische Migration, kein Rename. `zero_grad()`
setzt nun standardmäßig auf `None`, wie Experiment-HF. Der eingebettete
MNIST-Download-Demo wurde aus dem Bibliotheksmodul entfernt; das README zeigt
stattdessen ein offline lauffähiges Beispiel.

`state_dict` enthält eine neue Variantenkennung, Konfiguration, globalen Zähler,
Base-/Meta-Zustände, geordnete Shapes und Blöcke. Laden validiert vollständig
vor dem Übernehmen, kopiert Tensoren und übernimmt die gespeicherte Konfiguration.
Alte Paket-/HF-Checkpoints sind absichtlich inkompatibel; Modelgewichte können
als Warmstart dienen. Gleiche Shapes bei vertauschter Parameterreihenfolge sind
nicht erkennbar. Modell, RNG und Datenposition separat sichern.

Fixed-Checkpoints haben die separate Variantenkennung `fixed_torch_base_v1`
und enthalten den nativen Optimizer-Zustand statt m/v/h und Meta-Zuständen.
Laden stellt weiterhin die gespeicherte Base-/Meta-Konfiguration wieder her,
auch beim Wechsel zwischen fixed und adaptiv. Alte Algorithmus-3-Checkpoints mit
`meta="fixed"` werden wegen der geänderten Baseregel abgelehnt; Modellgewichte
können als Warmstart dienen.

[Tests und reproduzierbarer CPU-Vergleich](algorithm3-validation.md).
