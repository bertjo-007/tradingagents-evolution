# Forschungsschleife, Lebenszyklus, Trade-Review und Agenten-Evaluation

Vier Teile, die aus den Bausteinen M1–M8 einen laufenden Forschungsbetrieb
machen. Keiner davon ruft ein Modell auf, ausser man verlangt es ausdrücklich,
und keiner kann eine Risikogrenze ändern.

## 1. Die Forschungsschleife: `taq research run`

Ein Durchgang ist ein Trichter mit zwei Stufen
(`tradingagents_quant/loop.py`):

**Stufe 1, deterministisch und gratis.**

1. Für jedes Instrument im neuesten Snapshot wird festgehalten:
   - das Marktregime am letzten Bar
   - welche Regeln der Bibliothek dort long sind
   - das Momentum über 12 Monate ohne den letzten Monat (12-1)
2. **Kandidaten** sind die Instrumente in einem Aufwärtsregime, nach Momentum
   geordnet. Die Ordnung entscheidet nur, wo Analyse ausgegeben wird. Sie ist
   kein Handelssignal und nicht validiert.
3. Jedes Paper-Konto wird über die Tage weitergeführt, die es noch nicht
   gesehen hat. Dazu kommt das Trade-Review jedes Kontos (Abschnitt 3).
4. Für jede Strategie-Version wird ihre Stufe im Lebenszyklus festgehalten
   (Abschnitt 2).

**Stufe 2, Agenten, kostenpflichtig, nur auf Verlangen.**

- `--agents N` lässt die Agenten die besten N Kandidaten analysieren. Das Risk
  Gate prüft jede Analyse.
- Ein Lauf, der das Modell aufruft, braucht `--yes`. `--cache replay` wiederholt
  aufgezeichnete Antworten gratis.
- Es gelten die Token-Budgets je Lauf und je Tag (`[agents]`). Erreicht der
  Durchgang das Budget, endet die Agenten-Stufe, nicht der ganze Durchgang. Der
  Status ist dann `stopped`.

```powershell
taq research run                       # Stufe 1, gratis
taq research run --ingest              # vorher frische Daten holen
taq research run --agents 2 --yes      # plus zwei Agentenanalysen (kostet)
taq research list                      # frühere Durchgänge
```

Jeder Durchgang wird am Ende **einmal** in `research_runs` geschrieben
(append-only). Gespeichert werden Snapshot, Konfigurations-Fingerprint,
Code-Version, Screen, Paper-Konten, Lebenszyklus, Agentenläufe, Hinweise und
Fehler. Das Dashboard zeigt die Durchgänge im Überblick und den letzten Screen
unter «Research».

Ist der letzte Bar älter als `[data].max_stale_days`, sagt der Durchgang das.
Er holt nicht selbst nach, ausser mit `--ingest`.

### Was die Schleife nicht kann

- **Ihre Grenzen ändern.** Die Konfiguration ist unveränderlich (pydantic
  `frozen`). Ein Test lässt einen Agentenlauf versuchen,
  `max_drawdown` hochzusetzen. Der Versuch scheitert und wird als Fehler
  festgehalten. Fingerprint und Konfigurationsdatei bleiben Byte für Byte
  gleich.
- **Geld ausgeben, ohne dass jemand Ja sagt.** Ohne `--yes` bricht ein Lauf mit
  Agenten ab, bevor irgendetwas geschieht.
- **Eine Strategie befördern.** Das geht nur über den Lebenszyklus und nur mit
  Validierung.

### Regelmässig laufen lassen

Die Schleife selbst plant nichts. Unter Windows übernimmt das die
Aufgabenplanung, zum Beispiel werktags um 23:30 Schweizer Zeit, nach
US-Börsenschluss:

```powershell
schtasks /Create /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 23:30 /TN taq-research `
  /TR "C:\Dev\venvs\tradingagents\Scripts\taq.exe research run --ingest"
```

Ohne `--agents` kostet das nichts. Agenten in einem geplanten Lauf nur mit
festem Budget und mit bewusst gesetztem `--yes`. Wieder entfernen:
`schtasks /Delete /TN taq-research`.

## 2. Der Strategie-Lebenszyklus: `taq lifecycle`

Research → Backtesting → Validation → Paper → Under review → Suspended.

Die Stufe wird **nie gesetzt und nie gespeichert**. Sie wird bei jeder Abfrage
aus den Belegen in der Datenbank abgeleitet (`tradingagents_quant/lifecycle.py`):

| Stufe | Beleg |
|---|---|
| `research` | Die Spezifikation existiert, für genau diese Version gibt es weder Backtest noch Walk-Forward. |
| `backtesting` | Backtests oder Walk-Forward-Versuche existieren, aber keine Validierung. |
| `validation` | Die Version ist die Wahl der letzten Faltung eines Walk-Forward-Experiments mit dem Urteil `validated`. |
| `paper` | Validiert **und** in einem aktiven Paper-Konto. |
| `under_review` | Validiert, aber die Belege haben gedreht: Ein Paper-Konto wurde an seiner Drawdown-Grenze suspendiert oder fiel tiefer als das 1,5-fache der schlechtesten Out-of-Sample-Faltung, oder ein späteres Experiment auf derselben Regel und denselben Instrumenten ist gescheitert. |
| `suspended` | Von Hand suspendiert (mit Begründung), oder ein Paper-Konto hat wegen unerklärter Daten angehalten. |

**Ohne Validierung kein Paper-Trading.**

- `taq lifecycle promote --experiment wf-… --name …` eröffnet ein Paper-Konto
  auf genau der Version, die ein validiertes Experiment gewählt hat. Bei jedem
  anderen Urteil verweigert der Befehl.
- `taq paper open` auf einer nicht validierten Version verlangt
  `--exploratory`. Ein solches Konto ist eine Erkundung und befördert nichts.
- Versionen, die nur als Benchmark dienen, erscheinen nicht in der Liste.

```powershell
taq lifecycle                                      # alle Versionen mit Stufe und Grund
taq lifecycle promote --experiment wf-… --name tf  # Validation -> Paper
taq lifecycle suspend --version 1a2b… --reason "Datenanbieter in Prüfung"
taq lifecycle reinstate --version 1a2b… --reason "geprüft"
```

Suspendierungen und Wiederaufnahmen stehen append-only in `strategy_reviews`.

## 3. Trade-Review: `taq review`

`tradingagents_quant/review.py` zählt und teilt, erklärt aber nichts. Es zeigt:

- Trefferquote und Ergebnis, aufgeteilt in Bruttogewinn und Bruttoverlust
- die längste Verlustserie
- das Ergebnis nach Ausstiegsgrund, nach Regime beim Einstieg, nach Haltedauer
  und nach Instrument
- den Anteil der Kosten am Bruttoergebnis
- die schlechtesten und die besten Trades

Ein **Befund** wird genannt, wenn eine Gruppe von mindestens drei Trades
mindestens 25 % der Verluste trägt und dabei mindestens das 1,5-fache ihres
Anteils an den Trades ausmacht. Weitere Befunde:

- die Kosten nehmen 25 % oder mehr des Bruttoergebnisses
- fünf oder mehr Verluste in Folge
- unter 30 Trades sind alle Anteile grob

```powershell
taq review --run bt-…        # ein gespeicherter Backtest
taq review --account tf      # ein Paper-Konto
```

Für Paper-Konten werden die Round-Trips aus den Ausführungen im Hauptbuch
rekonstruiert. Ein Trade beginnt, wenn eine Position von null auf long geht,
und endet, wenn sie wieder null ist. Ein Test prüft, dass die Summe der
Round-Trips das Ergebnis des Kontos ergibt.

## 4. Agenten-Evaluation: `taq evaluate`

Die Frage: Trägt das Rating der Agenten Information? Für jeden gespeicherten
Entscheid wird aus dem neuesten Snapshot gelesen:

- die Total-Return-Rendite vom Schluss des Handelstags bis 5 Handelstage danach
  (`--horizon`)
- dieselbe Rendite für den Benchmark
- die Differenz, das Alpha. Bei Entscheiden über den Benchmark selbst wird
  gegen Cash gemessen.

| Mass | Was |
|---|---|
| Rank-IC | Spearman-Korrelation zwischen Rating (Sell −1 … Buy +1) und Alpha, mit 95 %-Intervall (Fisher z). |
| Brier | Das Rating als Wahrscheinlichkeit für positives Alpha gelesen: `p = 0.5 + Score/4`, also Buy 0,75, Overweight 0,625, Hold 0,5. Der Vergleich ist 0,25 für «immer 0,5». Die Abbildung ist eine Festlegung, keine Anpassung an Daten. |
| Trefferquote | Richtungsaussagen (Buy/Overweight gegen Underweight/Sell) mit Wilson-Intervall. |
| Gate | Mittleres Alpha der Entscheide, die das Risk Gate freigegeben bzw. blockiert hat. |
| Veto gegen Signal allein | Gepaarter A/B-Vergleich auf denselben Bars: Trendfolge (Standard) allein gegen Trendfolge mit den Agenten als Veto. Kein Kauf, wenn sie Underweight oder Sell sagen. Ausgewiesen werden der Mittelwert der Differenz und t. |

**Nur Vorwärts-Entscheide zählen für die Schlagzeile.** Vorwärts heisst: der
Entscheid fiel höchstens drei Tage nach seinem Datum. Ein später gefällter
Entscheid über ein früheres Datum ist historisch. Das Modell kann aus dem
Training wissen, wie es ausging, und News-Archive sind nicht point-in-time.
Historische Entscheide stehen getrennt da und werden nie zusammengezählt.

Unter 30 abgerechneten Vorwärts-Entscheiden zieht die Auswertung keinen
Schluss. Die Zahlen stehen trotzdem da. Das vorab festgelegte
Erfolgskriterium (siehe [ARCHITEKTUR.md](ARCHITEKTUR.md), Abschnitt 5) lautet
nicht «Alpha nachgewiesen», sondern: «Das Rating ist kalibriert, und das Veto
senkt den Drawdown bei gleicher Trefferquote.»
