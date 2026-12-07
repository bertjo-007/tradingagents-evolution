# Konfiguration

Die Konfiguration bestimmt Modi, Universum, Daten, Kosten, Backtest-Parameter,
Risikogrenzen und die Agenten. Jeder Lauf speichert ihren **Fingerprint**, einen
Hash über jeden Wert. So lässt sich jedes Ergebnis der Konfiguration zuordnen,
die es erzeugt hat.

## Woher sie kommt

In dieser Reihenfolge, das Spätere überschreibt das Frühere:

1. die Standardwerte im Code (`tradingagents_quant/config.py`)
2. eine TOML-Datei, und zwar `TAQ_CONFIG`, falls gesetzt, sonst `taq.toml` im
   Datenverzeichnis
3. Umgebungsvariablen `TAQ_<ABSCHNITT>_<FELD>`, z. B. `TAQ_UNIVERSE_BENCHMARK=QQQ`
   oder `TAQ_RISK_MAX_DRAWDOWN=0.2`

Vorlage: [`config/taq.example.toml`](../config/taq.example.toml). Sie nennt jeden
Standardwert, und ein Test prüft, dass sie mit dem Code übereinstimmt.

```powershell
taq config        # die wirksame Konfiguration und ihr Fingerprint
```

## Die Abschnitte

| Abschnitt | Inhalt | Mehr |
|---|---|---|
| `[modes]` | Research, Backtesting, Paper-Trading an/aus. `live_trading_mode` und `live_order_execution` sind Konstanten. | unten |
| `[universe]` | Instrumente, Benchmark, Kalendersymbol, Währung | [DATEN.md](DATEN.md) |
| `[data]` | Historienbeginn, ab wie vielen Tagen Daten veraltet sind, Mindestlänge für annualisierte Kennzahlen | [DATEN.md](DATEN.md) |
| `[costs]` | Kommission, Spread, Slippage, Bruchteile von Aktien | [BACKTESTING.md](BACKTESTING.md) |
| `[backtest]` | Startkapital, risikofreier Zins, Rebalancing-Band | [BACKTESTING.md](BACKTESTING.md) |
| `[risk]` | Die Grenzen der Risiko-Engine | [RISIKO.md](RISIKO.md) |
| `[agents]` | Anbieter, Modelle, Aufzeichnung, Token-Budgets, Analysten | [AGENTEN.md](AGENTEN.md) |

## Was sich nicht konfigurieren lässt

- **Live-Handel.** `live_trading_mode` ist auf `false` festgelegt und
  `live_order_execution` auf `"disabled"`. Jeder andere Wert bricht den Start
  ab, ob er in der Datei steht oder in der Umgebung. Ein Modul, das Orders an
  einen Broker schicken könnte, gibt es nicht.
- **Zugangsdaten.** Sie stehen nie in der Konfiguration. Ein Test verweigert
  Feldnamen, die nach Schlüsseln aussehen.
- **Änderungen zur Laufzeit.** Die geladene Konfiguration ist unveränderlich.
  Weder Strategie noch Forschungsschleife noch Agent kann eine Grenze anheben.
  Eine Änderung heisst: Datei ändern, und das ergibt einen neuen Fingerprint.

## Beispiel

```toml
# %LOCALAPPDATA%\tradingagents-quant\taq.toml
[universe]
symbols = ["SPY", "QQQ", "TLT", "GLD"]

[risk]
max_position_weight = 0.25
max_drawdown = 0.15
require_stop = true

[agents]
max_tokens_per_day = 1000000
```
