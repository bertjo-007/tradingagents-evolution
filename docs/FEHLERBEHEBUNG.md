# Fehlerbehebung

| Meldung oder Symptom | Ursache | Abhilfe |
|---|---|---|
| `no snapshot yet: run taq ingest first` | Es gibt noch keine Daten. | `taq ingest` |
| `the latest bar is N days old` | Der Snapshot ist älter als `[data].max_stale_days`. | `taq ingest` oder `taq research run --ingest` |
| `data directory … lies inside the synced folder …` (`UnsafeStorageLocationError`) | Das Datenverzeichnis liegt in OneDrive, Dropbox oder iCloud, auch über eine Junction. | `TAQ_DATA_DIR` auf einen lokalen Ordner setzen, z. B. `C:\Dev\data\taq` |
| `… asks for live trading` | Live-Handel wurde verlangt, in der Datei oder über `TAQ_MODES_LIVE_…`. | Den Eintrag entfernen. Live-Handel gibt es nicht. |
| `database schema version N is newer than this code` | Eine neuere Version des Codes hat die Datenbank schon migriert. | Code aktualisieren (`git pull`), die Datenbank nicht zurückdrehen. |
| `strategy version … is not validated` beim Eröffnen eines Paper-Kontos | Ohne Validierung keine Beförderung. | `taq lifecycle promote --experiment …` für eine validierte Version, sonst `--exploratory` |
| `the test periods overlap those of N earlier experiment(s)` bei `taq walkforward` | Die Testperioden wurden schon einmal angeschaut. | Bewusst entscheiden; `--allow-reuse` zählt den erneuten Blick in der Korrektur mit. |
| `this run calls … and costs money` | Ein Agentenlauf ohne Bestätigung. | `--yes`, oder `--cache replay` für einen aufgezeichneten Lauf |
| `ReplayMiss` | Im Modus `replay` fehlt eine aufgezeichnete Antwort. | Mit `--cache record --yes` aufzeichnen |
| `BudgetExceeded` | Token-Budget je Lauf oder je Tag erreicht. | Warten bis zum nächsten Tag oder `[agents].max_tokens_per_*` bewusst ändern |
| `… is not a loopback address and the dashboard has no login` | `taq dashboard --host` mit einer Netzadresse. | Auf Loopback lassen; nur wer weiss, was er tut, nimmt `--allow-remote`. |
| `the dashboard needs its extra` | FastAPI/uvicorn fehlen. | `pip install -e ".[dashboard]"` |
| `ModuleNotFoundError: tradingagents_quant` nach Verschieben des Projekts | Die Editable-Installation zeigt noch auf den alten Ort. | Im Projektordner erneut `pip install -e ".[dev,dashboard]"` |
| Das Label erscheint als `PAPER TRADE â€" …` | Umgeleitete Ausgabe in der Windows-Codepage | `taq` stellt UTF-8 selbst ein. Beim Lesen der Datei UTF-8 wählen. |
| Paper-Konto `halted` | Die Daten haben sich seit dem letzten Lauf ohne erklärende Kapitalmassnahme geändert. | `taq verify --drift` lesen und die Ursache klären. Ein angehaltenes Konto bleibt angehalten (seine Historie stimmt nicht mehr mit den Daten überein); weiter geht es mit einem neuen Konto. |
| Paper-Konto `suspended` | Drawdown über `[risk].max_drawdown`. Neue Positionen sind gesperrt, Ausstiege laufen weiter. | Prüfen; `taq paper resume --name … --reason …` |
| Tests hängen oder melden `test tried to reach the network` | Ein Test wollte ins Netz. | Unit-Tests laufen offline. Netztests tragen `@pytest.mark.integration`. |
| `vite`/`node_modules`-Fehler | Gibt es hier nicht. | Das Dashboard hat keinen Build-Schritt. |

## Diagnose

```powershell
taq config                 # welche Konfiguration wirkt, wo die Daten liegen
taq snapshots              # welche Snapshots es gibt
taq verify                 # Hashes der gespeicherten Daten nachrechnen
taq paper verify           # Hash-Ketten der Paper-Konten prüfen
taq research list          # frühere Durchgänge mit Fehlern und Hinweisen
```
