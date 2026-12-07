# Installation

Python 3.11 bis 3.14. Entwickelt und getestet unter Windows 11 mit Python 3.13;
die CI prüft Linux auf 3.11–3.14 und Windows auf 3.13.

## Windows (empfohlen mit uv)

Das virtuelle Environment gehört **nicht** in einen synchronisierten Ordner
(OneDrive, Dropbox): Tausende kleine Dateien plus Sync ergeben gesperrte
Dateien. Darum liegt es ausserhalb des Projekts.

```powershell
git clone https://github.com/bertjo-007/tradingagents-evolution
cd tradingagents-evolution
git switch evolution

uv venv --python 3.13 C:\Dev\venvs\tradingagents
uv pip install --python C:\Dev\venvs\tradingagents\Scripts\python.exe -e ".[dev,dashboard]"
```

Ohne uv:

```powershell
py -3.13 -m venv C:\Dev\venvs\tradingagents
C:\Dev\venvs\tradingagents\Scripts\python.exe -m pip install -e ".[dev,dashboard]"
```

Die Extras:

| Extra | Für |
|---|---|
| (keines) | Forschungskern, Agentenschicht, `taq` |
| `dev` | Tests (`pytest`) und Lint (`ruff`) |
| `dashboard` | `taq dashboard` (FastAPI, uvicorn) |

## Linux und macOS

```bash
python3.13 -m venv ~/.venvs/tradingagents
~/.venvs/tradingagents/bin/pip install -e ".[dev,dashboard]"
```

## Prüfen

```powershell
taq --help
taq config                 # wirksame Konfiguration, Fingerprint, Datenverzeichnis
python -m pytest -q        # ohne Netz und ohne Modell, ein paar Minuten
ruff check .
```

`pytest -m integration` holt echte Daten aus dem Netz und läuft nur, wenn man
es so aufruft.

## Erste Schritte

```powershell
taq ingest                                   # Snapshot des Universums (Yahoo)
taq report                                   # Qualität je Serie
taq backtest --strategy sma_cross --symbol SPY
taq walkforward --hypothesis docs/hypothesen/H-001.toml
taq research run                             # ein Durchgang der Forschungsschleife
taq dashboard                                # http://127.0.0.1:8000/
```

## Der LLM-Schlüssel (nur für die Agenten)

Der Forschungskern braucht keinen Schlüssel. Die Agentenschicht liest
`GOOGLE_API_KEY` aus der Umgebung. `taq agent` übernimmt für den eigenen
Prozess `GEMINI_API_KEY`, wenn nur dieser gesetzt ist. Den Schlüssel als
Benutzervariable setzen, nie in eine Datei im Repo:

```powershell
[Environment]::SetEnvironmentVariable("GOOGLE_API_KEY", "…", "User")
```

Jeder Agentenlauf kostet Geld und verlangt `--yes`, siehe
[AGENTEN.md](AGENTEN.md).

## Wo die Daten liegen

Datenbank und Snapshots liegen unter `%LOCALAPPDATA%\tradingagents-quant\`
(Linux: `~/.local/share/tradingagents-quant`). `TAQ_DATA_DIR` legt einen anderen
Ort fest. Ein synchronisierter Ordner wird verweigert, weil SQLite mit
Sync-Diensten die Datenbank beschädigen kann. Siehe [DATEN.md](DATEN.md).
