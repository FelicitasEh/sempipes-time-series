"""
erster_operator.py
==================
Wendet den semantischen Operator sem_gen_features auf eine Zeitreihe an.

Aufgabe: den Stromverbrauch der aktuellen Stunde vorhersagen. Bekannt sind
nur der Zeitstempel und der Verbrauch der Vorstunde. Die Daten sind künstlich.

Aufruf im Wurzelverzeichnis des Repositorys:
    .venv/bin/python experiments/zeitreihen/erster_operator.py          # simuliertes Sprachmodell
    .venv/bin/python experiments/zeitreihen/erster_operator.py --echt   # Academic Cloud

Die Variante --echt braucht ACADEMIC_CLOUD_API_KEY in der Datei .env.
"""

import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import skrub
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

import sempipes
import sempipes.llm.llm as llm_modul

ANZAHL_STUNDEN = 24 * 120
TEST_STUNDEN = 24 * 20
OPERATOR_NAME = "zeit_merkmale"

AUFTRAG = (
    "This is a time series REGRESSION task: predict the electricity demand of the current hour. "
    "Rows are hourly and sorted by 'zeit'. 'verbrauch_vorstunde' is the demand one hour earlier. "
    "Create calendar, lag and rolling window features. Use only the current and earlier rows, never later rows."
)

# So könnte die Antwort eines Sprachmodells aussehen
SIMULIERTE_ANTWORT = """```python
def _sem_gen_features(df):
    df["stunde"] = df["zeit"].dt.hour
    df["ist_wochenende"] = (df["zeit"].dt.dayofweek >= 5).astype(int)
    df["verbrauch_vortag"] = df["verbrauch_vorstunde"].shift(23)
    df["mittel_24h"] = df["verbrauch_vorstunde"].rolling(24).mean()
    return df
```"""


def erzeuge_zeitreihe() -> pd.DataFrame:
    """Künstlicher Verbrauch mit Tagesgang, Wochenende und Rauschen."""
    zufall = np.random.default_rng(42)
    zeit = pd.Series(pd.date_range("2025-01-01", periods=ANZAHL_STUNDEN, freq="h"))
    tagesgang = 200 * np.sin(2 * np.pi * (zeit.dt.hour - 8) / 24)
    wochenende = -150 * (zeit.dt.dayofweek >= 5)
    verbrauch = 1000 + tagesgang + wochenende + zufall.normal(0, 30, ANZAHL_STUNDEN)
    daten = pd.DataFrame({"zeit": zeit, "verbrauch_vorstunde": verbrauch.shift(1), "verbrauch": verbrauch})
    return daten.dropna().reset_index(drop=True)


def simuliere_sprachmodell() -> None:
    """Ersetzt den LLM-Aufruf durch eine feste Antwort. Der übrige Ablauf bleibt echt."""

    def antworte(messages, **_):  # pylint: disable=unused-argument
        return SimpleNamespace(choices=[SimpleNamespace(message={"content": SIMULIERTE_ANTWORT})], usage=None)

    llm_modul.completion = antworte


def nutze_academic_cloud() -> None:
    """Stellt die Academic Cloud als Sprachmodell ein."""
    sempipes.update_config(
        llm_for_code_generation=sempipes.academiccloud_llm("qwen3-coder-next", temperature=0.0, num_retries=5)
    )


def baue_pipeline(training: pd.DataFrame, mit_operator: bool) -> skrub.DataOp:
    """skrub-Pipeline, wahlweise mit semantischem Operator vor dem Modell."""
    daten = skrub.var("daten", training)
    merkmale = daten.drop(columns="verbrauch").skb.mark_as_X()
    zielwert = daten["verbrauch"].skb.mark_as_y()
    if mit_operator:
        merkmale = merkmale.sem_gen_features(nl_prompt=AUFTRAG, name=OPERATOR_NAME, how_many=5)
    # Zeitstempel entfernen, damit nur Zahlen ins Modell gehen
    zahlen = merkmale.drop(columns="zeit")
    return zahlen.skb.apply(HistGradientBoostingRegressor(random_state=42), y=zielwert)


def berechne_fehler(training: pd.DataFrame, test: pd.DataFrame, mit_operator: bool) -> float:
    """Trainiert die Pipeline und liefert den mittleren absoluten Fehler im Testzeitraum."""
    pipeline = baue_pipeline(training, mit_operator)
    umgebung = pipeline.skb.get_data()
    lerner = pipeline.skb.make_learner()
    lerner.fit({**umgebung, "daten": training})
    if mit_operator:
        zeige_operator(lerner, test)
    return mean_absolute_error(test["verbrauch"], lerner.predict({**umgebung, "daten": test}))


def zeige_operator(lerner, test: pd.DataFrame) -> None:
    """Gibt den erzeugten Code und die Lücken am Beginn des Testzeitraums aus."""
    operator = lerner.find_fitted_estimator(OPERATOR_NAME)
    print("\n--- Vom Operator erzeugter Code ---")
    print(operator.generated_code_)
    luecken = operator.transform(test.drop(columns="verbrauch")).isna().sum()
    print("\n--- Fehlende Werte im Testzeitraum ---")
    print(luecken.to_string())


def main() -> None:
    """Vergleicht die Vorhersage ohne und mit semantischem Operator."""
    parser = argparse.ArgumentParser(description="Semantischer Operator auf einer Zeitreihe")
    parser.add_argument("--echt", action="store_true", help="Academic Cloud statt Simulation verwenden")
    if parser.parse_args().echt:
        nutze_academic_cloud()
    else:
        simuliere_sprachmodell()

    daten = erzeuge_zeitreihe()
    training, test = daten.iloc[:-TEST_STUNDEN], daten.iloc[-TEST_STUNDEN:].reset_index(drop=True)

    fehler_ohne = berechne_fehler(training, test, mit_operator=False)
    fehler_mit = berechne_fehler(training, test, mit_operator=True)
    print("\n--- Mittlerer absoluter Fehler ---")
    print(f"ohne Operator: {fehler_ohne:6.1f}")
    print(f"mit Operator:  {fehler_mit:6.1f}")


if __name__ == "__main__":
    main()
