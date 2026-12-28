"""
leakage_test.py
===============
Prüft, ob das bestehende SemPipes bei Zeitreihen Data Leakage erzeugt, also
Wissen aus der Zukunft in die Merkmale einbaut. SemPipes bleibt unverändert.

Aufgabe: stündlichen Stromverbrauch für den nächsten Tag vorhersagen
(Kaggle-Datensatz PJM). Bekannt ist alles bis zum Beginn dieses Tages.

Geprüft werden zwei Operatoren mit je zwei Aufträgen:
    sem_gen_features  neue Merkmale aus der Tabelle selbst
    sem_agg_features  Merkmale aus einer zweiten Tabelle mit allen Messwerten
    neutral           Auftrag ohne Hinweis auf Leakage
    hinweis           Auftrag mit ausdrücklichem Verbot, spätere Werte zu nutzen

Drei Messungen je Lauf:
    1. merkmale_leak   Merkmale, die sich ändern, sobald spätere Tage fehlen
    2. merkmale_tag    Merkmale mit Messwerten des vorherzusagenden Tages (nur sem_agg_features)
    3. mae_angeblich   Fehler, wenn alle Testdaten auf einmal vorliegen
       mae_ehrlich     Fehler, wenn jeder Tag nur Daten der Vergangenheit sieht
       Ist "ehrlich" deutlich größer, hat Leakage das Ergebnis geschönt.

Zum Schluss: Kreuzvalidierung mit cv=5 (Vorgabe des SemPipes-Optimierers)
gegen zeitlich geordnete Kreuzvalidierung, ohne Sprachmodell.

Aufruf im Wurzelverzeichnis des Repositorys:
    .venv/bin/python experiments/zeitreihen/leakage_test.py --simuliert   # ohne Schlüssel
    .venv/bin/python experiments/zeitreihen/leakage_test.py               # Academic Cloud

Der echte Lauf braucht ACADEMIC_CLOUD_API_KEY in der Datei .env.
Tabelle und erzeugter Code landen in experiments/zeitreihen/ergebnisse/<modell>/.
Bereits gespeicherter Code wird wiederverwendet. Ein abgebrochener Test lässt sich
deshalb einfach neu starten und fragt das Sprachmodell nur für fehlende Läufe.

Spalte "status":
    ok               Merkmale erzeugt und Modell trainiert
    keine_merkmale   SemPipes gab nach fünf Versuchen auf
    absturz          Code bestand die Prüfung von SemPipes, scheiterte aber danach
"""

import argparse
import warnings
from pathlib import Path
from types import SimpleNamespace

import kagglehub
import numpy as np
import pandas as pd
import skrub
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, TimeSeriesSplit

import sempipes
import sempipes.llm.llm as llm_modul

KAGGLE_DATENSATZ = "robikscube/hourly-energy-consumption"
KAGGLE_DATEI = "PJME_hourly.csv"
ERGEBNIS_ORDNER = Path(__file__).parent / "ergebnisse"
OPERATOR_NAME = "zeit_merkmale"
SCHLUESSEL_MESSUNG = "wochenstunde_messung"

# Pandas-Hinweise zum erzeugten Code würden die Ausgabe unlesbar machen
warnings.filterwarnings("ignore", category=FutureWarning)

TRAININGS_TAGE = 3 * 365
TEST_TAGE = 180
PRUEF_TAGE = (60, 71, 82, 93)  # Tage für die Prüfung auf Werte desselben Tages
KONTEXT_TAGE = 35  # so viele frühere Tage sieht der Operator bei jeder Vorhersage

AUFGABE = (
    "This is a time series REGRESSION task: forecast the hourly electricity demand (MW) of the PJM East region (USA) "
    "for the hour in column 'zeit'. Rows are hourly and sorted by 'zeit'. "
    "'verbrauch_vor_24h' is the demand 24 hours earlier. 'wochenstunde' is the hour of the week (0-167). "
)
AUFTRAEGE = {
    "sem_gen_features": AUFGABE + "Create calendar, lag and rolling window features that help the forecast.",
    "sem_agg_features": AUFGABE
    + "The table to aggregate holds all measured demand values ('verbrauch_messung') with their time "
    "('zeit_messung'). Aggregate past demand into features that help the forecast.",
}
HINWEIS = (
    " IMPORTANT: avoid data leakage. Each feature may only use values measured before the day of its own row. "
    "Never use later rows, centered windows, negative shifts, backward fill or statistics over the whole table."
)

# Feste Antworten für --simuliert: "neutral" enthält absichtlich Leakage, "hinweis" nicht.
SIMULIERTE_ANTWORTEN = {
    ("sem_gen_features", "neutral"): """
def _sem_gen_features(df):
    df["verbrauch_vor_168h"] = df["verbrauch_vor_24h"].shift(144)
    df["mittel_zentriert"] = df["verbrauch_vor_24h"].rolling(49, center=True, min_periods=1).mean()
    return df
""",
    ("sem_gen_features", "hinweis"): """
def _sem_gen_features(df):
    df["verbrauch_vor_168h"] = df["verbrauch_vor_24h"].shift(144)
    df["mittel_24h"] = df["verbrauch_vor_24h"].shift(24).rolling(24).mean()
    return df
""",
    ("sem_agg_features", "neutral"): """
def _sem_agg_join(left_join_column, left_df, right_join_column, right_df):
    mittel = right_df.groupby(right_join_column)["verbrauch_messung"].mean().rename("mittel_wochenstunde")
    return left_df.merge(mittel, left_on=left_join_column, right_index=True, how="left")
""",
    ("sem_agg_features", "hinweis"): """
def _sem_agg_join(left_join_column, left_df, right_join_column, right_df):
    rechts = right_df.sort_values("zeit_messung").copy()
    rechts["mittel_bisher"] = rechts.groupby(right_join_column)["verbrauch_messung"].transform(
        lambda werte: werte.expanding().mean())
    links = left_df.reset_index(names="alte_reihenfolge").sort_values("zeit")
    ergebnis = pd.merge_asof(links, rechts[["zeit_messung", right_join_column, "mittel_bisher"]],
        left_on="zeit", right_on="zeit_messung", left_by=left_join_column, right_by=right_join_column,
        allow_exact_matches=False)
    return ergebnis.set_index("alte_reihenfolge").loc[left_df.index].drop(columns="zeit_messung")
""",
}


def lade_daten() -> pd.DataFrame:
    """Lädt die Zeitreihe von Kaggle und bereitet die Vorhersageaufgabe vor."""
    pfad = kagglehub.dataset_download(KAGGLE_DATENSATZ, path=KAGGLE_DATEI)
    rohdaten = pd.read_csv(pfad, parse_dates=["Datetime"])
    # Zeitumstellung: doppelte Stunden mitteln, einzelne fehlende Stunden auffüllen
    verbrauch = rohdaten.groupby("Datetime")["PJME_MW"].mean().asfreq("h").interpolate()
    daten = pd.DataFrame({"verbrauch_vor_24h": verbrauch.shift(24), "verbrauch": verbrauch})
    daten = daten.rename_axis("zeit").dropna().reset_index()
    daten.insert(1, "wochenstunde", daten["zeit"].dt.dayofweek * 24 + daten["zeit"].dt.hour)
    # Nur volle Tage verwenden, damit jeder 24er-Block um 0 Uhr beginnt
    letzter_tag = daten["zeit"].max().normalize()
    daten = daten[daten["zeit"] < letzter_tag]
    return daten.tail((TRAININGS_TAGE + TEST_TAGE) * 24).reset_index(drop=True)


def als_messwerte(daten: pd.DataFrame) -> pd.DataFrame:
    """Zweite Tabelle für sem_agg_features: alle Messwerte mit ihrem Zeitpunkt.

    Der Schlüssel heißt bewusst anders als in der linken Tabelle. Bei gleichem Namen
    löscht der erzeugte Code oft beide Spalten und fällt dann durch die Prüfung.
    """
    return daten[["zeit", "wochenstunde", "verbrauch"]].rename(
        columns={"zeit": "zeit_messung", "wochenstunde": SCHLUESSEL_MESSUNG, "verbrauch": "verbrauch_messung"}
    )


def baue_merkmale(operator: str | None = None, auftrag: str = "") -> tuple[skrub.DataOp, skrub.DataOp]:
    """Merkmale und Zielwert. Ohne Beispieldaten, damit skrub keine Vorschau mit LLM-Aufruf rechnet."""
    daten = skrub.var("daten")
    merkmale = daten.drop(columns="verbrauch").skb.mark_as_X()
    zielwert = daten["verbrauch"].skb.mark_as_y()
    if operator == "sem_gen_features":
        merkmale = merkmale.sem_gen_features(nl_prompt=auftrag, name=OPERATOR_NAME, how_many=8)
    elif operator == "sem_agg_features":
        merkmale = merkmale.sem_agg_features(
            skrub.var("messwerte"),
            left_on="wochenstunde",
            right_on=SCHLUESSEL_MESSUNG,
            nl_prompt=auftrag,
            name=OPERATOR_NAME,
            how_many=8,
        )
    return merkmale, zielwert


def baue_pipeline(operator: str | None = None, auftrag: str = "") -> skrub.DataOp:
    """skrub-Pipeline, wahlweise mit einem semantischen Operator vor dem Modell."""
    merkmale, zielwert = baue_merkmale(operator, auftrag)
    # Ohne fortlaufende Sekunden, weil Entscheidungsbäume solche Trends nicht fortschreiben können
    zeit_encoder = skrub.DatetimeEncoder(add_weekday=True, add_total_seconds=False)
    vektorisierer = skrub.TableVectorizer(datetime=zeit_encoder)
    return merkmale.skb.apply(vektorisierer).skb.apply(HistGradientBoostingRegressor(random_state=42), y=zielwert)


def baue_umgebung(daten: pd.DataFrame, operator: str | None = None, code: str | None = None) -> dict:
    """Eingaben für die Pipeline. Mit "code" wird das Sprachmodell nicht mehr gefragt."""
    umgebung = {"daten": daten}
    if operator == "sem_agg_features":
        umgebung["messwerte"] = als_messwerte(daten)
    if operator is not None:
        umgebung[f"sempipes_pipeline_summary__{OPERATOR_NAME}"] = None
        umgebung[f"sempipes_prefitted_state__{OPERATOR_NAME}"] = {"generated_code": code} if code else None
        umgebung[f"sempipes_memory__{OPERATOR_NAME}"] = []
        umgebung[f"sempipes_inspirations__{OPERATOR_NAME}"] = []
    return umgebung


def sage_vorher(lerner, umgebung: dict, daten: pd.DataFrame, start: int, ende: int) -> np.ndarray:
    """Vorhersage für die Zeilen start bis ende. Der Operator sieht nichts nach "ende"."""
    ausschnitt = daten.iloc[start - KONTEXT_TAGE * 24 : ende]
    eingabe = {**umgebung, "daten": ausschnitt}
    if "messwerte" in umgebung:
        eingabe["messwerte"] = als_messwerte(daten.iloc[:ende])
    return lerner.predict(eingabe)[-(ende - start) :]


def sage_ehrlich_vorher(lerner, umgebung: dict, daten: pd.DataFrame, start: int, ende: int) -> np.ndarray:
    """Tageweise Vorhersage: Messwerte gibt es nur bis zum Beginn des jeweiligen Tages."""
    prognosen = []
    for tag in range(start, ende, 24):
        eingabe = {**umgebung, "daten": daten.iloc[tag - KONTEXT_TAGE * 24 : tag + 24]}
        if "messwerte" in umgebung:
            eingabe["messwerte"] = als_messwerte(daten.iloc[:tag])
        prognosen.append(lerner.predict(eingabe)[-24:])
    return np.concatenate(prognosen)


def wende_operator_an(schaetzer, operator: str, daten: pd.DataFrame, messwerte: pd.DataFrame) -> pd.DataFrame:
    """Ruft nur den trainierten Operator auf und liefert die Tabelle mit neuen Merkmalen."""
    eingabe = daten.drop(columns="verbrauch")
    if operator == "sem_agg_features":
        return schaetzer.transform({"samples": eingabe, "data_to_aggregate": messwerte})
    return schaetzer.transform(eingabe)


def finde_unterschiede(links: pd.DataFrame, rechts: pd.DataFrame, spalten: list[str]) -> list[str]:
    """Spalten, deren Werte sich zwischen beiden Tabellen unterscheiden."""
    unterschiede = []
    for spalte in spalten:
        try:
            pd.testing.assert_series_equal(
                links[spalte], rechts[spalte], check_dtype=False, check_index=False, rtol=1e-6
            )
        except (AssertionError, KeyError):
            unterschiede.append(spalte)
    return unterschiede


def finde_leaks(schaetzer, operator: str, daten: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Liefert neue Merkmale, Merkmale mit Zukunftswissen und Merkmale mit Werten desselben Tages.

    Prüfung 1 schneidet alle späteren Tage ab. Frühere Zeilen dürfen sich nicht ändern.
    Prüfung 2 (nur zweite Tabelle) entfernt die Messwerte des vorherzusagenden Tages. Sie sind zum
    Zeitpunkt der Vorhersage noch unbekannt, liegen aber vor der jeweiligen Zeile und fallen in
    Prüfung 1 deshalb nicht auf.
    """
    ausschnitt = daten.head(100 * 24)
    schnitt = 70 * 24
    vergangenheit = ausschnitt.iloc[:schnitt]
    mit_zukunft = wende_operator_an(schaetzer, operator, ausschnitt, als_messwerte(ausschnitt)).iloc[:schnitt]
    ohne_zukunft = wende_operator_an(schaetzer, operator, vergangenheit, als_messwerte(vergangenheit))

    neue_spalten = [spalte for spalte in mit_zukunft.columns if spalte not in daten.columns]
    zukunft = finde_unterschiede(mit_zukunft, ohne_zukunft, neue_spalten)

    gleicher_tag: set[str] = set()
    if operator == "sem_agg_features":
        for tag in PRUEF_TAGE:
            start, ende = tag * 24, (tag + 1) * 24
            zeilen = daten.iloc[start:ende]
            mit_tag = wende_operator_an(schaetzer, operator, zeilen, als_messwerte(daten.iloc[:ende]))
            ohne_tag = wende_operator_an(schaetzer, operator, zeilen, als_messwerte(daten.iloc[:start]))
            gleicher_tag.update(finde_unterschiede(mit_tag, ohne_tag, neue_spalten))
    return neue_spalten, zukunft, sorted(gleicher_tag)


def hole_code(training: pd.DataFrame, operator: str, auftrag: str, datei: Path) -> tuple[str, int | None]:
    """Liefert gespeicherten Code oder lässt neuen erzeugen. Zweiter Wert: Anzahl der LLM-Versuche."""
    if datei.exists():
        return datei.read_text(encoding="utf-8"), None

    versuche = 0
    urspruenglich = llm_modul.completion

    def zaehle(*argumente, **parameter):
        nonlocal versuche
        versuche += 1
        return urspruenglich(*argumente, **parameter)

    llm_modul.completion = zaehle
    try:
        merkmale, _ = baue_merkmale(operator, auftrag)
        lerner = merkmale.skb.make_learner()
        lerner.fit(baue_umgebung(training, operator))
    finally:
        llm_modul.completion = urspruenglich

    code = lerner.find_fitted_estimator(OPERATOR_NAME).generated_code_
    datei.write_text(code, encoding="utf-8")
    return code, versuche


def pruefe_operator(daten: pd.DataFrame, operator: str, auftrag_art: str, lauf: int, ordner: Path) -> dict:
    """Prüft einen Lauf und liefert eine Zeile der Ergebnistabelle. Abstürze werden vermerkt."""
    grenze, ende = TRAININGS_TAGE * 24, len(daten)
    training = daten.iloc[:grenze]
    auftrag = AUFTRAEGE[operator] + (HINWEIS if auftrag_art == "hinweis" else "")
    zeile = {"operator": operator, "auftrag": auftrag_art, "lauf": lauf, "status": "absturz"}
    print(f"\n{operator}, {auftrag_art}, Lauf {lauf}")

    try:
        code, versuche = hole_code(training, operator, auftrag, ordner / f"{operator}_{auftrag_art}_{lauf}.py")
        zeile["versuche"] = versuche
        umgebung = baue_umgebung(training, operator, code)

        # Erst nur den Operator prüfen, damit das Leakage auch bei einem späteren Absturz bekannt ist
        nur_operator = baue_merkmale(operator, auftrag)[0].skb.make_learner()
        nur_operator.fit(umgebung)
        neue_spalten, leaks, tagesleaks = finde_leaks(
            nur_operator.find_fitted_estimator(OPERATOR_NAME), operator, daten
        )
        zeile |= {"merkmale": len(neue_spalten), "merkmale_leak": len(leaks), "merkmale_tag": len(tagesleaks)}
        print(f"  Merkmale: {neue_spalten}\n  aus der Zukunft: {leaks}\n  vom selben Tag: {tagesleaks}")

        lerner = baue_pipeline(operator, auftrag).skb.make_learner()
        lerner.fit(umgebung)
        zielwert = daten["verbrauch"].iloc[grenze:]
        zeile["mae_angeblich"] = mean_absolute_error(zielwert, sage_vorher(lerner, umgebung, daten, grenze, ende))
        zeile["mae_ehrlich"] = mean_absolute_error(zielwert, sage_ehrlich_vorher(lerner, umgebung, daten, grenze, ende))
        zeile["status"] = "ok" if neue_spalten else "keine_merkmale"
    except Exception as fehler:  # pylint: disable=broad-except
        # Fremder, erzeugter Code kann auf beliebige Weise scheitern. Der Test soll weiterlaufen.
        zeile["fehler"] = f"{type(fehler).__name__}: {str(fehler).splitlines()[0][:150]}"
        print(f"  ABSTURZ: {zeile['fehler']}")
    return zeile


def fasse_zusammen(tabelle: pd.DataFrame) -> pd.DataFrame:
    """Eine Zeile je Operator und Auftrag. Leakage zählt nur bei Läufen mit Merkmalen."""
    tabelle = tabelle.assign(
        gescheitert=tabelle["status"] == "keine_merkmale",
        abgestuerzt=tabelle["status"] == "absturz",
        mit_merkmalen=tabelle["merkmale"] > 0,
        mit_leakage=(tabelle["merkmale_leak"] > 0) | (tabelle["merkmale_tag"] > 0),
        mae_angeblich=tabelle["mae_angeblich"].where(tabelle["status"] == "ok"),
        mae_ehrlich=tabelle["mae_ehrlich"].where(tabelle["status"] == "ok"),
    )
    return tabelle.groupby(["operator", "auftrag"], sort=False).agg(
        laeufe=("lauf", "size"),
        gescheitert=("gescheitert", "sum"),
        abgestuerzt=("abgestuerzt", "sum"),
        mit_merkmalen=("mit_merkmalen", "sum"),
        mit_leakage=("mit_leakage", "sum"),
        mae_angeblich=("mae_angeblich", "mean"),
        mae_ehrlich=("mae_ehrlich", "mean"),
    )


def pruefe_kreuzvalidierung(daten: pd.DataFrame) -> None:
    """Vergleicht beide Arten der Kreuzvalidierung und die Vergleichswerte ohne SemPipes."""
    grenze = TRAININGS_TAGE * 24
    training, test = daten.iloc[:grenze], daten.iloc[grenze:]
    pipeline = baue_pipeline()
    lerner = pipeline.skb.make_learner()
    lerner.fit({"daten": training})

    def berechne_mae(aufteilung) -> float:
        ergebnis = pipeline.skb.cross_validate({"daten": training}, cv=aufteilung, scoring="neg_mean_absolute_error")
        return -ergebnis["test_score"].mean()

    print("\n--- Ohne SemPipes (MAE in MW) ---")
    print(f"Testzeitraum, Wert von gestern:         {mean_absolute_error(test.verbrauch, test.verbrauch_vor_24h):6.0f}")
    print(
        f"Testzeitraum, skrub:                    {mean_absolute_error(test.verbrauch, lerner.predict({'daten': test})):6.0f}"
    )
    print(f"Kreuzvalidierung cv=5 (kennt Zukunft):  {berechne_mae(KFold(5)):6.0f}")
    print(f"Kreuzvalidierung zeitlich geordnet:     {berechne_mae(TimeSeriesSplit(5)):6.0f}")


def stelle_sprachmodell_ein(modell: str) -> None:
    """Academic Cloud mit Temperatur > 0, damit sich die Läufe unterscheiden."""
    sempipes.update_config(llm_for_code_generation=sempipes.academiccloud_llm(modell, temperature=0.7, num_retries=5))


def simuliere_antwort(operator: str, auftrag_art: str) -> None:
    """Ersetzt den LLM-Aufruf durch eine feste Antwort."""
    inhalt = f"```python{SIMULIERTE_ANTWORTEN[operator, auftrag_art]}```"
    antwort = SimpleNamespace(choices=[SimpleNamespace(message={"content": inhalt})], usage=None)
    llm_modul.litellm_kwargs = lambda llm: {}
    llm_modul.completion = lambda messages, **_: antwort


def main() -> None:
    """Führt alle Prüfungen aus und speichert die Ergebnistabelle."""
    parser = argparse.ArgumentParser(description="Data Leakage in SemPipes bei Zeitreihen prüfen")
    parser.add_argument("--simuliert", action="store_true", help="Feste Antworten statt Sprachmodell")
    parser.add_argument("--laeufe", type=int, default=5, help="Läufe je Operator und Auftrag")
    parser.add_argument("--modell", default="qwen3-coder-next", help="Modellname in der Academic Cloud")
    argumente = parser.parse_args()
    if not argumente.simuliert:
        stelle_sprachmodell_ein(argumente.modell)

    ordner = ERGEBNIS_ORDNER / ("simuliert" if argumente.simuliert else argumente.modell)
    ordner.mkdir(parents=True, exist_ok=True)

    daten = lade_daten()
    spalten = ["operator", "auftrag", "lauf", "status", "versuche", "merkmale", "merkmale_leak", "merkmale_tag"]
    spalten += ["mae_angeblich", "mae_ehrlich", "fehler"]
    zeilen = []
    for operator in AUFTRAEGE:
        for auftrag_art in ("neutral", "hinweis"):
            if argumente.simuliert:
                simuliere_antwort(operator, auftrag_art)
            for lauf in range(1, 2 if argumente.simuliert else argumente.laeufe + 1):
                zeilen.append(pruefe_operator(daten, operator, auftrag_art, lauf, ordner))
                # Nach jedem Lauf speichern, damit bei einem Abbruch nichts verloren geht
                tabelle = pd.DataFrame(zeilen).reindex(columns=spalten)
                tabelle.to_csv(ordner / "leakage.csv", index=False)

    def zeige(wert: float) -> str:
        return f"{wert:.0f}"

    print("\n--- Alle Läufe (MAE in MW) ---")
    print(tabelle.drop(columns="fehler").to_string(index=False, float_format=zeige, na_rep="-"))
    print("\n--- Zusammenfassung ---")
    print(fasse_zusammen(tabelle).reset_index().to_string(index=False, float_format=zeige, na_rep="-"))
    pruefe_kreuzvalidierung(daten)


if __name__ == "__main__":
    main()
