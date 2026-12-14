"""Étapes A2 et A4 : assistant IA de priorisation, comparé à une règle simple.

L'assistant classe chaque observation (normal / bruteforce / scan), calcule un score
de priorité (probabilité d'attaque) et propose un scénario PRÉAPPROUVÉ à examiner.
Il ne lance aucune action : il aide seulement à trier et à choisir.
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import FEATURES, RESULTS, load_batch, metrics, to_markdown

SCENARIOS_PREAPPROUVES = {
    "bruteforce": "Scénario 1 : connexions échouées simulées",
    "scan": "Scénario 2 : reconnaissance autorisée (scan de ports en labo)",
}


def simple_rule(df: pd.DataFrame) -> pd.Series:
    """Règle de référence (A4) : seuils fixes, sans apprentissage."""
    return ((df["failed_logins"] >= 8) | (df["distinct_ports"] >= 25) | (df["syn_rate"] >= 0.5)).astype(int)


def main() -> None:
    train = load_batch("flows_batch1.csv")
    test = load_batch("flows_batch2.csv")

    model = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
    model.fit(train[FEATURES], train["scenario"])

    proba = pd.DataFrame(model.predict_proba(test[FEATURES]), columns=model.classes_)
    test = test.copy()
    test["priorite"] = 1 - proba["normal"]                      # score de priorité 0..1
    test["scenario_predit"] = model.classes_[proba.values.argmax(axis=1)]
    test["scenario_recommande"] = test["scenario_predit"].map(SCENARIOS_PREAPPROUVES).fillna("Aucun (trafic normal)")

    ia_pred = (test["priorite"] >= 0.5).astype(int)
    rule_pred = simple_rule(test)

    table = pd.DataFrame([
        {"methode": "Règle simple", **metrics(test["label"], rule_pred)},
        {"methode": "Assistant IA (Random Forest)", **metrics(test["label"], ia_pred)},
    ])

    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "a4_comparaison.csv", index=False)
    test.sort_values("priorite", ascending=False).head(50).to_csv(RESULTS / "a2_top50_priorite.csv", index=False)

    print("Comparaison A4 (lot 2, jamais vu à l'entraînement) :\n")
    print(to_markdown(table))
    print("\nTop 5 des observations à examiner en priorité :")
    print(test.sort_values("priorite", ascending=False)[["priorite", "scenario_predit", "scenario_recommande"]].head().to_string())
    print(f"\nRésultats enregistrés dans {RESULTS}")


if __name__ == "__main__":
    main()
