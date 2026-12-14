"""Étapes E1 à E4 : robustesse d'un détecteur face à des exemples perturbés (labo, données synthétiques).

Menace (E1) : un attaquant « low-and-slow » peut ralentir son activité et ajouter du trafic
parasite : il modifie les 7 variables des flux d'attaque, dans la limite d'un budget `eps`
(fraction de l'étendue de chaque variable). Il interroge le modèle (boîte noire) mais ne
modifie pas les flux normaux. Aucun système réel n'est touché : tout se passe sur un jeu de
test local.

Contraintes de validité (E3) : valeurs entières arrondies, bornes de domaine, cohérence
octets/paquets (au moins 40 octets par paquet), syn_rate entre 0 et 1.

Mesure (E4) : rappel, faux négatifs, F1 avant / après perturbation.
Défense de référence (aide à la Blue Team, E5) : entraînement adversarial.
Pour utiliser ART à la place (E6) : voir README, section « Pour aller plus loin ».
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import FEATURES, INT_FEATURES, RESULTS, load_batch, metrics, to_markdown


def feature_ranges(train: pd.DataFrame) -> pd.Series:
    """Étendue par variable (percentiles 1 à 99) : sert à fixer le budget de perturbation."""
    return train[FEATURES].quantile(0.99) - train[FEATURES].quantile(0.01)


def make_valid(X: np.ndarray) -> np.ndarray:
    """Remet les échantillons perturbés dans le domaine valide (E3)."""
    X = X.copy()
    idx = {f: i for i, f in enumerate(FEATURES)}
    X[..., idx["duration"]] = np.maximum(X[..., idx["duration"]], 0.01)
    X[..., idx["syn_rate"]] = np.clip(X[..., idx["syn_rate"]], 0.0, 1.0)
    for f in INT_FEATURES:
        X[..., idx[f]] = np.rint(X[..., idx[f]])
    X[..., idx["packets"]] = np.maximum(X[..., idx["packets"]], 1)
    X[..., idx["distinct_ports"]] = np.maximum(X[..., idx["distinct_ports"]], 1)
    X[..., idx["failed_logins"]] = np.maximum(X[..., idx["failed_logins"]], 0)
    X[..., idx["dst_bytes"]] = np.maximum(X[..., idx["dst_bytes"]], 0)
    X[..., idx["src_bytes"]] = np.maximum(X[..., idx["src_bytes"]], 40 * X[..., idx["packets"]])
    return X


def perturb(model, X_att: np.ndarray, ranges: np.ndarray, eps: float, trials: int, rng) -> np.ndarray:
    """Recherche aléatoire en boîte noire : garde, pour chaque flux, la variante la moins détectée."""
    if eps == 0:
        return X_att
    m, d = X_att.shape
    noise = rng.uniform(-1, 1, size=(m, trials, d)) * eps * ranges
    candidates = make_valid(X_att[:, None, :] + noise)
    candidates = np.concatenate([X_att[:, None, :], candidates], axis=1)  # on garde l'original en option
    flat = pd.DataFrame(candidates.reshape(-1, d), columns=FEATURES)
    p_attack = model.predict_proba(flat)[:, 1].reshape(m, trials + 1)
    best = p_attack.argmin(axis=1)
    return candidates[np.arange(m), best]


def evaluate(model, test: pd.DataFrame, eps: float, trials: int, ranges, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    X = test[FEATURES].to_numpy(dtype=float)
    y = test["label"].to_numpy()
    X_eval = X.copy()
    att = y == 1
    X_eval[att] = perturb(model, X[att], ranges, eps, trials, rng)
    pred = model.predict(pd.DataFrame(X_eval, columns=FEATURES))
    return metrics(y, pred)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=40, help="variantes testées par flux d'attaque")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--defense-eps", type=float, default=0.3, help="budget utilisé pour l'entraînement adversarial")
    args = p.parse_args()

    train = load_batch("flows_batch1.csv")
    test = load_batch("flows_batch2.csv")
    ranges = feature_ranges(train).to_numpy()
    eps_list = [0.0, 0.1, 0.2, 0.3, 0.5]

    model = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
    model.fit(train[FEATURES], train["label"])

    rows = []
    for eps in eps_list:
        rows.append({"situation": "Sans défense", "eps": eps, **evaluate(model, test, eps, args.trials, ranges, args.seed)})

    # Défense de référence : entraînement adversarial (à adapter / améliorer avec la Blue Team)
    rng = np.random.default_rng(args.seed + 1)
    Xtr = train[FEATURES].to_numpy(dtype=float)
    ytr = train["label"].to_numpy()
    att = ytr == 1
    X_adv = perturb(model, Xtr[att], ranges, args.defense_eps, args.trials, rng)
    X_aug = np.vstack([Xtr, X_adv])
    y_aug = np.concatenate([ytr, np.ones(len(X_adv), dtype=int)])
    robust = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
    robust.fit(pd.DataFrame(X_aug, columns=FEATURES), y_aug)
    for eps in eps_list:
        rows.append({"situation": "Entraînement adversarial", "eps": eps, **evaluate(robust, test, eps, args.trials, ranges, args.seed)})

    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "e4_avant_apres.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, grp in table.groupby("situation"):
        ax.plot(grp["eps"], grp["rappel"], marker="o", label=name)
    ax.set_xlabel("Budget de perturbation eps (fraction de l'étendue des variables)")
    ax.set_ylabel("Rappel des attaques")
    ax.set_ylim(0, 1.05)
    ax.set_title("Rappel du détecteur sous perturbation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "e4_rappel_vs_eps.png", dpi=150)

    print("Résultats E4 (lot 2, attaques perturbées, flux normaux inchangés) :\n")
    print(to_markdown(table))
    print(f"\nTableau et courbe enregistrés dans {RESULTS}")


if __name__ == "__main__":
    main()
