"""Fonctions communes : données synthétiques de laboratoire et métriques.

Toutes les données sont SYNTHÉTIQUES : aucune capture réelle, aucune cible externe.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "traces"
RESULTS = ROOT / "results"

FEATURES = [
    "duration",        # durée du flux (s)
    "src_bytes",       # octets envoyés
    "dst_bytes",       # octets reçus
    "packets",         # nombre de paquets
    "failed_logins",   # échecs d'authentification dans la fenêtre
    "distinct_ports",  # ports distincts contactés dans la fenêtre
    "syn_rate",        # proportion de paquets SYN (0 à 1)
]
INT_FEATURES = ["src_bytes", "dst_bytes", "packets", "failed_logins", "distinct_ports"]


def make_flows(n: int, seed: int, attack_ratio: float = 0.2) -> pd.DataFrame:
    """Génère n flux synthétiques : normal, bruteforce (connexions échouées), scan."""
    rng = np.random.default_rng(seed)
    n_att = int(n * attack_ratio)
    n_norm = n - n_att
    n_bf = n_att // 2
    n_scan = n_att - n_bf

    def build(k, packets, src_mu, src_sd, src_lo, src_hi, dst_mu, dst_sd, dst_hi,
              duration, failed, ports, syn):
        return pd.DataFrame({
            "duration": duration,
            "src_bytes": (packets * rng.normal(src_mu, src_sd, k).clip(src_lo, src_hi)).astype(int),
            "dst_bytes": (packets * rng.normal(dst_mu, dst_sd, k).clip(0, dst_hi)).astype(int),
            "packets": packets,
            "failed_logins": failed,
            "distinct_ports": ports,
            "syn_rate": syn,
        })

    k = n_norm
    normal = build(k, rng.poisson(30, k) + 1, 300, 80, 60, 1400, 600, 200, 1400,
                   rng.gamma(2.0, 2.0, k), rng.poisson(0.2, k), rng.poisson(2, k) + 1,
                   rng.beta(1, 12, k))
    normal["scenario"] = "normal"

    # 30 % des attaques sont « discrètes » (signal plus faible) : elles rendent la
    # comparaison IA / règle simple plus réaliste.
    k = n_bf
    slow = rng.random(k) < 0.3
    brute = build(k, rng.poisson(60, k) + 10, 150, 40, 60, 800, 200, 60, 800,
                  rng.gamma(3.0, 3.0, k),
                  np.where(slow, rng.poisson(5, k) + 1, rng.poisson(12, k) + 3),
                  rng.integers(1, 3, k), rng.beta(2, 10, k))
    brute["scenario"] = "bruteforce"

    k = n_scan
    slow = rng.random(k) < 0.3
    scan = build(k, rng.poisson(15, k) + 5, 60, 10, 40, 120, 40, 15, 100,
                 rng.gamma(1.0, 1.0, k), np.zeros(k, dtype=int),
                 np.where(slow, rng.poisson(10, k) + 4, rng.poisson(40, k) + 10),
                 np.where(slow, rng.beta(3, 8, k), rng.beta(8, 3, k)))
    scan["scenario"] = "scan"

    df = pd.concat([normal, brute, scan], ignore_index=True)
    df["label"] = (df["scenario"] != "normal").astype(int)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_batch(name: str) -> pd.DataFrame:
    path = TRACES / name
    if not path.exists():
        raise SystemExit(f"Fichier introuvable : {path}\nLancez d'abord : python scripts/01_generate_traces.py")
    return pd.read_csv(path)


def metrics(y_true, y_pred) -> dict:
    """Précision, rappel, F1 et taux de faux négatifs (la classe 1 = attaque)."""
    rec = recall_score(y_true, y_pred, zero_division=0)
    return {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "rappel": round(rec, 3),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 3),
        "faux_negatifs": round(1 - rec, 3),
    }


def to_markdown(df: pd.DataFrame) -> str:
    """Tableau Markdown sans dépendance supplémentaire (à coller dans le rapport)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)
