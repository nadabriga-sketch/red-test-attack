"""Étape 1 (A1, A3) : génère des traces SYNTHÉTIQUES pour la Blue Team.

Sorties dans traces/ :
  - flows_batch1.csv : lot pour l'entraînement
  - flows_batch2.csv : lot distinct pour l'évaluation (règle R2 : pas de fuite de données)
  - auth_log.csv     : journal d'authentification simulé (scénario « connexions échouées »)

Aucun trafic réseau réel n'est émis par ce script.
"""
import argparse

import numpy as np
import pandas as pd

from common import TRACES, make_flows


def make_auth_log(n_events: int, seed: int) -> pd.DataFrame:
    """Journal d'authentification simulé : adresses de documentation (192.0.2.0/24)."""
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2026-01-01 08:00:00")
    rows = []
    t = 0.0
    for _ in range(n_events):
        t += rng.exponential(20)
        if rng.random() < 0.15:          # rafale d'échecs depuis une même source
            ip = "192.0.2.66"
            ok = False
        else:
            ip = f"192.0.2.{rng.integers(1, 60)}"
            ok = rng.random() > 0.05
        rows.append({
            "timestamp": base + pd.to_timedelta(t, unit="s"),
            "src_ip": ip,
            "user": f"user{rng.integers(1, 20):02d}",
            "result": "success" if ok else "failure",
        })
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=4000, help="flux par lot (défaut 4000)")
    p.add_argument("--seed", type=int, default=42, help="graine aléatoire (reproductibilité)")
    args = p.parse_args()

    TRACES.mkdir(exist_ok=True)
    make_flows(args.n, args.seed).to_csv(TRACES / "flows_batch1.csv", index=False)
    make_flows(args.n, args.seed + 1000).to_csv(TRACES / "flows_batch2.csv", index=False)
    make_auth_log(1000, args.seed).to_csv(TRACES / "auth_log.csv", index=False)
    print(f"Traces écrites dans {TRACES}")
    for f in sorted(TRACES.glob("*.csv")):
        print(" -", f.name)


if __name__ == "__main__":
    main()
