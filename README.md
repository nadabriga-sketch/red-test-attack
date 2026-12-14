# AI-Powered Red Team & Blue Team — partie Red Team

Projet de fin de module « IA pour la cybersécurité » (EMSI).
Ce dépôt contient la partie du **binôme Red Team** : laboratoire, scénarios, assistant IA (module A) et robustesse adversariale (E1 à E4).

> **Règle d'or** : tout reste dans le laboratoire (conteneurs, données synthétiques). Aucune attaque sur Internet, sur l'infrastructure EMSI ou sur un tiers. Les réponses automatiques sont simulées.

## Équipe
| Binôme | Membres |
|---|---|
| Red Team | [Nom 1], [Nom 2] |
| Blue Team | [Nom 3], [Nom 4] |

## Contenu du dépôt
| Fichier / dossier | Rôle | Exigence |
|---|---|---|
| `config/scope.yaml` | Périmètre autorisé du laboratoire | Section 3 |
| `docker-compose.yml` | Cible volontairement vulnérable (DVWA), liaison locale uniquement | A1 |
| `scripts/01_generate_traces.py` | Génère les traces synthétiques (2 lots + journal d'authentification) | A1, A3 |
| `scripts/02_assistant_ia.py` | Assistant IA de priorisation, comparé à une règle simple | A2, A4 |
| `scripts/03_adversarial.py` | Perturbations valides, mesure avant/après, défense de référence | E1 à E4 |
| `scripts/04_second_framework.py` | Mini-MLP avec le second framework (PyTorch ou Keras) | 7.7 |
| `docs/` | Modèle de fiche scénario (annexe B), fiche de contributions, journal d'expériences | A3, L2 |
| `traces/`, `results/` | Données générées et résultats (créés par les scripts) | |

## Installation
Prérequis : Python 3.10 ou plus. Docker (facultatif, seulement pour la cible vulnérable).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # ne rien mettre de secret dedans
```

## Lancement
Tout d'un coup (hors second framework) :
```bash
bash run_all.sh
```

Ou étape par étape :
```bash
python scripts/01_generate_traces.py            # crée traces/*.csv
python scripts/02_assistant_ia.py               # crée results/a4_comparaison.csv
python scripts/03_adversarial.py                # crée results/e4_avant_apres.csv et .png
python scripts/04_second_framework.py --framework torch   # ou keras (voir ci-dessous)
```

Laboratoire (facultatif) :
```bash
docker compose up -d       # DVWA sur http://127.0.0.1:8080
docker compose down        # arrêt
```

## Résultats produits
| Fichier | Contenu |
|---|---|
| `results/a4_comparaison.csv` | Précision, rappel, F1 : règle simple contre assistant IA |
| `results/a2_top50_priorite.csv` | Les 50 observations les plus prioritaires avec scénario recommandé |
| `results/e4_avant_apres.csv` | Rappel, faux négatifs, F1 selon le budget de perturbation |
| `results/e4_rappel_vs_eps.png` | Courbe rappel contre budget (à mettre dans le rapport) |

## Reproductibilité
- Les graines aléatoires sont fixées (`--seed 42` par défaut).
- Le lot 1 sert à l'entraînement, le lot 2 (jamais vu) à l'évaluation (règle R2).
- Pour la Blue Team : remettre `traces/flows_batch1.csv` et `traces/flows_batch2.csv` (ou vos propres traces de laboratoire) avec les fiches scénario.

## Second framework (script 04)
Installez **un seul** des deux, selon le choix de la Blue Team pour son MLP principal :
- Blue en TensorFlow : `pip install torch` puis `--framework torch`
- Blue en PyTorch : `pip install tensorflow` puis `--framework keras`

## Pour aller plus loin
- Remplacer la recherche aléatoire du script 03 par ART (`adversarial-robustness-toolbox`) ou CleverHans, ou justifier l'expérience actuelle (module E6).
- Brancher le détecteur réel de la Blue Team à la place du Random Forest de substitution.
- Remplacer les données synthétiques par des traces de laboratoire ou un jeu public (UNSW-NB15, CIC-IDS2017).

## Limites
- Données synthétiques : les chiffres ne se transposent pas tels quels à un réseau réel.
- Le détecteur du script 03 est un modèle de substitution, à remplacer par celui de la Blue Team.
- Aucun outil d'attaque, d'exfiltration, de persistance ni de charge destructrice n'est inclus.

## Sources
[À compléter : documentation scikit-learn, ART, DVWA, articles consultés.]
