"""Mini-exemple avec le SECOND framework (section 7.7 du cahier des charges).

Un petit MLP de classification (normal / attaque) sur les traces du laboratoire.
  - Si la Blue Team a fait son MLP avec TensorFlow  -> lancez avec --framework torch
  - Si la Blue Team a fait son MLP avec PyTorch      -> lancez avec --framework keras

Installez le framework choisi (voir requirements.txt).
"""
import argparse

import numpy as np
from sklearn.preprocessing import StandardScaler

from common import FEATURES, load_batch, metrics, to_markdown
import pandas as pd


def run_torch(Xtr, ytr, Xte, epochs):
    import torch
    from torch import nn

    torch.manual_seed(0)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
    with torch.no_grad():
        return (torch.sigmoid(model(torch.tensor(Xte, dtype=torch.float32))) > 0.5).numpy().ravel().astype(int)


def run_keras(Xtr, ytr, Xte, epochs):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(0)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(Xtr.shape[1],)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model.fit(Xtr, ytr, epochs=epochs, batch_size=64, verbose=0)
    return (model.predict(Xte, verbose=0).ravel() > 0.5).astype(int)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--framework", choices=["torch", "keras"], required=True)
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()

    train, test = load_batch("flows_batch1.csv"), load_batch("flows_batch2.csv")
    scaler = StandardScaler().fit(train[FEATURES])          # ajusté sur l'entraînement uniquement
    Xtr, Xte = scaler.transform(train[FEATURES]), scaler.transform(test[FEATURES])

    runner = run_torch if args.framework == "torch" else run_keras
    pred = runner(Xtr, train["label"].to_numpy(), Xte, args.epochs)
    table = pd.DataFrame([{"framework": args.framework, **metrics(test["label"], pred)}])
    print(to_markdown(table))


if __name__ == "__main__":
    main()
