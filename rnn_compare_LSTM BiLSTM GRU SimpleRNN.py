#!/usr/bin/env python3
"""
RNN vs LSTM vs GRU vs BiLSTM — End-to-end benchmark on IMDB sentiment (Keras built-in dataset)

What this script does
- Loads IMDB sentiment data (Keras built-in)
- Trains 4 models under identical settings: SimpleRNN, LSTM, GRU, Bidirectional LSTM
- Compares best validation accuracy and minimum validation loss
- Saves:
  - per-model accuracy/loss curves (PNG)
  - comparison bar charts (PNG)
  - run summary as JSON + CSV


"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Embedding, SimpleRNN, LSTM, GRU, Bidirectional
from tensorflow.keras.preprocessing.sequence import pad_sequences


# -----------------------------
# Config
# -----------------------------
@dataclass
class RunConfig:
    # Data
    max_features: int = 20000
    max_len: int = 200
    train_samples: int = 20000
    test_samples: int = 10000

    # Model
    embedding_dim: int = 128
    rnn_units: int = 64
    dense_units: int = 32
    dropout: float = 0.5

    # Training
    batch_size: int = 128
    epochs: int = 6
    lr: float = 1e-3
    seed: int = 42

    # Output
    artifacts_dir: str = "artifacts"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dirs(artifacts_dir: Path) -> Dict[str, Path]:
    plots_dir = artifacts_dir / "plots"
    tables_dir = artifacts_dir / "tables"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    return {"artifacts": artifacts_dir, "plots": plots_dir, "tables": tables_dir}


def load_imdb(config: RunConfig) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=config.max_features)

    # Subsample to keep run-time reasonable on CPU
    x_train = x_train[: config.train_samples]
    y_train = y_train[: config.train_samples]
    x_test = x_test[: config.test_samples]
    y_test = y_test[: config.test_samples]

    x_train = pad_sequences(x_train, maxlen=config.max_len)
    x_test = pad_sequences(x_test, maxlen=config.max_len)

    return (x_train, y_train), (x_test, y_test)


def compile_model(model: tf.keras.Model, lr: float) -> tf.keras.Model:
    opt = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_model(name: str, config: RunConfig) -> tf.keras.Model:
    common_head = [
        Embedding(input_dim=config.max_features, output_dim=config.embedding_dim),
        Dropout(config.dropout),
    ]

    tail = [
        Dense(config.dense_units, activation="relu"),
        Dropout(config.dropout),
        Dense(1, activation="sigmoid"),
    ]

    if name == "SimpleRNN":
        core = [SimpleRNN(config.rnn_units)]
    elif name == "LSTM":
        core = [LSTM(config.rnn_units)]
    elif name == "GRU":
        core = [GRU(config.rnn_units)]
    elif name == "BiLSTM":
        core = [Bidirectional(LSTM(config.rnn_units))]
    else:
        raise ValueError(f"Unknown model name: {name}")

    model = Sequential(common_head + core + tail, name=name)

    # Force-build so model.summary() shows correct shapes/params
    dummy = np.zeros((1, config.max_len), dtype=np.int32)
    _ = model(dummy, training=False)

    return compile_model(model, config.lr)


def plot_history(history: tf.keras.callbacks.History, out_path: Path, title: str, metric: str) -> None:
    values = history.history.get(metric, [])
    val_values = history.history.get(f"val_{metric}", [])

    plt.figure()
    plt.plot(values, label=f"train_{metric}")
    plt.plot(val_values, label=f"val_{metric}")
    plt.xlabel("epoch")
    plt.ylabel(metric)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def train_one(name: str, model: tf.keras.Model, x_train, y_train, x_test, y_test, config: RunConfig) -> Dict:
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        batch_size=config.batch_size,
        epochs=config.epochs,
        verbose=1,
        callbacks=callbacks,
    )

    # Evaluate on test set
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    # Best metrics from history
    best_val_acc = float(np.max(history.history.get("val_accuracy", [np.nan])))
    min_val_loss = float(np.min(history.history.get("val_loss", [np.nan])))

    result = {
        "model": name,
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "best_val_accuracy": best_val_acc,
        "min_val_loss": min_val_loss,
        "epochs_ran": int(len(history.history.get("loss", []))),
        "params": int(model.count_params()),
    }
    return result, history


def bar_chart(results: pd.DataFrame, col: str, out_path: Path, title: str) -> None:
    plt.figure()
    plt.bar(results["model"], results[col])
    plt.ylabel(col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark RNN/LSTM/GRU/BiLSTM on IMDB sentiment.")
    p.add_argument("--max_features", type=int, default=20000)
    p.add_argument("--max_len", type=int, default=200)
    p.add_argument("--train_samples", type=int, default=20000)
    p.add_argument("--test_samples", type=int, default=10000)

    p.add_argument("--embedding_dim", type=int, default=128)
    p.add_argument("--rnn_units", type=int, default=64)
    p.add_argument("--dense_units", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.5)

    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--artifacts_dir", type=str, default="artifacts")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    config = RunConfig(**vars(args))

    set_seed(config.seed)
    paths = ensure_dirs(Path(config.artifacts_dir))

    run_meta = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": os.sys.version.split()[0],
        "tensorflow": tf.__version__,
        "config": asdict(config),
    }

    print("\n=== Dataset ===")
    print("IMDB sentiment classification (Keras built-in)")
    print(f"Train samples: {config.train_samples}  Test samples: {config.test_samples}")
    print(f"Max features: {config.max_features}  Max len: {config.max_len}\n")

    (x_train, y_train), (x_test, y_test) = load_imdb(config)

    model_names = ["SimpleRNN", "LSTM", "GRU", "BiLSTM"]
    all_results: List[Dict] = []
    histories: Dict[str, tf.keras.callbacks.History] = {}

    for name in model_names:
        print(f"\n=== Training: {name} ===")
        model = build_model(name, config)
        model.summary()

        result, history = train_one(name, model, x_train, y_train, x_test, y_test, config)
        all_results.append(result)
        histories[name] = history

        # Curves
        plot_history(history, paths["plots"] / f"{name}_accuracy.png", f"{name} — Accuracy", "accuracy")
        plot_history(history, paths["plots"] / f"{name}_loss.png", f"{name} — Loss", "loss")

    results_df = pd.DataFrame(all_results).sort_values("best_val_accuracy", ascending=False).reset_index(drop=True)

    # Comparison charts
    bar_chart(results_df, "best_val_accuracy", paths["plots"] / "comparison_best_val_accuracy.png",
              "Best Validation Accuracy (Higher is Better)")
    bar_chart(results_df, "min_val_loss", paths["plots"] / "comparison_min_val_loss.png",
              "Minimum Validation Loss (Lower is Better)")

    # Save tables
    results_csv = paths["tables"] / "results_summary.csv"
    results_json = paths["tables"] / "results_summary.json"
    results_df.to_csv(results_csv, index=False)
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump({"meta": run_meta, "results": all_results}, f, indent=2)

    # Console summary
    winner_acc = results_df.loc[0, "model"]
    best_acc = results_df.loc[0, "best_val_accuracy"]
    winner_loss = results_df.sort_values("min_val_loss", ascending=True).iloc[0]["model"]
    best_loss = results_df.sort_values("min_val_loss", ascending=True).iloc[0]["min_val_loss"]

    print("\n=== Final Comparison (Validation) ===")
    print(results_df[["model", "best_val_accuracy", "min_val_loss", "test_accuracy", "test_loss", "params", "epochs_ran"]].to_string(index=False))
    print("\nBest validation accuracy :", f"{winner_acc}  ({best_acc:.4f})")
    print("Minimum validation loss  :", f"{winner_loss}  ({best_loss:.4f})")
    print(f"\nArtifacts written to: {paths['artifacts'].resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
