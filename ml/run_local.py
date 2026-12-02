"""Run the whole model pipeline (notebooks 01-04) on your own computer instead of Colab.

Same steps, settings and random seeds as the notebooks. Audio preprocessing is imported from
backend/app/audio.py, so training and the deployed backend use exactly the same code.

Usage (from the project root, using the backend virtual environment):
    backend\\.venv\\Scripts\\pip install -r ml\\requirements-local.txt
    backend\\.venv\\Scripts\\python ml\\run_local.py --data-dir "C:\\pumppulse_data"

The data folder must contain 6_dB_pump.zip (download it from https://zenodo.org/records/3384388).
Keep it OUTSIDE OneDrive/Dropbox folders: the extracted audio is about 8 GB.
Steps can be run separately with --steps, e.g. --steps cnn autoencoder
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app import audio  # noqa: E402
from app.model_def import PumpCNN  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPECTED_MD5 = "a09ba6060c10fc09cd4c8770213b0b9f"
CFG = {"sample_rate": 16000, "n_fft": 1024, "hop_length": 512, "n_mels": 64, "clip_seconds": 10.0}
SEED = 42
RESULTS = ROOT / "ml" / "results"
MODEL_OUT = ROOT / "backend" / "model" / "pumppulse_cnn.pt"
DEMO_DIR = ROOT / "demo_samples"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything():
    torch.manual_seed(SEED)
    np.random.seed(SEED)


# ---------------------------------------------------------------- Step 1: verify, extract, inventory
def step_dataset(data_dir: Path):
    zip_path = data_dir / "6_dB_pump.zip"
    extract_dir = data_dir / "mimii_6dB"

    if not extract_dir.exists():
        log("Checking MD5 of the zip ...")
        md5 = hashlib.md5()
        with open(zip_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                md5.update(chunk)
        log(f"MD5 {md5.hexdigest()} (expected {EXPECTED_MD5})")
        if md5.hexdigest() != EXPECTED_MD5:
            sys.exit("MD5 mismatch: delete the zip and download it again.")
        log("Extracting ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir)

    rows = []
    for path in extract_dir.rglob("*.wav"):
        parts = path.relative_to(extract_dir).parts
        rows.append({
            "path": "/".join(parts),
            "machine_id": next((p for p in parts if p.startswith("id_")), None),
            "label": next((p for p in parts if p in ("normal", "abnormal")), None),
        })
    inv = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)

    import soundfile as sf
    infos = [sf.info(str(extract_dir / p)) for p in inv["path"]]
    inv["sample_rate"] = [i.samplerate for i in infos]
    inv["channels"] = [i.channels for i in infos]
    inv["duration_s"] = [round(i.duration, 2) for i in infos]

    summary = {
        "total_files": len(inv),
        "unknown_id_or_label": int(inv[["machine_id", "label"]].isna().any(axis=1).sum()),
        "counts": pd.crosstab(inv["machine_id"], inv["label"], margins=True).to_dict(),
        "sample_rates": {int(k): int(v) for k, v in inv["sample_rate"].value_counts().items()},
        "channels": {int(k): int(v) for k, v in inv["channels"].value_counts().items()},
        "durations_s": {float(k): int(v) for k, v in inv["duration_s"].value_counts().items()},
        "total_hours": round(inv["duration_s"].sum() / 3600, 2),
    }
    print(pd.crosstab(inv["machine_id"], inv["label"], margins=True))
    print(json.dumps({k: v for k, v in summary.items() if k != "counts"}, indent=2))
    inv.to_csv(RESULTS / "inventory_6dB.csv", index=False)
    (RESULTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2))

    # Normal vs abnormal spectrogram figure for the report
    example_id = inv["machine_id"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, label in zip(axes, ("normal", "abnormal")):
        rel = inv.query("machine_id == @example_id and label == @label")["path"].iloc[0]
        mel = audio.log_mel(audio.load_channel0((extract_dir / rel).read_bytes(), CFG["sample_rate"]), CFG)
        img = ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(f"{label} - {example_id}")
        ax.set_xlabel("frame"); ax.set_ylabel("Mel band")
    fig.colorbar(img, ax=axes, label="dB")
    fig.savefig(RESULTS / "mel_normal_vs_abnormal.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log("Dataset step done.")


# ---------------------------------------------------------------- Step 2: features and split
def step_features(data_dir: Path):
    from sklearn.model_selection import train_test_split
    from tqdm import tqdm

    extract_dir = data_dir / "mimii_6dB"
    inv = pd.read_csv(RESULTS / "inventory_6dB.csv")

    strata = inv["machine_id"] + "_" + inv["label"]
    train_df, temp_df = train_test_split(inv, test_size=0.30, stratify=strata, random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50,
                                       stratify=temp_df["machine_id"] + "_" + temp_df["label"], random_state=SEED)
    split_df = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")])
    split_df = split_df.sort_values("path").reset_index(drop=True)
    split_df["y"] = (split_df["label"] == "abnormal").astype(int)
    print(pd.crosstab([split_df["split"], split_df["machine_id"]], split_df["label"], margins=True))
    split_df.drop(columns=["sample_rate", "channels", "duration_s"]).to_csv(RESULTS / "split_6dB.csv", index=False)

    target_len = int(CFG["sample_rate"] * CFG["clip_seconds"])
    first = audio.log_mel(np.zeros(target_len, dtype=np.float32), CFG)
    X = np.zeros((len(split_df), CFG["n_mels"], first.shape[1]), dtype=np.float16)
    for i, rel in enumerate(tqdm(split_df["path"], desc="log-Mel", mininterval=10)):
        y = audio.load_channel0((extract_dir / rel).read_bytes(), CFG["sample_rate"])
        X[i] = audio.log_mel(audio.fix_length(y, target_len), CFG)
    np.savez(data_dir / "features_6dB.npz", X=X, y=split_df["y"].values,
             split=split_df["split"].values, path=split_df["path"].values)
    log(f"Saved features {X.shape}")

    # Demo clips from the TEST set only (never seen in training)
    DEMO_DIR.mkdir(exist_ok=True)
    demo = split_df[split_df["split"] == "test"].groupby(["machine_id", "label"]).sample(n=2, random_state=SEED)
    for _, row in demo.iterrows():
        name = f"{row['machine_id']}_{row['label']}_{Path(row['path']).name}"
        shutil.copy(extract_dir / row["path"], DEMO_DIR / name)
    log(f"Copied {len(demo)} test-set demo clips to {DEMO_DIR}")


def load_features(data_dir: Path):
    d = np.load(data_dir / "features_6dB.npz", allow_pickle=True)
    return d["X"].astype(np.float32), d["y"].astype(np.float32), d["split"], d["path"]


def evaluate(y_true, y_pred, scores, name, threshold):
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    return {
        "model": name, "threshold": float(threshold), "test_size": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_confusion(cm, title, path, cmap):
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(np.array(cm), display_labels=["normal", "abnormal"]).plot(cmap=cmap)
    plt.title(title)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------- Step 3: CNN classifier
def step_cnn(data_dir: Path, epochs=30, batch_size=32, lr=1e-3, patience=6):
    from sklearn.metrics import classification_report, f1_score

    seed_everything()
    out = RESULTS / "results_cnn"
    out.mkdir(exist_ok=True)
    X, y, split, paths = load_features(data_dir)
    tr, va, te = [np.where(split == s)[0] for s in ("train", "val", "test")]
    mean, std = float(X[tr].mean()), float(X[tr].std())
    Xn = (X - mean) / std
    log(f"Train/val/test {len(tr)}/{len(va)}/{len(te)} | abnormal ratio (train) {y[tr].mean():.3f} | mean {mean:.3f} std {std:.3f}")

    def loader(idx, shuffle):
        return DataLoader(TensorDataset(torch.from_numpy(Xn[idx]).unsqueeze(1), torch.from_numpy(y[idx])),
                          batch_size=batch_size, shuffle=shuffle)

    train_l, val_l, test_l = loader(tr, True), loader(va, False), loader(te, False)
    model = PumpCNN()
    log(f"PumpCNN parameters: {sum(p.numel() for p in model.parameters())}")
    pos_weight = torch.tensor([(y[tr] == 0).sum() / (y[tr] == 1).sum()])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def run_epoch(dl, train):
        model.train(train)
        total, correct, n = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for xb, yb in dl:
                logits = model(xb)
                loss = criterion(logits, yb)
                if train:
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                total += loss.item() * len(yb); correct += ((logits > 0).float() == yb).sum().item(); n += len(yb)
        return total / n, correct / n

    history, best, wait, best_state = [], float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(train_l, True)
        vl, vacc = run_epoch(val_l, False)
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": vacc})
        log(f"Epoch {epoch:2d} | train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {vacc:.3f} | {time.time() - t0:.0f}s")
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                log("Early stopping."); break
    model.load_state_dict(best_state)
    model.eval()
    h = pd.DataFrame(history)
    h.to_csv(out / "training_history.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ("loss", "acc")):
        ax.plot(h["epoch"], h[f"train_{key}"], label="train"); ax.plot(h["epoch"], h[f"val_{key}"], label="val")
        ax.set_title("Loss" if key == "loss" else "Accuracy"); ax.set_xlabel("epoch"); ax.legend()
    fig.savefig(out / "training_curves.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    def probs(dl):
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(model(xb)).numpy() for xb, _ in dl])

    val_p = probs(val_l)
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)
    val_f1 = [f1_score(y[va], val_p >= t, zero_division=0) for t in thresholds]
    threshold = float(thresholds[int(np.argmax(val_f1))])
    log(f"Threshold {threshold} (validation F1 {max(val_f1):.4f})")

    test_p = probs(test_l)
    y_test = y[te].astype(int)
    pred = (test_p >= threshold).astype(int)
    metrics = evaluate(y_test, pred, test_p, "PumpCNN", threshold)
    metrics["validation_f1"] = float(max(val_f1))
    metrics["epochs_trained"] = len(history)
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, pred, target_names=["normal", "abnormal"]))
    (out / "metrics_cnn.json").write_text(json.dumps(metrics, indent=2))
    (out / "classification_report.txt").write_text(classification_report(y_test, pred, target_names=["normal", "abnormal"]))
    save_confusion(metrics["confusion_matrix"], "PumpCNN - test set", out / "confusion_matrix_cnn.png", "Blues")

    pred_df = pd.DataFrame({"path": paths[te], "true": y_test, "pred": pred, "prob_abnormal": np.round(test_p, 4)})
    pred_df["machine_id"] = pred_df["path"].str.extract(r"(id_\d+)", expand=False)
    pred_df["correct"] = pred_df["true"] == pred_df["pred"]
    pred_df.to_csv(out / "test_predictions_cnn.csv", index=False)
    per_id = pred_df.groupby("machine_id").agg(clips=("correct", "size"), accuracy=("correct", "mean")).round(4)
    per_id.to_csv(out / "per_pump_accuracy.csv")
    print(per_id)
    print("Incorrect predictions:\n", pred_df[~pred_df["correct"]].to_string(index=False))

    one = torch.from_numpy(Xn[te[:1]]).unsqueeze(1)
    with torch.no_grad():
        model(one)
        t0 = time.perf_counter()
        for _ in range(50):
            model(one)
    metrics["cpu_model_ms_per_clip"] = round((time.perf_counter() - t0) / 50 * 1000, 2)
    (out / "metrics_cnn.json").write_text(json.dumps(metrics, indent=2))
    log(f"CPU inference (model only): {metrics['cpu_model_ms_per_clip']} ms/clip")

    torch.save({
        "model_name": "PumpCNN",
        "state_dict": model.state_dict(),
        "config": {**CFG, "mean": mean, "std": std, "threshold": threshold,
                   "dataset": "MIMII pump, 6 dB SNR, channel 0"},
        "test_metrics": {k: v for k, v in metrics.items() if k != "confusion_matrix"},
    }, MODEL_OUT)
    log(f"Saved {MODEL_OUT} ({MODEL_OUT.stat().st_size / 1024:.0f} KB)")


# ---------------------------------------------------------------- Step 4: autoencoder
class PumpAutoencoder(nn.Module):
    """Same as ml/04_autoencoder_compare.py."""
    def __init__(self):
        super().__init__()
        def down(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.BatchNorm2d(c_out), nn.ReLU())
        def up(c_in, c_out):
            return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1), nn.BatchNorm2d(c_out), nn.ReLU())
        self.encoder = nn.Sequential(down(1, 16), down(16, 32), down(32, 64))
        self.decoder = nn.Sequential(up(64, 32), up(32, 16), nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def step_autoencoder(data_dir: Path, epochs=40, batch_size=32, lr=1e-3, patience=6):
    from sklearn.metrics import f1_score

    seed_everything()
    out = RESULTS / "results_autoencoder"
    out.mkdir(exist_ok=True)
    X, y, split, _ = load_features(data_dir)
    X = X[:, :, : (X.shape[2] // 8) * 8]
    y = y.astype(int)
    tr, va, te = [np.where(split == s)[0] for s in ("train", "val", "test")]
    tr_n = tr[y[tr] == 0]
    mean, std = float(X[tr_n].mean()), float(X[tr_n].std())
    Xn = (X - mean) / std

    def loader(idx, shuffle):
        t = torch.from_numpy(Xn[idx]).unsqueeze(1)
        return DataLoader(TensorDataset(t, t), batch_size=batch_size, shuffle=shuffle)

    train_l, val_l = loader(tr_n, True), loader(va[y[va] == 0], False)
    model = PumpAutoencoder()
    log(f"Autoencoder parameters: {sum(p.numel() for p in model.parameters())} | normal training clips {len(tr_n)}")
    criterion, optimizer = nn.MSELoss(), torch.optim.Adam(model.parameters(), lr=lr)

    def run_epoch(dl, train):
        model.train(train)
        total, n = 0.0, 0
        with torch.set_grad_enabled(train):
            for xb, _ in dl:
                loss = criterion(model(xb), xb)
                if train:
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                total += loss.item() * len(xb); n += len(xb)
        return total / n

    history, best, wait, best_state = [], float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tl, vl = run_epoch(train_l, True), run_epoch(val_l, False)
        history.append({"epoch": epoch, "train_loss": tl, "val_normal_loss": vl})
        log(f"AE epoch {epoch:2d} | train {tl:.4f} | val(normal) {vl:.4f} | {time.time() - t0:.0f}s")
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                log("Early stopping."); break
    model.load_state_dict(best_state)
    model.eval()
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)

    def scores(idx):
        res = []
        with torch.no_grad():
            for i in range(0, len(idx), batch_size):
                xb = torch.from_numpy(Xn[idx[i:i + batch_size]]).unsqueeze(1)
                res.append(((model(xb) - xb) ** 2).mean(dim=(1, 2, 3)).numpy())
        return np.concatenate(res)

    val_s, test_s = scores(va), scores(te)
    plt.hist(test_s[y[te] == 0], bins=50, alpha=0.6, label="normal")
    plt.hist(test_s[y[te] == 1], bins=50, alpha=0.6, label="abnormal")
    plt.xlabel("Reconstruction error"); plt.legend(); plt.title("Autoencoder scores - test set")
    plt.savefig(out / "score_histogram.png", dpi=120, bbox_inches="tight"); plt.close()

    candidates = np.quantile(val_s, np.linspace(0.01, 0.99, 99))
    val_f1 = [f1_score(y[va], val_s >= t, zero_division=0) for t in candidates]
    threshold = float(candidates[int(np.argmax(val_f1))])
    metrics = evaluate(y[te], (test_s >= threshold).astype(int), test_s, "PumpAutoencoder", threshold)
    metrics["validation_f1"] = float(max(val_f1))
    metrics["epochs_trained"] = len(history)
    print(json.dumps(metrics, indent=2))
    (out / "metrics_autoencoder.json").write_text(json.dumps(metrics, indent=2))
    save_confusion(metrics["confusion_matrix"], "Autoencoder - test set", out / "confusion_matrix_autoencoder.png", "Oranges")

    cnn = json.loads((RESULTS / "results_cnn" / "metrics_cnn.json").read_text())
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    comparison = pd.DataFrame([{"model": "CNN classifier (supervised)", **{c: cnn[c] for c in cols}},
                               {"model": "CNN autoencoder (normal-only)", **{c: metrics[c] for c in cols}}]).round(4)
    print(comparison.to_string(index=False))
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    log("Autoencoder step done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--steps", nargs="+", default=["dataset", "features", "cnn", "autoencoder"],
                        choices=["dataset", "features", "cnn", "autoencoder"])
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() - 2))
    steps = {"dataset": step_dataset, "features": step_features, "cnn": step_cnn, "autoencoder": step_autoencoder}
    for name in args.steps:
        log(f"=== {name} ===")
        steps[name](args.data_dir)
