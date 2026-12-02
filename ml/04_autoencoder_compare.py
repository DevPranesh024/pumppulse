# PumpPulse - Step 4: CNN Autoencoder anomaly detector and comparison with the CNN classifier
# Run in: Google Colab with a GPU. Needs features_6dB.npz (Step 2) and results_cnn/metrics_cnn.json (Step 3).
# Idea: train ONLY on normal sounds. Abnormal sounds are reconstructed badly -> high error -> anomaly.
# The autoencoder is for comparison in the report; the deployed backend uses the CNN.

# %% Cell 1 - Mount Drive, imports, settings
from google.colab import drive
drive.mount('/content/drive')

import os, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

PROJECT_DIR = '/content/drive/MyDrive/PumpPulse'
RESULTS_DIR = os.path.join(PROJECT_DIR, 'results_autoencoder')
os.makedirs(RESULTS_DIR, exist_ok=True)
SEED, EPOCHS, BATCH_SIZE, LR, PATIENCE = 42, 40, 32, 1e-3, 6
torch.manual_seed(SEED)
np.random.seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', device)

# %% Cell 2 - Load the same features and split as the CNN
data = np.load(os.path.join(PROJECT_DIR, 'features_6dB.npz'), allow_pickle=True)
X = data['X'].astype(np.float32)
y = data['y'].astype(int)
split = data['split']

# The encoder halves the time axis 3 times, so crop frames to a multiple of 8.
X = X[:, :, : (X.shape[2] // 8) * 8]
train_idx, val_idx, test_idx = [np.where(split == s)[0] for s in ('train', 'val', 'test')]
train_normal_idx = train_idx[y[train_idx] == 0]   # abnormal training clips are NOT used

MEAN, STD = float(X[train_normal_idx].mean()), float(X[train_normal_idx].std())
Xn = (X - MEAN) / STD
print('Input shape:', Xn.shape[1:], '| normal training clips:', len(train_normal_idx))

def make_loader(idx, shuffle):
    t = torch.from_numpy(Xn[idx]).unsqueeze(1)
    return DataLoader(TensorDataset(t, t), batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader = make_loader(train_normal_idx, True)
val_normal_loader = make_loader(val_idx[y[val_idx] == 0], False)

# %% Cell 3 - Convolutional autoencoder
class PumpAutoencoder(nn.Module):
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

model = PumpAutoencoder().to(device)
with torch.no_grad():
    sample = torch.from_numpy(Xn[:1]).unsqueeze(1).to(device)
    assert model(sample).shape == sample.shape, 'Output shape must equal input shape'
print('Trainable parameters:', sum(p.numel() for p in model.parameters()))

# %% Cell 4 - Train on normal clips; early stopping on normal validation reconstruction loss
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

def run_epoch(loader, train):
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for xb, _ in loader:
            xb = xb.to(device)
            loss = criterion(model(xb), xb)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * len(xb); n += len(xb)
    return total / n

history, best_val, wait = [], float('inf'), 0
best_path = '/content/best_ae.pt'
for epoch in range(1, EPOCHS + 1):
    tr, va = run_epoch(train_loader, True), run_epoch(val_normal_loader, False)
    history.append({'epoch': epoch, 'train_loss': tr, 'val_normal_loss': va})
    print(f'Epoch {epoch:2d} | train {tr:.4f} | val(normal) {va:.4f}')
    if va < best_val:
        best_val, wait = va, 0
        torch.save(model.state_dict(), best_path)
    else:
        wait += 1
        if wait >= PATIENCE:
            print('Early stopping.'); break
model.load_state_dict(torch.load(best_path))
pd.DataFrame(history).to_csv(os.path.join(RESULTS_DIR, 'training_history.csv'), index=False)

# %% Cell 5 - Anomaly score = reconstruction error per clip
def scores(idx):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), BATCH_SIZE):
            xb = torch.from_numpy(Xn[idx[i:i + BATCH_SIZE]]).unsqueeze(1).to(device)
            out.append(((model(xb) - xb) ** 2).mean(dim=(1, 2, 3)).cpu().numpy())
    return np.concatenate(out)

val_scores, test_scores = scores(val_idx), scores(test_idx)

import matplotlib.pyplot as plt
plt.hist(test_scores[y[test_idx] == 0], bins=50, alpha=0.6, label='normal')
plt.hist(test_scores[y[test_idx] == 1], bins=50, alpha=0.6, label='abnormal')
plt.xlabel('Reconstruction error'); plt.legend(); plt.title('Autoencoder scores - test set')
plt.savefig(os.path.join(RESULTS_DIR, 'score_histogram.png'), dpi=120, bbox_inches='tight')
plt.show()

# %% Cell 6 - Threshold chosen on validation set, evaluated on test set
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, ConfusionMatrixDisplay)

candidates = np.quantile(val_scores, np.linspace(0.01, 0.99, 99))
val_f1s = [f1_score(y[val_idx], val_scores >= t, zero_division=0) for t in candidates]
THRESHOLD = float(candidates[int(np.argmax(val_f1s))])

y_test = y[test_idx]
test_pred = (test_scores >= THRESHOLD).astype(int)
ae_metrics = {
    'model': 'PumpAutoencoder',
    'threshold': THRESHOLD,
    'test_size': int(len(y_test)),
    'accuracy': float(accuracy_score(y_test, test_pred)),
    'precision': float(precision_score(y_test, test_pred, zero_division=0)),
    'recall': float(recall_score(y_test, test_pred, zero_division=0)),
    'f1': float(f1_score(y_test, test_pred, zero_division=0)),
    'roc_auc': float(roc_auc_score(y_test, test_scores)),
    'confusion_matrix': confusion_matrix(y_test, test_pred).tolist(),
}
print(json.dumps(ae_metrics, indent=2))
with open(os.path.join(RESULTS_DIR, 'metrics_autoencoder.json'), 'w') as f:
    json.dump(ae_metrics, f, indent=2)

ConfusionMatrixDisplay(confusion_matrix(y_test, test_pred), display_labels=['normal', 'abnormal']).plot(cmap='Oranges')
plt.title('Autoencoder - test set')
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix_autoencoder.png'), dpi=120, bbox_inches='tight')
plt.show()

# %% Cell 7 - Side-by-side comparison table for the report
with open(os.path.join(PROJECT_DIR, 'results_cnn', 'metrics_cnn.json')) as f:
    cnn_metrics = json.load(f)
cols = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
comparison = pd.DataFrame([{**{'model': 'CNN classifier (supervised)'}, **{c: cnn_metrics[c] for c in cols}},
                           {**{'model': 'CNN autoencoder (normal-only)'}, **{c: ae_metrics[c] for c in cols}}]).round(4)
print(comparison.to_string(index=False))
comparison.to_csv(os.path.join(PROJECT_DIR, 'model_comparison.csv'), index=False)
