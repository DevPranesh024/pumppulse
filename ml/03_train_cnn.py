# PumpPulse - Step 3: Train and evaluate the CNN classifier (Normal vs Abnormal)
# Run in: Google Colab with a GPU (Runtime > Change runtime type > T4 GPU). Works on CPU, just slower.
# Needs: features_6dB.npz from Step 2.
# Output (Drive/PumpPulse/results_cnn + model): pumppulse_cnn.pt, metrics_cnn.json, plots, test predictions.

# %% Cell 1 - Mount Drive, imports, settings
from google.colab import drive
drive.mount('/content/drive')

import os, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

PROJECT_DIR = '/content/drive/MyDrive/PumpPulse'
RESULTS_DIR = os.path.join(PROJECT_DIR, 'results_cnn')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Must match Step 2 and backend/app/audio.py
SR, N_FFT, HOP, N_MELS, CLIP_SECONDS = 16000, 1024, 512, 64, 10.0
SEED = 42
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3
PATIENCE = 6   # stop early if validation loss does not improve for this many epochs

torch.manual_seed(SEED)
np.random.seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', device)

# %% Cell 2 - Load features and normalise with TRAIN-set statistics only
data = np.load(os.path.join(PROJECT_DIR, 'features_6dB.npz'), allow_pickle=True)
X = data['X'].astype(np.float32)
y = data['y'].astype(np.float32)
split = data['split']
paths = data['path']

train_idx, val_idx, test_idx = [np.where(split == s)[0] for s in ('train', 'val', 'test')]
MEAN = float(X[train_idx].mean())
STD = float(X[train_idx].std())
Xn = (X - MEAN) / STD

def make_loader(idx, shuffle):
    ds = TensorDataset(torch.from_numpy(Xn[idx]).unsqueeze(1), torch.from_numpy(y[idx]))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader = make_loader(train_idx, True)
val_loader = make_loader(val_idx, False)
test_loader = make_loader(test_idx, False)
print('Train/val/test sizes:', len(train_idx), len(val_idx), len(test_idx))
print('Abnormal ratio in train:', round(y[train_idx].mean(), 3))
print('Normalisation mean/std:', MEAN, STD)

# %% Cell 3 - CNN model (identical copy lives in backend/app/model_def.py)
class PumpCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        # x: (batch, 1, n_mels, frames) -> one logit per clip (positive = abnormal)
        return self.classifier(self.pool(self.features(x))).squeeze(1)

model = PumpCNN().to(device)
print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))

# %% Cell 4 - Train with class weighting (abnormal clips are the minority class)
pos_weight = torch.tensor([(y[train_idx] == 0).sum() / (y[train_idx] == 1).sum()], device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

def run_epoch(loader, train):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += ((logits > 0).float() == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n

history, best_val, wait = [], float('inf'), 0
best_path = '/content/best_cnn.pt'
for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_loader, True)
    va_loss, va_acc = run_epoch(val_loader, False)
    history.append({'epoch': epoch, 'train_loss': tr_loss, 'train_acc': tr_acc, 'val_loss': va_loss, 'val_acc': va_acc})
    print(f'Epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}')
    if va_loss < best_val:
        best_val, wait = va_loss, 0
        torch.save(model.state_dict(), best_path)
    else:
        wait += 1
        if wait >= PATIENCE:
            print('Early stopping.')
            break

model.load_state_dict(torch.load(best_path))
pd.DataFrame(history).to_csv(os.path.join(RESULTS_DIR, 'training_history.csv'), index=False)

# %% Cell 5 - Training curves
import matplotlib.pyplot as plt
h = pd.DataFrame(history)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(h['epoch'], h['train_loss'], label='train'); axes[0].plot(h['epoch'], h['val_loss'], label='val')
axes[0].set_title('Loss'); axes[0].legend()
axes[1].plot(h['epoch'], h['train_acc'], label='train'); axes[1].plot(h['epoch'], h['val_acc'], label='val')
axes[1].set_title('Accuracy'); axes[1].legend()
plt.savefig(os.path.join(RESULTS_DIR, 'training_curves.png'), dpi=120, bbox_inches='tight')
plt.show()

# %% Cell 6 - Pick the decision threshold on the VALIDATION set (best F1), never on the test set
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, classification_report)

def predict_probs(loader):
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.concatenate(probs)

val_probs = predict_probs(val_loader)
thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)
val_f1s = [f1_score(y[val_idx], val_probs >= t, zero_division=0) for t in thresholds]
THRESHOLD = float(thresholds[int(np.argmax(val_f1s))])
print('Chosen threshold:', THRESHOLD, '| validation F1 at that threshold:', round(max(val_f1s), 4))

# %% Cell 7 - Final evaluation on the held-out TEST set
test_probs = predict_probs(test_loader)
test_pred = (test_probs >= THRESHOLD).astype(int)
y_test = y[test_idx].astype(int)

metrics = {
    'model': 'PumpCNN',
    'threshold': THRESHOLD,
    'test_size': int(len(y_test)),
    # float() keeps plain Python numbers so the checkpoint loads with torch's safe weights_only mode
    'accuracy': float(accuracy_score(y_test, test_pred)),
    'precision': float(precision_score(y_test, test_pred, zero_division=0)),
    'recall': float(recall_score(y_test, test_pred, zero_division=0)),
    'f1': float(f1_score(y_test, test_pred, zero_division=0)),
    'roc_auc': float(roc_auc_score(y_test, test_probs)),
    'confusion_matrix': confusion_matrix(y_test, test_pred).tolist(),
}
print(json.dumps(metrics, indent=2))
print(classification_report(y_test, test_pred, target_names=['normal', 'abnormal']))
with open(os.path.join(RESULTS_DIR, 'metrics_cnn.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

# %% Cell 8 - Confusion matrix plot
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay(confusion_matrix(y_test, test_pred), display_labels=['normal', 'abnormal']).plot(cmap='Blues')
plt.title('PumpCNN - test set')
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix_cnn.png'), dpi=120, bbox_inches='tight')
plt.show()

# %% Cell 9 - Per-pump results and examples of correct / incorrect predictions (needed for the report)
pred_df = pd.DataFrame({'path': paths[test_idx], 'true': y_test, 'pred': test_pred, 'prob_abnormal': test_probs})
pred_df['machine_id'] = pred_df['path'].str.extract(r'(id_\d+)')
pred_df['correct'] = pred_df['true'] == pred_df['pred']
pred_df.to_csv(os.path.join(RESULTS_DIR, 'test_predictions_cnn.csv'), index=False)

print('Accuracy per pump model:')
print(pred_df.groupby('machine_id')['correct'].mean().round(3))
print('\nCorrect examples:')
print(pred_df[pred_df['correct']].sample(min(5, pred_df['correct'].sum()), random_state=SEED))
print('\nIncorrect examples:')
print(pred_df[~pred_df['correct']].head(10))

# %% Cell 10 - Measure inference time for one clip on CPU (what the backend will use)
cpu_model = PumpCNN()
cpu_model.load_state_dict(torch.load(best_path, map_location='cpu'))
cpu_model.eval()
one = torch.from_numpy(Xn[test_idx[:1]]).unsqueeze(1)
with torch.no_grad():
    cpu_model(one)
    start = time.perf_counter()
    for _ in range(20):
        cpu_model(one)
print(f'CPU inference per clip: {(time.perf_counter() - start) / 20 * 1000:.1f} ms (model only, no preprocessing)')

# %% Cell 11 - Save the checkpoint for the backend (weights + everything needed to preprocess)
checkpoint = {
    'model_name': 'PumpCNN',
    'state_dict': cpu_model.state_dict(),
    'config': {
        'sample_rate': SR, 'n_fft': N_FFT, 'hop_length': HOP, 'n_mels': N_MELS,
        'clip_seconds': CLIP_SECONDS, 'mean': MEAN, 'std': STD, 'threshold': THRESHOLD,
        'dataset': 'MIMII pump, 6 dB SNR, channel 0',
    },
    'test_metrics': {k: v for k, v in metrics.items() if k != 'confusion_matrix'},
}
model_path = os.path.join(PROJECT_DIR, 'pumppulse_cnn.pt')
torch.save(checkpoint, model_path)
print('Saved', model_path, f'({os.path.getsize(model_path) / 1024:.0f} KB)')
print('Download it and place it at backend/model/pumppulse_cnn.pt')
