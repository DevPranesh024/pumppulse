# PumpPulse - Step 2: Preprocess audio into log-Mel spectrograms and split train/val/test
# Run in: Google Colab, after 01_dataset_setup (needs inventory_6dB.csv on Drive).
# Output (saved to Drive/PumpPulse): features_6dB.npz, split_6dB.csv, demo_samples/*.wav

# %% Cell 1 - Mount Drive and settings
from google.colab import drive
drive.mount('/content/drive')

import os
PROJECT_DIR = '/content/drive/MyDrive/PumpPulse'
DATA_DIR = '/content/mimii_6dB'
ZIP_PATH = '/content/6_dB_pump.zip'
URL = 'https://zenodo.org/records/3384388/files/6_dB_pump.zip?download=1'

# These settings MUST match backend/app/audio.py. They are also stored inside the model checkpoint.
SR = 16000
N_FFT = 1024
HOP = 512
N_MELS = 64
CLIP_SECONDS = 10.0   # verified in Step 1 Cell 6; change if your durations differ
SEED = 42

# %% Cell 2 - Re-download and extract the data if the Colab runtime was reset
if not os.path.isdir(DATA_DIR):
    !wget -c -O {ZIP_PATH} "{URL}"
    !unzip -q -o {ZIP_PATH} -d {DATA_DIR}
    !rm {ZIP_PATH}
print('Data folder exists:', os.path.isdir(DATA_DIR))

# %% Cell 3 - Load the inventory and make the train/val/test split (70/15/15)
# Stratified on machine_id + label so every pump model and both classes appear in every split.
import pandas as pd
from sklearn.model_selection import train_test_split

inventory = pd.read_csv(os.path.join(PROJECT_DIR, 'inventory_6dB.csv'))
strata = inventory['machine_id'] + '_' + inventory['label']

train_df, temp_df = train_test_split(inventory, test_size=0.30, stratify=strata, random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.50,
                                   stratify=temp_df['machine_id'] + '_' + temp_df['label'],
                                   random_state=SEED)
train_df = train_df.assign(split='train')
val_df = val_df.assign(split='val')
test_df = test_df.assign(split='test')
split_df = pd.concat([train_df, val_df, test_df]).sort_values('path').reset_index(drop=True)
split_df['y'] = (split_df['label'] == 'abnormal').astype(int)

print(pd.crosstab([split_df['split']], split_df['label'], margins=True))
split_df.to_csv(os.path.join(PROJECT_DIR, 'split_6dB.csv'), index=False)

# %% Cell 4 - Feature extraction function (identical logic to the backend)
import numpy as np
import librosa

TARGET_LEN = int(SR * CLIP_SECONDS)

def load_channel0(path):
    y, _ = librosa.load(path, sr=SR, mono=False)
    return y[0] if y.ndim > 1 else y

def fix_length(y):
    # Pad short clips with zeros and cut long clips, so every input has the same shape.
    if len(y) < TARGET_LEN:
        return np.pad(y, (0, TARGET_LEN - len(y)))
    return y[:TARGET_LEN]

def log_mel(y):
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)
    return librosa.power_to_db(mel, ref=1.0).astype(np.float32)

example = log_mel(fix_length(load_channel0(os.path.join(DATA_DIR, split_df['path'][0]))))
print('Feature shape (n_mels, frames):', example.shape)

# %% Cell 5 - Extract features for every clip (about 10-20 minutes on CPU)
from tqdm.auto import tqdm

features = np.zeros((len(split_df), N_MELS, example.shape[1]), dtype=np.float32)
for i, rel_path in enumerate(tqdm(split_df['path'])):
    features[i] = log_mel(fix_length(load_channel0(os.path.join(DATA_DIR, rel_path))))

np.savez_compressed(os.path.join(PROJECT_DIR, 'features_6dB.npz'),
                    X=features.astype(np.float16),
                    y=split_df['y'].values,
                    split=split_df['split'].values,
                    path=split_df['path'].values)
print('Saved features:', features.shape)

# %% Cell 6 - Copy a few TEST-set recordings to Drive for the live demo
# These clips are never seen during training, so the demo shows honest predictions.
import shutil

demo_dir = os.path.join(PROJECT_DIR, 'demo_samples')
os.makedirs(demo_dir, exist_ok=True)
demo_rows = split_df[split_df['split'] == 'test'].groupby(['machine_id', 'label']).sample(n=2, random_state=SEED)
for _, row in demo_rows.iterrows():
    name = f"{row['machine_id']}_{row['label']}_{os.path.basename(row['path'])}"
    shutil.copy(os.path.join(DATA_DIR, row['path']), os.path.join(demo_dir, name))
print(sorted(os.listdir(demo_dir)))
