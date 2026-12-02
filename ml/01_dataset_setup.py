# PumpPulse - Step 1: Download, verify and inspect the MIMII pump dataset
# Run in: Google Colab (Runtime > Change runtime type > CPU is fine for this step)
# Each "# %%" block is one Colab cell. The same cells are in 01_dataset_setup.ipynb.

# %% Cell 1 - Mount Google Drive (outputs are saved here so they survive Colab resets)
from google.colab import drive
drive.mount('/content/drive')

import os
PROJECT_DIR = '/content/drive/MyDrive/PumpPulse'
os.makedirs(PROJECT_DIR, exist_ok=True)
print('Project folder:', PROJECT_DIR)

# %% Cell 2 - Download 6_dB_pump.zip (7.7 GB) from Zenodo into Colab's local disk
# -c lets wget resume if the download is interrupted. Takes roughly 5-20 minutes.
ZIP_PATH = '/content/6_dB_pump.zip'
URL = 'https://zenodo.org/records/3384388/files/6_dB_pump.zip?download=1'
!wget -c -O {ZIP_PATH} "{URL}"
!ls -lh {ZIP_PATH}

# %% Cell 3 - Verify the download using the MD5 checksum published on Zenodo
import subprocess
EXPECTED_MD5 = 'a09ba6060c10fc09cd4c8770213b0b9f'
actual_md5 = subprocess.run(['md5sum', ZIP_PATH], capture_output=True, text=True).stdout.split()[0]
print('Expected:', EXPECTED_MD5)
print('Actual:  ', actual_md5)
print('OK - file is intact' if actual_md5 == EXPECTED_MD5 else 'MISMATCH - delete the zip and re-run Cell 2')

# %% Cell 4 - Extract the zip
DATA_DIR = '/content/mimii_6dB'
!unzip -q -o {ZIP_PATH} -d {DATA_DIR}
!find {DATA_DIR} -maxdepth 3 -type d

# %% Cell 5 - Build an inventory of every .wav file (machine id + label read from the folder names)
import glob
import pandas as pd

rows = []
for path in glob.glob(os.path.join(DATA_DIR, '**', '*.wav'), recursive=True):
    parts = path.split(os.sep)
    machine_id = next((p for p in parts if p.startswith('id_')), None)
    label = next((p for p in parts if p in ('normal', 'abnormal')), None)
    rows.append({'path': os.path.relpath(path, DATA_DIR), 'machine_id': machine_id, 'label': label})

inventory = pd.DataFrame(rows).sort_values('path').reset_index(drop=True)
print('Total wav files:', len(inventory))
print('Files with unknown id/label:', inventory[['machine_id', 'label']].isna().any(axis=1).sum())
print()
print(pd.crosstab(inventory['machine_id'], inventory['label'], margins=True))

inventory.to_csv(os.path.join(PROJECT_DIR, 'inventory_6dB.csv'), index=False)
print('\nSaved inventory to Drive.')

# %% Cell 6 - Check the real audio properties (sample rate, channels, duration) from file headers
import soundfile as sf

info = [sf.info(os.path.join(DATA_DIR, p)) for p in inventory['path']]
inventory['sample_rate'] = [i.samplerate for i in info]
inventory['channels'] = [i.channels for i in info]
inventory['duration_s'] = [round(i.duration, 2) for i in info]

print('Sample rates:', inventory['sample_rate'].value_counts().to_dict())
print('Channels:    ', inventory['channels'].value_counts().to_dict())
print('Durations (s):', inventory['duration_s'].value_counts().to_dict())
print('Total hours:  ', round(inventory['duration_s'].sum() / 3600, 2))

# %% Cell 7 - Listen to one normal and one abnormal clip from the same pump (channel 0 only)
import numpy as np
import librosa
from IPython.display import Audio, display

def load_channel0(rel_path, sr=16000):
    # MIMII files are multi-channel; we keep only the first microphone,
    # because a real product would use a single microphone.
    y, _ = librosa.load(os.path.join(DATA_DIR, rel_path), sr=sr, mono=False)
    return y[0] if y.ndim > 1 else y

example_id = inventory['machine_id'].iloc[0]
normal_path = inventory.query('machine_id == @example_id and label == "normal"')['path'].iloc[0]
abnormal_path = inventory.query('machine_id == @example_id and label == "abnormal"')['path'].iloc[0]

y_normal = load_channel0(normal_path)
y_abnormal = load_channel0(abnormal_path)
print('Normal:  ', normal_path, y_normal.shape)
display(Audio(y_normal, rate=16000))
print('Abnormal:', abnormal_path, y_abnormal.shape)
display(Audio(y_abnormal, rate=16000))

# %% Cell 8 - Plot log-Mel spectrograms side by side
import matplotlib.pyplot as plt
import librosa.display

N_FFT, HOP, N_MELS = 1024, 512, 64

def log_mel(y, sr=16000):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=np.max)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, y, title in [(axes[0], y_normal, 'Normal'), (axes[1], y_abnormal, 'Abnormal')]:
    img = librosa.display.specshow(log_mel(y), sr=16000, hop_length=HOP, x_axis='time', y_axis='mel', ax=ax)
    ax.set_title(f'{title} - {example_id}')
fig.colorbar(img, ax=axes, format='%+2.0f dB')
plt.savefig(os.path.join(PROJECT_DIR, 'mel_normal_vs_abnormal.png'), dpi=120, bbox_inches='tight')
plt.show()
print('Mel shape for one clip (n_mels, frames):', log_mel(y_normal).shape)
