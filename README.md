# PumpPulse

**An Intelligent Deep Learning-Based Water Pump Anomaly Detection System** (CDS301 Deep Learning project, Sai University)

Upload a ~10 second recording of a water pump; a CNN trained on log-Mel spectrograms from the MIMII dataset predicts
whether the pump sounds **normal** or **abnormal**, stores the result per pump, and raises a maintenance alert for anomalies.

```
User → React (Netlify) → FastAPI (Render) → Librosa log-Mel → PyTorch CNN → SQLite → result + alerts → dashboard
```

## Results (training run of 2 December 2026, `ml/results/`)

Dataset: MIMII `6_dB_pump.zip` (MD5 verified), 4205 clips (3749 normal, 456 abnormal), all 16 kHz, 8-channel, 10 s.
Split 70/15/15 stratified by pump model and label; test set = 631 clips (564 normal, 67 abnormal).

| Model (test set) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| CNN classifier (deployed) | 0.9937 | 0.9565 | 0.9851 | 0.9706 | 0.9991 |
| CNN autoencoder (normal-only) | 0.8938 | 0.5000 | 0.2239 | 0.3093 | 0.5893 |

CNN confusion matrix: 561 normal passed, 3 false alarms, 1 missed fault, 66 faults caught. Threshold 0.34 (chosen on
validation F1). Model inference 2.96 ms per clip on a laptop CPU; a full upload request takes 19–36 ms. All 16 demo clips
in `demo_samples/` are classified correctly. Caveat: train and test clips come from the same four pumps, so accuracy on
an unseen pump is likely lower.

## Project structure

```
pumppulse/
├── ml/                         # Google Colab notebooks (Member 1)
│   ├── 01_dataset_setup.ipynb       download + verify MIMII 6_dB_pump.zip, inventory, first spectrograms
│   ├── 02_preprocess_split.ipynb    log-Mel features, 70/15/15 split, demo samples from the test set
│   ├── 03_train_cnn.ipynb           train + evaluate CNN, save pumppulse_cnn.pt
│   ├── 04_autoencoder_compare.ipynb CNN autoencoder + comparison table
│   ├── 0X_*.py                      same code as plain Python (source of the notebooks)
│   ├── make_notebooks.py            regenerates the .ipynb files from the .py files
│   ├── run_local.py                 same pipeline on your own computer (alternative to Colab)
│   └── results/                     real metrics, plots and prediction CSVs from the training run
├── demo_samples/               # 16 held-out test recordings for the live demo
├── backend/                    # FastAPI + SQLite + model inference (Member 2)
│   ├── app/                         main.py, routers/, audio.py, inference.py, model_def.py, db_models.py …
│   ├── model/pumppulse_cnn.pt       ← put the trained model here
│   ├── tests/test_api.py            automated API tests
│   ├── predict_file.py              run the model on WAV files from the command line
│   └── Dockerfile                   used for deployment
├── frontend/                   # React (Vite) website (Member 3)
│   └── src/pages/                   Home, Login, Register, Dashboard, Pumps, Upload, Result, History, Alerts
└── docs/
    ├── deployment.md                hosting, API connection, deployed testing, common errors
    ├── commercialization.md         business model, pricing, costs, Business Model Canvas
    ├── report_template.md           report structure mapped to the marking scheme
    └── presentation_and_demo.md     slide plan, demo script, viva questions
```

## Order of work

| Phase | Who | Where | Done when |
|---|---|---|---|
| 1. Dataset | Member 1 | Colab: `01_dataset_setup.ipynb` | MD5 OK, inventory table, spectrogram image |
| 2. Features & split | Member 1 | Colab: `02_preprocess_split.ipynb` | `features_6dB.npz`, `split_6dB.csv`, `demo_samples/` on Drive |
| 3. CNN | Member 1 | Colab (GPU): `03_train_cnn.ipynb` | `pumppulse_cnn.pt` + metrics/plots on Drive |
| 4. Autoencoder | Member 1 | Colab (GPU): `04_autoencoder_compare.ipynb` | `model_comparison.csv` |
| 5. Backend | Member 2 | VS Code | tests pass; `/api/health` shows model loaded |
| 6. Frontend | Member 3 | VS Code | full flow works locally |
| 7. Deploy | Member 3 (+2) | Render + Netlify | public URL passes the test table in `docs/deployment.md` |
| 8. Report, BMC, slides | All | `docs/` | submitted |

Members 2 and 3 can build and test the backend and frontend while Member 1 trains. The upload page works as soon as the real model file is added.

## 1. Model (Google Colab)

1. Go to colab.research.google.com → File → Upload notebook → choose `ml/01_dataset_setup.ipynb`.
2. Run cells top to bottom. Notebooks 03 and 04: Runtime → Change runtime type → **T4 GPU**.
3. Run 01 → 02 → 03 → 04 in order. Everything important is saved to `Google Drive/MyDrive/PumpPulse/`.
4. Download `pumppulse_cnn.pt` from Drive into `backend/model/`.
5. Download the `demo_samples/` folder (real held-out test clips) for testing and the live demo.

### Alternative: run the same pipeline on your own computer

`ml/run_local.py` runs the steps of notebooks 01–04 locally with the same settings and seeds, importing the
preprocessing code directly from `backend/app/audio.py`. Download `6_dB_pump.zip` into a folder **outside OneDrive**
(it extracts to about 8 GB), then from the project root:

```bash
backend\.venv\Scripts\pip install -r ml\requirements-local.txt
backend\.venv\Scripts\python ml\run_local.py --data-dir "C:\Users\<you>\pumppulse_data"
```

It writes the model to `backend/model/pumppulse_cnn.pt`, all metrics and plots to `ml/results/`, and
16 held-out test clips to `demo_samples/`.

## 2. Backend (VS Code terminal, Windows)

Requires Python 3.10–3.13.

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest -v
uvicorn app.main:app --reload
```

macOS/Linux: activate with `source .venv/bin/activate`.

- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/api/health (`model_loaded` must be `true`)
- Check the model on real clips without the server: `python predict_file.py path\to\normal.wav path\to\abnormal.wav`

The SQLite database `backend/pumppulse.db` is created automatically on first start. Open it with the
"SQLite Viewer" VS Code extension to show the tables.

Optional environment variables: `MODEL_PATH`, `DATABASE_PATH`, `SECRET_KEY`, `CORS_ORIGINS`, `MAX_UPLOAD_MB` (see `backend/app/config.py`).

## 3. Frontend (second VS Code terminal)

Requires Node.js 18+ (nodejs.org, LTS version).

```bash
cd frontend
copy .env.example .env
npm install
npm run dev
```

Open http://localhost:5173 → Sign up → Pumps → register a pump → Analyse → upload a WAV from `demo_samples/` → result → History → Alerts → Dashboard.

## 4. Deployment

See [docs/deployment.md](docs/deployment.md): backend on Render (free web service), frontend on Netlify (Vercel as an alternative), CORS setup, and a test checklist.

## API summary

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/auth/register`, `/api/auth/login` | Create account / log in (returns JWT) |
| GET | `/api/auth/me` | Current user |
| GET/POST | `/api/pumps` | List / register pumps |
| GET/DELETE | `/api/pumps/{id}` | Pump details / delete |
| POST | `/api/predictions` | Upload WAV (`pump_id`, `file`) → real model prediction, saved, alert if abnormal |
| GET | `/api/predictions?pump_id=` | Analysis history |
| GET | `/api/predictions/{id}` | One analysis |
| GET | `/api/alerts?status=open\|resolved` | Maintenance alerts |
| PATCH | `/api/alerts/{id}/resolve` | Mark alert inspected |
| GET | `/api/dashboard` | Summary counts and pump status |
| GET | `/api/health` | Model loaded? threshold, test metrics |

## Common errors and fixes

| Error | Fix |
|---|---|
| Colab: download interrupted / runtime reset | Re-run the download cell (`wget -c` resumes). Data in `/content` is lost on reset; Drive files are kept. Notebook 02 Cell 2 re-downloads automatically. |
| Colab: `FileNotFoundError: inventory_6dB.csv` | Run notebook 01 first (Cell 5 saves it to Drive). |
| Colab: `CUDA out of memory` | Lower `BATCH_SIZE` to 16. |
| Colab: RAM crash in notebook 03/04 | Runtime → restart and run again; or use a High-RAM runtime. |
| `pip install` fails on torch | Use Python 3.10–3.13 (64-bit). Check with `python --version`. |
| `ModuleNotFoundError: app` | Run commands from inside the `backend` folder. |
| `/api/health` → `model_loaded: false` | `backend/model/pumppulse_cnn.pt` missing; `model_error` gives the reason. |
| `Error(s) in loading state_dict` | `PumpCNN` in `backend/app/model_def.py` must exactly match notebook 03 Cell 3. |
| Upload: "Could not read the audio" | File is not a real WAV (renamed mp3 etc.). Convert to WAV first. |
| Frontend: "Cannot reach the PumpPulse server" | Backend not running, or wrong `VITE_API_URL` in `frontend/.env` (restart `npm run dev` after editing). |
| Browser: CORS error | Add the frontend URL to `CORS_ORIGINS` for the backend. |
| `npm` not recognised | Install Node.js LTS and reopen VS Code. |
| "Please log in again" | Token expired (24 h) or `SECRET_KEY` changed; log in again. |

## Honesty rules we follow

- Every prediction shown in the app is produced by the trained model at request time; nothing is hard-coded.
- All metrics in the report come from `metrics_cnn.json` / `metrics_autoencoder.json` on the held-out test set.
- The threshold is chosen on the validation set, never the test set.
- `backend/tests` uses a temporary **untrained** model only to test API plumbing. It is never deployed.

## Dataset citation

Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido, Kaori Suefusa, Yohei Kawaguchi (Hitachi, Ltd.).
*MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection.* DCASE 2019 Workshop.
Zenodo, DOI [10.5281/zenodo.3384388](https://doi.org/10.5281/zenodo.3384388). Licence CC BY-SA 4.0.
