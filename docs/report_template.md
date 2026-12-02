# PumpPulse — Project report template (12–15 pages)

Fill every `[FILL: …]` with **real** outputs from your notebooks and deployed app. Never type numbers that did not come
from a run. Sections follow the CDS301 marking scheme.

**Title page:** PumpPulse: An Intelligent Deep Learning-Based Water Pump Anomaly Detection System · CDS301 · team names & roll numbers · deployment URL · GitHub URL

## 1. Problem identification and market analysis (Task 1, ~2 pages)
- Problem: reactive pump maintenance in hostels, apartments, hospitals, small industries; consequences (outages, emergency repairs).
- Stakeholders and users: facility managers, maintenance technicians, residents/patients.
- Measurable impact: number of failures caught early, outage hours avoided (to be measured in a pilot; say so).
- Existing solutions and limits: manual inspection, vibration monitoring (see `commercialization.md` §3).
- Why deep learning: see `commercialization.md` §1. Include one normal vs abnormal spectrogram figure (`mel_normal_vs_abnormal.png`).

## 2. Related work (~1 page)
- MIMII dataset paper: Purohit et al., "MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection", DCASE 2019 Workshop, arXiv:1909.09347.
- Autoencoder baseline used with MIMII (github.com/MIMII-hitachi/mimii_baseline).
- CNNs on log-Mel spectrograms for audio classification (cite one survey or paper you read).

## 3. Dataset and preprocessing (~2 pages)
- Source: Zenodo record 3384388, DOI 10.5281/zenodo.3384388, CC BY-SA 4.0; file used: `6_dB_pump.zip` (7.7 GB, MD5 verified).
- Inventory table from notebook 01 Cell 5: `[FILL: counts per machine id × normal/abnormal]`.
- Audio properties from Cell 6: `[FILL: sample rate, channels, durations]`.
- Preprocessing: channel 0 → pad/trim to `[FILL]` s → log-Mel (n_fft 1024, hop 512, 64 Mel bands) → standardise with train mean/std.
- Split: stratified 70/15/15 by machine id and label, seed 42: `[FILL: table from notebook 02 Cell 3]`.
- Ethics: public licensed data; no personal data; limitation that it contains only 4 pump models and only 6 dB SNR used.

## 4. Model design (~2 pages)
- CNN architecture diagram/table: 4 × (Conv3×3 → BatchNorm → ReLU → MaxPool2) with 16/32/64/128 filters → global average pool → dropout 0.3 → 1 output (sigmoid).
  Parameters: `[FILL from notebook 03 Cell 3]`.
- Justification: spectrograms are image-like, CNNs learn local time–frequency patterns; small model → fast CPU inference, cheap hosting.
- Training: BCE loss with class weight (imbalance), Adam lr 1e-3, batch 32, early stopping (patience 6), threshold chosen on validation F1.
- Autoencoder: trained on normal clips only; anomaly score = reconstruction MSE.

## 5. Results (~2 pages)
- Training curves (`training_curves.png`).
- Test metrics table (from `metrics_cnn.json`): accuracy `[FILL]`, precision `[FILL]`, recall `[FILL]`, F1 `[FILL]`, ROC-AUC `[FILL]`, threshold `[FILL]`.
- Confusion matrix figure (`confusion_matrix_cnn.png`).
- Per-pump accuracy (Cell 9) and **examples of correct and incorrect predictions** with file names and probabilities.
- Comparison with autoencoder (`model_comparison.csv`) and discussion of why one performs better and the trade-off
  (the autoencoder needs no fault examples, which matters for new customers).
- Error analysis: which pump ids / cases fail and possible reasons.

## 6. System design (~2 pages)
- Architecture diagram: User → React (Vercel) → FastAPI (Hugging Face Space) → preprocessing → CNN → SQLite → response → dashboard.
- Database schema: users, pumps, predictions, alerts (see `backend/app/db_models.py`).
- API endpoint table (from `/docs`).
- Frontend pages with screenshots (home, dashboard, upload, result, history, alerts).
- Validation and error handling (file type/size/length, auth, per-user data isolation).

## 7. Testing and deployment (~2 pages)
- Automated backend tests (`pytest -v` output screenshot).
- Functional test table from `deployment.md` §5 with actual outcomes.
- Inference latency: `[FILL: processing_ms from several uploads, model-only ms from notebook 03 Cell 10]`.
- Deployment steps, URLs, configuration; cost, security, scalability, limitations.

## 8. Commercialization (~2 pages)
- Summarise `commercialization.md`; include the Business Model Canvas.

## 9. Conclusion and future work (½ page)

## 10. Team contributions
| Member | Responsibilities | Files |
|---|---|---|
| Member 1 | Dataset, preprocessing, CNN, autoencoder, evaluation | `ml/` |
| Member 2 | Backend, database, model integration, tests | `backend/` |
| Member 3 | Frontend, deployment, commercialization | `frontend/`, `docs/` |

## References
Cite: MIMII dataset (Zenodo DOI + DCASE paper), PyTorch, Librosa, FastAPI, React, SQLite, scikit-learn, hosting platforms, and any market sources used.
