# Presentation (10–12 slides) and live demo script

## Slides

| # | Slide | Content | Presenter |
|---|---|---|---|
| 1 | Title | PumpPulse, team, course, deployment URL | Any |
| 2 | Problem | Reactive pump maintenance → outages and costly repairs; who is affected | Member 3 |
| 3 | Why deep learning | Normal vs abnormal spectrogram image; noise makes simple rules fail | Member 1 |
| 4 | Dataset | MIMII pump, 6 dB, real counts table, licence, split | Member 1 |
| 5 | Model | CNN architecture diagram, training setup | Member 1 |
| 6 | Results | Real test metrics, confusion matrix, CNN vs autoencoder table | Member 1 |
| 7 | Architecture | React → FastAPI → preprocessing → CNN → SQLite diagram | Member 2 |
| 8 | Backend & API | Endpoints, validation, security, latency measured | Member 2 |
| 9 | Live demo | (switch to browser) | Member 3 + 2 |
| 10 | Deployment & testing | Platforms, test table, limitations | Member 3 |
| 11 | Business model | Customers, pricing tiers, costs, BMC | Member 3 |
| 12 | Conclusion & future work | Limitations, pilot plan, next features | All |

## Before the demo (checklist)

- [ ] Open `/api/health` on the Space 5 minutes before, so it is awake and shows `model_loaded: true`
- [ ] Have `demo_samples/` from Drive downloaded locally; choose one normal and one abnormal **test-set** clip and
      check beforehand (with `predict_file.py`) what the model really predicts for them
- [ ] Create a demo account (or register live)
- [ ] Backup: screen recording of a full run, in case the internet fails

## Demo script (about 4 minutes)

1. **Open the website** (Vercel URL): explain the home page in one sentence.
2. **Log in** with the demo account (or register live).
3. **Register a pump:** Pumps → "Hostel Block A main pump", "Ground floor pump room", Centrifugal → Register.
4. **Upload a normal recording:** Analyse → pick the pump → choose the normal test clip → play it briefly → Run analysis.
5. **Show the prediction:** label, confidence, anomaly probability vs threshold, spectrogram, processing time.
   Mention the clip was held out from training.
6. **Upload an abnormal recording** the same way.
7. **Show the anomaly result:** red result card, "maintenance alert created".
8. **History:** both analyses with timestamps and probabilities; filter by pump.
9. **Dashboard & alerts:** counts, pump status table; Alerts page → "Mark inspected" to show the workflow.

If a clip is misclassified live, say so: it is a genuine model output, and you can point to the confusion matrix for the
measured error rate. Never swap in a clip just because it "works" without stating it.

## Likely individual questions to prepare

- Why log-Mel spectrograms? Why channel 0? Why 6 dB?
- How was the threshold chosen, and why not on the test set?
- What is class imbalance and how did you handle it?
- Precision vs recall: which matters more for maintenance, and why?
- How does the backend make sure preprocessing matches training?
- How are passwords stored? What does the JWT token contain?
- What happens to the database when the free Space restarts?
- How would you adapt the model to a customer's own pump?
