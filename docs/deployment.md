# Deployment guide

| Part | Platform | Why |
|---|---|---|
| FastAPI backend + model + SQLite | **Render** free web service (native Python) | Free; runs a long-lived Python server; public HTTPS URL |
| React frontend | **Netlify** free plan (Vercel works too, section 3b) | Builds Vite apps from GitHub; free HTTPS URL |

Free-tier rules change, so check them before the demo. As of December 2026:

- **Render free web service:** 512 MB RAM, 0.1 CPU, 750 free hours a month. It spins down after 15 minutes
  without traffic, and the next request takes about a minute to wake it. The filesystem is ephemeral.
- **Measured fit:** the backend uses about 345 MB of RAM with the model loaded and a prediction made (measured
  locally), so it fits in 512 MB.
- **Why not Hugging Face Spaces?** Hugging Face now requires a paid plan (PRO) to create Docker or Gradio Spaces
  on CPU. `backend/Dockerfile` is kept for anyone who has PRO or another Docker host.
- **Why not the backend on Netlify?** Netlify hosts static sites and short serverless functions; it cannot run a
  long-lived Python server with PyTorch.

> **Important limitation:** on Render's free plan the disk is wiped whenever the service restarts, redeploys or spins
> down, so the SQLite database (users, pumps, history) is lost. That is fine for a demo: wake the service, register and
> run the demo in one session. For a real product, use a paid instance with a persistent disk
> (`DATABASE_PATH=/var/data/pumppulse.db`) or a hosted database.

---

## 0. Before you deploy (local checks)

1. `backend/model/pumppulse_cnn.pt` exists (from `ml/03_train_cnn.ipynb` or `ml/run_local.py`).
2. Backend tests pass: `cd backend` then `.venv\Scripts\python -m pytest -v`.
3. `.venv\Scripts\python predict_file.py ..\demo_samples\id_00_normal_00000391.wav ..\demo_samples\id_00_abnormal_00000014.wav`
   gives NORMAL and ABNORMAL.
4. The frontend works locally against the local backend (see README).

## 1. Put the code on GitHub

Render and Netlify both deploy from a GitHub repository. Create an empty repository on github.com (e.g. `pumppulse`,
no README), then from the project folder:

```bash
git init
git add .
git commit -m "PumpPulse initial version"
git branch -M main
git remote add origin https://github.com/<your-username>/pumppulse.git
git push -u origin main
```

The `.gitignore` excludes `node_modules`, virtual environments, `.env` files, the local database and the dataset.
The model file (395 KB) and the 16 demo clips (about 40 MB) are small enough to commit.

## 2. Deploy the backend on Render

`render.yaml` in the project root already describes the service: root folder `backend`, Python 3.11, build
`pip install -r requirements.txt`, start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, health check
`/api/health`, and a generated `SECRET_KEY`.

1. Sign up at render.com with your GitHub account.
2. **New → Blueprint** → connect GitHub if asked → choose the `pumppulse` repository.
3. Render reads `render.yaml` and shows the `pumppulse-api` service on the **Free** plan.
   It asks for a value for `CORS_ORIGINS`: enter `http://localhost:5173` for now (you change it in step 4).
4. Click **Apply** (or **Deploy Blueprint**). The first build takes about 5–10 minutes because PyTorch is large.
   Watch it in the service's **Logs**.
5. When the status shows **Live**, open `https://pumppulse-api.onrender.com/api/health` (Render shows your exact URL
   at the top of the service page; it may have a suffix such as `pumppulse-api-x1y2.onrender.com`).
   It must show `"model_loaded": true` and `"threshold": 0.34`. API docs: the same address ending in `/docs`.

**Without the Blueprint (manual):** New → Web Service → pick the repo → Language **Python 3**, Root Directory
`backend`, Build Command `pip install -r requirements.txt`, Start Command
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`, Instance Type **Free**. Under Environment add `PYTHON_VERSION` =
`3.11.11`, `SECRET_KEY` = a long random string (`python -c "import secrets; print(secrets.token_hex(32))"`) and
`CORS_ORIGINS`.

## 3. Deploy the frontend on Netlify

`frontend/netlify.toml` holds the build command, output folder, Node version and the redirect that makes page
refreshes on routes like `/dashboard` work. `frontend/public/_redirects` does the same for drag-and-drop deploys.

**Option A — from GitHub (recommended: redeploys on every push)**

1. Sign in at netlify.com with GitHub → **Add new site → Import an existing project → GitHub** → pick `pumppulse`.
2. **Base directory:** `frontend`. Netlify reads the rest from `netlify.toml`.
3. **Environment variables:** `VITE_API_URL` = your Render URL, e.g. `https://pumppulse-api.onrender.com`
   (no trailing slash).
4. Click **Deploy**. You get a URL such as `https://pumppulse-xyz.netlify.app`. Rename it under
   Site configuration → Change site name (e.g. `pumppulse-cds301.netlify.app`).

**Option B — drag and drop (no GitHub needed for the frontend)**

1. Put the backend URL in `frontend/.env`: `VITE_API_URL=https://pumppulse-api.onrender.com`
2. Build: `cd frontend` then `npm run build`.
3. Go to app.netlify.com/drop and drag the **`frontend/dist`** folder (not the whole `frontend` folder) onto the page.
4. Every later change means building again and dragging `dist` again.

> `VITE_` variables are baked in at build time. If you change `VITE_API_URL`, trigger a new deploy
> (Deploys → Trigger deploy → Deploy site), or rebuild and drag again for Option B.

## 3b. Alternative: Vercel

Sign in at vercel.com with GitHub → **Add New → Project** → import `pumppulse` → Root Directory `frontend` →
Environment Variable `VITE_API_URL` = your Render URL → **Deploy**. `frontend/vercel.json` handles page refreshes.

## 4. Connect them (CORS)

On Render: service → **Environment** → edit `CORS_ORIGINS` to

```
https://pumppulse-cds301.netlify.app,http://localhost:5173
```

(your real Netlify URL, comma-separated, no spaces or trailing slashes) → **Save changes**. Render redeploys.

## 5. Test the deployed application

Open `/api/health` on Render first and wait until it answers: a sleeping free service needs about a minute to wake.

| # | Test | Expected |
|---|---|---|
| 1 | Open `/api/health` on Render | `model_loaded: true`, threshold 0.34, test metrics |
| 2 | Open the Netlify URL | Home page loads |
| 3 | Register, log out, log in | Dashboard opens; wrong password shows an error |
| 4 | Register a pump | Appears in the pump list |
| 5 | Upload a **test-set normal** clip from `demo_samples/` | Result page shows the model's prediction and spectrogram |
| 6 | Upload a **test-set abnormal** clip | Result shown; an alert appears on the Alerts page |
| 7 | Upload a `.txt` / very short wav | Clear error message, nothing saved |
| 8 | History and Dashboard | Show the uploads above with correct counts |
| 9 | Latency | Note `processing_ms` on the result page (slower than on a laptop: the free plan has 0.1 CPU) |
| 10 | Phone | Open the Netlify URL on a phone; pages remain usable |

Record which results matched the true labels; that is your deployment test evidence for the report. Use genuine
model outputs only. If a demo clip is misclassified, report it honestly as an incorrect prediction.

## 6. Common deployment errors

| Symptom | Cause | Fix |
|---|---|---|
| Frontend shows "Cannot reach the PumpPulse server" | Wrong `VITE_API_URL`, or Render service asleep or still building | Open `/api/health` and wait for it; check the URL; redeploy Netlify after changing the variable |
| Browser console: "blocked by CORS policy" | Netlify URL missing from `CORS_ORIGINS` | Add the exact origin (https, no trailing `/`) on Render and save |
| `/api/health` shows `model_loaded: false` | `backend/model/pumppulse_cnn.pt` not in GitHub | `git add backend/model/pumppulse_cnn.pt`, commit, push |
| Render build fails at `pip install` | Network hiccup, or wrong Python version | Check Logs; set `PYTHON_VERSION` to `3.11.11`; Manual Deploy → Clear build cache & deploy |
| Render log: "Out of memory" / instance restarts | Over 512 MB RAM | Make sure only one worker runs (the start command above); tell us and we can slim the backend further |
| 404 "Page not found" when refreshing `/dashboard` on Netlify | Base directory not `frontend`, or `dist` built without `_redirects` | Set Base directory to `frontend`; rebuild |
| Users and history disappeared | Free service restarted or spun down (ephemeral disk) | Expected on free tier; register again before the demo |
| Upload returns 413 | File > 20 MB | Use a ~10 s clip; MIMII clips are ~2.5 MB |

## 7. Cost, security and scalability notes (for the report)

- **Cost:** both platforms are used on free plans, so the prototype costs nothing to host. See `docs/commercialization.md` for production estimates.
- **Security:** passwords are salted PBKDF2 hashes; API access uses signed JWT tokens; each user only sees their own pumps;
  uploads are type-, size- and content-checked; HTTPS is provided by both platforms; `SECRET_KEY` is generated by Render, not in code.
- **Limitations:** ephemeral SQLite on the free plan; one small instance (0.1 CPU, 512 MB); the service sleeps after
  15 minutes idle and takes about a minute to wake; model trained on one dataset (MIMII, 4 pump models), so accuracy on
  other pumps and microphones is unknown until validated with real customer recordings.
- **Scaling path:** a paid instance with a persistent disk or managed PostgreSQL, object storage for recordings, and more instances.
