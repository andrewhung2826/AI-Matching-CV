# Deployment Guide: Split Architecture (Vercel + Cloud API) & Docker

This project supports two production deployment architectures while keeping one-click local execution via `start_app.bat` (`http://localhost:8000`).

> **Security Note:** `.dockerignore` and `.gitignore` exclude `.env`, `.venv/`, raw datasets, tests, and local SQLite files so secrets/API keys are never committed or baked into builds.

---

## Option A (Recommended): Split Frontend (Vercel) + Backend API (Render / Railway / Azure)

Splitting the static UI onto Vercel's edge CDN makes the web interface load instantaneously, lets you iterate on `frontend/` independently, and routes ML/SHAP API calls cleanly to your Python container backend.

### 1. Deploy Backend API (`Render`, `Railway`, or `Azure Container Apps`)

1. Ensure `models/matcher_bundle.joblib` (~14.9 MB) is pushed to your Git repository.
2. Deploy from the root `Dockerfile`:
   - **Render (Blueprint):** Connect this repo on [Render](https://dashboard.render.com/) -> **New Blueprint Instance** -> Render automatically picks up `render.yaml` (`runtime: docker`, `healthCheckPath: /api/health`).
     > Note on RAM: Loading CPU PyTorch + `paraphrase-multilingual-MiniLM-L12-v2` + RandomForest/SHAP typically uses ~500–700 MB RAM; if Render Free (512 MB) hits OOM on cold start, use Railway/Azure/Starter tier (>= 1 GB RAM) or Hugging Face Spaces CPU Basic (16 GB RAM).
   - **Railway / Azure Container Apps:** Point to the repo root `Dockerfile`. The container binds `0.0.0.0:${PORT:-7860}` automatically.
3. Configure Backend environment variables:
   - `CORS_ORIGINS`: set to your Vercel domain after Step 2 (e.g. `https://your-app.vercel.app`), or keep `*` during initial testing.
   - `GEMINI_API_KEY` *(optional)*: if omitted, the API falls back cleanly to fast local heuristics + ML + SHAP.
4. Copy your public Backend HTTPS URL (for example `https://ml-llm-matching-api.onrender.com`) and verify `GET <BACKEND_URL>/api/health` returns `{"status": "ok", ...}`.

### 2. Deploy Frontend (`Vercel`)

1. Open [frontend/config.js](file:///d:/ML-LLM-Matching/frontend/config.js) and replace `"https://REPLACE_WITH_YOUR_BACKEND_URL"` with your actual Backend HTTPS URL (no trailing slash):
   ```js
   window.APP_CONFIG = {
     API_BASE_URL:
       window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
         ? ""
         : "https://ml-llm-matching-api.onrender.com",
   };
   ```
   *(Running locally at `http://localhost:8000` still keeps `API_BASE_URL = ""` automatically so `start_app.bat` continues working seamlessly.)*
2. Import the repository into [Vercel](https://vercel.com/new):
   - Set **Framework Preset** to `Other`
   - Set **Root Directory** to `frontend`
   - Leave Build Command empty; [frontend/vercel.json](file:///d:/ML-LLM-Matching/frontend/vercel.json) is already configured (`cleanUrls: true` and `no-cache` headers on `/config.js`).
3. Click **Deploy** and open your `https://<project>.vercel.app` URL.
4. *(Recommended)* Update `CORS_ORIGINS` on your Backend to `https://<project>.vercel.app` instead of `*`.

---

## Option B: All-in-One Hugging Face Spaces (Docker SDK)

Hugging Face Spaces CPU Basic includes **16 GB RAM** for free, making it ideal when hosting the full backend + MiniLM embeddings + frontend together in one container.

1. Create a Space (`https://huggingface.co/new-space`) with **Docker -> Blank**.
2. Push your repository using [README_HF.md](file:///d:/ML-LLM-Matching/README_HF.md) as the Space's `README.md` (use Git LFS for `*.joblib`):
   ```bash
   git clone https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<YOUR_SPACE_NAME> ../hf-space-deploy
   cd ../hf-space-deploy
   git lfs install
   git lfs track "*.joblib"
   git add .gitattributes

   # Copy runtime project files (PowerShell example, never copy .env or .venv)
   robocopy d:\ML-LLM-Matching . /E /XD .git .venv venv __pycache__ .pytest_cache data\raw reports tests /XF .env .env.local recruitment.db *.log
   Copy-Item d:\ML-LLM-Matching\README_HF.md README.md -Force

   git add .
   git commit -m "Deploy Intelligent Recruitment Matching System"
   git push
   ```
3. *(Optional)* Set `GEMINI_API_KEY` in Space **Settings -> Variables and secrets**.
4. Once built, access your public app at `https://<YOUR_HF_USERNAME>-<YOUR_SPACE_NAME>.hf.space`.

---

## Option C: Local Development (`start_app.bat` & Local Docker)

- **Windows one-click local run:** Double-click `start_app.bat` and open `http://localhost:8000`.
- **Local Docker test:**
  ```bash
  docker build -t recruitment-matcher:latest .
  docker run --rm -p 7860:7860 recruitment-matcher:latest
  # Open http://localhost:7860 (or pass -e GEMINI_API_KEY=... for LLM mode)
  ```
