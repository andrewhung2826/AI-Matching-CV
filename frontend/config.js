// Leave empty string "" when running locally (same origin with FastAPI at http://localhost:8000).
// When deploying Frontend separately to Vercel, replace with your Backend API URL,
// e.g. "https://ml-llm-matching-api.onrender.com" (no trailing slash).
window.APP_CONFIG = {
  API_BASE_URL:
    window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
      ? ""
      : "https://REPLACE_WITH_YOUR_BACKEND_URL",
};
