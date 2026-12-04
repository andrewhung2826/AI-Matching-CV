---
title: Intelligent Recruitment Matching System
emoji: 🎯
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Intelligent Recruitment Matching System (CV-JD AI Screener)

Production-ready, privacy-first CV-JD matching and candidate ranking platform powered by layout-aware PDF/DOCX parsing, PII anonymization, verified structured feature extraction, Multi-Source ML scoring (RandomForest 3-class + SentenceTransformer embeddings), SHAP explainability, and Human-in-the-loop (HITL) rescoring.

## Key Capabilities

- **Privacy & PII Anonymization**: Automatically reads 1-column / 2-column PDFs and DOCX resumes and masks emails, phone numbers, dates of birth, URLs, and candidate names before downstream ML/LLM processing.
- **Multi-Source 3-Class ML Scoring**: Combines multilingual semantic embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), fold-safe TF-IDF keywords, skill taxonomy overlap, experience ratios, and education matching.
- **SHAP Feature Attribution & AI Explanation**: Surfaces top positive and negative drivers behind every candidate's `[0–100]` match score (`Not Matched`, `Potential`, `Strong Match`).
- **Human-in-the-Loop Rescoring**: Recruiters can edit extracted CV skills or years of experience directly in the UI and immediately recalculate the ML + SHAP score.
- **Resilient Local Fallback**: Works out-of-the-box with zero external API keys using local ML + SHAP + structured template explanations; optionally enhanced when `GEMINI_API_KEY` is configured in Space Secrets.

## Space Configuration (Optional Secrets)

| Variable | Description | Default |
|---|---|---|
| `GEMINI_API_KEY` | Optional Google Gemini API key for LLM extraction & narrative explanations | *(unset — uses fast local heuristics + SHAP)* |
| `LLM_PROVIDER` | `"gemini"` or `"ollama"` | `"gemini"` |
| `GEMINI_MODEL` | Gemini model name | `"gemini-2.5-flash"` |
| `MAX_UPLOAD_SIZE_MB` | Maximum CV file size per upload | `5` |
