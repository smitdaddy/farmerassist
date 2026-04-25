# Agri-Assistant

Agri-Assistant is a multilingual Streamlit application that combines retrieval-augmented generation (RAG) with live weather and market data to support farmers with timely, localized advice.

## Features
- **Multilingual chat** with automatic language detection and translation.
- **Retrieval-augmented answers** sourced from a curated agricultural PDF knowledge base.
- **Live weather insights** summarizing current conditions, short-range forecasts, and actionable guidance.
- **Market price snapshots** with advisories to inform selling decisions.
- **Admin ingestion workflow** for rebuilding embeddings as new documents arrive.

## Prerequisites
- Python 3.10+
- A virtual environment (recommended)
- API keys:
  - `OPENWEATHER_API_KEY`
  - `MARKET_API_BASE_URL` and optional `MARKET_API_KEY`
  - `GEMINI_API_KEY` for Gemini LLM responses (optional — fallback summarization enabled)
  - `GOOGLE_APPLICATION_CREDENTIALS` pointing to a Google Cloud Translate service account (optional)

Copy `.env.example` to `.env` and fill in the values you have available.

## Installation
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Knowledge Base Ingestion
1. Drop PDFs into `data/raw_pdfs/` and update `data/manifest.sample.json` (duplicate as `manifest.json` if desired).
2. Build or refresh the vector store:
   ```powershell
   python ingestion\build_vector_store.py --pdf-dir data\raw_pdfs --store data\vector_store
   ```
   - Use `--refresh` to discard previous embeddings.
   - Override the embedding model via `--model-name` if needed.

## Running the App
```powershell
streamlit run app.py
```
- Open the provided local URL in your browser.
- Use the sidebar to set location (for weather) and crop (for market prices).
- Toggle `?debug=true` in the URL to enable verbose logging.

## Testing
Run unit tests (includes async service mocks):
```powershell
pytest
```

## Project Structure
```
app.py                         # Streamlit UI and orchestration
ingestion/build_vector_store.py # PDF loader, chunker, and FAISS builder
rag/pipeline.py                 # Retrieval pipeline with Gemini integration
services/                       # Weather, market, and translation helpers
  ├── weather.py
  ├── market.py
  └── translation.py
tests/                          # Pytest suite covering critical behaviours
```

## Troubleshooting
- If the assistant reports missing knowledge base data, re-run the ingestion step and ensure `data/vector_store/latest` points to a valid index.
- Without API credentials, weather and market panels degrade gracefully but show placeholder advisories.
- Gemini API is optional; absence triggers extractive, context-based fallback answers.
