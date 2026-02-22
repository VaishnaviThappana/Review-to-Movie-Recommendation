# Review-to-Movie Recommendation Engine (LLM-powered)

Production-ready web app that converts a free-text movie review into top movie recommendations based on semantic similarity, sentiment alignment, and LLM-driven explainability.

## Tech Stack

- Python
- FastAPI
- HuggingFace Transformers
- Sentence-Transformers
- ChromaDB (persistent vector DB)
- FAISS (fast cosine similarity retrieval)
- Pandas
- HTML/CSS/JavaScript frontend

## Project Structure

```text
review-to-movie-recommender/
|
|- data/raw/tmdb_5000_movies.csv
|- src/
|  |- embeddings.py
|  |- sentiment.py
|  |- vectordb.py
|  |- recommender.py
|  |- explainability.py
|  |- llm_pipeline.py
|- api/main.py
|- frontend/index.html
|- frontend/styles.css
|- frontend/app.js
|- requirements.txt
|- README.md
|- .gitignore
```

## Features

1. Dataset Loader
- Loads TMDB 5000 movies via Pandas
- Uses `overview` as semantic source
- Cleans missing overviews and titles

2. Embedding Pipeline
- `all-MiniLM-L6-v2` SentenceTransformer embeddings
- Normalized vectors for cosine-compatible search
- Stored in ChromaDB and indexed in FAISS
- Persisted locally in `data/vector_store/`

3. Vector Search
- Encodes user review
- Runs FAISS similarity search
- Returns top candidates quickly

4. Sentiment Analysis
- DistilBERT sentiment model (`distilbert-base-uncased-finetuned-sst-2-english`)
- Aligns candidate ranking to user sentiment intent

5. LLM Integration
- Uses OpenAI-compatible API if `OPENAI_API_KEY` is set
- Falls back to local HuggingFace FLAN-T5 pipeline
- Extracts themes and generates recommendation explanations

6. Performance
- Precomputes and caches embeddings (`data/cache/movie_embeddings.npy`)
- Caches processed movie sentiment (`data/cache/processed_movies.csv`)
- Reuses persisted Chroma+FAISS index across runs

## API

### `POST /recommend`

Request body:

```json
{
  "review": "I love dark psychological thrillers with morally grey villains"
}
```

Response body:

```json
{
  "recommendations": [
    {
      "title": "...",
      "score": 0.8123,
      "explanation": "Recommended because ..."
    }
  ]
}
```

### `GET /health`
Returns service status.

## Setup Instructions

### 1. Create virtual environment

Windows PowerShell:

```powershell
cd review-to-movie-recommender
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
cd review-to-movie-recommender
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure optional OpenAI-compatible LLM (optional)

```bash
# PowerShell
$env:OPENAI_API_KEY="your_api_key"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"   # optional
$env:LLM_MODEL="gpt-4o-mini"                        # optional
```

If `OPENAI_API_KEY` is not set, local HuggingFace FLAN-T5 fallback is used.

### 4. Run backend

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Serve frontend

Use any static server from `frontend/`.

Python built-in server:

```bash
cd frontend
python -m http.server 5500
```

Open:
- `http://127.0.0.1:5500`

Backend endpoint expected by frontend:
- `http://127.0.0.1:8000/recommend`

## Notes

- First startup can be slow due to model downloads and initial index creation.
- Subsequent runs are faster because cache and vector indices are persisted.
- For production deployment, use a process manager and persistent volume for `data/cache/` and `data/vector_store/`.
