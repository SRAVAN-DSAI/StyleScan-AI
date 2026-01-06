# StyleScan AI

StyleScan AI is a full-stack Multimodal RAG (Retrieval-Augmented Generation) system designed for automated fashion valuation. It leverages Computer Vision, Vector Search, and Agentic Reasoning to estimate market value and provide contextual analysis for fashion items.

## Architecture
* **Computer Vision:** `CLIP-ViT-B-32` for embedding generation.
* **Vector Database:** Qdrant for semantic similarity search.
* **Predictive Model:** XGBoost Regressor trained on visual embeddings and metadata.
* **Agentic Reasoning:** Llama 3.2 (via Ollama) for generating valuation reports.
* **Live Market Data:** DuckDuckGo Search integration for real-time price validation.

## Tech Stack
* **Frontend:** Streamlit
* **Backend:** FastAPI, Uvicorn
* **Infrastructure:** Docker Compose

## Setup
1.  Ensure Docker and Docker Compose are installed.
2.  Run `docker compose up -d --build`.
3.  Access the frontend at `http://localhost:8501`.
