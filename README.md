# Book RAG — Ask Questions About Your Books

Upload your books and documents, then ask questions about them in plain English. Get precise, cited answers instantly — powered by AI.

---

## What It Does

You have a collection of books, PDFs, or notes. Instead of searching through them manually, you just ask:

> *"What are the key principles of machine learning?"*
> *"Summarize the main argument in chapter 3."*
> *"What does the author say about neural networks?"*

The API finds the most relevant passages across all your documents, ranks them, and generates a clear answer with source citations — telling you exactly which book and page the answer came from.

---

## How It Works (Simply)

```
Your Question
     ↓
Search across all your books (vector similarity)
     ↓
Pick the best matching passages (Cohere reranking)
     ↓
Generate a clear answer with citations (LLM)
     ↓
Answer + Sources returned
```

---

## Quick Start

### Option 1 — Run with Docker (Recommended)

No Python setup needed. Just Docker.

**1. Clone the repo**
```bash
git clone https://github.com/mgpt166/book-rag.git
cd book-rag
```

**2. Add your API keys**

Create a `.env` file in the project root:
```env
ANTHROPIC_API_KEY=your-key-here
COHERE_API_KEY=your-key-here
LANGSMITH_API_KEY=your-key-here
```

**3. Add your books**

Place PDF files into the `data/books/` folder.

**4. Index your books** (one-time setup)
```bash
# With Python venv
python scripts/ingest.py
```
This creates the `vector_store/` folder — the searchable index of your books.

**5. Build and run**
```bash
docker build -t book-rag:latest .

docker run --rm -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/vector_store:/app/vector_store" \
  book-rag:latest
```

> On Windows PowerShell, replace `$(pwd)` with `${PWD}`

**6. Ask your first question**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?"}'
```

Or in PowerShell:
```powershell
Invoke-RestMethod -Method POST -Uri http://localhost:8000/ask `
  -ContentType "application/json" `
  -Body '{"query": "What is machine learning?"}'
```

---

### Option 2 — Run Locally (Development)

```bash
git clone https://github.com/mgpt166/book-rag.git
cd book-rag

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# Install dependencies
pip install -e .

# Add your .env file, then start the server
uvicorn src.api.main:app --reload
```

---

## Example Response

```json
{
  "request_id": "abc123",
  "answer": "Machine learning is a subfield of artificial intelligence that gives computers the ability to learn from data without being explicitly programmed.",
  "sources": [
    "data/books/introduction_to_ml.pdf",
    "data/notes/ml_algorithms_notes.txt"
  ],
  "metrics": {
    "total_latency_ms": 4493
  }
}
```

The answer always tells you **which document it came from** — no hallucination, no guessing.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/ask` | POST | Ask a question about your books |
| `/health` | GET | Check if the service is running |
| `/docs` | GET | Interactive API documentation (Swagger UI) |

### `/ask` request body

```json
{
  "query": "Your question here"
}
```

Open `http://localhost:8000/docs` in your browser for the full interactive API explorer.

---

## Supported Document Types

- PDF files (`.pdf`)
- Text files (`.txt`)

Place them in `data/books/` and re-run the ingestion script to add new documents.

---

## Prerequisites

| Tool | Purpose | Required |
|---|---|---|
| Docker | Run the app in a container | For Docker setup |
| Python 3.11+ | Run locally | For local setup |
| Anthropic API key | LLM for answer generation | Yes |
| Cohere API key | Reranking for better results | Yes |
| LangSmith API key | Tracing and observability | Optional |

---

## Project Structure

```
book-rag/
├── src/
│   ├── api/          # FastAPI application
│   └── app/          # RAG pipeline (retrieval, reranking, generation)
├── scripts/          # Ingestion script to index your books
├── data/
│   └── books/        # Put your PDFs here
├── vector_store/     # Auto-generated index (created by ingestion)
├── Dockerfile        # Production container
└── config.py         # Configuration settings
```

---

## Getting API Keys

- **Anthropic** — [console.anthropic.com](https://console.anthropic.com)
- **Cohere** — [dashboard.cohere.com](https://dashboard.cohere.com)
- **LangSmith** — [smith.langchain.com](https://smith.langchain.com) (optional — for monitoring)

---

## Tech Stack

| Component | Technology |
|---|---|
| API Framework | FastAPI |
| Vector Database | ChromaDB |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace) |
| Reranking | Cohere Rerank |
| LLM | Claude (Anthropic) |
| Production Server | Gunicorn + Uvicorn |
| Container | Docker (multi-stage build) |

---

## License

MIT
