# GraphMind AI

> **Agentic RAG & Graph Knowledge Workspace** — Turn multi-format unstructured documents into grounded, verifiable intelligence with citations, vector similarity inspection, and honest knowledge graph visualization.

[![FastAPI](https://img.shields.io/badge/FastAPI-0.141.1-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19.2-61DAFB.svg?style=flat&logo=react)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-6.0-3178C6.svg?style=flat&logo=typescript)](https://www.typescriptlang.org)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-DC2626.svg?style=flat&logo=qdrant)](https://qdrant.tech)
[![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5:3B-black.svg?style=flat)](https://ollama.com)
[![Tests](https://img.shields.io/badge/Pytest-111_Passed-success.svg?style=flat)](backend/tests)

---

## 🌟 Key Features

- **Evidence-First Grounded Answers**: Assistant responses provide inline numerical citations `[1]`, `[2]` that interactively focus and highlight source evidence cards with cosine similarity meters, page numbers, and chunk indices.
- **Intelligent Query Routing**: Dynamically classifies user queries between `Grounded RAG` (document-informed retrieval) and `Direct AI` (general reasoning), providing route transparency and confidence metrics.
- **Knowledge Library & Ingestion**: Drag & drop support for **PDF**, **PPTX**, and **TXT** files with a 50MB guardrail, chunk preview inspector, and full vector lifecycle cleanup.
- **Document Scoping**: Focus research queries onto a single document or search globally across the entire vector knowledge base.
- **Honest Knowledge Graph**: Interactive SVG canvas displaying real document hubs and chunk satellites with zoom, pan, search filtering, and node inspection.
- **Vector Explorer Workbench**: Developer and research playground with configurable Top-K slider (1–20), cosine similarity meters, and raw point metadata.
- **System Diagnostics**: Built-in modal displaying live backend status, Qdrant collection statistics, and Ollama model configuration.

---

## 🏗️ Architecture

```
                    ┌──────────────────────────────┐
                    │      GraphMind Web UI        │
                    │   React 19 + TypeScript      │
                    │   Vite + Responsive CSS      │
                    └──────────────┬───────────────┘
                                   │ HTTPS / REST
                                   ▼
                    ┌──────────────────────────────┐
                    │    GraphMind API Backend     │
                    │   FastAPI + Pydantic v2      │
                    │   Query Router + RAG Pipeline│
                    └───────┬──────────────┬───────┘
                            │              │
             Embeddings &   │              │ Inference
             Vector Search  ▼              ▼ (Prompt + Context)
                    ┌──────────────┐ ┌──────────────┐
                    │ Qdrant Store │ │ Ollama LLM   │
                    │ (Docker /    │ │ (qwen2.5:3b  │
                    │  Cloud)      │ │  Local/Host) │
                    └──────────────┘ └──────────────┘
```

---

## 💻 Tech Stack

| Component | Technology | Description |
|---|---|---|
| **Frontend** | React 19, TypeScript, Vite | Dark obsidian SaaS workspace with Lucide icons |
| **Backend** | FastAPI, Uvicorn, Pydantic Settings | Asynchronous REST API with non-blocking endpoints |
| **Embeddings** | SentenceTransformers (`all-MiniLM-L6-v2`) | Local 384-dimensional dense semantic embeddings |
| **Vector DB** | Qdrant | Fast vector indexing with cosine distance and payload filtering |
| **LLM Engine** | Ollama (`qwen2.5:3b`) | Bounded, deterministic local generative model |
| **Testing** | Pytest (111 tests), Oxlint | Automated reliability, lifecycle, and lint suites |

---

## 📁 Project Structure

```text
graphmind-ai/
├── backend/
│   ├── app/
│   │   ├── cache/            # In-memory LRU cache
│   │   ├── core/             # Settings & centralized service singletons
│   │   ├── llm/              # Ollama client & prompt orchestration
│   │   ├── models/           # Pydantic schemas & response contracts
│   │   ├── rag/              # Grounded RAG service & context truncation
│   │   ├── retrieval/        # Retrieval service & document filters
│   │   ├── routers/          # FastAPI routes (/documents, /search, /rag, /query)
│   │   ├── routing/          # Query router (Direct vs Document)
│   │   ├── services/         # Embedding & Qdrant vector store integrations
│   │   └── main.py           # FastAPI application & CORS configuration
│   └── tests/                # 111 Pytest unit & integration tests
├── frontend/
│   ├── src/
│   │   ├── api/              # API client with error handling & trailing slash normalization
│   │   ├── components/       # UI workspaces (Ask, Library, Graph, Quizzes, Vector Tools)
│   │   ├── context/          # AppContext state & navigation
│   │   ├── types/            # TypeScript interfaces matching backend models
│   │   └── index.css         # Obsidian design system tokens & animations
│   ├── package.json          # Frontend dependencies & scripts
│   └── vite.config.ts        # Vite configuration
├── docker-compose.yml        # Qdrant & FastAPI stack definition
├── Dockerfile                # Production containerfile for FastAPI backend
├── .env.example              # Backend environment template
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🚀 Local Development Setup

### Prerequisites

1. **Python 3.11+**
2. **Node.js 18+ & npm**
3. **Docker** (for Qdrant vector database)
4. **Ollama** with `qwen2.5:3b` model installed

---

### Step 1: Clone & Configure

```bash
git clone https://github.com/yashwanth15-15/graphmind-ai.git
cd graphmind-ai

# Copy environment templates
cp .env.example .env
cp frontend/.env.example frontend/.env
```

---

### Step 2: Start Qdrant Vector Store

```bash
docker compose up -d qdrant
```

Verify Qdrant is running at `http://localhost:6333`.

---

### Step 3: Start Ollama LLM

Ensure Ollama is running and pull the default model:

```bash
ollama serve
ollama pull qwen2.5:3b
```

---

### Step 4: Start Backend API

```powershell
# Windows PowerShell
$env:PYTHONPATH="D:\Uptoskills\graphmind-ai"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Linux / macOS
export PYTHONPATH=.
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend will be available at `http://127.0.0.1:8000` with Swagger docs at `http://127.0.0.1:8000/docs`.

---

### Step 5: Start Frontend

```bash
cd frontend
npm install
npm run dev
```

Open your browser at `http://localhost:5173`.

---

## ⚙️ Environment Variables

### Backend (`.env`)

| Variable | Default | Description |
|---|---|---|
| `ENVIRONMENT` | `development` | Deployment environment (`development` / `production`) |
| `DEBUG` | `false` | Enable verbose debugging & OpenAPI docs in production |
| `PORT` | `8000` | HTTP port for FastAPI |
| `HOST` | `0.0.0.0` | Bind host address |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated list of allowed frontend origins |
| `LLM_PROVIDER` | `ollama` | LLM inference backend |
| `LLM_MODEL` | `qwen2.5:3b` | Local model name in Ollama |
| `LLM_TEMPERATURE` | `0.0` | Generation temperature for deterministic output |
| `LLM_NUM_PREDICT` | `256` | Maximum token limit per generation |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama daemon endpoint |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Dense vector embedding model |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant vector database URL |
| `QDRANT_API_KEY` | `""` | Optional API key for secured Qdrant instances |
| `QDRANT_COLLECTION` | `graphmind_documents` | Collection name for document chunks |
| `MAX_UPLOAD_FILE_SIZE_MB` | `50` | Maximum file size for document ingestion |

### Frontend (`frontend/.env`)

| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Base URL pointing to GraphMind FastAPI backend |

---

## 🧪 Testing & Verification

### Run Backend Pytest Suite (111 tests)

```powershell
# Windows PowerShell
$env:PYTHONPATH="D:\Uptoskills\graphmind-ai"
.\.venv\Scripts\python.exe -m pytest backend\tests -v

# Linux / macOS
PYTHONPATH=. pytest backend/tests -v
```

### Run Frontend Production Build & Lint

```bash
cd frontend
npm run build
npm run lint
```

---

## 🚢 Production Deployment Strategy

```
┌────────────────────────────────┐       ┌────────────────────────────────┐
│   Vercel / Netlify / Cloudflare│       │ Docker / Cloud Run / VPS       │
│   Frontend SPA (Vite + React)  │──────▶│ Backend API (FastAPI)          │
│   VITE_API_BASE_URL=https://...│ HTTPS │ CORS_ORIGINS=https://app...    │
└────────────────────────────────┘       └──────────────┬─────────────────┘
                                                        │
                                         ┌──────────────┴─────────────────┐
                                         │                                │
                                         ▼                                ▼
                         ┌──────────────────────────────┐ ┌──────────────────────────────┐
                         │ Qdrant Vector Service        │ │ Ollama Inference Server      │
                         │ (Docker on VPS / Managed)    │ │ (GPU/CPU Instance Host)      │
                         └──────────────────────────────┘ └──────────────────────────────┘
```

1. **Frontend**: Deploy the `frontend/` directory to **Vercel** or **Cloudflare Pages**. Configure `VITE_API_BASE_URL` in project environment settings.
2. **Backend**: Build and deploy the container using the included `Dockerfile` to **AWS ECS**, **GCP Cloud Run**, **Render**, or a **Docker VPS**.
3. **Qdrant**: Run Qdrant with persistent disk storage (`docker-compose.yml`) or connect to a managed **Qdrant Cloud** cluster using `QDRANT_URL` and `QDRANT_API_KEY`.
4. **Ollama**: Run Ollama on a GPU-accelerated VPS / dedicated machine with `qwen2.5:3b` pulled, and set `OLLAMA_URL` in backend environment variables.

---

## 📄 License

MIT License. Designed for modern agentic AI workflows and verifiable knowledge retrieval.
