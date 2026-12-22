
# ResearchIQ – Agentic RAG Research Assistant

An intelligent research assistant powered by **Agentic Retrieval-Augmented Generation (RAG)** that plans research tasks, retrieves information from multiple sources, evaluates evidence, and generates answers with citations.

ResearchIQ combines document retrieval, web search, multi-agent orchestration, and evidence-grounded answer generation to help users investigate complex questions through an interactive research interface.

## Overview

Traditional RAG systems generally retrieve relevant documents and generate an answer in a single retrieval-and-generation process.

ResearchIQ extends this approach with an agentic workflow. Instead of relying on a single retrieval step, it uses specialized components to plan questions, select information sources, retrieve evidence, evaluate relevance, and validate generated answers.

The system supports:

- Agent-based research planning.
- Multi-source information retrieval.
- Document-based semantic search.
- Web search using Tavily.
- Hybrid document retrieval.
- Evidence grading and normalization.
- Citation validation.
- Answer completeness evaluation.
- Research execution trace.
- Interactive Streamlit dashboard.

## Key Features

### 1. Agentic Research Planning
- Breaks complex research questions into smaller sub-questions.
- Uses an LLM-powered planner to organize the research process.
- Supports structured research plans.

### 2. Multi-Source Retrieval
- Retrieves information from uploaded documents.
- Uses Tavily for external web search.
- Routes research questions to available information sources.
- Combines evidence from multiple retrieval sources.

### 3. Document Retrieval
- Supports PDF, TXT, and DOCX documents.
- Extracts and processes document content.
- Splits documents into overlapping text chunks.
- Generates semantic embeddings using Sentence Transformers.
- Stores and retrieves document embeddings through ChromaDB.
- Supports hybrid retrieval.

### 4. Evidence Evaluation
- Grades retrieved evidence for relevance.
- Normalizes evidence for downstream processing.
- Uses evidence-grounded answer generation.
- Checks answer citations against retrieved evidence.
- Evaluates answer completeness.

### 5. Answer Generation
- Uses Ollama with the Llama 3.2 1B model.
- Generates structured research answers.
- Includes supporting evidence references.
- Provides extractive fallback behavior when generation cannot complete successfully.

### 6. Interactive Dashboard
The Streamlit interface provides:
- Research question input.
- Generated research answers.
- Retrieved evidence.
- Source information.
- Agent execution trace.
- Research plan and evidence evaluation.
- Citation information and answer status.

## System Architecture

```text
                User Research Question
                          |
                          v
                Streamlit Dashboard
                          |
                          v
                 Research Orchestrator
                       LangGraph
                          |
                          v
                  Research Planner
                          |
                          v
                  Source Selection
                          |
             +------------+------------+
             |                         |
             v                         v
       Document Search             Web Search
             |                         |
             v                         v
       ChromaDB +                 Tavily Search
       Sentence Transformers
             |                         |
             +------------+------------+
                          |
                          v
                   Evidence Collection
                          |
                          v
                    Evidence Grader
                          |
                          v
                  Evidence Normalization
                          |
                          v
                  Answer Generation
                    Ollama LLM
                          |
                          v
                  Citation Validation
                          |
                          v
                Completeness Evaluation
                          |
                          v
                 Final Research Answer
                          |
                          v
                 Streamlit Dashboard
```

## Agent Workflow

ResearchIQ follows a multi-stage research workflow.

| Stage | Component | Responsibility |
|---|---|---|
| 1 | Research Planner | Breaks the question into research steps. |
| 2 | Source Router | Selects available information sources. |
| 3 | Multi-Source Retriever | Retrieves document and web evidence. |
| 4 | Evidence Grader | Evaluates retrieved evidence. |
| 5 | Evidence Normalizer | Organizes retrieved evidence. |
| 6 | Answer Generator | Generates an evidence-grounded answer. |
| 7 | Citation Validator | Checks citation references. |
| 8 | Completeness Evaluator | Evaluates answer coverage. |

The workflow makes the research process more transparent by exposing the execution trace and retrieved evidence.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Agent Orchestration | LangGraph, LangChain |
| LLM | Llama 3.2 1B |
| Local Model Runtime | Ollama |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Web Search | Tavily API |
| Backend | FastAPI |
| Frontend | Streamlit |
| Data Validation | Pydantic |
| Document Processing | PyMuPDF, PyPDF, python-docx |
| API Communication | HTTPX, Requests |
| Testing | Pytest |
| Deployment | Docker, Hugging Face Spaces |

## Project Structure

```text
ResearchIQ/
│
├── app/
│   ├── main.py
│   ├── schemas.py
│   ├── service.py
│   └── streamlit_app.py
│
├── src/
│   ├── agents/
│   │   ├── planner.py
│   │   ├── router.py
│   │   ├── retrieval.py
│   │   ├── grader.py
│   │   ├── answer_generator.py
│   │   ├── citation_validator.py
│   │   ├── completeness_evaluator.py
│   │   ├── evidence.py
│   │   ├── rewriter.py
│   │   ├── state.py
│   │   └── graph.py
│   │
│   ├── ingestion/
│   │   ├── document_loader.py
│   │   ├── text_chunker.py
│   │   └── ingest.py
│   │
│   ├── retrieval/
│   │   ├── chroma_store.py
│   │   └── hybrid_retriever.py
│   │
│   ├── tools/
│   │   ├── document_search.py
│   │   ├── web_search.py
│   │   └── database_search.py
│   │
│   ├── reliability/
│   └── api/
│
├── documents/
│   └── Knowledge base documents
│
├── data/
│   └── chroma/
│
├── tests/
│
├── benchmark/
│
├── docs/
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── start.sh
├── requirements.txt
└── README.md
```

## Installation and Local Setup

### Prerequisites

- Python 3.11 or compatible Python environment.
- Git.
- Ollama.
- At least one compatible local LLM model.
- Tavily API key for web search.

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ResearchIQ
```

### 2. Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Start Ollama

Download Ollama from:

https://ollama.com/

Pull the required model:

```bash
ollama pull llama3.2:1b
```

Start the Ollama service if it is not already running.

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```env
TAVILY_API_KEY=your_tavily_api_key

CHROMA_PERSIST_DIR=data/chroma

EMBEDDING_MODEL=all-MiniLM-L6-v2

OLLAMA_MODEL=llama3.2:1b
```

Never commit your actual `.env` file or API credentials.

### 6. Ingest Documents

Place your PDF, TXT, and DOCX documents inside the `documents/` directory.

Run:

```bash
python -m src.ingestion.ingest --directory documents
```

This processes documents, generates chunks and stores embeddings in ChromaDB.

### 7. Launch the Application

Start the Streamlit dashboard:

```bash
streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal.

## API Endpoints

ResearchIQ also includes a FastAPI backend.

Start the API server:

```bash
uvicorn app.main:app --reload
```

Available endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/research` | Submit a research question |
| GET | `/research/{task_id}` | Retrieve research task status and result |

API documentation:

```text
http://localhost:8000/docs
```

## Deployment – Hugging Face Spaces

ResearchIQ is configured for Docker-based deployment on Hugging Face Spaces.

### Deployment Architecture

```text
             Hugging Face Space
                     |
                     v
                Docker Image
                     |
          +----------+----------+
          |                     |
          v                     v
      Streamlit UI          Ollama Server
          |                     |
          |                 Llama 3.2 1B
          |
          v
     ResearchIQ Agents
          |
     +----+-----+
     |          |
     v          v
  ChromaDB    Tavily API
     |
     v
 Sentence Transformers
```

### 1. Configure the Space

Create a Hugging Face Space and select Docker as the SDK.

Space configuration in the README front matter:

```yaml
---
title: ResearchIQ
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---
```

### 2. Docker Configuration

The project includes:

- `Dockerfile` – installs Python dependencies and Ollama.
- `start.sh` – starts Ollama, downloads the LLM, initializes ChromaDB, and launches Streamlit.
- `.dockerignore` – excludes local development files from the Docker build.

### 3. Configure Secrets

In your Hugging Face Space:

1. Open Settings.
2. Navigate to Variables and Secrets.
3. Add a secret:

```text
TAVILY_API_KEY=your_actual_api_key
```

Do not store API keys in the Dockerfile or public repository.

### 4. Deploy

Push the project to the Hugging Face Space repository.

```bash
git remote add hf https://huggingface.co/spaces/kavyaponduru/ResearchIQ

git push hf main
```

Replace `Kavya Ponduru` with your Hugging Face username.

Hugging Face will build the Docker image and start the application.

**First startup:** The container downloads the Ollama model and embedding model and initializes the document index. The first launch may take longer than subsequent launches.

### 5. Deployment Considerations

- Ollama inference speed depends on the available Space hardware.
- The Llama 3.2 1B model runs locally inside the container.
- ChromaDB uses persistent local storage within the container unless persistent storage is configured.
- A container restart or rebuild may require document re-indexing.
- Tavily web search requires a valid API key.
- CPU-only inference may have higher response latency.

## Testing

Run the test suite locally:

```bash
pytest tests -v
```

ResearchIQ includes tests covering components such as:

- Planner behavior.
- Source routing.
- Document retrieval.
- Web search.
- Evidence grading.
- Citation validation.
- Answer generation.
- Graph execution.
- API behavior.

## Future Improvements

Potential extensions include:

- More advanced retrieval and reranking strategies.
- Additional research data sources.
- Improved semantic evidence evaluation.
- Richer research reports and export functionality.
- Persistent task and execution history.
- Expanded evaluation and observability.

## Limitations

ResearchIQ is an educational and portfolio demonstration of agentic RAG concepts.

- Retrieval quality depends on the indexed documents and external search results.
- Evidence grading and completeness checks use heuristic evaluation.
- Citation validation checks citation structure and evidence support indicators; it does not guarantee complete semantic entailment.
- LLM responses may occasionally use extractive fallback when generation fails.
- Web search depends on Tavily availability and API limits.
- The FastAPI task store is in-memory and is not intended for durable production workloads.

Always independently verify important information returned by the assistant.

## Author

**Kavya Ponduru**

## License

This project is licensed under the MIT License.