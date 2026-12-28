# FinSight AI — Multi-Agent Financial Research & Document Intelligence

FinSight AI is a Python-based financial research platform that combines market data, financial news, web research and company-specific PDF documents into structured research reports. It uses a LangGraph workflow to coordinate specialized LLM-powered research, analysis, report-writing and review stages, with an interactive Streamlit interface.

The project is intended for research, education and experimentation. It is not an automated trading system or a substitute for professional financial advice.

## Features

- **Company research:** Search using a company name or stock ticker and resolve it to market data.
- **Market and fundamental analysis:** Retrieve stock history, financial information and technical indicators, including RSI, using yfinance and Pandas.
- **Financial news:** Fetch relevant headlines using Tavily, classify sentiment as positive, neutral or negative, and extract article content when available.
- **Multi-stage AI research:** Combine market data, news, web research and uploaded documents through a stateful LangGraph pipeline powered by Groq.
- **Document intelligence (RAG):** Upload, manage and query PDFs; retrieve relevant passages with source filenames and page references.
- **Company-specific retrieval:** Filter research document retrieval by company ID to prevent mixing unrelated company documents.
- **Report generation and critic review:** Produce structured research reports and separate LLM-generated feedback.
- **Persistent storage:** Store research results and document metadata using PostgreSQL, SQLAlchemy and pgvector.
- **Interactive dashboard:** View market metrics, price charts, sentiment, research results and workflow progress through Streamlit and Plotly.
- **Command-line execution:** Run the financial research pipeline directly from the terminal.

## Application Screenshots

The screenshots below show a local demonstration of the stock research and document intelligence workflows, not independently verified market data or performance benchmarks.

### Stock research and workflow progress

![Company search and completed research progress](docs/screenshots/01-stock-research.webp)

### Market dashboard

![Market indicators and interactive candlestick chart with moving averages](docs/screenshots/02-market-dashboard.webp)

### News sentiment

![Sentiment indicator and classified news headlines](docs/screenshots/03-news-sentiment.webp)

### PDF upload and indexing

![Financial document upload form and indexing statistics](docs/screenshots/04-document-upload.webp)

### Document question answering

![Document selection and question input](docs/screenshots/05-document-qa.webp)

![Generated answer with page-level source references](docs/screenshots/06-document-answer.webp)

![Continuation of the answer and supporting passage controls](docs/screenshots/07-supporting-passages.webp)

In this demonstration, the application displayed a total research runtime of 117 seconds and an indexed sample PDF with 358 searchable chunks. These are observations from one run, not average latency or retrieval-quality measurements.

## Architecture

```mermaid
flowchart TD
    UI["Streamlit dashboard"] --> PIPE["LangGraph research pipeline"]
    CLI["Command-line interface"] --> PIPE
    PIPE --> COL["1. Data collection"]
    YF["yfinance: market and fundamentals"] --> COL
    NEWS["Tavily: news"] --> COL
    COL --> RES["2. Company research"]
    WEB["Tavily: web research"] --> RES
    RES --> ANA["3. Combined financial analysis"]
    ANA --> REP["4. Report generation"]
    REP --> CRIT["5. Critic review"]
    CRIT --> OUT["Research report and separate review feedback"]
    OUT --> SAVE["Research result persistence"]
    SAVE --> DB[("PostgreSQL + pgvector")]
    UI --> DOC["PDF upload and document Q&A"]
    DOC --> EXT["PDF extraction and page-aware chunking"]
    EXT --> EMB["Embedding generation"]
    EMB --> DB
    DB --> RET["Company-filtered passage retrieval"]
    RET --> RES
    RET --> QA["Document Q&A"]
    QA --> UI
    DB --> DOC
```

The research pipeline executes five sequential LangGraph nodes. Within the data collection node, market and news retrieval run concurrently using a thread pool.

### Research workflow

| Stage | Responsibility |
| --- | --- |
| Data collection | Resolve the ticker, fetch market data and news, label news sentiment, and attempt article extraction. |
| Company research | Retrieve web research and relevant company-specific PDF passages, then generate a research summary. |
| Combined analysis | Synthesize market, fundamental and risk analysis from the collected context. |
| Report generation | Generate the final structured financial research report. |
| Critic review | Review the report against supplied market data and document context and return separate feedback. |

Research results are saved to the database when configured. The pipeline records execution timings and document retrieval status. Certain news, sentiment, document retrieval and persistence errors are handled without necessarily stopping the entire workflow.

### Document intelligence workflow

1. Upload a PDF and manage its associated document metadata.
2. Extract text from PDF pages and split it into overlapping chunks (default chunk size: 1,000; overlap: 150).
3. Generate embeddings and store document vectors in PostgreSQL with pgvector.
4. Retrieve passages relevant to a question or company research request.
5. Use retrieved passages as context for document question answering or financial research.

The document management subsystem also supports duplicate detection by file hash, updates and deletion.

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Language | Python |
| LLM integration | Groq, LangChain, LangChain Core |
| Workflow orchestration | LangGraph |
| Search and extraction | Tavily, Requests, Beautiful Soup, lxml |
| Financial data | yfinance, Pandas |
| Frontend and charts | Streamlit, Plotly |
| Database and vector search | PostgreSQL, pgvector, SQLAlchemy, psycopg |
| Configuration and validation | python-dotenv, Pydantic |
| Infrastructure | Docker Compose |
| Terminal output | Rich |

## Repository Structure

```text
.
├── agents.py                      # LLM chains and agent-related logic
├── app.py                         # Streamlit user interface
├── pipeline.py                    # Stateful research workflow and CLI
├── tools.py                       # Search, market data and analysis utilities
├── database/
│   ├── __init__.py
│   ├── connection.py              # Database connection and sessions
│   ├── models.py                  # ORM models
│   ├── repository.py              # Persistence operations
│   └── migrations/
│       └── 001_document_management.sql
├── rag/
│   ├── __init__.py
│   ├── chunker.py                 # PDF text chunking
│   ├── document_manager.py        # Document ingestion and lifecycle
│   ├── embeddings.py              # Embedding generation
│   ├── pdf_loader.py              # PDF page extraction
│   ├── qa.py                      # Document question answering
│   ├── retriever.py               # Relevant passage retrieval
│   └── vector_store.py            # Document and vector storage
├── streamlit/
│   └── config.toml
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.10 or newer (use a Python version supported by the installed dependencies)
- Git
- Docker with Docker Compose
- Groq and Tavily API keys

### 1. Clone the repository

```bash
git clone https://github.com/anupramteke06/FinSight-AI-Multi-Agent-Financial-Research-Document-Intelligence-Platform.git
cd FinSight-AI-Multi-Agent-Financial-Research-Document-Intelligence-Platform
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the example configuration:

```bash
cp .env.example .env
```

On Windows PowerShell, use `Copy-Item .env.example .env`.

Edit the new `.env` file using your actual credentials and the values expected by the repository's example configuration.

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Authentication for Groq LLM requests |
| `TAVILY_API_KEY` | Authentication for Tavily web and news search |
| `POSTGRES_DB` | PostgreSQL database name |
| `POSTGRES_USER` | PostgreSQL user |
| `POSTGRES_PASSWORD` | PostgreSQL password |
| `DATABASE_URL` | Database connection string |
| `EMBEDDING_MODEL` | Configured embedding model |
| `EMBEDDING_DIMENSION` | Vector size matching the embedding model and database schema |
| `DOCUMENT_STORAGE_DIR` | Local directory for managed PDF files |

Keep API keys, database passwords and private documents out of version control. Ensure the database URL matches the Compose configuration and that the embedding dimensions match the database schema.

### 4. Start PostgreSQL

```bash
docker compose up -d
docker compose ps
```

The database must support pgvector. Ensure the database schema is initialized and the document-management migration has been applied as required by the repository configuration before using document ingestion.

### 5. Start the application

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

Alternatively, start the research pipeline in the terminal:

```bash
python pipeline.py
```

Enter a company name or ticker when prompted.

To stop the database containers afterwards:

```bash
docker compose down
```

## Usage

### Stock research

1. Open the stock research view.
2. Enter a company name or ticker, such as MSFT or AAPL.
3. Run research and follow the workflow progress.
4. Inspect the market data, financial analysis, generated report and critic feedback.

### Document intelligence

1. Open the documents section.
2. Upload a company report or other permitted financial PDF.
3. Associate it with the relevant company where applicable.
4. Browse the document library and ask questions about uploaded documents.
5. Verify answers against the referenced original passages.

## Limitations

- Market and news data depend on external services, which may be delayed, incomplete or unavailable.
- LLM-generated analysis and sentiment labels can be inaccurate. Critic feedback is model-generated and does not guarantee factual correctness; it does not automatically revise the report.
- PDF extraction and retrieval depend on document quality and embedding configuration. Scanned PDFs require OCR before upload.
- Validate company relevance in retrieved news and check for incomplete or truncated generated answers.
- API usage may incur costs and is subject to provider rate limits.
- This is a research application, not a validated investment decision system. Independently verify financial information before relying on it.

## Roadmap

Planned improvements, not claims about existing functionality:

- Add automated unit and integration tests.
- Add GitHub Actions continuous integration.
- Evaluate document retrieval quality and report factual accuracy.
- Improve setup automation, migration documentation and reproducibility.
- Add a documented deployment process and user-facing examples.

## Contributing

Issues, reproducible bug reports and improvement suggestions are welcome. For proposed code changes, open an issue to discuss the scope, then submit a pull request describing the change and how it was tested.

## License

No open-source license has been verified for this repository. Check with the project owner before reusing or redistributing the code; a public repository does not by itself grant an open-source license.

## Author

**Anup Ramteke** — [GitHub](https://github.com/anupramteke06)
