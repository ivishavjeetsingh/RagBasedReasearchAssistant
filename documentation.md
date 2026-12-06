# Local RAG Research Assistant — Project Documentation

## 1. Project overview

This project is a local-first research-paper assistant focused on cybersecurity. It searches arXiv for relevant papers, downloads PDFs, extracts and cleans their text, divides the text into overlapping chunks, creates local sentence-transformer embeddings, and stores those chunks and their metadata in a persistent ChromaDB collection. A Streamlit chat app uses semantic retrieval over that index and Google Gemini through a LangGraph workflow to answer questions with source citations.

### Intended data flow

```text
arXiv Atom API
      │ search results
      ▼
main.py ── downloads PDFs ──► data/pdfs/
                                  │
                                  ▼
ingest.py ── extracts, cleans, and chunks PDF text
                                  │
                                  ▼
database.py ── embeds chunks with all-MiniLM-L6-v2
                                  │
                                  ▼
                         data/chroma_db/
                         cybersecurity_papers
                                  │
                                  ▼
app.py ── LangGraph query rewrite, retrieval, Gemini answer, citations
```

The processing stages are manually run Python scripts rather than a web service or automated workflow. `database.py` calls the preprocessing pipeline directly, so running it performs both ingestion and indexing in one run.

## 2. Current implementation and observed workspace state

The source code contains four main stages:

| Stage | Implemented in | Current behavior |
|---|---|---|
| Paper discovery and download | [`main.py`](./main.py) | Queries arXiv for cybersecurity-related results and downloads up to five PDFs by default. |
| PDF extraction and chunking | [`ingest.py`](./ingest.py) | Extracts page text with PyMuPDF, cleans it, preserves source/page metadata, and creates overlapping text chunks. |
| Embedding and persistence | [`database.py`](./database.py) | Embeds chunks with `all-MiniLM-L6-v2` and upserts them in batches into a persistent ChromaDB collection. |
| Semantic retrieval and chat | [`rag.py`](./rag.py), [`app.py`](./app.py) | LangGraph rewrites follow-up questions, searches the existing local vector index, and uses Gemini to generate cited answers in Streamlit. |

At the time this document was written, the workspace contained five PDFs in `data/pdfs/`:

- `paper_001_2202.07883.pdf`
- `paper_002_2006.11446.pdf`
- `paper_003_2106.00834.pdf`
- `paper_004_2607.17035.pdf`
- `paper_005_2603.07726.pdf`

The workspace also contains a populated-looking ChromaDB persistence directory at `data/chroma_db/`, including a Chroma SQLite file and a collection data directory. The code names the collection `cybersecurity_papers`. This inspection did not query the collection, so the number of indexed chunks and whether its contents exactly match the current PDFs are not asserted here.

Other observations about the current project state:

- `src/` exists but is empty; the Python source files are currently at the project root.
- A top-level `chroma_db/` directory exists separately from `data/chroma_db/`. The application code uses **`data/chroma_db/`**; the top-level directory is not referenced by the source files.
- `__pycache__/.venv/` is the local Python environment, not application source.
- There is no README, application configuration file, or CI configuration. Focused RAG workflow tests are in `tests/test_rag.py`.
- Phase labels in the code jump from Phase 3 (preprocessing) to Phase 4 (embedding/indexing). No separate Phase 2 implementation was found.

## 3. Repository layout

```text
Local-RAG-Research-Assistant/
├── main.py                 # arXiv search and PDF download script
├── ingest.py               # PDF text extraction, cleanup, and chunking
├── database.py             # embedding generation and ChromaDB upsert
├── rag.py                  # LangGraph retrieval and Gemini answer workflow
├── app.py                  # Streamlit chat UI
├── requirements.txt        # Python dependency declarations
├── documentation.md        # this project guide
├── tests/
│   └── test_rag.py         # focused RAG workflow tests
├── data/
│   ├── pdfs/               # downloaded/source PDFs consumed by ingest.py
│   └── chroma_db/          # persistent ChromaDB data used by database.py
├── chroma_db/              # separate top-level directory; unused by current code
├── src/                    # empty in the inspected workspace
└── __pycache__/
    └── .venv/              # local Python environment; not project source
```

The application paths are constructed relative to the **current working directory**, not relative to the location of each `.py` file. Run commands from the project root to ensure that PDF and database paths resolve to the folders shown above.

## 4. Source file and function reference

### [`main.py`](./main.py) — arXiv paper downloader

This script uses Python's standard library (`urllib`, `xml.etree.ElementTree`, `os`, and `time`) to query the arXiv Atom API and download PDFs.

Configuration at the top of the file:

- `NUMBER_OF_PAPERS = 5`: maximum number of successful downloads requested in a run.
- `OUTPUT_FOLDER = data/pdfs`: local download destination.
- `SEARCH_QUERY`: OR-combined search terms for cybersecurity, network security, malware, threat intelligence, cloud security, zero trust, and vulnerability management.
- `ATOM_NS`: Atom XML namespace used to find result entries.
- `BATCH_SIZE`: currently evaluates to 20 for the default target of five papers.

Processing behavior:

1. Creates `data/pdfs/` if it does not exist.
2. Preserves valid existing downloads and skips papers whose arXiv IDs are already present.
3. Requests arXiv search results in batches, sorted by relevance in descending order.
4. Normalizes arXiv IDs by removing a version suffix and tracks IDs seen during the current run to avoid duplicate downloads.
5. Downloads each PDF, accepts it if it is larger than 1,000 bytes, and names it `paper_NNN_<arxiv-id>.pdf`.
6. Waits three seconds after each attempted PDF download.
7. Prints download totals and failures.

**Important:** this script runs its downloading logic at module import time; it has no `if __name__ == "__main__"` guard and exposes no reusable download function. Importing `main.py` therefore also runs the network/download process.

Failure handling is console-based. An API request or XML parse failure ends the search loop; individual download failures are counted and the script continues. A failed paper ID is already marked as seen for that run and is not retried from a later result batch.

### [`ingest.py`](./ingest.py) — PDF preprocessing pipeline

This module uses PyMuPDF (`pymupdf`) to extract text and LangChain's `RecursiveCharacterTextSplitter` to produce chunks.

Configuration:

- `PDF_FOLDER = data/pdfs`
- `CHUNK_SIZE = 1000`
- `CHUNK_OVERLAP = 150`

Functions:

#### `clean_extracted_text(raw_text)`

Returns cleaned text, or an empty string for a falsey input. It:

- Removes a common arXiv header pattern.
- Joins words split by a hyphen at a line break.
- Replaces single newlines with spaces while retaining paragraph breaks.
- Replaces selected control/non-printable characters with spaces.
- Collapses repeated spaces/tabs and normalizes repeated blank lines.
- Trims leading and trailing whitespace.

This is text normalization, not semantic or layout-aware document reconstruction. It does not perform OCR for image-only/scanned pages.

#### `load_and_preprocess_pdf(pdf_path)`

Opens a PDF, extracts each page in sorted text order with `page.get_text("text", sort=True)`, cleans it with `clean_extracted_text`, and keeps pages whose cleaned text exceeds 30 characters. It returns a list of page records shaped like:

```python
{
    "text": "<cleaned page text>",
    "metadata": {
        "source": "<PDF filename>",
        "page": 1
    }
}
```

If opening or processing the PDF raises an exception, it prints an error and returns the pages accumulated so far (normally an empty list if the failure happened before iteration).

#### `run_preprocessing_pipeline()`

Finds `.pdf` files directly in `data/pdfs/`, sorted by filename; calls `load_and_preprocess_pdf` for each; and chunks each retained page independently using `RecursiveCharacterTextSplitter`. The configured preferred separators are paragraph breaks, newlines, spaces, and finally individual characters.

Each output record has this shape:

```python
{
    "text": "<chunk text>",
    "metadata": {
        "source": "<PDF filename>",
        "page": 1,
        "chunk_id": "<filename>_p1_c0"
    }
}
```

Chunk numbering starts at zero for each page. Because text is split page by page, chunks do not span PDF page boundaries. The function prints counts and a preview of the first chunk and returns the complete list. Missing/empty input folders produce an empty list with a console message.

When run directly (`python ingest.py`), the module executes this pipeline and prints the number of chunks; it does not persist them.

### [`database.py`](./database.py) — embeddings and vector persistence

This module imports `run_preprocessing_pipeline` from `ingest.py`, uses ChromaDB's persistent client, and configures ChromaDB's sentence-transformer embedding function.

Configuration:

- `CHROMA_PATH = data/chroma_db`
- `COLLECTION_NAME = cybersecurity_papers`
- `BATCH_SIZE = 50`
- Embedding model: `all-MiniLM-L6-v2`

#### `create_vector_db()`

The main indexing function:

1. Runs `run_preprocessing_pipeline()`.
2. Returns early with a message if no chunks are available.
3. Opens/creates a persistent ChromaDB client at `data/chroma_db/`.
4. Initializes the `all-MiniLM-L6-v2` embedding function. The model may need to be downloaded on first use.
5. Opens or creates the `cybersecurity_papers` collection with that embedding function.
6. Separates chunk text, metadata, and IDs, using `metadata["chunk_id"]` as the Chroma record ID.
7. Calls `collection.upsert(...)` in batches of 50. Chroma generates embeddings from the supplied documents and stores them with metadata.
8. Prints the collection count and storage location.

The module runs `create_vector_db()` only when invoked as a script (`python database.py`). Re-running it updates records with matching IDs and inserts new IDs. It does **not** delete IDs that are no longer present in the source PDFs, so changing/removing source documents can leave stale records in the collection.

## 5. Python environment and dependencies

### Python environment used in this workspace

The configured project interpreter is a **Python 3.12.4 virtual environment (`venv`)** at `__pycache__/.venv/`:

- Environment type: `venv` (an isolated Python installation for this project).
- Interpreter on this Windows machine: `__pycache__\.venv\Scripts\python.exe`.
- Environment configuration file: `__pycache__\.venv\pyvenv.cfg`.
- Package installer: `pip` 26.2.1 in the inspected environment.

A virtual environment keeps this application's packages separate from the machine-wide Python installation and from other projects. It also makes it possible to install and upgrade the project's libraries without changing other Python applications. The environment is local machine state, not source code; it is not a portable dependency lockfile. On another computer, create a new environment and install from `requirements.txt`.

To explicitly run a command using the configured interpreter in PowerShell:

```powershell
.\__pycache__\.venv\Scripts\python.exe --version
.\__pycache__\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\__pycache__\.venv\Scripts\python.exe database.py
```

The interpreter/package versions below describe this workspace when inspected. They are an environment snapshot, not a promise that a fresh install will reproduce every version: several requirements are unpinned, and `requirements.txt` does not lock the full transitive dependency tree.

### Libraries imported by the application code

The three application modules directly rely on the following standard-library and third-party APIs:

| Library/module | Kind | Where and why it is used |
|---|---|---|
| `os` | Python standard library | Builds the relative input/output paths, lists files, creates the PDF directory, checks file sizes/existence, removes old/invalid downloads, and computes absolute paths for status output. |
| `time` | Python standard library | Adds a three-second courtesy delay between arXiv PDF download attempts. |
| `urllib.request` | Python standard library | Sends HTTP requests to the arXiv Atom API and downloads PDF response bodies. |
| `urllib.parse` | Python standard library | URL-encodes the arXiv search expression before placing it in the API query URL. |
| `xml.etree.ElementTree` | Python standard library | Parses the Atom XML response and locates paper entries, IDs, and titles. |
| `re` | Python standard library | Applies regular expressions to remove arXiv headers, repair line-break hyphenation, and normalize extracted text. |
| `pymupdf` (distribution `pymupdf`) | Third-party | Opens PDF files and extracts text page by page in `load_and_preprocess_pdf`. |
| `langchain_text_splitters` | Third-party | Supplies `RecursiveCharacterTextSplitter`, which splits each cleaned page into 1,000-character chunks with 150-character overlap and preferred paragraph/line/word boundaries. |
| `chromadb` | Third-party | Creates a persistent local vector database, its `cybersecurity_papers` collection, and stores or updates chunk documents and metadata. |
| `chromadb.utils.embedding_functions` | ChromaDB API | Provides `SentenceTransformerEmbeddingFunction` to connect ChromaDB document upserts with the chosen embedding model. |

The embedding function is configured with **`all-MiniLM-L6-v2`**, a sentence-transformer model. It transforms each text chunk into a numeric vector so semantically related text can be compared in a vector database. `rag.py` uses those vectors for semantic retrieval before passing the matching passages to Gemini.

### Declared direct requirements and their purpose/status

The complete manifest is [`requirements.txt`](./requirements.txt). “Declared” means that the package is listed there; “used” describes whether the current three application files import or rely on it.

| Requirement | Manifest pin | Installed here | Purpose and current code status |
|---|---:|---:|---|
| `pymupdf` | `1.28.2` | `1.28.2` | **Used.** PDF text extraction in `ingest.py`. |
| `streamlit` | `1.65.0` | `1.65.0` | **Used.** Chat interface in `app.py`. |
| `chromadb` | Unpinned | `1.5.9` | **Used.** Persistent vector storage and integration with the embedding function. |
| `sentence-transformers` | Unpinned | `6.1.0` | **Used through ChromaDB's embedding-function integration.** Supplies the local sentence embedding model implementation. |
| `langchain` | `1.4.3` | `1.4.3` | **Declared; used as part of the text-splitting stack.** The code imports `RecursiveCharacterTextSplitter` from the separately packaged `langchain_text_splitters` module. |
| `langchain-google-genai` | Unpinned | `4.5.4` | **Used.** Gemini chat model integration in `rag.py`. |
| `langgraph` | Unpinned | `1.2.12` | **Used.** Orchestrates query rewriting, retrieval, and answer generation. |
| `langchain-text-splitters` | Unpinned | `1.1.3` | **Used.** Supplies the recursive text splitter in `ingest.py`. |
| `langchain-community` | Unpinned | `0.4.2` | **Not directly imported by current source.** Provides community integrations for LangChain; no such integration is used in the current pipeline. |
| `langchain-openai` | `1.4.3` | `1.4.3` | **Not directly imported by current source.** Provides LangChain integration with OpenAI; the project currently uses local embeddings and does not invoke an LLM. |
| `openai` | Unpinned | `2.54.0` | **Not directly imported by current source.** Declared for potential OpenAI API use, but no API call, key, or generated answer currently exists. |
| `python-dotenv` | `1.2.4` | `1.2.4` | **Not directly imported by current source.** Would load configuration/secrets from a `.env` file if wired into the application; there is no `.env` loading currently. |
| `tiktoken` | Unpinned | `0.14.0` | **Not directly imported by current source.** A tokenizer commonly used for token counting/model limits; this pipeline splits by characters, not model tokens. |

### Important installed packages that support the main libraries

The environment contains many packages installed as dependencies of the direct requirements. These are not all imported by project code; they support operations inside the libraries above:

| Supporting package(s) | Installed version(s) | What they support here |
|---|---:|---|
| `torch`, `transformers`, `tokenizers`, `huggingface_hub`, `safetensors` | `2.14.1`, `5.18.0`, `0.23.2`, `1.33.0`, `0.8.0` | Model loading, tokenization, model weights, and execution for the sentence-transformer embedding stack. |
| `langchain-core`, `langchain-text-splitters` | `1.9.1`, `1.1.3` | Core LangChain document/tool abstractions and the text splitter imported by `ingest.py`. |
| `numpy`, `scipy`, `scikit-learn`, `joblib`, `threadpoolctl` | `2.5.3`, `1.18.1`, `1.9.1`, `1.6.0`, `3.7.0` | Numerical arrays and supporting scientific/ML operations used by embedding/model packages. |
| `onnxruntime`, `networkx`, `sympy`, `mpmath` | `1.30.0`, `3.7`, `1.14.0`, `1.3.0` | Optional/runtime support in the model and numerical ecosystem; not directly called by project code. |
| `pydantic`, `pydantic-core`, `pydantic-settings` | `2.13.5`, `2.46.5`, `2.15.0` | Data validation and settings support used internally by ChromaDB and related libraries. |
| `httpx`, `requests`, `urllib3`, `aiohttp`, `grpcio` | `0.28.1`, `2.34.2`, `2.8.0`, `3.14.3`, `1.84.0` | HTTP/network transports used by dependency integrations. The downloader itself uses Python's `urllib`, not these clients. |
| `protobuf`, `googleapis-common-protos` | `7.36.2`, `1.75.5` | Serialization and protocol definitions used by database/telemetry integrations. |
| `SQLAlchemy`, `PyPika`, `mmh3`, `uuid_utils`, `orjson` | `2.1.3`, `0.51.1`, `5.3.1`, `0.17.1`, `3.12.0` | Database/query, hashing/ID, and serialization support within ChromaDB and its dependencies. |
| `opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-proto`, OTLP packages | `1.45.0`, `1.45.0`, `1.45.0`, mixed `0.66b0`/`1.45.0` | Instrumentation and telemetry support installed with the vector/database stack; the project does not configure telemetry itself. |
| `altair`, `pandas`, `pyarrow`, `pillow`, `pydeck`, `watchdog`, `starlette`, `uvicorn` | `6.3.0`, `3.0.6`, `25.0.1`, `12.3.0`, `0.9.3`, `6.0.0`, `1.7.0`, `0.54.0` | Primarily part of Streamlit's UI/server/data-display dependency stack. There is no current Streamlit application using them. |
| `python-dotenv`, `tiktoken`, `openai`, `langchain-openai`, `langchain-community` | `1.2.4`, `0.14.0`, `2.54.0`, `1.4.3`, `0.4.2` | Installed declared packages for possible configuration, token counting, OpenAI, and LangChain integrations; not directly used in the current source. |

Other installed packages (for example `anyio`, `tenacity`, `packaging`, `PyYAML`, `rich`, `click`, `filelock`, and `certifi`) are lower-level framework/runtime utilities. Their presence does not mean the application directly calls them. The environment package listing also includes `pip` and `setuptools`, which manage Python packages rather than implement application features.

### How to interpret the dependency list

There are three distinct layers:

1. **Python standard library:** included with Python; no `pip install` is needed for `os`, `time`, `urllib`, `xml.etree.ElementTree`, or `re`.
2. **Direct project dependencies:** third-party packages that the source imports or uses as primary integrations, notably PyMuPDF, LangChain's text splitter, ChromaDB, and Sentence-Transformers.
3. **Declared but not currently wired in:** OpenAI/LangChain OpenAI integration, dotenv, tokenization, and community integration packages. They are not used by the current application flow.

The search index uses the local `all-MiniLM-L6-v2` embedding model; Google Gemini is used for contextual question rewriting and answer generation. Set `GOOGLE_API_KEY` or enter it in the app sidebar. The requirements file does not pin every dependency, so a fresh installation may resolve to versions different from the existing local environment.

## 6. Setup and running

Use the configured virtual environment (or another compatible Python environment) with the dependencies in `requirements.txt` installed. From the project root in PowerShell:

```powershell
.\__pycache__\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Download/refresh the paper set

```powershell
.\__pycache__\.venv\Scripts\python.exe main.py
```

This requires network access to arXiv. Valid PDFs are preserved and matching arXiv papers are skipped.

### Preprocess only

```powershell
.\__pycache__\.venv\Scripts\python.exe ingest.py
```

This extracts, cleans, chunks, and prints a summary. It does not write chunks to disk or update ChromaDB.

### Preprocess, embed, and index

```powershell
.\__pycache__\.venv\Scripts\python.exe database.py
```

This is the end-to-end indexing command for already downloaded PDFs. It re-runs preprocessing before embedding; it does not invoke the arXiv downloader. On the first run the embedding model may be fetched by its integration if it is not already available locally.

### Start the RAG chat app

Set a Gemini API key, then start Streamlit from the project root:

```powershell
$env:GOOGLE_API_KEY = "your-google-gemini-api-key"
.\__pycache__\.venv\Scripts\python.exe -m streamlit run app.py
```

The app also accepts the API key in its sidebar. It searches the existing `cybersecurity_papers` ChromaDB collection; run `database.py` first if the collection has not been built. Set `GEMINI_MODEL` to override the default `gemini-2.5-flash` model.

Run indexing commands from the project root, as their data paths are relative. The chat app resolves its vector database relative to its own file.

## 7. Data, persistence, and metadata

### Source PDFs

The downloader stores PDFs under `data/pdfs/`. The preprocessing pipeline accepts any directly contained file with a `.pdf` extension, regardless of capitalization. Its metadata records only the source filename and one-based page number. Paper title, authors, publication date, abstract, arXiv ID as a distinct field, and PDF URL are not preserved in Chroma metadata.

### Vector collection

The persistent ChromaDB client uses `data/chroma_db/`; the configured collection is `cybersecurity_papers`. Every stored record contains:

- **Document:** a chunk of cleaned PDF text.
- **Metadata:** `source`, `page`, and `chunk_id`.
- **ID:** the same stable chunk ID string, constructed from filename, page number, and per-page chunk index.
- **Embedding:** generated by the configured Sentence-Transformer model through ChromaDB.

IDs are stable only while the input filename, page numbering, and chunk ordering/content layout remain compatible. There is no explicit collection reset, stale-record pruning, or rebuild/version mechanism.

## 8. What is not implemented yet

The chat app now provides semantic retrieval, Gemini answer generation, follow-up question rewriting, and source/page citations. It does not provide:

- An API/service layer, authentication, or multi-user state.
- Automated tests, logging configuration, structured progress reporting, or a configurable settings file.
- OCR for scanned PDFs, robust table/layout reconstruction, or document-quality evaluation.
- Incremental synchronization that removes stale chunks or detects changed PDFs.

These are possible future extensions, not descriptions of current behavior.

## 9. Operational notes and constraints

- **Downloader side effect:** `main.py` performs network/download work immediately at import.
- **Relative paths:** running from a different working directory can create or use unexpected `data/` paths.
- **Network dependence:** only the downloader needs arXiv connectivity. The first local embedding setup may also need to fetch model files if absent.
- **Local resource use:** Sentence-Transformer model initialization and embedding consume local disk, memory, and CPU/GPU resources depending on the environment.
- **Error visibility:** most status is printed to stdout. PDF and download exceptions are caught and reported; preprocessing can continue after an individual PDF fails.
- **No OCR:** pages with no extractable text or 30 or fewer cleaned characters are skipped.
- **Index freshness:** `upsert` replaces matching chunk IDs, but does not remove obsolete records. An index can therefore contain records from previous inputs.
- Answers depend on the quality of the existing local embeddings and retrieved passages; citations refer to the source PDF filename and page number.

## 10. Quick reference

| Need | File/command |
|---|---|
| Change search terms, download destination, or paper target | Edit constants at the top of [`main.py`](./main.py). |
| Change text cleanup, page threshold, chunk size, or overlap | Edit constants/functions in [`ingest.py`](./ingest.py). |
| Change embedding model, collection name, database location, or batch size | Edit constants in [`database.py`](./database.py). |
| Download missing PDFs from arXiv | Run `python main.py` (valid existing downloads are kept). |
| Inspect preprocessing output | Run `python ingest.py`. |
| Rebuild/update the vector collection from current PDFs | Run `python database.py`. |
| Launch semantic search and cited Q&A | Run `python -m streamlit run app.py` after configuring `GOOGLE_API_KEY`. |
| Install declared packages | Run `python -m pip install -r requirements.txt`. |
