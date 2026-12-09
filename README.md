# PDF RAG pipeline (LangChain)

**Ingestion:** PDF → `PyPDFLoader` → text cleanup → `RecursiveCharacterTextSplitter` → HuggingFace embeddings (`all-MiniLM-L6-v2`, local) → Chroma vector DB (`./vector_db`)

**Retrieval:** user query → Chroma similarity search (top-k) → prompt with context → LLM (any provider via `init_chat_model`) → answer + sources

## How it works

```mermaid
flowchart TD
    subgraph ING["Ingestion pipeline: uv run rag ingest"]
        direction TB
        A["PDF files in ./data"] --> B["1. Load<br/>PyPDFLoader, one Document per page<br/>+ source_file metadata"]
        B --> C["2. Parse and clean<br/>re-join hyphenated breaks, collapse whitespace,<br/>drop empty pages"]
        C --> D["3. Chunk<br/>RecursiveCharacterTextSplitter<br/>size 1000, overlap 200"]
        D --> E["4. Deterministic IDs<br/>sha256 of file, page, start_index"]
        E --> F["5. Embed<br/>HuggingFace all-MiniLM-L6-v2<br/>local, normalized"]
        F --> G[("Chroma vector DB<br/>./vector_db, cosine<br/>upsert, no duplicates")]
    end

    subgraph RET["Retrieval pipeline: uv run rag ask / chat"]
        direction TB
        Q["User question"] --> R["6. Embed query<br/>same MiniLM model"]
        R --> S["7. Similarity search<br/>top-k chunks, default 4"]
        S --> T["8. Format context<br/>tag each chunk with file, page N"]
        T --> U["9. Build prompt<br/>system rules + context + question"]
        U --> V["10. LLM<br/>init_chat_model, any provider<br/>from LLM_PROVIDER / LLM_MODEL"]
        V --> W["Answer with citations<br/>+ list of sources"]
    end

    G -. "stored vectors" .-> S
    S -. "rag search: stops here, prints chunks + scores" .-> X["Scored chunks, no LLM"]
```

### Code flow

How each CLI command moves through the modules and functions:

```mermaid
flowchart LR
    ENV[".env / environment<br/>LLM_PROVIDER, LLM_MODEL, LLM_API_KEY<br/>RAG_* overrides"] --> CFG["config.py<br/>DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP,<br/>EMBEDDING_MODEL, CHROMA_DIR, TOP_K"]

    subgraph CLI["__init__.py: main()"]
        C1["rag ingest [PATH]"]
        C2["rag search QUERY [-k]"]
        C3["rag ask QUESTION [-k]"]
        C4["rag chat [-k]"]
    end

    subgraph INGM["ingestion.py"]
        I0["run_ingestion()"] --> I1["load_pdfs()"] --> I2["parse_documents()"] --> I3["split_documents()"] --> I4["store_chunks()<br/>+ _chunk_id()"]
    end

    subgraph RETM["retrieval.py"]
        R0["search()<br/>similarity_search_with_relevance_scores"]
        R1["ask()"] --> R2["build_rag_chain()"]
        R2 --> R3["get_retriever()<br/>errors if DB is empty"]
        R2 --> R4["get_llm()<br/>init_chat_model"]
        R2 --> R5["format_docs() → PROMPT → LLM<br/>→ StrOutputParser"]
    end

    subgraph EMB["embeddings.py"]
        E1["get_embeddings()<br/>HuggingFace MiniLM, cached"]
        E2["get_vector_store()<br/>Chroma, cosine"]
        E2 --> E1
    end

    DB[("./vector_db")]

    C1 --> I0
    C2 --> R0
    C3 --> R1
    C4 --> R2
    I4 --> E2
    R0 --> E2
    R3 --> E2
    E2 <--> DB
    CFG -.-> INGM
    CFG -.-> RETM
    CFG -.-> EMB
    R5 --> OUT["answer + sources<br/>printed by CLI"]
```

### Step by step

**Ingestion** (`src/rag/ingestion.py`)

1. **Load**: every PDF under `./data` (or a path you pass) is read with `PyPDFLoader`. Each page becomes a `Document` tagged with `source_file`.
2. **Parse and clean**: words split by a hyphen at a line break are re-joined, runs of spaces and blank lines are collapsed, and empty pages are dropped.
3. **Chunk**: `RecursiveCharacterTextSplitter` cuts pages into ~1000-character chunks with 200 characters of overlap, splitting on paragraphs, then lines, then sentences. Each chunk records its `start_index`.
4. **Assign IDs**: each chunk's ID is a SHA-256 hash of `file | page | start_index`, so re-ingesting the same PDF updates existing chunks instead of duplicating them.
5. **Embed and store**: chunks are embedded locally with `all-MiniLM-L6-v2` (no API key needed) and upserted into a persistent Chroma collection using cosine distance.

**Retrieval** (`src/rag/retrieval.py`)

6. **Embed the query** with the same embedding model used at ingestion.
7. **Search**: Chroma returns the top-k most similar chunks (`RAG_TOP_K`, default 4). `rag search` stops here and prints the chunks with their scores.
8. **Format context**: retrieved chunks are joined, each prefixed with `[file, page N]`.
9. **Prompt**: a system prompt tells the model to answer only from the context, say "I don't know" when the answer isn't there, and cite sources.
10. **Generate**: the LLM configured by `LLM_PROVIDER` / `LLM_MODEL` writes the answer. The CLI prints it followed by the source pages.

## Setup

```bash
uv sync
cp .env.example .env   # set LLM_PROVIDER, LLM_MODEL, LLM_API_KEY
```

## Usage

```bash
uv run rag ingest                 # ingest every PDF in ./data (or pass a file/folder)
uv run rag search "query"         # vector search only, no LLM
uv run rag ask "your question"    # retrieve + generate
uv run rag chat                   # interactive prompt loop
```

Re-ingesting is idempotent: chunk IDs are deterministic, so existing chunks are updated rather than duplicated.

## Code

| File | Role |
|---|---|
| `src/rag/config.py` | Settings (all overridable via env / `.env`) |
| `src/rag/embeddings.py` | Shared embedding model + Chroma handle |
| `src/rag/ingestion.py` | Load → parse → chunk → embed → store |
| `src/rag/retrieval.py` | Retriever + LCEL RAG chain |
| `src/rag/__init__.py` | CLI |

## Switching LLM

The LLM is created with LangChain's `init_chat_model`, so any provider works. Install its package and set:

```bash
LLM_PROVIDER=groq LLM_MODEL=llama-3.3-70b-versatile   # needs langchain-groq + GROQ_API_KEY (or LLM_API_KEY)
LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini             # needs langchain-openai + OPENAI_API_KEY (or LLM_API_KEY)
```

`RAG_LLM_PROVIDER` / `RAG_LLM_MODEL` are accepted as fallbacks; `LLM_PROVIDER` / `LLM_MODEL` win if both are set. With nothing set, the default is `anthropic` / `claude-opus-5-5`.
