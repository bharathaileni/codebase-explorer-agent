# 🔍 Codebase Explorer Agent

An AI-powered agent that lets you **explore and ask natural language questions about any GitHub repository**. It clones the repo, intelligently chunks the source code, indexes it into a vector database, and uses a ReAct-style LLM agent to answer questions by searching, reading, and analyzing the code.

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-2.0_Flash-4285F4?logo=google&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-Llama_3.3-orange?logo=meta&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-green)

---

## ✨ Features

- **🧠 ReAct Agent** — Multi-step reasoning with tool use (not simple retrieve-and-answer)
- **📦 Any GitHub Repo** — Paste a URL and start asking questions
- **🔍 4 Agent Tools** — Semantic search, file reading, directory listing, regex grep
- **⚡ Smart Chunking** — AST-based parsing for Python, regex boundaries for other languages
- **🔄 LLM Failover** — Gemini primary → Groq automatic fallback
- **💬 Conversational** — Multi-turn chat with memory
- **🎨 Premium UI** — Streamlit dashboard with agent thinking visualization

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                     │
│                                                          │
│  GitHub URL → Clone Repo → AST Chunking → ChromaDB      │
│                              (Python ast)    (ONNX)      │
└──────────────────────────────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│                     AGENT LAYER                          │
│                                                          │
│  User Question → ReAct Loop:                             │
│    THOUGHT → ACTION (tool) → OBSERVATION → repeat        │
│    until → FINAL_ANSWER                                  │
│                                                          │
│  Tools: semantic_search | read_file | list_files | grep  │
│  LLMs:  Gemini 2.0 Flash → Groq Llama 3.3 (fallback)   │
└──────────────────────────────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│                    STREAMLIT UI                           │
│                                                          │
│  Chat interface with real-time agent step visualization  │
└──────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/YOUR_USERNAME/codebase-explorer-agent.git
cd codebase-explorer-agent
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env` with your keys:
```
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

**Get keys:**
- [Google AI Studio](https://aistudio.google.com/apikey) — Free Gemini API key
- [Groq Console](https://console.groq.com/keys) — Free Groq API key

### 3. Run

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
codebase_agent/
├── app.py                    # Streamlit dashboard
├── config.py                 # Centralized configuration
├── ingestion/
│   ├── clone.py              # Git cloning (shallow clone)
│   ├── chunker.py            # AST-based code chunking
│   ├── embedder.py           # ChromaDB ONNX embedding + storage
│   └── pipeline.py           # Orchestrator: Clone → Chunk → Embed
├── agent/
│   ├── llm.py                # Gemini/Groq with auto-failover
│   ├── tools.py              # 4 agent tools
│   └── graph.py              # ReAct agent loop
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 🔧 How It Works

### 1. Ingestion Pipeline
When you paste a GitHub URL and click "Index Repo":
1. **Clone** — Shallow clones the repo using GitPython
2. **Chunk** — Parses source files using Python's `ast` module (for `.py` files) or regex boundary detection (for other languages) to extract functions, classes, and logical blocks
3. **Embed & Store** — ChromaDB auto-generates embeddings using its built-in ONNX model and stores them with metadata (file path, line numbers, language, chunk type)

### 2. Agent Reasoning (ReAct Loop)
When you ask a question:
1. The LLM receives your question + available tools
2. It generates a **THOUGHT** (reasoning about what to do)
3. It picks an **ACTION** (which tool to call, with parameters)
4. The tool executes and returns an **OBSERVATION**
5. Steps 2-4 repeat until the agent is confident
6. It returns a **FINAL_ANSWER** with code references

### 3. Agent Tools
| Tool | Purpose |
|---|---|
| `semantic_search` | Vector similarity search over code chunks |
| `read_file` | Read specific files with line numbers |
| `list_files` | Browse directory structure |
| `grep_code` | Regex search across the codebase |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| LLM (Primary) | Google Gemini 2.0 Flash |
| LLM (Fallback) | Groq — Llama 3.3 70B Versatile |
| Embeddings | ChromaDB Default (ONNX + all-MiniLM-L6-v2) |
| Vector Database | ChromaDB (persistent, cosine similarity) |
| Code Parsing | Python `ast` + regex boundary detection |
| Git Operations | GitPython (shallow clone) |
| UI | Streamlit + Custom CSS |
| Agent Pattern | ReAct (Reasoning + Acting) |

---

## 📝 Example Usage

1. **Index a repo**: Paste `https://github.com/pallets/flask` and click Index
2. **Ask questions**:
   - *"What does this project do?"*
   - *"How is routing implemented?"*
   - *"Show me the error handling patterns"*
   - *"What API endpoints exist?"*
   - *"Trace the flow from request to response"*

---

## ⚙️ Configuration

All settings are in `config.py`:

| Setting | Default | Description |
|---|---|---|
| `GEMINI_MODEL` | `gemini-2.0-flash` | Primary LLM model |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Fallback LLM model |
| `MAX_CHUNK_CHARS` | `2000` | Max characters per code chunk |
| `CHROMA_DB_PATH` | `./chroma_db` | Vector database location |

---

## 📄 License

MIT License — feel free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [Google Gemini](https://ai.google.dev/) — Primary LLM
- [Groq](https://groq.com/) — Fast LLM inference fallback
- [ChromaDB](https://www.trychroma.com/) — Vector database with built-in embeddings
- [Streamlit](https://streamlit.io/) — Dashboard framework
