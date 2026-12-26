---
title: AskDoc AI
emoji: 📄
colorFrom: indigo
colorTo: purple
sdk: docker
pinned: false
---

<div align="center">

# AskDoc AI 📄🤖

**Enterprise Document Q&A Chatbot powered by RAG + LLM**

[![Live demo](https://img.shields.io/badge/Live_demo-d9541e?style=for-the-badge&logo=vercel&logoColor=white)](https://askdoc-ai-pi.vercel.app/)

![FastAPI](https://img.shields.io/badge/FastAPI-1b2230?style=flat-square&logo=fastapi&logoColor=ff7a45)
![Python](https://img.shields.io/badge/Python-1b2230?style=flat-square&logo=python&logoColor=ff7a45)
![Groq](https://img.shields.io/badge/LLM-Groq_(GPT--OSS_120B)-1b2230?style=flat-square&labelColor=d9541e)
![Retrieval](https://img.shields.io/badge/Retrieval-TF--IDF-1b2230?style=flat-square&labelColor=d9541e)
![License](https://img.shields.io/badge/License-MIT-1b2230?style=flat-square&labelColor=d9541e)

[Architecture](#architecture) · [Features](#features) · [Tech stack](#tech-stack) · [Setup](#setup) · [How it works](#how-it-works) · [API](#api-endpoints)

</div>

Upload any PDF document and ask questions about it. AskDoc AI uses Retrieval Augmented Generation (RAG) to find relevant sections and generate accurate, context-aware answers.

![AskDoc AI Demo](docs/screenshot.png)

## Architecture

```mermaid
flowchart TB
    subgraph upload ["When a PDF is uploaded"]
        direction LR
        A([User uploads PDF]) --> B["<b>PDF Text Extraction</b><br/>PyPDF2 extracts raw text"]
        B --> C["<b>Text Chunking (Smart Split)</b><br/>Split into overlapping ~500 char chunks<br/>with sentence-boundary awareness"]
        C --> D["<b>TF-IDF Index Building</b><br/>Build term frequency-inverse document<br/>frequency vectors for each chunk"]
        D --> E([Document Ready!])
    end
    subgraph ask ["When the user asks a question"]
        direction LR
        F([User asks question]) --> G["<b>Similarity Search</b><br/>Cosine similarity between query<br/>TF-IDF vector and chunk vectors"]
        G -->|Top 3 chunks| H["<b>RAG Prompt Assembly</b><br/>Inject retrieved context into<br/>structured LLM prompt"]
        H --> I["<b>LLM (Groq)</b><br/>GPT-OSS 120B generates answer<br/>grounded in document context"]
        I --> J([Answer + Sources])
    end
    upload --> ask
```

## Features

| Feature | What it does |
|:--|:--|
| **PDF Upload** | Drag and drop or click to upload any PDF document |
| **Intelligent Chunking** | Splits text at sentence boundaries with configurable overlap |
| **TF-IDF Retrieval** | No external embedding API needed; fast, local similarity search |
| **RAG Pipeline** | Retrieved chunks are injected as context into the LLM prompt |
| **Groq LLM** | Uses GPT-OSS 120B via Groq's API for fast, high-quality responses |
| **Source Attribution** | Shows how many document chunks were used for each answer |
| **Modern Chat UI** | Dark-themed, responsive interface with real-time feedback |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI (Python) |
| LLM | Groq API (GPT-OSS 120B) |
| Retrieval | TF-IDF + Cosine Similarity |
| PDF Parsing | PyPDF2 |
| HTTP Client | httpx (async) |
| Frontend | Vanilla HTML/CSS/JS |

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/ZentaCros/askdoc-ai.git
cd askdoc-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Edit .env and add your Groq API key (free at https://console.groq.com)

# 4. Run the server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# 5. Open http://localhost:8000
```

## How It Works

1. **PDF Processing**: When a document is uploaded, PyPDF2 extracts the raw text. The text is then split into overlapping chunks (~500 characters each) using smart boundary detection that prefers splitting at sentence endings.

2. **Indexing**: Each chunk is converted into a TF-IDF (Term Frequency-Inverse Document Frequency) vector. This creates a searchable index without needing any external embedding API.

3. **Retrieval**: When the user asks a question, the query is also converted to a TF-IDF vector. Cosine similarity is computed between the query vector and all chunk vectors. The top 3 most relevant chunks are selected.

4. **Generation**: The retrieved chunks are assembled into a structured prompt with instructions for the LLM. The prompt is sent to Groq's API (GPT-OSS 120B), which generates a response grounded in the document context.

5. **Response**: The answer is displayed in the chat interface along with the number of source chunks used.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serve frontend |
| `GET` | `/health` | Health check (document status, chunk count) |
| `POST` | `/upload` | Upload and process a PDF file |
| `POST` | `/chat` | Ask a question about the uploaded document |

## Project Structure

<details>
<summary>Show the folder tree</summary>

```
askdoc-ai/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI endpoints (/upload, /chat, /health)
│   ├── config.py         # Environment configuration
│   └── rag.py            # RAG pipeline (chunking, indexing, retrieval)
├── static/
│   ├── index.html        # Chat interface
│   ├── style.css         # Dark theme styles
│   └── script.js         # Frontend logic
├── .env.example          # Environment template
├── .gitignore
├── requirements.txt
└── README.md
```

</details>

## Challenges & Solutions

| Challenge | Solution |
|:--|:--|
| **No External Embedding API** | Instead of relying on paid embedding APIs (OpenAI, Cohere), I implemented TF-IDF-based retrieval that runs entirely locally. This makes the system free to use and reduces latency. |
| **Chunk Boundary Quality** | Naive character-based splitting breaks mid-sentence. I implemented smart boundary detection that finds the nearest sentence ending (period/newline) within the chunk window. |
| **Async LLM Calls** | Used httpx async client with FastAPI to make non-blocking API calls to Groq, keeping the server responsive during LLM generation. |

## Future Improvements

- [ ] Support for multiple document uploads
- [ ] Conversation memory (multi-turn chat)
- [ ] Vector database (FAISS/ChromaDB) for larger documents
- [ ] Azure OpenAI integration for enterprise deployment
- [ ] Docker containerization for cloud deployment

## Author

**Muhammad Hamza Azeem**
- GitHub: [ZentaCros](https://github.com/ZentaCros)
- LinkedIn: [hamza-azeem-data-scientist](https://linkedin.com/in/hamza-azeem-data-scientist-86a99925a)

## License

MIT
