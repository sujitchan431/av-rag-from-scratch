<div align="center">

# 🔍 RAG System — AI Research Papers QA

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.1.x-green)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-blue)](https://github.com/facebookresearch/faiss)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Full RAG pipeline for QA over 3 landmark AI papers — Attention Is All You Need, RAG (Lewis et al.), and GPT-3. No cloud API needed — runs entirely on local CPU.

**🎓 Part of the [Analytics Vidhya GenAI Pinnacle Plus Program](https://www.analyticsvidhya.com/)**

</div>

---

## 📋 Overview

End-to-end RAG system built from scratch: PDF ingestion → text cleaning → chunking → FAISS vector indexing → MMR retrieval → Flan-T5-Large generation → full source attribution. Runs locally, no API keys required.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| PDF Loading | LangChain `PyPDFLoader` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) |
| Vector DB | FAISS `IndexFlatIP` (cosine similarity, disk-persisted) |
| Retrieval | MMR (Maximal Marginal Relevance) |
| LLM | `google/flan-t5-large` (770M params, CPU-capable) |
| Orchestration | LangChain `RetrievalQA` |

---

## 📁 Project Structure

```
8th RAG/
├── RAG/
│   ├── rag_system.py       ← Complete RAG system (559 lines)
│   └── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run

```bash
pip install -r RAG/requirements.txt
# First run downloads ~780MB Flan-T5-Large (cached after)
python RAG/rag_system.py
```

> **No API keys needed.** Runs on CPU (5-15 sec/query).

---

## 📄 Source Papers

| File | Paper | Authors |
|------|-------|---------|
| `1706.03762v7.pdf` | Attention Is All You Need | Vaswani et al., 2017 |
| `2005.11401v4.pdf` | Retrieval-Augmented Generation for Knowledge-Intensive NLP | Lewis et al., 2020 |
| `2005.14165v4.pdf` | Language Models are Few-Shot Learners (GPT-3) | Brown et al., 2020 |

---

## 🔧 RAG Architecture

```
3 PDFs → PyPDFLoader → RecursiveCharacterTextSplitter (700 chars, 120 overlap)
    → clean_text() (dehyphenation, whitespace collapse)
    → HuggingFaceEmbeddings (MiniLM-L6-v2, 384-dim)
    → FAISS IndexFlatIP (saved to disk)
    → MMR Retriever (fetch_k=20 → top_k=4, λ=0.65)
    → Flan-T5-Large → RetrievalQA
    → Answer + Source Attribution (paper, page, excerpt)
```

---

## 🎯 Design Decisions

| Decision | Rationale |
|----------|-----------|
| Chunk size 700 chars | ~175 tokens; 4 chunks fit T5 512-token limit |
| 17% overlap | Prevents cutting sentences at boundaries |
| MMR λ=0.65 | 65% relevance, 35% diversity — avoids 4 identical paragraphs |
| `do_sample=False` | Deterministic, reproducible answers |
| FAISS disk cache | Skip re-embedding on re-runs |
| "Use ONLY the context" | Prevents hallucination from training memory |

---

## 💡 Key Learnings

- Chunking strategies and why overlap matters
- FAISS IndexFlatIP for exact cosine similarity search
- MMR vs simple top-k: diversity prevents repetitive context
- Encoder-decoder LLM (Flan-T5) for QA vs decoder-only
- Source attribution: deduplicate by paper+page, show 280-char excerpts
- Hallucination prevention via grounding-only prompts

---

## 📝 Sample Questions

1. What are the main components of a RAG model?
2. What are the two sub-layers in each Transformer encoder?
3. How is positional encoding implemented in Transformers?
4. What is multi-head attention and why is it beneficial?
5. How does GPT-3 implement few-shot learning at inference?

---

## 🎓 Program Context

This project is **Assignment 8** of the **Analytics Vidhya GenAI Pinnacle Plus Program** — RAG Systems module.

---

## 📄 License

MIT © 2026 [sujitchan431](https://github.com/sujitchan431)
