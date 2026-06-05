# 8th Assignment — RAG (Retrieval-Augmented Generation)

## Project Overview

Full RAG pipeline for question-answering over **3 landmark AI research papers**. Loads PDFs, chunks/embeds text, builds a FAISS vector index with MMR retrieval, and generates answers with source attribution using Flan-T5-Large — all locally without external LLM APIs.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| PDF Loading | LangChain `PyPDFLoader` |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) |
| Vector DB | FAISS (IndexFlatIP, cosine similarity, persisted to disk) |
| Retrieval | MMR (Maximal Marginal Relevance) |
| LLM | `google/flan-t5-large` (770M params, CPU-capable) |
| Orchestration | LangChain `RetrievalQA` chain |

## File Structure

```
8th RAG/
├── RAG/
│   ├── rag_system.py       ← Complete RAG system (559 lines)
│   └── requirements.txt    ← 9 dependencies
└── fd6LsbgvTRy5XtEgpHTD_RAG Project Dataset/
    └── RAG Project Dataset/
        ├── 1706.03762v7.pdf  ← "Attention Is All You Need" (Vaswani et al., 2017)
        ├── 2005.11401v4.pdf  ← "RAG for Knowledge-Intensive NLP" (Lewis et al., 2020)
        └── 2005.14165v4.pdf  ← "Language Models are Few-Shot Learners" GPT-3 (Brown et al., 2020)
```

## RAG Pipeline Architecture

```
3 PDFs → PyPDFLoader → RecursiveCharacterTextSplitter (700 chars, 120 overlap)
    → clean_text() (dehyphenation, whitespace) → chunks with metadata
    → HuggingFaceEmbeddings (MiniLM-L6-v2) → FAISS IndexFlatIP (saved to disk)
    → MMR Retriever (fetch_k=20, top_k=4, λ=0.65)
    → Flan-T5-Large → RetrievalQA chain → answer + source attribution
```

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Chunk size 700 chars | ~175 tokens; 4 chunks fit Flan-T5 512-token input |
| 17% overlap (120 chars) | Prevents cutting sentences at exact boundary |
| MMR λ=0.65 | 65% relevance, 35% diversity — avoids returning 4 near-identical paragraphs |
| `do_sample=False` | Deterministic, reproducible answers |
| `repetition_penalty=1.25` | Suppresses repetitive filler |
| FAISS disk persistence | Skip re-embedding on subsequent runs |

## Source Attribution System

Per answer returns deduplicated sources with:
- Paper title + authors
- Page number (1-indexed)
- Source filename
- Topic tag
- First 280-char excerpt

## Sample Questions (5)

1. Main components of a RAG model and interaction
2. Two sub-layers in each Transformer encoder layer
3. Positional encoding implementation and necessity
4. Multi-head attention and benefits
5. Few-shot learning in GPT-3

## Work Completed

- [x] 4-section modular RAG system (preprocessing → retrieval → generation → attribution)
- [x] PDF text cleaning (dehyphenation, whitespace collapse, lone-number removal)
- [x] FAISS vector index with disk persistence
- [x] MMR retrieval with configurable diversity/relevance tradeoff
- [x] Flan-T5-Large local LLM (no API key needed)
- [x] Hallucination prevention via "use ONLY the context" prompt
- [x] Full source attribution with paper/page/excerpt
- [x] JSON output of all QA results
- [x] Interactive REPL mode for custom questions
- [x] Pretty-printed boxed display output

## Complexity

**High** — End-to-end RAG system from scratch: PDF ingestion, text preprocessing, embedding, vector indexing, MMR retrieval, local LLM generation, and source attribution. All components custom-configured, not default.
