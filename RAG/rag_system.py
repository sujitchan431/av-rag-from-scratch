#!/usr/bin/env python3
"""
RAG System for AI Research Papers — Question Answering
=======================================================
Papers:
  1. "Attention Is All You Need"                         (1706.03762v7.pdf)
  2. "Retrieval-Augmented Generation..."                 (2005.11401v4.pdf)
  3. "Language Models are Few-Shot Learners" (GPT-3)    (2005.14165v4.pdf)

Deliverables:
  1. Document Preprocessing  — Load, clean, chunk, vectorize PDFs
  2. Retrieval System        — FAISS index + MMR retriever
  3. Answer Generation       — Flan-T5-Large LLM
  4. Source Attribution      — Paper title, authors, page, excerpt

Install: pip install -r requirements.txt
Run    : python rag_system.py
"""

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

import os, re, json
from pathlib import Path
from typing import List, Dict
from collections import Counter

BASE_DIR = r"Location of your PDF files here" # <--- UPDATE THIS PATH

# Paper registry — maps filename → human-readable metadata
PAPER_META = {
    "1706.03762v7.pdf": {
        "title":   "Attention Is All You Need",
        "authors": "Vaswani et al., 2017",
        "topic":   "Transformer Architecture",
    },
    "2005.11401v4.pdf": {
        "title":   "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "authors": "Lewis et al., 2020",
        "topic":   "RAG Framework",
    },
    "2005.14165v4.pdf": {
        "title":   "Language Models are Few-Shot Learners",
        "authors": "Brown et al., 2020",
        "topic":   "GPT-3 / Few-Shot Learning",
    },
}

PDF_PATHS   = [os.path.join(BASE_DIR, fn) for fn in PAPER_META]
FAISS_DIR   = os.path.join(BASE_DIR, "faiss_index")
RESULTS_OUT = os.path.join(BASE_DIR, "rag_qa_results.json")

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 700    # chars per chunk  (~175 tokens)
CHUNK_OVERLAP = 120    # overlap between chunks

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K      = 4     # final chunks returned
FETCH_K    = 20    # candidate pool before MMR reranking
MMR_LAMBDA = 0.65  # 0=max diversity, 1=max relevance

# ── Embedding model ───────────────────────────────────────────────────────────
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# 22M params | 384-dim | fast CPU inference | strong semantic search

# ── LLM ───────────────────────────────────────────────────────────────────────
LLM_MODEL = "google/flan-t5-large"
# 770M params | instruction-tuned | CPU-capable | good QA performance


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DOCUMENT PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


def load_pdfs(paths: List[str]) -> List[Document]:
    """
    Load each PDF with PyPDFLoader and attach structured metadata.

    Metadata per page:
        source_file  — filename (used as stable key)
        paper_title  — human-readable title
        authors      — citation string
        topic        — subject area
        page         — 1-indexed page number
    """
    all_docs: List[Document] = []

    for path in paths:
        fn   = Path(path).name
        meta = PAPER_META.get(fn, {})

        loader = PyPDFLoader(path)
        docs   = loader.load()

        for doc in docs:
            doc.metadata.update({
                "source_file": fn,
                "paper_title": meta.get("title",   fn),
                "authors":     meta.get("authors", ""),
                "topic":       meta.get("topic",   ""),
                "page":        doc.metadata.get("page", 0) + 1,   # 1-indexed
            })

        print(f"  ✓ [{len(docs):3d} pages]  {meta.get('title', fn)[:55]}")
        all_docs.extend(docs)

    return all_docs


def clean_text(text: str) -> str:
    """
    Remove common PDF extraction noise:
      - Hyphenation across line breaks  (e.g. "atten-\\ntion" → "attention")
      - Excessive whitespace / newlines
      - Lone page numbers
    """
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)   # dehyphenate
    text = re.sub(r'\s+', ' ', text)                        # collapse whitespace
    text = re.sub(r'^\s*\d{1,3}\s*$', '', text, flags=re.MULTILINE)  # lone nums
    return text.strip()


def chunk_documents(docs: List[Document]) -> List[Document]:
    """
    Split pages into overlapping fixed-size chunks.

    Strategy
    --------
    RecursiveCharacterTextSplitter tries separators in order:
      paragraph break → line break → sentence end → space → char
    This preserves semantic boundaries as much as possible.

    chunk_size=700 / overlap=120
      → each chunk ≈ 175 tokens
      → 4 chunks in context ≈ 700 tokens  (fits flan-t5-large input limit)
      → 17% overlap prevents cutting a sentence exactly at boundary
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    raw_chunks = splitter.split_documents(docs)

    chunks: List[Document] = []
    for i, c in enumerate(raw_chunks):
        c.page_content    = clean_text(c.page_content)
        c.metadata["chunk_id"] = i
        if len(c.page_content) >= 80:   # drop near-empty chunks (headers etc.)
            chunks.append(c)

    return chunks


def preprocessing_report(docs: List[Document], chunks: List[Document]):
    """Print preprocessing statistics."""
    dist = Counter(c.metadata["paper_title"] for c in chunks)
    avg  = sum(len(c.page_content) for c in chunks) // len(chunks)

    print(f"\n  Total pages  : {len(docs)}")
    print(f"  Total chunks : {len(chunks)}")
    print(f"  Avg chunk    : {avg} chars  (~{avg//4} tokens)")
    print(f"\n  Distribution:")
    for title, n in dist.items():
        bar = "█" * (n // 5)
        print(f"    {n:4d} | {bar:<20} | {title[:45]}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — RETRIEVAL SYSTEM  (Embeddings + FAISS + MMR)
# ══════════════════════════════════════════════════════════════════════════════

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def build_embeddings() -> HuggingFaceEmbeddings:
    """
    Load sentence-transformer embedding model.

    all-MiniLM-L6-v2
      • 384-dimensional dense vectors
      • Trained via contrastive learning on 1B+ sentence pairs
      • normalize_embeddings=True  →  dot product = cosine similarity
      • ~5ms per chunk on CPU
    """
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )


def build_vectorstore(
    chunks:  List[Document],
    emb:     HuggingFaceEmbeddings,
    rebuild: bool = False,
) -> FAISS:
    """
    Build (or reload) a FAISS vector index.

    FAISS (Facebook AI Similarity Search)
      • In-memory IndexFlatIP (inner product on unit vectors = cosine sim)
      • Exact search — no approximation, no accuracy loss
      • Saved to disk so rebuilding is skipped on subsequent runs

    Set rebuild=True to force re-indexing (e.g. after adding new papers).
    """
    if os.path.exists(FAISS_DIR) and not rebuild:
        print(f"  Loading FAISS index from {FAISS_DIR} ...")
        vs = FAISS.load_local(
            FAISS_DIR, emb, allow_dangerous_deserialization=True
        )
        print(f"  ✓ Index loaded")
    else:
        print(f"  Building FAISS index over {len(chunks)} chunks ...")
        vs = FAISS.from_documents(chunks, emb)
        vs.save_local(FAISS_DIR)
        print(f"  ✓ Index built & saved to {FAISS_DIR}")

    return vs


def build_retriever(vs: FAISS):
    """
    MMR (Maximal Marginal Relevance) retriever.

    Pipeline
    --------
    1. Embed the query with the same model used for indexing.
    2. Fetch top-FETCH_K candidates by cosine similarity (fast FAISS lookup).
    3. Apply MMR to select TOP_K chunks that are:
         (a) relevant to the query
         (b) diverse among themselves — avoids 4 near-identical paragraphs

    MMR objective for doc d_i:
        argmax [ λ · sim(q, d_i)  −  (1−λ) · max_{d_j ∈ S} sim(d_i, d_j) ]

    lambda_mult=0.65  →  65% relevance, 35% diversity penalty.
    Good balance: still gets best matches but pulls from different sections.
    """
    return vs.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k":           TOP_K,
            "fetch_k":     FETCH_K,
            "lambda_mult": MMR_LAMBDA,
        },
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — LLM ANSWER GENERATION
# ══════════════════════════════════════════════════════════════════════════════

from transformers import pipeline as hf_pipeline, AutoTokenizer
from langchain_community.llms import HuggingFacePipeline
import torch


def load_llm() -> HuggingFacePipeline:
    """
    Load Flan-T5-Large for generative answer synthesis.

    Flan-T5-Large
      • 770M parameters (encoder-decoder)
      • Fine-tuned on 1,800+ tasks with natural language instructions
      • Handles QA, summarisation, reasoning natively
      • max_new_tokens=350  →  detailed answers without runaway generation
      • do_sample=False     →  deterministic (reproducible) answers
      • truncation=True     →  silently trims context if >512 input tokens
      • repetition_penalty  →  suppresses repetitive filler phrases

    No GPU required — runs on CPU in ~5-15 sec per query.
    First run downloads ~780 MB model weights (cached afterwards).
    """
    device = 0 if torch.cuda.is_available() else -1
    print(f"  Device : {'CUDA GPU' if device == 0 else 'CPU'}")
    print(f"  Model  : {LLM_MODEL}  (~780 MB, downloads on first run)")

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)

    pipe = hf_pipeline(
        task="text2text-generation",
        model=LLM_MODEL,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=350,
        do_sample=False,
        truncation=True,
        repetition_penalty=1.25,
    )

    return HuggingFacePipeline(pipeline=pipe)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — RAG CHAIN + SOURCE ATTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# Prompt Engineering
# ------------------
# • "Use ONLY the context" prevents hallucination from training memory.
# • Explicit instruction for technical depth matches research-paper domain.
# • "If not in context, say so" forces honest attribution.

RAG_PROMPT = """You are an expert AI research assistant.
Answer the question using ONLY the information in the context provided below.
Be specific, technical, and thorough. Cite details directly from the context.
If the context does not contain enough information, state that clearly.

Context:
{context}

Question: {question}

Answer:"""


def build_rag_chain(llm: HuggingFacePipeline, retriever) -> RetrievalQA:
    """
    Assemble the RAG chain.

    chain_type="stuff"
      Concatenates all TOP_K retrieved chunks into one context string,
      then passes [prompt + context + question] to the LLM in a single call.
      Simple, low-latency, works well when chunks fit the model's input window.

    return_source_documents=True
      The chain returns the raw Document objects used for generation,
      enabling precise source attribution (paper, page, excerpt).
    """
    prompt = PromptTemplate(
        template=RAG_PROMPT,
        input_variables=["context", "question"],
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt, "verbose": False},
    )

    return chain


def ask(chain: RetrievalQA, question: str) -> Dict:
    """
    Run one question through the RAG pipeline.

    Returns
    -------
    {
      "question": str,
      "answer":   str,          ← LLM-generated answer
      "sources":  [             ← attributed source chunks (deduplicated)
        {
          "paper_title": str,
          "authors":     str,
          "page":        int,
          "file":        str,
          "topic":       str,
          "excerpt":     str,   ← first 280 chars of the chunk
        }, ...
      ]
    }
    """
    out    = chain.invoke({"query": question})
    answer = out["result"].strip()
    docs   = out.get("source_documents", [])

    # Deduplicate: same paper + same page → one source entry
    sources = []
    seen    = set()
    for doc in docs:
        m   = doc.metadata
        key = f"{m.get('source_file')}||{m.get('page')}"
        if key not in seen:
            seen.add(key)
            excerpt = doc.page_content[:280]
            if len(doc.page_content) > 280:
                excerpt += "…"
            sources.append({
                "paper_title": m.get("paper_title", "Unknown"),
                "authors":     m.get("authors",     ""),
                "page":        m.get("page",         "?"),
                "file":        m.get("source_file",  "?"),
                "topic":       m.get("topic",        ""),
                "excerpt":     excerpt,
            })

    return {"question": question, "answer": answer, "sources": sources}


# ══════════════════════════════════════════════════════════════════════════════
# DISPLAY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _wrap(text: str, width: int = 72, indent: str = "") -> str:
    """Word-wrap text to width."""
    words, lines, line = text.split(), [], ""
    for w in words:
        if len(line) + len(w) + 1 <= width:
            line = f"{line} {w}" if line else w
        else:
            lines.append(indent + line)
            line = w
    if line:
        lines.append(indent + line)
    return "\n".join(lines)


def display_result(r: Dict, show_excerpts: bool = True):
    """Pretty-print a RAG result with full source attribution."""
    W = 76

    print("\n" + "╔" + "═" * W + "╗")
    print(f"║  QUESTION                                                                    ║")
    for ln in _wrap(r["question"], W - 4, "  ").split("\n"):
        print(f"║  {ln:<{W - 4}} ║")

    print("╠" + "═" * W + "╣")
    print(f"║  ANSWER                                                                      ║")
    for ln in _wrap(r["answer"], W - 4, "  ").split("\n"):
        print(f"║  {ln:<{W - 4}} ║")

    print("╠" + "═" * W + "╣")
    ns = len(r["sources"])
    hdr = f"  SOURCES  ({ns} chunk{'s' if ns != 1 else ''} retrieved)"
    print(f"║{hdr:<{W}} ║")

    for i, s in enumerate(r["sources"], 1):
        print("╟" + "─" * W + "╢")
        title_line = f"  [{i}] {s['paper_title']}"
        print(f"║{title_line:<{W}} ║")
        auth_line  = f"       {s['authors']}  |  Page {s['page']}  |  Topic: {s['topic']}"
        print(f"║{auth_line:<{W}} ║")
        file_line  = f"       File: {s['file']}"
        print(f"║{file_line:<{W}} ║")

        if show_excerpts:
            print(f"║{'       Excerpt:':<{W}} ║")
            for ln in _wrap(s["excerpt"], W - 9, "         ").split("\n"):
                print(f"║  {ln:<{W - 4}} ║")

    print("╚" + "═" * W + "╝\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

SAMPLE_QUESTIONS = [
    "What are the main components of a RAG model, and how do they interact?",
    "What are the two sub-layers in each encoder layer of the Transformer model?",
    "Explain how positional encoding is implemented in Transformers and why it is necessary.",
    "Describe the concept of multi-head attention in the Transformer architecture. Why is it beneficial?",
    "What is few-shot learning, and how does GPT-3 implement it during inference?",
]


def build_rag_system(rebuild_index: bool = False):
    """
    Build and return the complete RAG chain.
    Call this once; then use ask() repeatedly.
    """
    print("\n[1/4]  DOCUMENT PREPROCESSING")
    print("       " + "─" * 50)
    docs   = load_pdfs(PDF_PATHS)
    chunks = chunk_documents(docs)
    preprocessing_report(docs, chunks)

    print("\n[2/4]  RETRIEVAL SYSTEM — Embeddings + FAISS + MMR")
    print("       " + "─" * 50)
    emb     = build_embeddings()
    vs      = build_vectorstore(chunks, emb, rebuild=rebuild_index)
    ret     = build_retriever(vs)
    print(f"  ✓ MMR retriever  k={TOP_K}, fetch_k={FETCH_K}, λ={MMR_LAMBDA}")

    print("\n[3/4]  ANSWER GENERATION — Loading LLM")
    print("       " + "─" * 50)
    llm   = load_llm()
    chain = build_rag_chain(llm, ret)
    print("  ✓ RAG chain ready")

    return chain


def run_sample_questions(chain: RetrievalQA) -> List[Dict]:
    """Run all sample questions, display results, save JSON."""
    print("\n[4/4]  QUESTION ANSWERING")
    print("       " + "─" * 50)

    results = []
    for i, q in enumerate(SAMPLE_QUESTIONS, 1):
        print(f"\n  → Q{i}/{len(SAMPLE_QUESTIONS)}: {q[:60]}...")
        r = ask(chain, q)
        display_result(r, show_excerpts=True)
        results.append(r)

    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved → {RESULTS_OUT}")
    return results


def interactive_mode(chain: RetrievalQA):
    """REPL for asking arbitrary questions."""
    print("\n" + "═" * 50)
    print("  INTERACTIVE Q&A  (type 'quit' to exit)")
    print("═" * 50)

    while True:
        try:
            q = input("\n  Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not q or q.lower() in {"quit", "exit", "q"}:
            print("  Exiting.")
            break

        r = ask(chain, q)
        display_result(r, show_excerpts=True)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("╔" + "═" * 60 + "╗")
    print("║   RAG SYSTEM — AI Research Papers QA                  ║")
    print("║   Transformer  ·  RAG  ·  GPT-3                       ║")
    print("╚" + "═" * 60 + "╝")

    # Build system (set rebuild_index=True to re-embed after adding papers)
    chain = build_rag_system(rebuild_index=False)

    # Run the 5 sample questions
    run_sample_questions(chain)

    # Launch interactive Q&A
    interactive_mode(chain)
