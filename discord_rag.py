"""Embeddings + Chroma vector store for the Discord docs (text + CLIP images)."""
from pathlib import Path

import re

import chromadb
import torch
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from rag_prep import load_docs

REPO = "discord-api-docs"
DB_DIR = "chroma_db"
TEXT_MODEL = "BAAI/bge-base-en-v1.5"          # 768-d, strong English retrieval model
CLIP_MODEL = "clip-ViT-B-32"                  # bonus 1: text and images in one space
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge query instruction
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_text_model = _clip_model = _client = None
_bm25 = None   # (BM25 index, ids, documents, metadatas)


def text_model():
    global _text_model
    if _text_model is None:
        _text_model = SentenceTransformer(TEXT_MODEL, device=DEVICE)
    return _text_model


def clip_model():
    global _clip_model
    if _clip_model is None:
        _clip_model = SentenceTransformer(CLIP_MODEL, device=DEVICE)
    return _clip_model


def client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=DB_DIR)
    return _client


def build_index(repo=REPO):
    global _bm25
    _bm25 = None
    files, chunks, images = load_docs(repo)
    c = client()
    for name in ("discord_docs", "discord_images"):
        try:
            c.delete_collection(name)
        except Exception:
            pass

    # ---- text chunks ----
    col = c.create_collection("discord_docs", metadata={"hnsw:space": "cosine"})
    emb = text_model().encode([x["text"] for x in chunks], batch_size=32,
                              normalize_embeddings=True, show_progress_bar=True)
    col.add(ids=[x["id"] for x in chunks], documents=[x["text"] for x in chunks],
            metadatas=[x["metadata"] for x in chunks], embeddings=emb.tolist())

    # ---- images referenced by the Activities / Tutorials pages (bonus 1) ----
    uniq = {}
    for im in images:
        p = Path(repo) / im["src"].lstrip("/")
        if p.suffix.lower() in IMG_EXT and p.exists() and im["src"] not in uniq:
            uniq[im["src"]] = {**im, "path": str(p)}
    items = list(uniq.values())
    pil = [Image.open(x["path"]).convert("RGB") for x in items]
    iemb = clip_model().encode(pil, batch_size=16, normalize_embeddings=True)
    icol = c.create_collection("discord_images", metadata={"hnsw:space": "cosine"})
    icol.add(ids=[x["src"] for x in items],
             documents=[x["alt"] or x["title"] for x in items],
             metadatas=[{"path": x["path"], "alt": x["alt"], "doc_title": x["title"], "url": x["url"]}
                        for x in items],
             embeddings=iemb.tolist())
    return {"files": len(files), "chunks": len(chunks), "images": len(items)}


def _tokens(text):
    return re.findall(r"[a-z0-9_.]+", text.lower())


def _bm25_index():
    """Keyword index over the same chunks (built lazily from Chroma)."""
    global _bm25
    if _bm25 is None:
        data = client().get_collection("discord_docs").get(include=["documents", "metadatas"])
        _bm25 = (BM25Okapi([_tokens(d) for d in data["documents"]]),
                 data["ids"], data["documents"], data["metadatas"])
    return _bm25


def search_text(query, k=5, pool=20, rrf_k=60):
    """Hybrid search: dense (bge, cosine) + keyword (BM25), merged with Reciprocal Rank Fusion.
    Dense finds meaning; BM25 finds exact tokens such as '.env', 'DISCORD_TOKEN', 'blocked:csp'."""
    col = client().get_collection("discord_docs")
    q = text_model().encode([QUERY_PREFIX + query], normalize_embeddings=True)
    r = col.query(query_embeddings=q.tolist(), n_results=pool)
    dense_ids = r["ids"][0]
    dist = dict(zip(dense_ids, r["distances"][0]))
    bm25, ids, docs, metas = _bm25_index()
    scores = bm25.get_scores(_tokens(query))
    bm25_ids = [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])[:pool]]
    fused = {}
    for ranking in (dense_ids, bm25_ids):
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
    top = sorted(fused, key=lambda c: -fused[c])[:k]
    pos = {cid: i for i, cid in enumerate(ids)}
    return [{"id": cid, "text": docs[pos[cid]], **metas[pos[cid]],
             "distance": round(dist[cid], 3) if cid in dist else None,
             "rrf": round(fused[cid], 4)} for cid in top]


def search_images(query, k=2, max_distance=0.74):
    """CLIP text->image search. Only images that are close enough are returned."""
    col = client().get_collection("discord_images")
    short = " ".join(query.split()[:40])          # CLIP text encoder max = 77 tokens
    q = clip_model().encode([short], normalize_embeddings=True)
    r = col.query(query_embeddings=q.tolist(), n_results=k)
    return [{**m, "distance": round(dist, 3)}
            for m, dist in zip(r["metadatas"][0], r["distances"][0]) if dist <= max_distance]
