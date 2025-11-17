#!/usr/bin/env python
"""
Semantic search over the Twitter API Postman collection.

Usage:
    python semantic_search.py --query "How do I fetch tweets with expansions?" [--k 5] [--rebuild]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
# sentence-transformers is imported lazily inside embed_texts to avoid import errors
# during static analysis or module import if the package is not installed.


BASE_DIR = Path(__file__).resolve().parent
COLLECTION_PATH = BASE_DIR / "Twitter API v2.postman_collection.json"
INDEX_PATH = BASE_DIR / "semantic_index.pkl"
MODEL_NAME = "all-mpnet-base-v2"


@dataclass
class Chunk:
    text: str
    meta: Dict[str, str]


def load_collection(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iter_requests(items: Iterable[Dict], trail: List[str]) -> Iterable[Tuple[List[str], Dict]]:
    """Depth-first traversal yielding (breadcrumb, request)."""
    for item in items:
        name = item.get("name", "").strip()
        new_trail = trail + ([name] if name else [])
        if "item" in item:
            yield from iter_requests(item["item"], new_trail)
        elif "request" in item:
            yield new_trail, item["request"]


def format_url(req_url: Dict) -> str:
    if not req_url:
        return ""
    raw = req_url.get("raw")
    if raw:
        return raw
    path = "/".join(req_url.get("path", []))
    host = ".".join(req_url.get("host", []))
    return f"https://{host}/{path}".rstrip("/")


def render_params(params: List[Dict]) -> str:
    if not params:
        return ""
    lines = []
    for p in params:
        key = p.get("key")
        desc = p.get("description") or ""
        value = p.get("value")
        parts = [f"{key}"]
        if value:
            parts.append(f"default={value}")
        if desc:
            parts.append(desc.replace("\n", " ").strip())
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def build_chunks(collection: Dict) -> List[Chunk]:
    items = collection.get("item", [])
    chunks: List[Chunk] = []
    for trail, req in iter_requests(items, []):
        url = format_url(req.get("url", {}))
        method = (req.get("method") or "").upper()
        description = (req.get("description") or "").strip()
        header_lines = render_params(req.get("header"))
        query_lines = render_params(req.get("url", {}).get("query"))
        body_raw = ""
        body = req.get("body") or {}
        if body.get("raw"):
            body_raw = body["raw"]
        elif body.get("graphql"):
            body_raw = json.dumps(body["graphql"], indent=2)

        text_parts = [
            f"Section: {' > '.join(trail)}",
            f"Method: {method}",
            f"URL: {url}",
        ]
        if description:
            text_parts.append(f"Description: {description}")
        if header_lines:
            text_parts.append(f"Headers:\\n{header_lines}")
        if query_lines:
            text_parts.append(f"Query params:\\n{query_lines}")
        if body_raw:
            text_parts.append(f"Body:\\n{body_raw}")

        chunk_text = "\n".join(text_parts).strip()
        meta = {
            "section": " > ".join(trail),
            "method": method,
            "url": url,
        }
        chunks.append(Chunk(text=chunk_text, meta=meta))
    return chunks

def embed_texts(texts: List[str], model_name: str = MODEL_NAME) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency: please install the 'sentence-transformers' package (pip install -U sentence-transformers)"
        ) from exc

    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings.astype(np.float32)
    return embeddings.astype(np.float32)


def build_index(force: bool = False) -> Tuple[np.ndarray, List[Chunk]]:
    if INDEX_PATH.exists() and not force:
        try:
            with INDEX_PATH.open("rb") as f:
                saved = pickle.load(f)
        except Exception as exc:
            print(f"Warning: failed to load cached index ({exc}); rebuilding...", file=sys.stderr)
        else:
            has_keys = isinstance(saved, dict) and {"embeddings", "chunks"}.issubset(saved)
            model_matches = saved.get("model") == MODEL_NAME
            embeddings = saved.get("embeddings") if has_keys else None
            chunks = saved.get("chunks") if has_keys else None
            shape_matches = isinstance(embeddings, np.ndarray) and len(embeddings) == len(chunks or [])
            if has_keys and model_matches and shape_matches:
                return embeddings, chunks
            print("Warning: cached index is missing data or uses a different model; rebuilding...", file=sys.stderr)

    collection = load_collection(COLLECTION_PATH)
    chunks = build_chunks(collection)
    embeddings = embed_texts([c.text for c in chunks])
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INDEX_PATH.open("wb") as f:
        pickle.dump({"embeddings": embeddings, "chunks": chunks, "model": MODEL_NAME}, f)
    return embeddings, chunks


def search(query: str, k: int = 5, force_rebuild: bool = False) -> Dict:
    embeddings, chunks = build_index(force=force_rebuild)
    query_vec = embed_texts([query])[0]
    scores = np.dot(embeddings, query_vec)
    top_indices = scores.argsort()[-k:][::-1]

    results = []
    for idx in top_indices:
        chunk = chunks[idx]
        results.append(
            {
                "rank": len(results) + 1,
                "score": float(scores[idx]),
                "section": chunk.meta.get("section", ""),
                "method": chunk.meta.get("method", ""),
                "url": chunk.meta.get("url", ""),
                "text": chunk.text,
            }
        )
    return {
        "query": query,
        "k": k,
        "results": results,
        "meta": {"model": MODEL_NAME, "source": str(COLLECTION_PATH.name)},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantic search over Twitter API Postman documentation.")
    parser.add_argument("--query", required=True, help="Natural language question to search for.")
    parser.add_argument("--k", type=int, default=5, help="Number of results to return.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuilding the index.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = search(args.query, k=args.k, force_rebuild=args.rebuild)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
