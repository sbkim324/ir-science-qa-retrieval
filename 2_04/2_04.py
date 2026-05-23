import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENTS_PATH = ROOT_DIR / "data" / "documents.jsonl"
DEFAULT_BASELINE_PATH = ROOT_DIR / "submission" / "0_05.csv"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "submission" / "0_05_snowflake_arctic_l_v2_ko_1024.csv"
DEFAULT_MODEL_NAME = "dragonkue/snowflake-arctic-embed-l-v2.0-ko"
EXPECTED_DIMS = 1024


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def encode_texts(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int,
    label: str,
    prompt_name: Optional[str] = None,
) -> np.ndarray:
    print(f"Encoding {label}: {len(texts)} texts")
    encode_kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "show_progress_bar": True,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }
    if prompt_name:
        encode_kwargs["prompt_name"] = prompt_name

    try:
        embeddings = model.encode(texts, **encode_kwargs)
    except TypeError:
        # Older sentence-transformers versions may not support prompt_name.
        if prompt_name == "query":
            texts = [f"query: {text}" for text in texts]
        encode_kwargs.pop("prompt_name", None)
        embeddings = model.encode(texts, **encode_kwargs)

    embeddings = np.asarray(embeddings, dtype=np.float32)
    embeddings = l2_normalize(embeddings)

    if embeddings.ndim != 2:
        raise ValueError(f"{label} embeddings must be 2D, got shape={embeddings.shape}")
    if embeddings.shape[1] != EXPECTED_DIMS:
        raise ValueError(
            f"{DEFAULT_MODEL_NAME} should output {EXPECTED_DIMS} dims, "
            f"but got {embeddings.shape[1]} dims."
        )

    print(f"{label} embedding shape: {embeddings.shape}")
    return embeddings


def topk_exact_cosine(
    query_embeddings: np.ndarray,
    document_embeddings: np.ndarray,
    topk: int,
) -> Tuple[np.ndarray, np.ndarray]:
    scores = query_embeddings @ document_embeddings.T
    candidate_count = min(topk, scores.shape[1])
    unordered_indices = np.argpartition(-scores, kth=candidate_count - 1, axis=1)[:, :candidate_count]
    unordered_scores = np.take_along_axis(scores, unordered_indices, axis=1)
    order = np.argsort(-unordered_scores, axis=1)
    top_indices = np.take_along_axis(unordered_indices, order, axis=1)
    top_scores = np.take_along_axis(unordered_scores, order, axis=1)
    return top_indices, top_scores


def get_rows_to_reretrieve(rows: List[Dict[str, Any]]) -> Tuple[List[int], List[str]]:
    row_indices: List[int] = []
    queries: List[str] = []

    for row_idx, row in enumerate(rows):
        baseline_topk = row.get("topk") or []
        standalone_query = (row.get("standalone_query") or "").strip()

        # Keep the 0_05 blank/query policy fixed to isolate embedding-model effects.
        if not baseline_topk or not standalone_query:
            continue

        row_indices.append(row_idx)
        queries.append(standalone_query)

    return row_indices, queries


def replace_topk(
    baseline_rows: List[Dict[str, Any]],
    docs: List[Dict[str, Any]],
    row_indices: List[int],
    top_indices: np.ndarray,
    top_scores: np.ndarray,
) -> List[Dict[str, Any]]:
    output_rows = [dict(row) for row in baseline_rows]

    for query_pos, row_idx in enumerate(row_indices):
        selected_doc_indices = top_indices[query_pos]
        selected_scores = top_scores[query_pos]
        selected_docs = [docs[int(doc_idx)] for doc_idx in selected_doc_indices]

        output_rows[row_idx]["topk"] = [doc["docid"] for doc in selected_docs]
        output_rows[row_idx]["references"] = [
            {
                "score": float(score),
                "content": doc["content"],
            }
            for doc, score in zip(selected_docs, selected_scores)
        ]

    return output_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a 0_05-based submission using "
            "dragonkue/snowflake-arctic-embed-l-v2.0-ko "
            "1024-dimensional exact cosine retrieval."
        )
    )
    parser.add_argument("--documents", type=Path, default=DEFAULT_DOCUMENTS_PATH)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--device", default=None, help="Optional torch device, e.g. cuda or cpu.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--query-batch-size", type=int, default=64)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument(
        "--disable-query-prompt",
        action="store_true",
        help="Encode queries without prompt_name='query'. Useful for ablation only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading documents: {args.documents}")
    docs = load_jsonl(args.documents)
    print(f"Loaded documents: {len(docs)}")

    print(f"Loading 0_05 baseline: {args.baseline}")
    baseline_rows = load_jsonl(args.baseline)
    row_indices, queries = get_rows_to_reretrieve(baseline_rows)
    print(f"Baseline rows: {len(baseline_rows)}")
    print(f"Rows kept blank from 0_05: {len(baseline_rows) - len(row_indices)}")
    print(f"Rows to re-retrieve: {len(row_indices)}")

    model_kwargs: Dict[str, Any] = {}
    if args.device:
        model_kwargs["device"] = args.device

    print(f"Loading model: {args.model_name}")
    model = SentenceTransformer(args.model_name, **model_kwargs)
    max_seq_length = getattr(model, "max_seq_length", None)
    if max_seq_length is not None:
        print(f"Model max_seq_length: {max_seq_length}")

    document_texts = [doc["content"] for doc in docs]
    document_embeddings = encode_texts(
        model=model,
        texts=document_texts,
        batch_size=args.batch_size,
        label="documents",
    )

    query_prompt_name = None if args.disable_query_prompt else "query"
    print(f"Query prompt_name: {query_prompt_name or 'disabled'}")
    query_embeddings = encode_texts(
        model=model,
        texts=queries,
        batch_size=args.query_batch_size,
        label="queries",
        prompt_name=query_prompt_name,
    )

    print("Running exact cosine retrieval")
    top_indices, top_scores = topk_exact_cosine(
        query_embeddings=query_embeddings,
        document_embeddings=document_embeddings,
        topk=args.topk,
    )

    output_rows = replace_topk(
        baseline_rows=baseline_rows,
        docs=docs,
        row_indices=row_indices,
        top_indices=top_indices,
        top_scores=top_scores,
    )
    write_jsonl(args.output, output_rows)

    nonblank = sum(1 for row in output_rows if row.get("topk"))
    blank = len(output_rows) - nonblank
    print(f"Wrote: {args.output}")
    print(f"nonblank={nonblank}, blank={blank}, topk={args.topk}, dims={EXPECTED_DIMS}")


if __name__ == "__main__":
    main()
