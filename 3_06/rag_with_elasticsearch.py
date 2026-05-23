import os
import json
import traceback
from pathlib import Path

import torch
from dotenv import load_dotenv
from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer

# ============================================================
# 3_01 설정
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

load_dotenv(PROJECT_DIR / ".env")

# Public LB 추정 범위만 검색할지 여부
# - True  : 0~109행만 검색, 110~219행은 빈 결과로 채움
# - False : 전체 0~219행 검색. 최종 private/full 제출 때 사용
PUBLIC_ONLY_MODE = True

# public LB가 0~109행만 반영되는 것으로 추정되어 110으로 설정
PUBLIC_END_IDX = 110

# ============================================================
# 3_01 설정: 0_05 standalone_query 캐시 사용
# ============================================================
# 0_05에서 생성된 standalone_query를 재사용하여 OpenAI API 호출 없이 검색만 다시 수행한다.
CACHE_SUBMISSION_PATH = BASE_DIR / "0_05.csv"

# 출력 파일: 실행 폴더 안 sample_submission.csv
OUTPUT_PATH = BASE_DIR / "sample_submission.csv"

# Weighted Hybrid 가중치: 3_06 실험
SPARSE_WEIGHT = 0.35
DENSE_WEIGHT = 0.65

# 검색 후보 수
# BM25 top10 + Dense top10을 가져온 뒤 가중치 결합으로 최종 top3 선택
HYBRID_CANDIDATE_SIZE = 10
FINAL_TOPK = 3

# ============================================================
# 3_01 임베딩 모델 설정
# ============================================================
# 1_05 기존 모델:
# snunlp/KR-SBERT-V40K-klueNLI-augSTS, dims 768
#
# 3_01 변경 모델:
# 2_04 채택 모델 dragonkue/snowflake-arctic-embed-l-v2.0-ko, dims 1024
EMBEDDING_MODEL_NAME = "dragonkue/snowflake-arctic-embed-l-v2.0-ko"
EMBEDDING_DIMS = 1024

# GPU 사용 가능하면 자동으로 cuda 사용
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 80)
print("[3_01] 1_05 weighted hybrid + 2_04 snowflake embedding model")
print(f"[DEVICE] {DEVICE}")

if DEVICE == "cuda":
    print(f"[GPU] {torch.cuda.get_device_name(0)}")

print(f"[MODEL] {EMBEDDING_MODEL_NAME}")
print(f"[DIMS] {EMBEDDING_DIMS}")
print(f"[SPARSE_WEIGHT] {SPARSE_WEIGHT}")
print(f"[DENSE_WEIGHT] {DENSE_WEIGHT}")
print("[OpenAI API call in default F5 run] NO")
print("=" * 80)

# ============================================================
# Sentence Transformer 모델 초기화
# ============================================================
model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=DEVICE)


# SentenceTransformer를 이용하여 문서 임베딩 생성
def get_embedding(sentences):
    """
    문서 임베딩용 함수.
    2_04 방식처럼 normalize_embeddings=True를 사용한다.
    """
    return model.encode(
        sentences,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


# SentenceTransformer를 이용하여 query 임베딩 생성
def get_query_embedding(sentences):
    """
    query 임베딩용 함수.
    2_04 코드처럼 가능하면 prompt_name='query'를 사용한다.
    sentence-transformers 버전이 prompt_name을 지원하지 않으면
    'query: ...' prefix를 붙이는 방식으로 fallback한다.
    """
    try:
        return model.encode(
            sentences,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            prompt_name="query",
        )
    except TypeError:
        prefixed_sentences = [f"query: {text}" for text in sentences]

        return model.encode(
            prefixed_sentences,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )


# 주어진 문서의 리스트에서 배치 단위로 임베딩 생성
def get_embeddings_in_batches(docs, batch_size=32):
    batch_embeddings = []

    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        contents = [doc["content"] for doc in batch]

        embeddings = get_embedding(contents)
        batch_embeddings.extend(embeddings)

        print(f"[Embedding] document batch {i} ~ {i + len(batch) - 1}")

    return batch_embeddings


# 새로운 index 생성
def create_es_index(index, settings, mappings):
    if es.indices.exists(index=index):
        es.indices.delete(index=index)

    es.indices.create(index=index, settings=settings, mappings=mappings)


# 지정된 인덱스 삭제
def delete_es_index(index):
    if es.indices.exists(index=index):
        es.indices.delete(index=index)


# Elasticsearch 헬퍼 함수를 사용하여 대량 인덱싱 수행
def bulk_add(index, docs):
    actions = [
        {
            "_index": index,
            "_source": doc,
        }
        for doc in docs
    ]

    return helpers.bulk(es, actions)


# 역색인을 이용한 검색
def sparse_retrieve(query_str, size):
    query = {
        "match": {
            "content": {
                "query": query_str
            }
        }
    }

    return es.search(index="test", query=query, size=size, sort="_score")


# Vector 유사도를 이용한 검색
def dense_retrieve(query_str, size):
    query_embedding = get_query_embedding([query_str])[0]

    knn = {
        "field": "embeddings",
        "query_vector": query_embedding.tolist(),
        "k": size,
        "num_candidates": 100,
    }

    return es.search(index="test", knn=knn)


def normalize_scores(hits):
    """
    Elasticsearch 검색 결과의 _score를 0~1 범위로 정규화한다.
    검색 결과가 1개뿐이거나 점수가 모두 같으면 모두 1.0으로 처리한다.
    """
    if not hits:
        return {}

    scores = [hit["_score"] for hit in hits]
    min_score = min(scores)
    max_score = max(scores)

    normalized = {}

    for hit in hits:
        docid = hit["_source"]["docid"]

        if max_score == min_score:
            normalized[docid] = 1.0
        else:
            normalized[docid] = (hit["_score"] - min_score) / (max_score - min_score)

    return normalized


# 1_02: BM25 우선 Hybrid Retrieval
# BM25 결과를 우선 사용하고, BM25 결과가 3개 미만일 때만 Dense 결과로 보충한다.
# 3_01 기본 실행에서는 사용하지 않지만, 후속 실험을 위해 보존한다.
def hybrid_retrieve_bm25_first(query_str, size=3):
    sparse_result = sparse_retrieve(query_str, size)
    dense_result = dense_retrieve(query_str, size)

    final_hits = []
    seen_docids = set()

    # 1) BM25 결과를 먼저 추가
    for hit in sparse_result["hits"]["hits"]:
        docid = hit["_source"]["docid"]

        if docid not in seen_docids:
            final_hits.append(hit)
            seen_docids.add(docid)

        if len(final_hits) >= size:
            break

    # 2) BM25 결과가 부족할 때 Dense 결과로 보충
    if len(final_hits) < size:
        for hit in dense_result["hits"]["hits"]:
            docid = hit["_source"]["docid"]

            if docid not in seen_docids:
                final_hits.append(hit)
                seen_docids.add(docid)

            if len(final_hits) >= size:
                break

    return {
        "hits": {
            "hits": final_hits
        }
    }


# 1_05: BM25 + Dense Weighted Hybrid Retrieval
# BM25와 Dense 결과를 각각 정규화한 뒤 0.85 / 0.15 가중치로 결합한다.
def hybrid_retrieve_weighted(query_str, size=3, candidate_size=10):
    sparse_result = sparse_retrieve(query_str, candidate_size)
    dense_result = dense_retrieve(query_str, candidate_size)

    sparse_hits = sparse_result["hits"]["hits"]
    dense_hits = dense_result["hits"]["hits"]

    sparse_norm = normalize_scores(sparse_hits)
    dense_norm = normalize_scores(dense_hits)

    doc_store = {}

    # BM25 후보 저장
    for hit in sparse_hits:
        docid = hit["_source"]["docid"]
        doc_store[docid] = hit

    # Dense 후보 저장
    for hit in dense_hits:
        docid = hit["_source"]["docid"]

        if docid not in doc_store:
            doc_store[docid] = hit

    combined = []

    for docid, hit in doc_store.items():
        sparse_score = sparse_norm.get(docid, 0.0)
        dense_score = dense_norm.get(docid, 0.0)

        combined_score = (SPARSE_WEIGHT * sparse_score) + (DENSE_WEIGHT * dense_score)

        # references에 남길 수 있도록 custom score를 추가
        new_hit = dict(hit)
        new_hit["_score"] = combined_score

        # 분석용으로 sparse/dense 개별 점수도 보존
        new_source = dict(new_hit["_source"])
        new_source["sparse_score"] = sparse_score
        new_source["dense_score"] = dense_score
        new_hit["_source"] = new_source

        combined.append(new_hit)

    combined.sort(key=lambda x: x["_score"], reverse=True)

    return {
        "hits": {
            "hits": combined[:size]
        }
    }


# ============================================================
# Elasticsearch client 생성
# ============================================================
es_username = os.getenv("ELASTICSEARCH_USERNAME", "elastic")
es_password = os.getenv("ELASTICSEARCH_PASSWORD")

if not es_password:
    raise ValueError("ELASTICSEARCH_PASSWORD가 .env에 설정되어 있지 않습니다.")

es = Elasticsearch(
    ["https://localhost:9200"],
    basic_auth=(es_username, es_password),
    ca_certs=str(PROJECT_DIR / "elasticsearch-8.8.0" / "config" / "certs" / "http_ca.crt"),
)

print(es.info())


# ============================================================
# Elasticsearch index setting / mapping
# ============================================================
settings = {
    "analysis": {
        "analyzer": {
            "nori": {
                "type": "custom",
                "tokenizer": "nori_tokenizer",
                "decompound_mode": "mixed",
                "filter": ["nori_posfilter"],
            }
        },
        "filter": {
            "nori_posfilter": {
                "type": "nori_part_of_speech",
                # 어미, 조사, 구분자, 줄임표, 지정사, 보조 용언 등
                "stoptags": ["E", "J", "SC", "SE", "SF", "VCN", "VCP", "VX"],
            }
        },
    }
}

mappings = {
    "properties": {
        "docid": {"type": "keyword"},
        "content": {"type": "text", "analyzer": "nori"},
        "embeddings": {
            "type": "dense_vector",
            "dims": EMBEDDING_DIMS,
            "index": True,
            # 2_04가 normalize된 cosine 기반이라 cosine 사용
            "similarity": "cosine",
        },
    }
}


# ============================================================
# 문서 색인
# ============================================================
create_es_index("test", settings, mappings)

index_docs = []
documents_path = PROJECT_DIR / "data" / "documents.jsonl"

with open(documents_path, encoding="utf-8") as f:
    docs = [json.loads(line) for line in f if line.strip()]

print(f"[DATA] documents: {len(docs)}")

embeddings = get_embeddings_in_batches(docs)

for doc, embedding in zip(docs, embeddings):
    if len(embedding) != EMBEDDING_DIMS:
        raise ValueError(
            f"임베딩 차원이 맞지 않습니다. expected={EMBEDDING_DIMS}, got={len(embedding)}"
        )

    doc["embeddings"] = embedding.tolist()
    index_docs.append(doc)

ret = bulk_add("test", index_docs)
print(f"[INDEX] bulk result: {ret}")


# ============================================================
# 검색 테스트 출력
# ============================================================
test_query = "금성이 다른 행성들보다 밝게 보이는 이유는 무엇인가요?"

print("\n[TEST] Sparse retrieve")
search_result_retrieve = sparse_retrieve(test_query, 3)

for rst in search_result_retrieve["hits"]["hits"]:
    print("score:", rst["_score"], "source:", rst["_source"]["content"])

print("\n[TEST] Dense retrieve")
search_result_retrieve = dense_retrieve(test_query, 3)

for rst in search_result_retrieve["hits"]["hits"]:
    print("score:", rst["_score"], "source:", rst["_source"]["content"])

print("\n[TEST] Weighted hybrid retrieve")
search_result_retrieve = hybrid_retrieve_weighted(test_query, 3)

for rst in search_result_retrieve["hits"]["hits"]:
    print(
        "score:",
        rst["_score"],
        "sparse:",
        rst["_source"].get("sparse_score"),
        "dense:",
        rst["_source"].get("dense_score"),
        "source:",
        rst["_source"]["content"],
    )


# ============================================================
# RAG 구현
# ============================================================
# 아래 persona/tools/answer_question은 후속 API 호출 실험을 위해 보존한다.
# 단, 3_01 기본 F5 실행에서는 eval_rag()가 0_05 캐시를 쓰므로 API 호출이 발생하지 않는다.

persona_qa = """
## Role: 과학 상식 전문가

## Instructions
- 사용자의 이전 메시지 정보 및 주어진 Reference 정보를 활용하여 간결하게 답변을 생성한다.
- 주어진 검색 결과 정보로 대답할 수 없는 경우는 정보가 부족해서 답을 할 수 없다고 대답한다.
- 한국어로 답변을 생성한다.
"""

persona_function_calling = """
## Role: 과학 상식 전문가

## Instruction
- 사용자가 대화를 통해 과학 지식에 관한 주제로 질문하면 search api를 호출할 수 있어야 한다.
- 과학 상식과 관련되지 않은 나머지 대화 메시지에는 적절한 대답을 생성한다.
"""

tools = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "search relevant documents",
            "parameters": {
                "properties": {
                    "standalone_query": {
                        "type": "string",
                        "description": "Final query suitable for use in search from the user messages history.",
                    }
                },
                "required": ["standalone_query"],
                "type": "object",
            },
        },
    },
]


def get_openai_client():
    """
    OpenAI client는 전역에서 바로 만들지 않는다.
    3_01 검색-only 실험에서는 API 호출이 필요 없기 때문이다.

    나중에 answer_question()을 실제로 호출하는 실험에서만
    OPENAI_API_KEY를 검사하고 client를 생성한다.
    """
    from openai import OpenAI

    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY가 .env에 설정되어 있지 않습니다.")

    return OpenAI(api_key=openai_api_key)


llm_model = "gpt-4o-mini"


def empty_response():
    """
    public-only 실험에서 private 추정 구간을 0처리하기 위한 빈 응답.
    제출 파일의 형식은 유지하되 API 호출은 하지 않는다.
    """
    return {
        "standalone_query": "",
        "topk": [],
        "references": [],
        "answer": "",
    }


def load_cached_submission(cache_path):
    """
    0_05 결과 파일에서 eval_id별 standalone_query / answer를 읽어온다.
    파일 확장자는 .csv지만 실제 내용은 jsonl 형식이다.
    """
    cache = {}

    if not cache_path.exists():
        raise FileNotFoundError(f"캐시 파일을 찾을 수 없습니다: {cache_path}")

    with open(cache_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)
            cache[row["eval_id"]] = {
                "standalone_query": row.get("standalone_query", ""),
                "answer": row.get("answer", ""),
            }

    return cache


# LLM과 검색엔진을 활용한 RAG 구현
# 후속 API 호출 실험용으로 보존한다.
def answer_question(messages):
    response = empty_response()

    client = get_openai_client()

    msg = [{"role": "system", "content": persona_function_calling}] + messages

    try:
        result = client.chat.completions.create(
            model=llm_model,
            messages=msg,
            tools=tools,
            # 0_03에서 baseline 0.6대 재현에 사용한 강제 검색 설정
            tool_choice={"type": "function", "function": {"name": "search"}},
            temperature=0,
            seed=1,
            timeout=10,
        )
    except Exception:
        traceback.print_exc()
        return response

    # 검색이 필요한 경우 검색 호출 후 결과를 활용하여 답변 생성
    if result.choices[0].message.tool_calls:
        tool_call = result.choices[0].message.tool_calls[0]
        function_args = json.loads(tool_call.function.arguments)
        standalone_query = function_args.get("standalone_query", "")

        # 3_01에서는 현재 weighted hybrid 검색기를 사용하도록 유지
        search_result = hybrid_retrieve_weighted(
            standalone_query,
            size=FINAL_TOPK,
            candidate_size=HYBRID_CANDIDATE_SIZE,
        )

        response["standalone_query"] = standalone_query

        retrieved_context = []

        for rst in search_result["hits"]["hits"]:
            retrieved_context.append(rst["_source"]["content"])
            response["topk"].append(rst["_source"]["docid"])
            response["references"].append(
                {
                    "score": rst["_score"],
                    "sparse_score": rst["_source"].get("sparse_score", 0.0),
                    "dense_score": rst["_source"].get("dense_score", 0.0),
                    "content": rst["_source"]["content"],
                }
            )

        content = json.dumps(retrieved_context, ensure_ascii=False)
        messages.append({"role": "assistant", "content": content})
        msg = [{"role": "system", "content": persona_qa}] + messages

        try:
            qaresult = client.chat.completions.create(
                model=llm_model,
                messages=msg,
                temperature=0,
                seed=1,
                timeout=30,
            )
        except Exception:
            traceback.print_exc()
            return response

        response["answer"] = qaresult.choices[0].message.content

    # 이론상 tool_choice 강제 검색이면 거의 들어오지 않지만, 예외 상황 대비
    else:
        response["answer"] = result.choices[0].message.content

    return response


def eval_rag(eval_filename, output_filename):
    """
    3_01:
    - OpenAI API 호출 없이 실행
    - 0_05 결과 파일의 standalone_query를 재사용
    - BM25 + Dense weighted hybrid로 topk만 재생성
    - Dense 모델만 2_04 모델로 변경
    - 110~219행은 기존 public-only 방식대로 빈 결과 저장
    """
    cached_submission = load_cached_submission(CACHE_SUBMISSION_PATH)

    nonblank_count = 0
    blank_count = 0

    with open(eval_filename, encoding="utf-8") as f, open(output_filename, "w", encoding="utf-8") as of:
        idx = 0

        for line in f:
            j = json.loads(line)
            eval_id = j["eval_id"]

            print(f'Test {idx}')
            print(f'Eval ID: {eval_id}')
            print(f'Question: {j["msg"]}')

            if PUBLIC_ONLY_MODE and idx >= PUBLIC_END_IDX:
                response = empty_response()
                blank_count += 1
                print("Skip search: private 추정 구간이므로 빈 결과로 저장\n")

            else:
                cached = cached_submission.get(eval_id, {})
                standalone_query = cached.get("standalone_query", "")
                cached_answer = cached.get("answer", "")

                response = empty_response()
                response["standalone_query"] = standalone_query
                response["answer"] = cached_answer

                if not standalone_query:
                    blank_count += 1
                    print("Cached standalone_query가 비어 있어 검색을 수행하지 않음\n")

                else:
                    search_result = hybrid_retrieve_weighted(
                        standalone_query,
                        size=FINAL_TOPK,
                        candidate_size=HYBRID_CANDIDATE_SIZE,
                    )

                    for rst in search_result["hits"]["hits"]:
                        response["topk"].append(rst["_source"]["docid"])
                        response["references"].append(
                            {
                                "score": rst["_score"],
                                "sparse_score": rst["_source"].get("sparse_score", 0.0),
                                "dense_score": rst["_source"].get("dense_score", 0.0),
                                "content": rst["_source"]["content"],
                            }
                        )

                    if response["topk"]:
                        nonblank_count += 1
                    else:
                        blank_count += 1

                    print(f'Standalone Query: {standalone_query}')
                    print(f'TopK: {response["topk"]}\n')

            output = {
                "eval_id": eval_id,
                "standalone_query": response["standalone_query"],
                "topk": response["topk"],
                "answer": response["answer"],
                "references": response["references"],
            }

            of.write(f"{json.dumps(output, ensure_ascii=False)}\n")
            idx += 1

    print("=" * 80)
    print("[DONE] 3_01 finished")
    print(f"Output path: {output_filename}")
    print(f"Embedding model: {EMBEDDING_MODEL_NAME}")
    print(f"Embedding dims: {EMBEDDING_DIMS}")
    print(f"Device: {DEVICE}")
    print(f"Sparse weight: {SPARSE_WEIGHT}")
    print(f"Dense weight: {DENSE_WEIGHT}")
    print(f"Hybrid candidate size: {HYBRID_CANDIDATE_SIZE}")
    print(f"Final topk: {FINAL_TOPK}")
    print(f"Public only mode: {PUBLIC_ONLY_MODE}")
    print(f"Public end idx: {PUBLIC_END_IDX}")
    print(f"Nonblank rows: {nonblank_count}")
    print(f"Blank rows: {blank_count}")
    print("OpenAI API call in default eval_rag: NO")
    print("=" * 80)


# ============================================================
# 실행부
# F5 누르면 바로 실행
# ============================================================
eval_path = PROJECT_DIR / "data" / "eval.jsonl"
output_path = OUTPUT_PATH

eval_rag(eval_path, output_path)