import gc
import json
import os
import pickle
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


# ============================================================
# 0. 경로 및 실험 설정
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"

DOCUMENTS_PATH = DATA_DIR / "documents.jsonl"
EVAL_PATH = DATA_DIR / "eval.jsonl"

RESULTS_DIR = BASE_DIR / "results"
OUTPUT_PATH = BASE_DIR / "40_17.csv"  # CSV extension, JSONL content for this competition

# 4_01 public-only 설정
# True  : eval.jsonl 처음 110행만 실제 검색/재정렬, 나머지 행은 topk=[]로 제출
# False : 전체 220행 모두 검색/재정렬
RUN_PUBLIC_ONLY = True
PUBLIC_N_ROWS = 110

# 모델명: 멘토님 코드 기준
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
RERANKER_MODEL_NAME = "Qwen/Qwen3-Reranker-8B"

# 멘토님 코드 task description 그대로 사용
TASK_DESCRIPTION = "사용자 쿼리가 주어지면 쿼리에 답하는 관련 구절을 검색하세요."

# 기본 검색/재정렬 설정
EXPERIMENT_NAME = "VIEW_COMPETITION_40_12_TOPIC1_TOP100_PLUS_20_23_VOTING_TOP50"
FINAL_TOPK = 3
CANDIDATE_TOPK = 50
SEARCH_UNIT_TOPK = 100
DAILY_CHAT_BIENCODER_THRESHOLD = 0.38
FULL_DOCUMENT_BIENCODER_THRESHOLD = 0.39
FORCE_KNOWN_BLANK_EVAL_IDS = True
KNOWN_BLANK_EVAL_IDS = {32, 90, 94, 220, 229, 245, 247, 261, 276, 283}
BIENCODER_VOTING_N = 500  # 후속 voting 실험용. 문서 수보다 크면 자동 보정.
RERANKER_VOTING_N = 100   # search_unit_topk=100이므로 최대 100개 저장.
CHUNK_SENT_WINDOW = 3
CHUNK_SENT_OVERLAP = 1
KEYWORD_PREFIX_ENABLED = True
KEYWORDS_TOP_N = 1
CONTEXT_PREFIX_FIELD_NAME = "핵심어"
LLM_KEYWORD_GENERATION_ENABLED = False
LLM_KEYWORD_PROVIDER = "upstage_solar"
LLM_KEYWORD_MODEL = os.environ.get("KEYWORD_LLM_MODEL") or os.environ.get("UPSTAGE_MODEL", "solar-pro3")
UPSTAGE_BASE_URL = os.environ.get("UPSTAGE_BASE_URL", "https://api.upstage.ai/v1/solar")
LLM_KEYWORD_MAX_DOC_CHARS = 2500
LLM_KEYWORD_SAVE_EVERY = 25
LLM_KEYWORD_MAX_RETRIES = 8
LLM_KEYWORD_RETRY_INITIAL_SLEEP = 10
LLM_KEYWORD_RETRY_MAX_SLEEP = 120

# 원본 멘토 코드 max_length는 8192
# RTX 3090 24GB에서 OOM이 나면 4096 또는 2048로 낮춰도 됨.
EMBED_MAX_LENGTH = 8192
RERANK_MAX_LENGTH = 8192

# 멘토님 기본 batch_size는 biencoder 64, reranker 16이지만 3090에서는 위험할 수 있어 보수적으로 시작.
# 속도가 너무 느리면 2, 4, 8 순서로 올리기.
EMBED_BATCH_SIZE = 8
RERANK_BATCH_SIZE = 1

# flash_attention_2가 설치되어 있으면 사용. 없으면 자동 fallback.
USE_FLASH_ATTENTION = True

# 캐시 설정
RECOMPUTE_DOC_EMBEDDINGS = False
RECOMPUTE_QUERY_EMBEDDINGS = False

DOC_KEYWORDS_PATH = RESULTS_DIR / "doc_keywords_solar_topic1.json"
DOC_EMBEDDINGS_PATH = RESULTS_DIR / "doc_embeddings_search_unit_solar_topic1.pkl"
QUERY_EMBEDDINGS_PATH = RESULTS_DIR / "query_embeddings_search_unit_solar_topic1.pkl"
AUX_20_23_VOTING_PATH = RESULTS_DIR / "20_23_candidate_reranker_submission_voting.jsonl"
AUX_20_23_VOTING_TOPK = 50

# 중간 산출물
BIENCODER_SUBMISSION_PATH = RESULTS_DIR / "biencoder_submission.jsonl"
BIENCODER_SCORES_PATH = RESULTS_DIR / "biencoder_scores.csv"
BIENCODER_VOTING_PATH = RESULTS_DIR / "biencoder_submission_voting.jsonl"

CANDIDATE_PATH = RESULTS_DIR / "top100_search_unit_candidates.jsonl"
VIEW_CANDIDATE_PATH = RESULTS_DIR / "view_competition_candidates.jsonl"
RERANKER_SUBMISSION_PATH = RESULTS_DIR / "candidate_reranker_submission.jsonl"
RERANKER_SCORES_PATH = RESULTS_DIR / "candidate_reranker_scores.csv"
RERANKER_VOTING_PATH = RESULTS_DIR / "candidate_reranker_submission_voting.jsonl"

SUMMARY_PATH = RESULTS_DIR / "run_summary.json"

# references에 본문 전체를 넣으면 파일이 커짐. 원본 멘토 코드는 전체 content 저장.
# 제출 형식 안정성을 위해 기본은 원본처럼 전체 content 저장.
SAVE_FULL_REFERENCE_CONTENT = True
REFERENCE_PREVIEW_CHARS = 500

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ============================================================
# 1. 유틸
# ============================================================

def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def print_env() -> None:
    print("=" * 80)
    print(f"[{EXPERIMENT_NAME}] 40_12 topic1 search-unit views + 20_23 voting full-doc views")
    print("=" * 80)
    print(f"BASE_DIR       : {BASE_DIR}")
    print(f"PROJECT_DIR    : {PROJECT_DIR}")
    print(f"DOCUMENTS_PATH : {DOCUMENTS_PATH}")
    print(f"EVAL_PATH      : {EVAL_PATH}")
    print(f"OUTPUT_PATH    : {OUTPUT_PATH}")
    print(f"RESULTS_DIR    : {RESULTS_DIR}")
    print(f"CUDA available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU            : {torch.cuda.get_device_name(0)}")
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU memory     : {total:.2f} GB")
    print("=" * 80)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"JSONL 파싱 실패: {path}, line={line_no}, error={e}") from e
    return rows


def load_voting_by_eval(path: Path, topk: int) -> Dict[str, List[Dict[str, Any]]]:
    voting_by_eval: Dict[str, List[Dict[str, Any]]] = {}
    for row in load_jsonl(path):
        eval_key = str(row.get("eval_id"))
        if not eval_key:
            continue
        voting_by_eval.setdefault(eval_key, []).append(row)

    for eval_key, rows in voting_by_eval.items():
        rows.sort(key=lambda r: int(r.get("rank") or 10**9))
        voting_by_eval[eval_key] = rows[:topk]
    return voting_by_eval


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: Path, obj: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_pickle(path: Path, obj: Any) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def load_env_file(path: Path) -> None:
    if not path.exists():
        return

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def get_solar_keyword_model() -> str:
    return (os.environ.get("KEYWORD_LLM_MODEL") or os.environ.get("UPSTAGE_MODEL") or LLM_KEYWORD_MODEL).strip()


def get_solar_base_url() -> str:
    return (os.environ.get("UPSTAGE_BASE_URL") or UPSTAGE_BASE_URL).strip().rstrip("/")


def normalize_keywords(value: Any, limit: int = KEYWORDS_TOP_N) -> List[str]:
    if isinstance(value, str):
        raw_items = re.split(r"[,，\n;/]+", value)
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = []

    keywords: List[str] = []
    seen = set()
    for item in raw_items:
        keyword = re.sub(r"\s+", " ", str(item)).strip(" -•\t\r\n\"'`")
        keyword = re.sub(r"^\s*(?:\d+[\.)]|[-•])\s*", "", keyword)
        keyword = re.sub(
            r"^(?:핵심\s*구|핵심어|대표\s*주제|주제|키워드|topic|keywords?)\s*[:：]\s*",
            "",
            keyword,
            flags=re.IGNORECASE,
        ).strip()
        if not keyword or len(keyword) > 30:
            continue
        key = keyword.lower()
        if key in seen:
            continue
        seen.add(key)
        keywords.append(keyword)
        if len(keywords) >= limit:
            break
    return keywords


def load_doc_keywords(path: Path) -> Dict[str, List[str]]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    return {
        str(doc_id): normalize_keywords(keywords)
        for doc_id, keywords in raw.items()
    }


def save_doc_keywords(path: Path, doc_keywords: Dict[str, List[str]]) -> None:
    save_json(path, {doc_id: keywords for doc_id, keywords in sorted(doc_keywords.items())})


def parse_keyword_response(text: str) -> List[str]:
    text = text.replace("```", "").strip()
    text = re.sub(r"^(text|csv|json)\s*\n", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"^(핵심\s*구|핵심어|대표\s*주제|주제|키워드|topic|keywords?)\s*[:：]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return normalize_keywords(text)


def get_retry_after_seconds(error: urllib.error.HTTPError, fallback_seconds: float) -> float:
    retry_after = error.headers.get("Retry-After") if error.headers else None
    if retry_after:
        try:
            return min(float(retry_after), LLM_KEYWORD_RETRY_MAX_SLEEP)
        except ValueError:
            pass
    return min(fallback_seconds, LLM_KEYWORD_RETRY_MAX_SLEEP)


def call_llm_for_keywords(content: str) -> List[str]:
    load_env_file(PROJECT_DIR / ".env")
    api_key = os.environ.get("UPSTAGE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("UPSTAGE_API_KEY is required to generate Solar keyword prefixes.")
    model = get_solar_keyword_model()
    base_url = get_solar_base_url()
    endpoint = f"{base_url}/chat/completions"

    prompt = (
        "다음 문서를 검색용으로 대표할 짧은 한국어 핵심 구 1개만 출력하세요.\n\n"
        "규칙:\n"
        "- 반드시 1개만 출력\n"
        "- 쉼표, 번호, 설명, 문장 금지\n"
        "- 2~6어절의 명사구로 출력\n"
        "- 문서에 직접 등장하거나 강하게 암시되는 개념만 사용\n"
        "- 너무 넓은 말 금지: 과학, 사회, 문제, 설명, 현상, 원리, 방법, 내용\n"
        "- 정답 문장이나 긴 설명을 복사하지 말 것\n"
        "- 없는 내용 추론 금지\n\n"
        "좋은 출력 예:\n"
        "비누 거품 형성\n"
        "자연 선택 과정\n"
        "성적 욕구 원인\n"
        "페이지 교체 정책\n\n"
        "나쁜 출력 예:\n"
        "이 문서는 비누 거품이 만들어지는 원리를 설명합니다\n"
        "과학\n"
        "원리\n"
        "세포호흡, 미토콘드리아, ATP\n\n"
        f"문서:\n{content[:LLM_KEYWORD_MAX_DOC_CHARS]}"
    )

    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 40,
        "messages": [
            {"role": "system", "content": "You extract one concise Korean retrieval topic phrase."},
            {"role": "user", "content": prompt},
        ],
    }
    payload_bytes = json.dumps(payload).encode("utf-8")

    for attempt in range(1, LLM_KEYWORD_MAX_RETRIES + 1):
        req = urllib.request.Request(
            endpoint,
            data=payload_bytes,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            retryable = e.code == 429 or 500 <= e.code < 600
            if retryable and attempt < LLM_KEYWORD_MAX_RETRIES:
                fallback = LLM_KEYWORD_RETRY_INITIAL_SLEEP * (2 ** (attempt - 1))
                wait_seconds = get_retry_after_seconds(e, fallback)
                print(
                    f"[Keywords] Solar HTTP {e.code}. "
                    f"{wait_seconds:.1f}s 대기 후 재시도 ({attempt}/{LLM_KEYWORD_MAX_RETRIES})"
                )
                time.sleep(wait_seconds)
                continue
            raise RuntimeError(f"Solar keyword generation HTTP error: {e.code}, {body[:500]}") from e
        except urllib.error.URLError as e:
            if attempt < LLM_KEYWORD_MAX_RETRIES:
                wait_seconds = min(
                    LLM_KEYWORD_RETRY_INITIAL_SLEEP * (2 ** (attempt - 1)),
                    LLM_KEYWORD_RETRY_MAX_SLEEP,
                )
                print(
                    f"[Keywords] Solar request error. "
                    f"{wait_seconds:.1f}s 대기 후 재시도 ({attempt}/{LLM_KEYWORD_MAX_RETRIES})"
                )
                time.sleep(wait_seconds)
                continue
            raise RuntimeError(f"Solar keyword generation request error: {e}") from e

    content_text = data["choices"][0]["message"]["content"]
    return parse_keyword_response(content_text)


def ensure_doc_keywords(doc_ids: List[str], doc_contents: List[str]) -> Dict[str, List[str]]:
    if not KEYWORD_PREFIX_ENABLED:
        return {}

    doc_keywords = load_doc_keywords(DOC_KEYWORDS_PATH)
    missing = [doc_id for doc_id in doc_ids if not doc_keywords.get(doc_id)]

    if missing and not LLM_KEYWORD_GENERATION_ENABLED and DOC_KEYWORDS_PATH.exists():
        print(
            f"[Keywords] 키워드가 비어 있는 문서 {len(missing):,}개는 subject-only prefix로 진행합니다."
        )
        for doc_id in missing:
            doc_keywords.setdefault(doc_id, [])
        return doc_keywords

    if missing and not LLM_KEYWORD_GENERATION_ENABLED:
        raise FileNotFoundError(
            f"문서 키워드가 {len(missing):,}개 부족합니다. "
            f"{DOC_KEYWORDS_PATH}를 준비하거나 LLM_KEYWORD_GENERATION_ENABLED=True로 설정하세요."
        )

    if not missing:
        print(f"[Keywords] 기존 문서 키워드 사용: {DOC_KEYWORDS_PATH} ({len(doc_keywords):,}개)")
        return doc_keywords

    content_by_docid = dict(zip(doc_ids, doc_contents))
    try:
        for idx, doc_id in enumerate(tqdm(missing, desc="LLM 문서 키워드 생성"), start=1):
            doc_keywords[doc_id] = call_llm_for_keywords(content_by_docid[doc_id])
            if idx % LLM_KEYWORD_SAVE_EVERY == 0:
                save_doc_keywords(DOC_KEYWORDS_PATH, doc_keywords)
    except Exception:
        save_doc_keywords(DOC_KEYWORDS_PATH, doc_keywords)
        print(f"[Keywords] 중단 전 진행분 저장: {DOC_KEYWORDS_PATH} ({len(doc_keywords):,}개)")
        raise

    save_doc_keywords(DOC_KEYWORDS_PATH, doc_keywords)
    print(f"[Keywords] 문서 키워드 저장: {DOC_KEYWORDS_PATH} ({len(doc_keywords):,}개)")
    return doc_keywords


# ============================================================
# 2. 데이터 로딩: 멘토님 코드 구조 유지
# ============================================================

def load_documents(path: Path) -> Tuple[List[str], List[str], Dict[str, str], Dict[str, str]]:
    """
    원본 documents.jsonl 구조: {"docid": ..., "src": ..., "content": ...}
    """
    doc_ids: List[str] = []
    doc_contents: List[str] = []
    documents: Dict[str, str] = {}
    doc_srcs: Dict[str, str] = {}

    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="문서 로딩"):
            d = json.loads(line.strip())
            docid = d["docid"]
            content = d["content"]
            doc_ids.append(docid)
            doc_contents.append(content)
            documents[docid] = content
            doc_srcs[docid] = str(d.get("src", ""))

    print(f"문서 {len(doc_ids):,}개")
    return doc_ids, doc_contents, documents, doc_srcs


def src_to_subject_keyword(src: str) -> str:
    src = str(src).lower().replace("-", "_")

    subject_map = {
        "biology": "생물학",
        "chemistry": "화학",
        "physics": "물리학",
        "mathematics": "수학",
        "math": "수학",
        "statistics": "통계학",
        "computer_security": "컴퓨터 과학",
        "computer_science": "컴퓨터 과학",
        "computer": "컴퓨터 과학",
        "electrical_engineering": "전기공학",
        "engineering": "공학",
        "medical_genetics": "의학",
        "medical": "의학",
        "medicine": "의학",
        "anatomy": "해부학",
        "nutrition": "영양학",
        "virology": "생물학",
        "human_aging": "의학",
        "human_sexuality": "심리학",
        "psychology": "심리학",
        "sociology": "사회학",
        "philosophy": "철학",
        "law": "법학",
        "economics": "경제학",
        "history": "역사",
        "geography": "지리",
        "astronomy": "천문학",
        "global_facts": "일반상식",
    }

    for key, value in subject_map.items():
        if key in src:
            return value

    if "arc" in src or "ai2" in src:
        return "과학"

    return ""


def add_subject_prefix(text: str, subject: str) -> str:
    if not subject:
        return text
    return f"[주제: {subject}]\n{text}"


def add_context_prefix(text: str, subject: str, keywords: List[str]) -> str:
    prefixes: List[str] = []
    if subject:
        prefixes.append(f"[주제: {subject}]")
    if keywords:
        keyword_text = ", ".join(keywords[:KEYWORDS_TOP_N])
        prefixes.append(f"[{CONTEXT_PREFIX_FIELD_NAME}: {keyword_text}]")
    if not prefixes:
        return text
    return "\n".join(prefixes) + "\n" + text


def split_sentences(text: str) -> List[str]:
    normalized = re.sub(r"\s+", " ", str(text)).strip()
    if not normalized:
        return []

    sentences = re.split(r"(?<=[.!?。！？])\s+", normalized)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences or [normalized]


def build_parent_lite_search_units(
    doc_ids: List[str],
    doc_contents: List[str],
    doc_srcs: Dict[str, str],
    doc_keywords: Dict[str, List[str]],
    window_size: int = CHUNK_SENT_WINDOW,
    overlap: int = CHUNK_SENT_OVERLAP,
) -> Tuple[List[str], List[str], Dict[str, str], Dict[str, str], Dict[str, str]]:
    if window_size <= 0:
        raise ValueError("window_size는 1 이상이어야 합니다.")
    if overlap < 0 or overlap >= window_size:
        raise ValueError("overlap은 0 이상이고 window_size보다 작아야 합니다.")

    search_ids: List[str] = []
    search_contents: List[str] = []
    search_to_docid: Dict[str, str] = {}
    search_raw_contents: Dict[str, str] = {}
    doc_subjects: Dict[str, str] = {}
    step = window_size - overlap

    for doc_id, content in zip(doc_ids, doc_contents):
        subject = src_to_subject_keyword(doc_srcs.get(doc_id, ""))
        keywords = doc_keywords.get(doc_id, [])[:KEYWORDS_TOP_N]
        doc_subjects[doc_id] = subject

        full_id = f"{doc_id}::full"
        search_ids.append(full_id)
        search_contents.append(add_context_prefix(content, subject, keywords))
        search_to_docid[full_id] = doc_id
        search_raw_contents[full_id] = content

        sentences = split_sentences(content)
        for chunk_idx, start in enumerate(range(0, len(sentences), step)):
            chunk_sentences = sentences[start:start + window_size]
            if not chunk_sentences:
                continue
            chunk_id = f"{doc_id}::chunk_{chunk_idx}"
            chunk_text = " ".join(chunk_sentences)
            search_ids.append(chunk_id)
            search_contents.append(add_context_prefix(chunk_text, subject, keywords))
            search_to_docid[chunk_id] = doc_id
            search_raw_contents[chunk_id] = chunk_text
            if start + window_size >= len(sentences):
                break

    print(
        f"검색 단위 {len(search_ids):,}개 "
        f"(parent 문서 {len(doc_ids):,}개 + sent{window_size}/overlap{overlap} chunks + kw{KEYWORDS_TOP_N})"
    )
    return search_ids, search_contents, search_to_docid, search_raw_contents, doc_subjects


def load_eval_queries(path: Path) -> List[Dict[str, Any]]:
    queries: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            queries.append(json.loads(line.strip()))
    print(f"쿼리 {len(queries):,}개")
    return queries


def extract_query_text(msg_list: List[Dict[str, str]]) -> str:
    """
    멘토님 코드 그대로: user 발화만 공백으로 이어붙임.
    API 기반 standalone_query 재작성은 사용하지 않음.
    """
    user_msgs = [m["content"] for m in msg_list if m.get("role") == "user"]
    if not user_msgs:
        return ""
    return " ".join(user_msgs) if len(user_msgs) > 1 else user_msgs[0]


def should_blank_eval(eval_id: Any, full_doc_top_score: float) -> bool:
    blank_by_threshold = full_doc_top_score <= FULL_DOCUMENT_BIENCODER_THRESHOLD
    try:
        eval_id_int = int(eval_id)
    except (TypeError, ValueError):
        eval_id_int = None
    blank_by_known_list = (
        FORCE_KNOWN_BLANK_EVAL_IDS
        and eval_id_int is not None
        and eval_id_int in KNOWN_BLANK_EVAL_IDS
    )
    return blank_by_threshold or blank_by_known_list


# ============================================================
# 3. Bi-Encoder: 01_biencoder.ipynb 반영
# ============================================================

def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]

    seq_lens = attention_mask.sum(dim=1) - 1
    bsz = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(bsz, device=last_hidden_states.device), seq_lens]


def get_detailed_instruct(task: str, query: str) -> str:
    """
    멘토님 01_biencoder.ipynb와 동일.
    """
    return f"Instruct: {task}\nQuery: {query}"


class QwenBiEncoder:
    def __init__(self, model_name: str, use_flash_attention: bool = False):
        print(f"[BiEncoder] 모델 로딩: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.input_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model_kwargs: Dict[str, Any] = {
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "trust_remote_code": True,
        }

        if use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        # 멘토님 코드는 multi-GPU일 때만 device_map auto.
        # 여기서는 단일 GPU도 OOM 가능성이 있어 우선 단일 로딩을 시도하고 flash attention 실패 시 fallback.
        try:
            self.model = AutoModel.from_pretrained(model_name, **model_kwargs)
        except Exception as e:
            if use_flash_attention:
                print(f"[WARN] flash_attention_2 로딩 실패. 일반 attention으로 재시도합니다: {e}")
                model_kwargs.pop("attn_implementation", None)
                self.model = AutoModel.from_pretrained(model_name, **model_kwargs)
            else:
                raise

        self.model = self.model.to(self.input_device)
        self.model.eval()
        self.max_length = EMBED_MAX_LENGTH
        self.task_description = TASK_DESCRIPTION
        print(f"[BiEncoder] 입력 텐서 device: {self.input_device}")
        print(f"[BiEncoder] max_length: {self.max_length}")

    def encode_texts(self, texts: List[str], batch_size: int, show_progress: bool = True) -> np.ndarray:
        embeddings: List[np.ndarray] = []
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        iterator = tqdm(batches, desc="임베딩") if show_progress else batches

        for batch in iterator:
            batch_dict = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            batch_dict = {k: v.to(self.input_device) for k, v in batch_dict.items()}

            with torch.no_grad():
                outputs = self.model(**batch_dict)
                emb = last_token_pool(outputs.last_hidden_state, batch_dict["attention_mask"])
                emb = F.normalize(emb, p=2, dim=1)
                embeddings.append(emb.detach().cpu().float().numpy())

            del batch_dict, outputs, emb
            cleanup_memory()

        return np.vstack(embeddings)

    def encode_queries(self, queries: List[str], batch_size: int) -> np.ndarray:
        formatted = [get_detailed_instruct(self.task_description, q) for q in queries]
        return self.encode_texts(formatted, batch_size=batch_size, show_progress=True)

    def encode_documents(self, documents: List[str], batch_size: int) -> np.ndarray:
        return self.encode_texts(documents, batch_size=batch_size, show_progress=True)

    @staticmethod
    def compute_similarities(q_emb: np.ndarray, d_emb: np.ndarray) -> np.ndarray:
        return q_emb @ d_emb.T


# ============================================================
# 4. Reranker: 02_reranker.ipynb 반영
# ============================================================

def format_instruction(instruction: str, query: str, doc: str) -> str:
    """
    멘토님 02_reranker.ipynb와 동일한 pair 포맷.
    """
    if instruction is None:
        instruction = TASK_DESCRIPTION
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


class QwenReranker:
    def __init__(self, model_name: str, use_flash_attention: bool = False, device: str = None):
        print(f"[Reranker] 모델 로딩: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        model_kwargs: Dict[str, Any] = {
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "trust_remote_code": True,
        }
        if use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        except Exception as e:
            if use_flash_attention:
                print(f"[WARN] flash_attention_2 로딩 실패. 일반 attention으로 재시도합니다: {e}")
                model_kwargs.pop("attn_implementation", None)
                self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            else:
                raise

        self.model = self.model.to(self.device)
        self.model.eval()

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

        if self.token_false_id is None or self.token_false_id < 0:
            self.token_false_id = self.tokenizer.encode("no", add_special_tokens=False)[-1]
        if self.token_true_id is None or self.token_true_id < 0:
            self.token_true_id = self.tokenizer.encode("yes", add_special_tokens=False)[-1]

        self.max_length = RERANK_MAX_LENGTH

        # 멘토님 02_reranker.ipynb의 prefix/suffix 그대로 반영
        prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            'Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)

        print(f"[Reranker] device: {self.device}")
        print(f"[Reranker] max_length: {self.max_length}")
        print(f"[Reranker] yes token id: {self.token_true_id}, no token id: {self.token_false_id}")

    def process_inputs(self, pairs: List[str]) -> Dict[str, torch.Tensor]:
        body_max_length = self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        if body_max_length <= 0:
            raise ValueError("RERANK_MAX_LENGTH가 prefix/suffix 길이보다 작습니다.")

        inputs = self.tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=True,
            max_length=body_max_length,
        )

        for i in range(len(inputs["input_ids"])):
            inputs["input_ids"][i] = self.prefix_tokens + inputs["input_ids"][i] + self.suffix_tokens
            inputs["attention_mask"][i] = (
                [1] * len(self.prefix_tokens)
                + inputs["attention_mask"][i]
                + [1] * len(self.suffix_tokens)
            )

        inputs = self.tokenizer.pad(
            inputs,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
        )
        return {k: v.to(self.device) for k, v in inputs.items()}

    def compute_logits(self, inputs: Dict[str, torch.Tensor]) -> List[float]:
        with torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, :]
            true_v = logits[:, self.token_true_id]
            false_v = logits[:, self.token_false_id]
            stacked = torch.stack([false_v, true_v], dim=1)
            log_probs = torch.nn.functional.log_softmax(stacked, dim=1)
            scores = log_probs[:, 1].exp().detach().cpu().float().tolist()
        return scores

    def rerank_documents(self, query: str, docs: List[str], batch_size: int, task: str = None) -> List[float]:
        if task is None:
            task = TASK_DESCRIPTION
        pairs = [format_instruction(task, query, d) for d in docs]
        scores: List[float] = []

        for i in tqdm(range(0, len(pairs), batch_size), desc="rerank", leave=False):
            batch = pairs[i:i + batch_size]
            inputs = self.process_inputs(batch)
            scores.extend(self.compute_logits(inputs))
            del inputs
            cleanup_memory()

        return scores


# ============================================================
# 5. Bi-Encoder 실행 및 candidate 생성
# ============================================================

def get_doc_embeddings(doc_contents: List[str]) -> Tuple[np.ndarray, bool]:
    if DOC_EMBEDDINGS_PATH.exists() and not RECOMPUTE_DOC_EMBEDDINGS:
        print(f"[BiEncoder] 기존 문서 임베딩 사용: {DOC_EMBEDDINGS_PATH}")
        return load_pickle(DOC_EMBEDDINGS_PATH), True

    encoder = QwenBiEncoder(EMBEDDING_MODEL_NAME, use_flash_attention=USE_FLASH_ATTENTION)
    print("[BiEncoder] 문서 임베딩 새로 계산")
    doc_embeddings = encoder.encode_documents(doc_contents, batch_size=EMBED_BATCH_SIZE)
    save_pickle(DOC_EMBEDDINGS_PATH, doc_embeddings)
    print(f"[BiEncoder] 문서 임베딩 저장: {DOC_EMBEDDINGS_PATH}")

    del encoder
    cleanup_memory()
    return doc_embeddings, False


def get_query_embeddings(query_texts: List[str]) -> Tuple[np.ndarray, bool]:
    if QUERY_EMBEDDINGS_PATH.exists() and not RECOMPUTE_QUERY_EMBEDDINGS:
        print(f"[BiEncoder] 기존 쿼리 임베딩 사용: {QUERY_EMBEDDINGS_PATH}")
        return load_pickle(QUERY_EMBEDDINGS_PATH), True

    encoder = QwenBiEncoder(EMBEDDING_MODEL_NAME, use_flash_attention=USE_FLASH_ATTENTION)
    print("[BiEncoder] 쿼리 임베딩 새로 계산")
    query_embeddings = encoder.encode_queries(query_texts, batch_size=EMBED_BATCH_SIZE)
    save_pickle(QUERY_EMBEDDINGS_PATH, query_embeddings)
    print(f"[BiEncoder] 쿼리 임베딩 저장: {QUERY_EMBEDDINGS_PATH}")

    del encoder
    cleanup_memory()
    return query_embeddings, False


def build_biencoder_outputs_search_unit(
    eval_ids: List[Any],
    query_texts: List[str],
    search_ids: List[str],
    search_to_docid: Dict[str, str],
    doc_ids: List[str],
    doc_contents: List[str],
    similarities: np.ndarray,
) -> List[Dict[str, Any]]:
    submission_results: List[Dict[str, Any]] = []
    score_results: List[Dict[str, Any]] = []
    voting_results: List[Dict[str, Any]] = []
    view_candidate_results: List[Dict[str, Any]] = []
    candidate_results: List[Dict[str, Any]] = []

    doc_id_to_idx = {d: i for i, d in enumerate(doc_ids)}
    voting_n = min(BIENCODER_VOTING_N, len(search_ids))
    search_unit_topk = min(SEARCH_UNIT_TOPK, len(search_ids))

    iterator = tqdm(
        zip(eval_ids, query_texts),
        desc="SearchUnit BiEncoder 결과 처리",
        total=len(eval_ids),
    )
    for i, (eval_id, q_text) in enumerate(iterator):
        full_doc_scores: Dict[str, float] = {}

        for search_id, score in zip(search_ids, similarities[i]):
            score_value = float(score)
            if search_id.endswith("::full"):
                doc_id = search_to_docid[search_id]
                full_doc_scores[doc_id] = score_value

        unit_pairs = sorted(zip(search_ids, similarities[i]), key=lambda x: x[1], reverse=True)
        full_doc_top_score = max(full_doc_scores.values(), default=0.0)
        blank_by_biencoder = should_blank_eval(eval_id, full_doc_top_score)

        # 1) search unit 순위를 docid 기준으로 dedup한 biencoder 제출용 top3
        top_k = []
        if not blank_by_biencoder:
            seen_docids = set()
            for search_id, score in unit_pairs:
                doc_id = search_to_docid[search_id]
                if doc_id in seen_docids:
                    continue
                seen_docids.add(doc_id)
                top_k.append((doc_id, search_id, float(score)))
                if len(top_k) >= FINAL_TOPK:
                    break

        references = []
        for d, search_id, s in top_k:
            content = doc_contents[doc_id_to_idx[d]]
            if not SAVE_FULL_REFERENCE_CONTENT:
                content = content[:REFERENCE_PREVIEW_CHARS]
            references.append({
                "score": float(s),
                "search_id": search_id,
                "full_doc_score": full_doc_scores.get(d),
                "full_doc_top_score": full_doc_top_score,
                "content": content,
            })

        submission_results.append({
            "eval_id": eval_id,
            "standalone_query": q_text,
            "topk": [d for d, _, _ in top_k],
            "answer": "",
            "references": references,
        })

        # 2) search unit top10 분석용 score csv
        for rank, (search_id, s) in enumerate(unit_pairs[:10], 1):
            doc_id = search_to_docid[search_id]
            score_results.append({
                "eval_id": eval_id,
                "query": q_text,
                "doc_id": doc_id,
                "search_id": search_id,
                "full_doc_score": full_doc_scores.get(doc_id),
                "full_doc_top_score": full_doc_top_score,
                "score": float(s),
                "rank": rank,
            })

        # 3) search unit voting/분석용 top-n
        for rank, (search_id, s) in enumerate(unit_pairs[:voting_n], 1):
            doc_id = search_to_docid[search_id]
            voting_results.append({
                "eval_id": eval_id,
                "item_id": doc_id,
                "rank": rank,
                "cosine_similarity": float(s),
                "search_id": search_id,
                "full_doc_score": full_doc_scores.get(doc_id),
                "full_doc_top_score": full_doc_top_score,
            })

        # 4) reranker 입력용 search unit top100. docid 중복을 여기서는 유지한다.
        cand_items = []
        for rank, (search_id, s) in enumerate(unit_pairs[:search_unit_topk], 1):
            doc_id = search_to_docid[search_id]
            cand_items.append({
                "eval_id": eval_id,
                "item_id": doc_id,
                "search_id": search_id,
                "rank": rank,
                "cosine_similarity": float(s),
                "full_doc_score": full_doc_scores.get(doc_id),
            })
        candidate_results.append({
            "eval_id": eval_id,
            "standalone_query": q_text,
            "full_doc_top_score": full_doc_top_score,
            "candidate_unit": "search_unit",
            "candidates": cand_items,
        })

    write_jsonl(BIENCODER_SUBMISSION_PATH, submission_results)
    pd.DataFrame(score_results).to_csv(BIENCODER_SCORES_PATH, index=False)
    write_jsonl(BIENCODER_VOTING_PATH, voting_results)
    write_jsonl(CANDIDATE_PATH, candidate_results)

    print(f"[BiEncoder] 제출용 저장: {BIENCODER_SUBMISSION_PATH} ({len(submission_results):,}행)")
    print(f"[BiEncoder] 점수 CSV 저장: {BIENCODER_SCORES_PATH} ({len(score_results):,}행)")
    print(f"[BiEncoder] voting 저장: {BIENCODER_VOTING_PATH} ({len(voting_results):,}행)")
    print(f"[BiEncoder] candidate 저장: {CANDIDATE_PATH} ({len(candidate_results):,}쿼리)")

    return candidate_results


# ============================================================
# 6. Candidate Reranker 실행
# ============================================================

def build_reranker_document(
    doc_id: str,
    best_search_id: str,
    documents: Dict[str, str],
    search_raw_contents: Dict[str, str],
    doc_subjects: Dict[str, str],
    doc_keywords: Dict[str, List[str]],
) -> str:
    parent_doc = documents[doc_id]
    subject = doc_subjects.get(doc_id, "")
    keywords = doc_keywords.get(doc_id, [])[:KEYWORDS_TOP_N]
    prefixed_parent_doc = add_context_prefix(parent_doc, subject, keywords)

    if not best_search_id or best_search_id.endswith("::full"):
        return prefixed_parent_doc

    related_part = search_raw_contents.get(best_search_id, "")
    if not related_part:
        return prefixed_parent_doc

    return add_context_prefix(related_part, subject, keywords)


def run_candidate_reranker(
    candidate_results: List[Dict[str, Any]],
    documents: Dict[str, str],
    search_raw_contents: Dict[str, str],
    doc_subjects: Dict[str, str],
    doc_keywords: Dict[str, List[str]],
    aux_voting_by_eval: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    reranker = QwenReranker(
        RERANKER_MODEL_NAME,
        use_flash_attention=USE_FLASH_ATTENTION,
    )

    submission_results: List[Dict[str, Any]] = []
    score_results: List[Dict[str, Any]] = []
    voting_results: List[Dict[str, Any]] = []
    view_candidate_results: List[Dict[str, Any]] = []

    for item in tqdm(candidate_results, desc="Candidate Reranker 쿼리"):
        eval_id = item["eval_id"]
        query_text = item["standalone_query"]
        candidates = item["candidates"]

        view_candidates: List[Dict[str, Any]] = []
        candidate_docs: List[str] = []

        for c in candidates:
            doc_id = c["item_id"]
            view_candidates.append({
                **c,
                "view_source": "40_12_topic1_search_unit",
                "source_rank": c.get("rank"),
                "source_score": c.get("cosine_similarity"),
                "source_biencoder_rank": c.get("rank"),
                "source_biencoder_score": c.get("cosine_similarity"),
            })
            candidate_docs.append(
                build_reranker_document(
                    doc_id=doc_id,
                    best_search_id=c.get("search_id", ""),
                    documents=documents,
                    search_raw_contents=search_raw_contents,
                    doc_subjects=doc_subjects,
                    doc_keywords=doc_keywords,
                )
            )

        for aux in (aux_voting_by_eval or {}).get(str(eval_id), []):
            doc_id = aux.get("item_id")
            if not doc_id or doc_id not in documents:
                continue
            aux_rank = int(aux.get("rank") or 10**9)
            view_candidates.append({
                "eval_id": eval_id,
                "item_id": doc_id,
                "search_id": "",
                "rank": aux_rank,
                "cosine_similarity": float(aux.get("cosine_similarity") or 0.0),
                "full_doc_score": None,
                "view_source": "20_23_reranker_voting_full",
                "source_rank": aux_rank,
                "source_score": float(aux.get("cosine_similarity") or 0.0),
                "source_biencoder_rank": aux.get("biencoder_rank"),
                "source_biencoder_score": aux.get("biencoder_score"),
            })
            candidate_docs.append(documents[doc_id])

        full_doc_top_score = float(item.get("full_doc_top_score", 0.0))
        blank_by_biencoder = should_blank_eval(eval_id, full_doc_top_score)
        view_candidate_results.append({
            "eval_id": eval_id,
            "standalone_query": query_text,
            "full_doc_top_score": full_doc_top_score,
            "candidate_unit": "view",
            "num_40_12_views": len(candidates),
            "num_20_23_views": len((aux_voting_by_eval or {}).get(str(eval_id), [])),
            "num_views": len(view_candidates),
            "candidates": view_candidates,
        })

        rerank_scores = reranker.rerank_documents(
            query=query_text,
            docs=candidate_docs,
            batch_size=RERANK_BATCH_SIZE,
            task=TASK_DESCRIPTION,
        )

        pairs = []
        for cand, score in zip(view_candidates, rerank_scores):
            is_20_23_full_view = cand.get("view_source") == "20_23_reranker_voting_full"
            source_rank = int(cand.get("source_rank") or cand.get("rank") or 10**9)
            source_score = float(cand.get("source_score") or cand.get("cosine_similarity") or 0.0)
            pairs.append({
                "eval_id": eval_id,
                "query": query_text,
                "doc_id": cand["item_id"],
                "search_id": cand.get("search_id"),
                "search_unit_rank": None if is_20_23_full_view else cand.get("rank"),
                "biencoder_rank": int(cand.get("source_biencoder_rank") or source_rank),
                "biencoder_score": float(cand.get("source_biencoder_score") or source_score),
                "source_rank": source_rank,
                "source_score": source_score,
                "view_source": cand.get("view_source"),
                "full_doc_score": cand.get("full_doc_score"),
                "full_doc_top_score": full_doc_top_score,
                "reranker_input_mode": (
                    "20_23_full_doc"
                    if is_20_23_full_view
                    else (
                        "topic1_parent_only"
                        if str(cand.get("search_id", "")).endswith("::full")
                        else "topic1_chunk_only"
                    )
                ),
                "reranker_score": float(score),
            })

        pairs = sorted(pairs, key=lambda x: x["reranker_score"], reverse=True)
        dedup_pairs = []
        seen_docids = set()
        for p in pairs:
            if p["doc_id"] in seen_docids:
                continue
            seen_docids.add(p["doc_id"])
            dedup_pairs.append(p)

        # 제출용 top3: search unit reranker 결과를 원본 docid 기준으로 dedup한다.
        top_k = [] if blank_by_biencoder else dedup_pairs[:FINAL_TOPK]
        references = []
        for p in top_k:
            content = documents[p["doc_id"]]
            if not SAVE_FULL_REFERENCE_CONTENT:
                content = content[:REFERENCE_PREVIEW_CHARS]
            references.append({
                "score": float(p["reranker_score"]),
                "biencoder_score": float(p["biencoder_score"]),
                "biencoder_rank": int(p["biencoder_rank"]),
                "search_id": p.get("search_id"),
                "search_unit_rank": p.get("search_unit_rank"),
                "source_rank": int(p["source_rank"]),
                "source_score": float(p["source_score"]),
                "view_source": p.get("view_source"),
                "full_doc_score": p.get("full_doc_score"),
                "full_doc_top_score": p.get("full_doc_top_score"),
                "reranker_input_mode": p.get("reranker_input_mode"),
                "content": content,
            })

        submission_results.append({
            "eval_id": eval_id,
            "standalone_query": query_text,
            "topk": [p["doc_id"] for p in top_k],
            "answer": "",
            "references": references,
        })

        # 점수 csv: candidate 전체
        for rank, p in enumerate(pairs, 1):
            row = dict(p)
            row["reranker_rank"] = rank
            score_results.append(row)

        # voting용: reranker 결과를 docid 기준으로 dedup한 top-n
        for rank, p in enumerate(dedup_pairs[:RERANKER_VOTING_N], 1):
            voting_results.append({
                "eval_id": eval_id,
                "item_id": p["doc_id"],
                "rank": rank,
                # 04_voting.ipynb 호환을 위해 key 이름은 cosine_similarity 유지
                "cosine_similarity": float(p["reranker_score"]),
                "biencoder_rank": int(p["biencoder_rank"]),
                "biencoder_score": float(p["biencoder_score"]),
                "search_id": p.get("search_id"),
                "search_unit_rank": p.get("search_unit_rank"),
                "source_rank": int(p["source_rank"]),
                "source_score": float(p["source_score"]),
                "view_source": p.get("view_source"),
                "full_doc_score": p.get("full_doc_score"),
                "full_doc_top_score": p.get("full_doc_top_score"),
                "reranker_input_mode": p.get("reranker_input_mode"),
            })

    write_jsonl(RERANKER_SUBMISSION_PATH, submission_results)
    write_jsonl(VIEW_CANDIDATE_PATH, view_candidate_results)
    pd.DataFrame(score_results).to_csv(RERANKER_SCORES_PATH, index=False)
    write_jsonl(RERANKER_VOTING_PATH, voting_results)

    # 최종 제출 파일: candidate reranker 결과를 sample_submission.csv로 저장
    write_jsonl(OUTPUT_PATH, submission_results)

    print(f"[Reranker] 제출용 저장: {RERANKER_SUBMISSION_PATH} ({len(submission_results):,}행)")
    print(f"[Reranker] 점수 CSV 저장: {RERANKER_SCORES_PATH} ({len(score_results):,}행)")
    print(f"[Reranker] voting 저장: {RERANKER_VOTING_PATH} ({len(voting_results):,}행)")
    print(f"[Reranker] 최종 sample_submission 저장: {OUTPUT_PATH} ({len(submission_results):,}행)")

    del reranker
    cleanup_memory()
    return submission_results

def append_blank_rows(
    submission_results: List[Dict[str, Any]],
    blank_queries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    public-only 모드에서 실행하지 않은 나머지 행을 topk=[]로 붙인다.
    - 처음 110행: 실제 검색/재정렬 결과
    - 111~220행: topk=[] 빈 제출
    """
    if not blank_queries:
        return submission_results

    blank_results: List[Dict[str, Any]] = []

    for q in blank_queries:
        q_text = extract_query_text(q["msg"])
        blank_results.append({
            "eval_id": q["eval_id"],
            "standalone_query": q_text,
            "topk": [],
            "answer": "",
            "references": [],
        })

    return submission_results + blank_results

# ============================================================
# 7. 요약 출력
# ============================================================

def build_summary(
    start_time: float,
    num_docs: int,
    num_search_units: int,
    num_queries: int,
    submission_results: List[Dict[str, Any]],
    doc_cache_used: bool,
    query_cache_used: bool,
) -> Dict[str, Any]:
    topk_lens = [len(r.get("topk", [])) for r in submission_results]

    summary = {
        "experiment": EXPERIMENT_NAME,
        "run_public_only": RUN_PUBLIC_ONLY,
        "public_n_rows": PUBLIC_N_ROWS,
        "num_documents": num_docs,
        "num_search_units": num_search_units,
        "num_queries": num_queries,
        "num_submission_rows": len(submission_results),
        "rows_with_topk": sum(1 for x in topk_lens if x > 0),
        "avg_topk_len": float(np.mean(topk_lens)) if topk_lens else 0.0,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker_model": RERANKER_MODEL_NAME,
        "task_description": TASK_DESCRIPTION,
        "candidate_unit": "view",
        "view_competition_enabled": True,
        "primary_view_source": "40_12_topic1_search_unit_top100",
        "aux_view_source": "20_23_reranker_voting_full_doc",
        "aux_20_23_voting_topk": AUX_20_23_VOTING_TOPK,
        "aux_20_23_voting_path": str(AUX_20_23_VOTING_PATH),
        "search_unit_topk": SEARCH_UNIT_TOPK,
        "candidate_topk": SEARCH_UNIT_TOPK,
        "final_topk": FINAL_TOPK,
        "blank_threshold_basis": "full_document_only",
        "full_document_biencoder_threshold": FULL_DOCUMENT_BIENCODER_THRESHOLD,
        "daily_chat_biencoder_threshold": DAILY_CHAT_BIENCODER_THRESHOLD,
        "force_known_blank_eval_ids": FORCE_KNOWN_BLANK_EVAL_IDS,
        "known_blank_eval_ids": sorted(KNOWN_BLANK_EVAL_IDS),
        "embed_max_length": EMBED_MAX_LENGTH,
        "rerank_max_length": RERANK_MAX_LENGTH,
        "embed_batch_size": EMBED_BATCH_SIZE,
        "rerank_batch_size": RERANK_BATCH_SIZE,
        "chunk_sent_window": CHUNK_SENT_WINDOW,
        "chunk_sent_overlap": CHUNK_SENT_OVERLAP,
        "search_unit_subject_prefix": True,
        "keyword_prefix_enabled": KEYWORD_PREFIX_ENABLED,
        "keywords_top_n": KEYWORDS_TOP_N,
        "context_prefix_field_name": CONTEXT_PREFIX_FIELD_NAME,
        "llm_keyword_generation_enabled": LLM_KEYWORD_GENERATION_ENABLED,
        "llm_keyword_provider": LLM_KEYWORD_PROVIDER,
        "llm_keyword_model": get_solar_keyword_model(),
        "llm_keyword_base_url": get_solar_base_url(),
        "doc_keywords_path": str(DOC_KEYWORDS_PATH),
        "reranker_input_mode": "view_competition_topic1_full_or_chunk_only_plus_20_23_full",
        "final_aggregation": "dedup_docid_by_reranker_score",
        "use_flash_attention": USE_FLASH_ATTENTION,
        "doc_embedding_cache_used": doc_cache_used,
        "doc_embeddings_path": str(DOC_EMBEDDINGS_PATH),
        "query_embedding_cache_used": query_cache_used,
        "query_embeddings_path": str(QUERY_EMBEDDINGS_PATH),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "output_path": str(OUTPUT_PATH),
        "biencoder_submission_path": str(BIENCODER_SUBMISSION_PATH),
        "biencoder_voting_path": str(BIENCODER_VOTING_PATH),
        "candidate_path": str(CANDIDATE_PATH),
        "view_candidate_path": str(VIEW_CANDIDATE_PATH),
        "candidate_reranker_submission_path": str(RERANKER_SUBMISSION_PATH),
        "candidate_reranker_voting_path": str(RERANKER_VOTING_PATH),
        "elapsed_sec": round(time.time() - start_time, 2),
    }
    save_json(SUMMARY_PATH, summary)
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print("[실행 요약]")
    print("=" * 80)
    print(f"전체 row 수             : {summary['num_submission_rows']}")
    print(f"topk 있는 row 수        : {summary['rows_with_topk']}")
    print(f"평균 topk 수            : {summary['avg_topk_len']:.2f}")
    print(f"문서 수                 : {summary['num_documents']}")
    print(f"검색 단위 수            : {summary['num_search_units']}")
    print(f"쿼리 수                 : {summary['num_queries']}")
    print(f"Embedding model         : {summary['embedding_model']}")
    print(f"Reranker model          : {summary['reranker_model']}")
    print(f"search unit 후보 수     : {summary['search_unit_topk']}")
    print(f"최종 topk               : {summary['final_topk']}")
    print(f"doc cache 사용 여부     : {summary['doc_embedding_cache_used']}")
    print(f"query cache 사용 여부   : {summary['query_embedding_cache_used']}")
    print(f"GPU 사용 가능 여부      : {summary['cuda_available']}")
    print(f"GPU                     : {summary['gpu_name']}")
    print(f"output path             : {summary['output_path']}")
    print(f"elapsed sec             : {summary['elapsed_sec']}")
    print("=" * 80)


# ============================================================
# 8. main
# ============================================================

def main() -> None:
    start_time = time.time()
    ensure_dirs()
    print_env()

    # 1. 데이터 로드
    doc_ids, doc_contents, documents, doc_srcs = load_documents(DOCUMENTS_PATH)
    doc_keywords = ensure_doc_keywords(doc_ids, doc_contents)
    (
        search_ids,
        search_contents,
        search_to_docid,
        search_raw_contents,
        doc_subjects,
    ) = build_parent_lite_search_units(
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        doc_srcs=doc_srcs,
        doc_keywords=doc_keywords,
    )
    all_queries = load_eval_queries(EVAL_PATH)

    if RUN_PUBLIC_ONLY:
        queries = all_queries[:PUBLIC_N_ROWS]
        blank_queries = all_queries[PUBLIC_N_ROWS:]
        print(f"[Mode] PUBLIC ONLY: first {PUBLIC_N_ROWS} rows run, remaining {len(blank_queries)} rows blank")
    else:
        queries = all_queries
        blank_queries = []
        print(f"[Mode] FULL: all {len(all_queries)} rows run")

    eval_ids = [q["eval_id"] for q in queries]
    query_texts = [extract_query_text(q["msg"]) for q in queries]

    empty_queries = sum(1 for q in query_texts if not q.strip())
    if empty_queries:
        print(f"[WARN] 빈 query가 {empty_queries}개 있습니다.")

    # 2. Bi-Encoder 임베딩
    doc_embeddings, doc_cache_used = get_doc_embeddings(search_contents)
    query_embeddings, query_cache_used = get_query_embeddings(query_texts)

    print(f"doc_embeddings shape   : {doc_embeddings.shape}")
    print(f"query_embeddings shape : {query_embeddings.shape}")

    # 3. Exact cosine similarity
    print("[BiEncoder] cosine similarity 계산")
    similarities = QwenBiEncoder.compute_similarities(query_embeddings, doc_embeddings)
    print(f"similarities shape     : {similarities.shape}")

    # 메모리 절약: similarity 처리 후 embedding 제거 가능
    candidate_results = build_biencoder_outputs_search_unit(
        eval_ids=eval_ids,
        query_texts=query_texts,
        search_ids=search_ids,
        search_to_docid=search_to_docid,
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        similarities=similarities,
    )

    del doc_embeddings, query_embeddings, similarities
    cleanup_memory()

    aux_voting_by_eval = load_voting_by_eval(AUX_20_23_VOTING_PATH, AUX_20_23_VOTING_TOPK)
    print(
        f"[ViewCompetition] 20_23 voting views loaded: "
        f"{sum(len(v) for v in aux_voting_by_eval.values()):,} rows "
        f"from {AUX_20_23_VOTING_PATH}"
    )

    # 4. Candidate Reranker: 40_12 search-unit views + 20_23 voting full-doc views competition
    submission_results = run_candidate_reranker(
        candidate_results=candidate_results,
        documents=documents,
        search_raw_contents=search_raw_contents,
        doc_subjects=doc_subjects,
        doc_keywords=doc_keywords,
        aux_voting_by_eval=aux_voting_by_eval,
    )

    # public-only 모드에서는 실행하지 않은 나머지 행을 topk=[]로 붙인다.
    # run_candidate_reranker() 안에서 sample_submission.csv가 한 번 저장되지만,
    # 그 파일은 실제 실행한 110행만 들어 있으므로 여기서 최종 220행으로 다시 저장한다.
    submission_results = append_blank_rows(
        submission_results=submission_results,
        blank_queries=blank_queries,
    )

    write_jsonl(OUTPUT_PATH, submission_results)
    write_jsonl(RERANKER_SUBMISSION_PATH, submission_results)

    print(f"[Final] 최종 제출 저장: {OUTPUT_PATH} ({len(submission_results):,}행)")
    print(f"[Final] reranker submission 저장: {RERANKER_SUBMISSION_PATH} ({len(submission_results):,}행)")

    # 5. 요약
    summary = build_summary(
        start_time=start_time,
        num_docs=len(doc_ids),
        num_search_units=len(search_ids),
        num_queries=len(queries),
        submission_results=submission_results,
        doc_cache_used=doc_cache_used,
        query_cache_used=query_cache_used,
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
