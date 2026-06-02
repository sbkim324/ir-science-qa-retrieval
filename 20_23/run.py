# -*- coding: utf-8 -*-
"""
20_23_residual_directness_rescue
- Base: 20_22 safe replace after chunk
- Change: keep 20_22 structure, add a very conservative residual directness rescue on final top3 only
- Goal: promote a chunk-strong top2/top3 candidate only when query type is directness-sensitive and reranker gap is small
- No eval_id/doc_id hardcoding, no answer-keyword injection, no OpenAI API, daily-chat blank logic preserved
"""

import gc
import json
import os
import pickle
import re
import time
from collections import Counter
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
# 0. Paths and experiment settings
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"

DOCUMENTS_PATH = DATA_DIR / "documents.jsonl"
EVAL_PATH = DATA_DIR / "eval.jsonl"

RESULTS_DIR = BASE_DIR / "results"
OUTPUT_PATH = BASE_DIR / "20_23.csv"  # CSV extension, JSONL content for this competition

RUN_PUBLIC_ONLY = True
PUBLIC_N_ROWS = 110

EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
SNOWFLAKE_MODEL_NAME = "dragonkue/snowflake-arctic-embed-l-v2.0-ko"
RERANKER_MODEL_NAME = "Qwen/Qwen3-Reranker-8B"

TASK_DESCRIPTION = "사용자 쿼리가 주어지면 쿼리에 답하는 관련 구절을 검색하세요."

FINAL_TOPK = 3
DENSE_TOPK = 50
BM25_TOPK = 50
CANDIDATE_TOPK = 100
RRF_K = 60
DENSE_RRF_WEIGHT = 1.0
BM25_RRF_WEIGHT = 2.0
FILTER_ZERO_BM25 = True
DAILY_CHAT_BIENCODER_THRESHOLD = 0.38
BIENCODER_VOTING_N = 500
RERANKER_VOTING_N = 100

# 20_12 scope boost는 이번 실험 원인 분리를 위해 끔
USE_SCOPE_AWARE_BOOST = False
SCOPE_DENSE_TOPK = 30
SCOPE_BM25_TOPK = 30
SCOPE_DENSE_RRF_WEIGHT = 0.50
SCOPE_BM25_RRF_WEIGHT = 0.50
SCOPE_DOMAIN_BONUS = 0.004
SCOPE_FAMILY_BONUS = 0.0

# 20_16 Snowflake dense branch
# 기존 Qwen dense + BM25 안정 구조를 유지하고, Snowflake dense 후보만 추가한다.
USE_SNOWFLAKE_DENSE = True
SNOWFLAKE_TOPK = 50
SNOWFLAKE_RRF_WEIGHT = 0.65
SNOWFLAKE_EMBED_MAX_LENGTH = 512
SNOWFLAKE_BATCH_SIZE = 16
RECOMPUTE_SNOWFLAKE_DOC_EMBEDDINGS = False
RECOMPUTE_SNOWFLAKE_QUERY_EMBEDDINGS = False

# 20_18 conditional Snowflake top1 replacement
# 기본 Qwen Reranker topk는 유지하고, Qwen confidence가 낮거나 gap이 작은 일부 query에서만
# Snowflake top1을 [D, A, B] 형태로 제한적으로 앞에 넣는다.
USE_CONDITIONAL_SNOWFLAKE_REPLACE = True
REPLACE_QWEN_TOP1_SCORE_MAX = 0.20
REPLACE_QWEN_GAP_MAX = 0.03
REPLACE_MIN_SNOWFLAKE_ANCHOR_OVERLAP = 1
REPLACE_REQUIRE_SNOWFLAKE_BETTER_ANCHOR = True
REPLACE_BLOCK_OBVIOUS_DOMAIN_MISMATCH = True
MAX_REPLACE_APPLIED = 10

# 20_22 safe guard after chunk/subject branch
# 목적: 20_21 구조는 유지하되, Qwen reranker가 top1을 강하게 보고 있는 원인/역할형 질문에서
# Snowflake top1이 anchor 1개 차이와 low-gap 조건만으로 top1을 뒤집는 상황을 보수적으로 차단한다.
# eval_id/doc_id/정답 키워드 하드코딩이 아니라 query type + score/gap + anchor margin 기반 일반 규칙이다.
USE_SAFE_REPLACE_AFTER_CHUNK_GUARD = True
SAFE_REPLACE_QWEN_TOP1_SCORE_MIN = 0.90
SAFE_REPLACE_ANCHOR_MARGIN_MIN = 2
SAFE_REPLACE_PROTECTED_QUERY_KEYWORDS = [
    "원인", "이유", "왜", "때문", "요인", "역할"
]

# 20_23 residual directness rescue
# 목적: 20_22 최고 구조를 유지하면서, 최종 top2/top3 안에 이미 들어온 chunk-strong 후보가
# 원리/방법/역할형 질문에 더 직접적일 가능성이 높고 reranker 점수 차이가 작을 때만 top1으로 제한 승격한다.
# 새 후보를 외부에서 추가하지 않고, final top3 내부 순서만 바꾸므로 20_22를 크게 흔들지 않는다.
USE_RESIDUAL_DIRECTNESS_RESCUE = True
DIRECTNESS_RESCUE_QUERY_KEYWORDS = [
    "원리", "방법", "역할", "단점", "재료", "샘플", "sample", "농도", "제조"
]
DIRECTNESS_RESCUE_MAX_GAP = 0.07
DIRECTNESS_RESCUE_MAX_CANDIDATE_CHUNK_RANK = 1
DIRECTNESS_RESCUE_REQUIRE_BETTER_CHUNK_RANK = True
DIRECTNESS_RESCUE_REQUIRE_ANCHOR_NOT_WORSE = True
DIRECTNESS_RESCUE_MAX_APPLIED = 3

# 이전 selective rescue retrieval은 20_16 원인 분리를 위해 끔
USE_SELECTIVE_RESCUE_RETRIEVAL = False
RESCUE_DENSE_TOPK = 80
RESCUE_BM25_TOPK = 120
RESCUE_DENSE_RRF_WEIGHT = 0.25
RESCUE_BM25_RRF_WEIGHT = 0.70
RESCUE_LEXICAL_BONUS = 0.006
RESCUE_DOMAIN_BONUS = 0.003
RESCUE_MIN_ANCHOR_OVERLAP = 1

EMBED_MAX_LENGTH = 8192
RERANK_MAX_LENGTH = 8192
EMBED_BATCH_SIZE = 8
RERANK_BATCH_SIZE = 1
USE_FLASH_ATTENTION = True

RECOMPUTE_DOC_EMBEDDINGS = False
RECOMPUTE_QUERY_EMBEDDINGS = False

DOC_EMBEDDINGS_PATH = RESULTS_DIR / "doc_embeddings.pkl"
QUERY_EMBEDDINGS_PATH = RESULTS_DIR / "query_embeddings.pkl"
SNOWFLAKE_DOC_EMBEDDINGS_PATH = RESULTS_DIR / "snowflake_doc_embeddings.pkl"
SNOWFLAKE_QUERY_EMBEDDINGS_PATH = RESULTS_DIR / "snowflake_query_embeddings.pkl"

# 20_22: add 40_09 chunk/subject search-unit branch
# 40_09 pkl은 20_18 pkl과 구조가 다르므로 대체하지 않고 추가 branch로만 사용한다.
USE_CHUNK_SUBJECT_BRANCH = True
CHUNK_BRANCH_SEARCH_UNIT_TOPK = 100
CHUNK_BRANCH_RRF_WEIGHT = 1.00
CHUNK_SENT_WINDOW = 3
CHUNK_SENT_OVERLAP = 1
RECOMPUTE_CHUNK_SUBJECT_DOC_EMBEDDINGS = False
RECOMPUTE_CHUNK_SUBJECT_QUERY_EMBEDDINGS = False
CHUNK_SUBJECT_DOC_EMBEDDINGS_PATH = RESULTS_DIR / "doc_embeddings_parent_lite_sent3_subject.pkl"
CHUNK_SUBJECT_QUERY_EMBEDDINGS_PATH = RESULTS_DIR / "query_embeddings_parent_lite_sent3_subject.pkl"
CHUNK_SUBJECT_BRANCH_AUDIT_PATH = RESULTS_DIR / "chunk_subject_branch_audit.csv"


BIENCODER_SUBMISSION_PATH = RESULTS_DIR / "biencoder_submission.jsonl"
BIENCODER_SCORES_PATH = RESULTS_DIR / "biencoder_scores.csv"
BIENCODER_VOTING_PATH = RESULTS_DIR / "biencoder_submission_voting.jsonl"

CANDIDATE_PATH = RESULTS_DIR / "top100_hybrid_candidates.jsonl"
RERANKER_SUBMISSION_PATH = RESULTS_DIR / "candidate_reranker_submission.jsonl"
RERANKER_SCORES_PATH = RESULTS_DIR / "candidate_reranker_scores.csv"
RERANKER_VOTING_PATH = RESULTS_DIR / "candidate_reranker_submission_voting.jsonl"
HYBRID_CANDIDATES_PATH = RESULTS_DIR / "hybrid_candidates.csv"
HYBRID_SUMMARY_PATH = RESULTS_DIR / "hybrid_summary.csv"

SUMMARY_PATH = RESULTS_DIR / "run_summary.json"
SCOPE_PREDICTION_PATH = RESULTS_DIR / "scope_prediction_by_query.csv"
SCOPE_CANDIDATE_AUDIT_PATH = RESULTS_DIR / "scope_candidate_audit.csv"
COMPARE_WITH_2003_PATH = RESULTS_DIR / "compare_with_20_03.csv"
RESCUE_CANDIDATE_AUDIT_PATH = RESULTS_DIR / "snowflake_candidate_audit.csv"
CONDITIONAL_REPLACE_COMPARE_PATH = RESULTS_DIR / "conditional_replace_compare.csv"
CONDITIONAL_REPLACE_SUMMARY_PATH = RESULTS_DIR / "conditional_replace_summary.json"
DIRECTNESS_RESCUE_COMPARE_PATH = RESULTS_DIR / "residual_directness_rescue_compare.csv"
DIRECTNESS_RESCUE_SUMMARY_PATH = RESULTS_DIR / "residual_directness_rescue_summary.json"
HARDCASE_CONDITIONAL_CHECK_PATH = RESULTS_DIR / "hardcase_conditional_check.csv"
SCOPE_BOOST_SUMMARY_PATH = CONDITIONAL_REPLACE_SUMMARY_PATH
HARDCASE_SCOPE_CHECK_PATH = HARDCASE_CONDITIONAL_CHECK_PATH

SAVE_FULL_REFERENCE_CONTENT = True
REFERENCE_PREVIEW_CHARS = 500

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================================
# 1. Rule keywords
# ============================================================

GENERAL_CHAT_KEYWORDS = [
    "안녕", "반갑다", "힘들다", "신나", "그만 얘기",
    "너는 누구", "너 모르는", "너 잘하는", "똑똑하다",
    "우울한데", "즐거웠다",
]

PHYSICS_KEYWORDS = [
    "전류", "전압", "회로", "전구", "병렬", "직렬",
    "직류", "교류", "자기장", "힘", "운동", "공에 힘",
    "정상파", "파동", "기체의 부피", "부피", "압력",
    "열", "온도", "수성 뜨거운", "뜨거운 이유",
]

CHEM_KEYWORDS = [
    "세제", "비누", "거품", "산", "염기", "용액",
    "화학 반응", "반응", "메탄", "산소의 화학",
    "기름", "물이 섞", "혼합물", "표면장력",
    "계면활성제", "휘발", "연소",
]

BIO_KEYWORDS = [
    "DNA", "유전자", "세포", "혈액", "피", "피를 맑게",
    "노폐물", "기관", "기억 상실", "기억상실", "질병",
    "세균", "항생제", "감염", "바이러스", "임신",
    "피임", "생식", "꽃", "우성", "열성", "유전",
    "퓨린", "피리미딘", "글리코겐", "인체", "약",
    "복용", "후각", "피부", "털", "동물", "생존",
]

ASTRO_KEYWORDS = [
    "수성", "금성", "달", "태양", "은하", "별", "행성",
    "우주", "지구 자전", "해가 뜨", "공전",
    "달이 어떻게 보일까",
]

CS_KEYWORDS = [
    "오토마톤", "자동자", "DFA", "튜링", "문자열",
    "알고리즘", "파이썬", "Python", "코드", "평균 계산",
    "예외처리", "operator", "우선순위", "PRP",
    "안정성이 높은 PRP", "pseudorandom", "permutation",
    "Luby", "Rackoff", "보안", "암호",
]

ECO_KEYWORDS = [
    "나무", "생태계", "산불", "자연 회복", "빗방울",
    "비가 적", "네바다", "구름", "날씨", "증발",
    "강", "바다", "토양", "동물 집단", "이주",
    "환경", "엔진오일", "폐유", "재생 가능",
    "친환경", "재료", "분류",
]

SOCIAL_KEYWORDS = [
    "공교육", "문맹", "사회 발전", "이란 콘트라",
    "정치", "통학 버스", "각 나라",
]

RESCUE_TYPE_KEYWORDS = [
    "원리", "이유", "왜", "원인", "요인", "메커니즘",
    "방법", "처리", "어떻게", "절차", "방안",
    "비율", "수치", "얼마", "몇",
    "역할", "특징", "기능", "작용",
    "차이", "비교",
]

# ============================================================
# 2. Utilities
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
    print("[20_23_residual_directness_rescue] 20_22 base + residual directness rescue on final top3")
    print("=" * 80)
    print(f"BASE_DIR       : {BASE_DIR}")
    print(f"PROJECT_DIR    : {PROJECT_DIR}")
    print(f"DOCUMENTS_PATH : {DOCUMENTS_PATH}")
    print(f"EVAL_PATH      : {EVAL_PATH}")
    print(f"OUTPUT_PATH    : {OUTPUT_PATH}")
    print(f"RESULTS_DIR    : {RESULTS_DIR}")
    print(f"RUN_PUBLIC_ONLY: {RUN_PUBLIC_ONLY}")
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


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _contains_any(text: str, keywords: List[str]) -> bool:
    t = (text or "").lower()
    return any(k.lower() in t for k in keywords)


def tokenize_for_bm25(text: str) -> List[str]:
    if not text:
        return []
    tokens = re.findall(r"[\uac00-\ud7a3A-Za-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= 2]


def validate_no_mojibake() -> None:
    """Fail fast if Korean strings were saved with broken encoding."""
    values_to_check = [TASK_DESCRIPTION]
    keyword_lists = [
        GENERAL_CHAT_KEYWORDS,
        PHYSICS_KEYWORDS,
        CHEM_KEYWORDS,
        BIO_KEYWORDS,
        ASTRO_KEYWORDS,
        CS_KEYWORDS,
        ECO_KEYWORDS,
        SOCIAL_KEYWORDS,
        RESCUE_TYPE_KEYWORDS,
    ]
    for kws in keyword_lists:
        values_to_check.extend(kws)

    for value in values_to_check:
        if value.strip() == "":
            raise RuntimeError(f"Empty keyword detected: {value}")
        if "??" in value or "???" in value:
            raise RuntimeError(f"Broken keyword detected: {value}")
        if "\\u" in value:
            raise RuntimeError(f"Unicode escape detected in string: {value}")
        if "�" in value:
            raise RuntimeError(f"Mojibake detected in string: {value}")

    expected = "사용자 쿼리가 주어지면 쿼리에 답하는 관련 구절을 검색하세요."
    if TASK_DESCRIPTION != expected:
        raise RuntimeError(f"TASK_DESCRIPTION is not expected Korean text: {TASK_DESCRIPTION}")

    test_tokens = tokenize_for_bm25("세제 거품 DNA Python")
    required = {"세제", "거품", "dna", "python"}
    if not required.issubset(set(test_tokens)):
        raise RuntimeError(f"Korean tokenization regex seems broken: {test_tokens}")

    config_section = Path(__file__).read_text(encoding="utf-8").split("def _contains_any", 1)[0]
    if "\\u" in config_section:
        raise RuntimeError("Unicode escape remains in TASK_DESCRIPTION or keyword lists. Use real UTF-8 Korean strings.")


def parse_doc_scope(src: str) -> Tuple[str, str]:
    src = (src or "").strip()
    if "ko_ai2_arc" in src:
        return "ko_ai2_arc", "arc"
    if "ko_mmlu" in src:
        subject = re.sub(r".*ko_mmlu_+", "", src)
        subject = re.sub(r"_+(test|validation|train)$", "", subject)
        subject = subject.replace("__", "_").strip("_")
        return "ko_mmlu", subject if subject else "unknown"
    return "unknown", "unknown"




def src_to_subject_keyword(src: str) -> str:
    """40_09 subject prefix mapping. Used only for the additional chunk/subject branch."""
    src = str(src or "").lower().replace("-", "_")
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


def split_sentences(text: str) -> List[str]:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    sentences = re.split(r"(?<=[.!?。！？])\s+", normalized)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences or [normalized]


def build_chunk_subject_search_units(
    doc_ids: List[str],
    doc_contents: List[str],
    doc_scope_map: Dict[str, Dict[str, str]],
    window_size: int = CHUNK_SENT_WINDOW,
    overlap: int = CHUNK_SENT_OVERLAP,
) -> Tuple[List[str], List[str], Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Build 40_09-style full + sent3/overlap1 search units with subject prefix."""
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
        src = doc_scope_map.get(doc_id, {}).get("src", "")
        subject = src_to_subject_keyword(src)
        doc_subjects[doc_id] = subject

        full_id = f"{doc_id}::full"
        search_ids.append(full_id)
        search_contents.append(add_subject_prefix(content, subject))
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
            search_contents.append(add_subject_prefix(chunk_text, subject))
            search_to_docid[chunk_id] = doc_id
            search_raw_contents[chunk_id] = chunk_text
            if start + window_size >= len(sentences):
                break

    print(
        f"[ChunkSubject] 검색 단위 {len(search_ids):,}개 "
        f"(parent {len(doc_ids):,} + sent{window_size}/overlap{overlap})"
    )
    return search_ids, search_contents, search_to_docid, search_raw_contents, doc_subjects


def build_chunk_reranker_document(
    doc_id: str,
    search_id: Optional[str],
    documents: Dict[str, str],
    search_raw_contents: Optional[Dict[str, str]],
    doc_subjects: Optional[Dict[str, str]],
) -> str:
    """40_09-style reranker document view: best chunk + parent doc, only when a chunk was retrieved."""
    parent_doc = documents.get(doc_id, "")
    if not search_id or str(search_id).endswith("::full") or not search_raw_contents:
        return parent_doc
    related_part = search_raw_contents.get(str(search_id), "")
    if not related_part:
        return parent_doc
    subject = (doc_subjects or {}).get(doc_id, "")
    related_part = add_subject_prefix(related_part, subject)
    return f"[검색된 관련 부분]\n{related_part}\n\n[전체 문서]\n{parent_doc}"

def predict_query_scopes(query: str) -> Dict[str, Any]:
    q = (query or "").strip()
    result: Dict[str, Any] = {
        "predicted_domains": [],
        "predicted_source_families": [],
        "confidence": "very_low",
        "matched_rules": [],
        "apply_scope_boost": False,
    }
    if not q:
        return result
    if _contains_any(q, GENERAL_CHAT_KEYWORDS):
        result["confidence"] = "general_chat"
        return result

    if _contains_any(q, PHYSICS_KEYWORDS):
        result["predicted_domains"].extend(["conceptual_physics", "high_school_physics", "college_physics", "electrical_engineering"])
        result["predicted_source_families"].append("ko_mmlu")
        result["matched_rules"].append("physics_electricity_or_motion")
        result["confidence"] = "high"
    if _contains_any(q, CHEM_KEYWORDS):
        result["predicted_domains"].extend(["high_school_chemistry", "college_chemistry", "conceptual_physics"])
        result["predicted_source_families"].append("ko_mmlu")
        result["matched_rules"].append("chemistry_reaction_or_mixture")
        result["confidence"] = "high"
    if _contains_any(q, BIO_KEYWORDS):
        result["predicted_domains"].extend([
            "high_school_biology", "college_biology", "anatomy", "medical_genetics",
            "college_medicine", "virology", "human_aging", "nutrition", "human_sexuality",
        ])
        result["predicted_source_families"].append("ko_mmlu")
        result["matched_rules"].append("biology_medicine_genetics")
        result["confidence"] = "high"
    if _contains_any(q, ASTRO_KEYWORDS):
        result["predicted_domains"].extend(["astronomy", "conceptual_physics", "high_school_physics"])
        result["predicted_source_families"].append("ko_mmlu")
        result["matched_rules"].append("astronomy_space")
        result["confidence"] = "high"
    if _contains_any(q, CS_KEYWORDS):
        result["predicted_domains"].extend(["college_computer_science", "high_school_computer_science", "computer_security", "electrical_engineering"])
        result["predicted_source_families"].append("ko_mmlu")
        result["matched_rules"].append("computer_science_security")
        result["confidence"] = "high"
    if _contains_any(q, ECO_KEYWORDS):
        result["predicted_domains"].extend(["high_school_biology", "college_biology", "conceptual_physics", "global_facts"])
        result["predicted_source_families"].extend(["ko_ai2_arc", "ko_mmlu"])
        result["matched_rules"].append("ecology_environment_weather")
        if result["confidence"] != "high":
            result["confidence"] = "medium"
    if _contains_any(q, SOCIAL_KEYWORDS):
        result["predicted_domains"].append("global_facts")
        result["predicted_source_families"].append("ko_ai2_arc")
        result["matched_rules"].append("social_global_facts")
        if result["confidence"] != "high":
            result["confidence"] = "medium"

    result["predicted_domains"] = sorted(set(result["predicted_domains"]))
    result["predicted_source_families"] = sorted(set(result["predicted_source_families"]))
    has_only_arc = len(result["predicted_domains"]) == 1 and result["predicted_domains"][0] == "arc"
    result["apply_scope_boost"] = bool(result["predicted_domains"]) and result["confidence"] in {"high", "medium"} and not has_only_arc
    return result


def get_rescue_profile(query: str, scope_pred: Dict[str, Any]) -> Dict[str, Any]:
    """Query-text based rescue profile.

    This is intentionally generic:
    - no eval_id check
    - no doc_id check
    - no answer keyword insertion
    - uses only terms already in query + broad question-type triggers
    """
    q = (query or "").strip()
    q_lower = q.lower()

    if not q or _contains_any(q, GENERAL_CHAT_KEYWORDS):
        return {
            "apply_rescue": False,
            "matched_types": [],
            "anchor_terms": [],
            "predicted_domains": scope_pred.get("predicted_domains", []),
            "reason": "empty_or_general_chat",
        }

    matched_types = [kw for kw in RESCUE_TYPE_KEYWORDS if kw in q]
    domain_hit = bool(scope_pred.get("predicted_domains"))

    # Anchor terms are taken from the query itself only.
    raw_tokens = tokenize_for_bm25(q)
    stop_like = {
        "대해", "알려줘", "무엇", "어떤", "있나", "하는", "되는", "때문",
        "그리고", "있을", "수", "있는", "이유", "원리", "방법", "특징",
    }
    anchor_terms = []
    for tok in raw_tokens:
        if tok in stop_like:
            continue
        if len(tok) < 2:
            continue
        if tok not in anchor_terms:
            anchor_terms.append(tok)

    apply = bool((matched_types or domain_hit) and anchor_terms)
    return {
        "apply_rescue": apply,
        "matched_types": matched_types,
        "anchor_terms": anchor_terms[:12],
        "predicted_domains": scope_pred.get("predicted_domains", []),
        "reason": "matched_query_type_or_domain" if apply else "no_rescue_signal",
    }


def compute_anchor_overlap_bonus(anchor_terms: List[str], doc_text: str) -> Tuple[float, int]:
    if not anchor_terms or not doc_text:
        return 0.0, 0
    doc_lower = doc_text.lower()
    overlap = sum(1 for term in anchor_terms if term.lower() in doc_lower)
    required = min(max(RESCUE_MIN_ANCHOR_OVERLAP, 1), max(len(anchor_terms), 1))
    bonus = RESCUE_LEXICAL_BONUS if overlap >= required else 0.0
    return bonus, overlap

# ============================================================
# 3. Data loading and BM25
# ============================================================

def load_documents(path: Path) -> Tuple[List[str], List[str], Dict[str, str], Dict[str, Dict[str, str]]]:
    doc_ids: List[str] = []
    doc_contents: List[str] = []
    documents: Dict[str, str] = {}
    doc_scope_map: Dict[str, Dict[str, str]] = {}

    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="문서 로딩"):
            d = json.loads(line.strip())
            docid = d.get("docid") or d.get("doc_id") or d.get("id")
            content = d.get("content") or d.get("text") or ""
            src = d.get("src", "")
            if docid is None:
                raise ValueError(f"Document id field missing: {d.keys()}")
            source_family, domain = parse_doc_scope(src)
            doc_ids.append(str(docid))
            doc_contents.append(content)
            documents[str(docid)] = content
            doc_scope_map[str(docid)] = {"src": src, "source_family": source_family, "domain": domain}

    print(f"문서 {len(doc_ids):,}개")
    return doc_ids, doc_contents, documents, doc_scope_map


def load_eval_queries(path: Path) -> List[Dict[str, Any]]:
    rows = load_jsonl(path)
    print(f"쿼리 {len(rows):,}개")
    return rows


def extract_query_text(msg_list: List[Dict[str, str]]) -> str:
    user_msgs = [m.get("content", "") for m in msg_list if m.get("role") == "user"]
    if not user_msgs:
        return ""
    return " ".join(user_msgs) if len(user_msgs) > 1 else user_msgs[0]


class SimpleBM25Index:
    def __init__(self, tokenized_docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.tokenized_docs = tokenized_docs
        self.doc_lens = np.array([len(toks) for toks in tokenized_docs], dtype=np.float32)
        self.avgdl = float(np.mean(self.doc_lens)) if len(self.doc_lens) else 0.0
        self.doc_tfs = [Counter(toks) for toks in tokenized_docs]
        self.N = len(tokenized_docs)
        df = Counter()
        for toks in tokenized_docs:
            for term in set(toks):
                df[term] += 1
        self.idf = {term: np.log(1.0 + (self.N - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        if self.N == 0:
            return np.array([], dtype=np.float32)
        if not query_tokens:
            return np.zeros(self.N, dtype=np.float32)
        q_terms = Counter(query_tokens)
        scores = np.zeros(self.N, dtype=np.float32)
        denom_base = self.k1 * (1.0 - self.b + self.b * (self.doc_lens / max(self.avgdl, 1e-8)))
        for term, qf in q_terms.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.doc_tfs):
                f = tf.get(term, 0)
                if f <= 0:
                    continue
                scores[i] += idf * ((f * (self.k1 + 1.0)) / max(f + denom_base[i], 1e-8)) * qf
        return scores


def build_bm25_index(doc_contents: List[str]) -> Tuple[Any, bool]:
    tokenized_docs = [tokenize_for_bm25(c) for c in tqdm(doc_contents, desc="BM25 토큰화")]
    try:
        from rank_bm25 import BM25Okapi  # type: ignore
        print("[BM25] rank_bm25 BM25Okapi 사용")
        return BM25Okapi(tokenized_docs), True
    except Exception:
        print("[BM25] rank_bm25 미사용, SimpleBM25Index fallback 사용")
        return SimpleBM25Index(tokenized_docs), False


def get_topk_from_scores(
    scores: np.ndarray,
    doc_ids: List[str],
    topk: int,
    allowed_indices: Optional[List[int]] = None,
    filter_zero: bool = False,
    score_key: str = "score",
    rank_key: str = "rank",
) -> List[Dict[str, Any]]:
    if scores.size == 0:
        return []
    candidate_indices = np.asarray(allowed_indices if allowed_indices is not None else list(range(len(doc_ids))), dtype=np.int64)
    if candidate_indices.size == 0:
        return []
    k = min(topk, int(candidate_indices.size))
    local_scores = scores[candidate_indices]
    top_local = np.argpartition(local_scores, -k)[-k:]
    top_local = top_local[np.argsort(local_scores[top_local])[::-1]]
    rows: List[Dict[str, Any]] = []
    for rank, local_idx in enumerate(top_local, 1):
        global_idx = int(candidate_indices[int(local_idx)])
        score = float(scores[global_idx])
        if filter_zero and score <= 0.0:
            continue
        rows.append({"doc_id": doc_ids[global_idx], rank_key: rank, score_key: score})
    for i, row in enumerate(rows, 1):
        row[rank_key] = i
    return rows

# ============================================================
# 4. Qwen embedding and reranker
# ============================================================

def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    bsz = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(bsz, device=last_hidden_states.device), seq_lens]


def get_detailed_instruct(task: str, query: str) -> str:
    return f"Instruct: {task}\nQuery: {query}"


class QwenBiEncoder:
    def __init__(self, model_name: str, use_flash_attention: bool = False):
        print(f"[BiEncoder] 모델 로딩: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.input_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        kwargs: Dict[str, Any] = {
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "trust_remote_code": True,
        }
        if use_flash_attention:
            kwargs["attn_implementation"] = "flash_attention_2"
        try:
            self.model = AutoModel.from_pretrained(model_name, **kwargs)
        except Exception as e:
            if use_flash_attention:
                print(f"[WARN] flash_attention_2 로딩 실패. 일반 attention 재시도: {e}")
                kwargs.pop("attn_implementation", None)
                self.model = AutoModel.from_pretrained(model_name, **kwargs)
            else:
                raise
        self.model = self.model.to(self.input_device)
        self.model.eval()
        self.max_length = EMBED_MAX_LENGTH

    def encode_texts(self, texts: List[str], batch_size: int) -> np.ndarray:
        embeddings: List[np.ndarray] = []
        for i in tqdm(range(0, len(texts), batch_size), desc="임베딩"):
            batch = texts[i:i + batch_size]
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
        return self.encode_texts([get_detailed_instruct(TASK_DESCRIPTION, q) for q in queries], batch_size)

    def encode_documents(self, documents: List[str], batch_size: int) -> np.ndarray:
        return self.encode_texts(documents, batch_size)

    @staticmethod
    def compute_similarities(q_emb: np.ndarray, d_emb: np.ndarray) -> np.ndarray:
        return q_emb @ d_emb.T



def mean_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
    summed = torch.sum(last_hidden_states * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class SnowflakeDenseEncoder:
    """Lightweight HF encoder for dragonkue/snowflake-arctic-embed-l-v2.0-ko.

    기존 3_06 계열에서 Snowflake embedding이 강했던 점을 반영하되,
    최종 선택은 Qwen reranker가 하도록 retrieval branch로만 사용한다.
    """

    def __init__(self, model_name: str):
        print(f"[SnowflakeDense] 모델 로딩: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        kwargs: Dict[str, Any] = {
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "trust_remote_code": True,
        }
        self.model = AutoModel.from_pretrained(model_name, **kwargs).to(self.device)
        self.model.eval()
        self.max_length = SNOWFLAKE_EMBED_MAX_LENGTH

    def encode_texts(self, texts: List[str], batch_size: int, desc: str) -> np.ndarray:
        embeddings: List[np.ndarray] = []
        for i in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[i:i + batch_size]
            batch_dict = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            batch_dict = {k: v.to(self.device) for k, v in batch_dict.items()}
            with torch.no_grad():
                outputs = self.model(**batch_dict)
                emb = mean_pool(outputs.last_hidden_state, batch_dict["attention_mask"])
                emb = F.normalize(emb, p=2, dim=1)
                embeddings.append(emb.detach().cpu().float().numpy())
            del batch_dict, outputs, emb
            cleanup_memory()
        return np.vstack(embeddings)

    def encode_queries(self, queries: List[str], batch_size: int) -> np.ndarray:
        # 3_06의 "Dense 임베딩 모델 교체" 성격을 최대한 유지하기 위해 별도 query rewrite/prefix는 넣지 않는다.
        return self.encode_texts(queries, batch_size, "Snowflake 쿼리 임베딩")

    def encode_documents(self, documents: List[str], batch_size: int) -> np.ndarray:
        return self.encode_texts(documents, batch_size, "Snowflake 문서 임베딩")

    @staticmethod
    def compute_similarities(q_emb: np.ndarray, d_emb: np.ndarray) -> np.ndarray:
        return q_emb @ d_emb.T

def format_instruction(instruction: str, query: str, doc: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


class QwenReranker:
    def __init__(self, model_name: str, use_flash_attention: bool = False):
        print(f"[Reranker] 모델 로딩: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs: Dict[str, Any] = {
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "trust_remote_code": True,
        }
        if use_flash_attention:
            kwargs["attn_implementation"] = "flash_attention_2"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        except Exception as e:
            if use_flash_attention:
                print(f"[WARN] flash_attention_2 로딩 실패. 일반 attention 재시도: {e}")
                kwargs.pop("attn_implementation", None)
                self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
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
        prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            'Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)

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
            inputs["attention_mask"][i] = [1] * len(self.prefix_tokens) + inputs["attention_mask"][i] + [1] * len(self.suffix_tokens)
        inputs = self.tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=self.max_length)
        return {k: v.to(self.device) for k, v in inputs.items()}

    def compute_logits(self, inputs: Dict[str, torch.Tensor]) -> List[float]:
        with torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, :]
            true_v = logits[:, self.token_true_id]
            false_v = logits[:, self.token_false_id]
            stacked = torch.stack([false_v, true_v], dim=1)
            log_probs = torch.nn.functional.log_softmax(stacked, dim=1)
            return log_probs[:, 1].exp().detach().cpu().float().tolist()

    def rerank_documents(self, query: str, docs: List[str], batch_size: int) -> List[float]:
        pairs = [format_instruction(TASK_DESCRIPTION, query, d) for d in docs]
        scores: List[float] = []
        for i in tqdm(range(0, len(pairs), batch_size), desc="rerank", leave=False):
            inputs = self.process_inputs(pairs[i:i + batch_size])
            scores.extend(self.compute_logits(inputs))
            del inputs
            cleanup_memory()
        return scores

# ============================================================
# 5. Cache, retrieval, reranking
# ============================================================

def get_doc_embeddings(doc_contents: List[str]) -> Tuple[np.ndarray, bool]:
    if DOC_EMBEDDINGS_PATH.exists() and not RECOMPUTE_DOC_EMBEDDINGS:
        emb = load_pickle(DOC_EMBEDDINGS_PATH)
        if len(emb) == len(doc_contents):
            print(f"[BiEncoder] 기존 문서 임베딩 사용: {DOC_EMBEDDINGS_PATH}")
            return emb, True
        print("[BiEncoder] 문서 임베딩 cache row 수 불일치. 재계산합니다.")
    encoder = QwenBiEncoder(EMBEDDING_MODEL_NAME, USE_FLASH_ATTENTION)
    emb = encoder.encode_documents(doc_contents, EMBED_BATCH_SIZE)
    save_pickle(DOC_EMBEDDINGS_PATH, emb)
    del encoder
    cleanup_memory()
    return emb, False


def get_query_embeddings(query_texts: List[str]) -> Tuple[np.ndarray, bool]:
    if QUERY_EMBEDDINGS_PATH.exists() and not RECOMPUTE_QUERY_EMBEDDINGS:
        emb = load_pickle(QUERY_EMBEDDINGS_PATH)
        if len(emb) == len(query_texts):
            print(f"[BiEncoder] 기존 쿼리 임베딩 사용: {QUERY_EMBEDDINGS_PATH}")
            return emb, True
        print("[BiEncoder] 쿼리 임베딩 cache row 수 불일치. 재계산합니다.")
    encoder = QwenBiEncoder(EMBEDDING_MODEL_NAME, USE_FLASH_ATTENTION)
    emb = encoder.encode_queries(query_texts, EMBED_BATCH_SIZE)
    save_pickle(QUERY_EMBEDDINGS_PATH, emb)
    del encoder
    cleanup_memory()
    return emb, False



def get_snowflake_doc_embeddings(doc_contents: List[str]) -> Tuple[Optional[np.ndarray], bool]:
    if not USE_SNOWFLAKE_DENSE:
        return None, False
    if SNOWFLAKE_DOC_EMBEDDINGS_PATH.exists() and not RECOMPUTE_SNOWFLAKE_DOC_EMBEDDINGS:
        emb = load_pickle(SNOWFLAKE_DOC_EMBEDDINGS_PATH)
        if len(emb) == len(doc_contents):
            print(f"[SnowflakeDense] 기존 문서 임베딩 사용: {SNOWFLAKE_DOC_EMBEDDINGS_PATH}")
            return emb, True
        print("[SnowflakeDense] 문서 임베딩 cache row 수 불일치. 재계산합니다.")
    encoder = SnowflakeDenseEncoder(SNOWFLAKE_MODEL_NAME)
    emb = encoder.encode_documents(doc_contents, SNOWFLAKE_BATCH_SIZE)
    save_pickle(SNOWFLAKE_DOC_EMBEDDINGS_PATH, emb)
    del encoder
    cleanup_memory()
    return emb, False


def get_snowflake_query_embeddings(query_texts: List[str]) -> Tuple[Optional[np.ndarray], bool]:
    if not USE_SNOWFLAKE_DENSE:
        return None, False
    if SNOWFLAKE_QUERY_EMBEDDINGS_PATH.exists() and not RECOMPUTE_SNOWFLAKE_QUERY_EMBEDDINGS:
        emb = load_pickle(SNOWFLAKE_QUERY_EMBEDDINGS_PATH)
        if len(emb) == len(query_texts):
            print(f"[SnowflakeDense] 기존 쿼리 임베딩 사용: {SNOWFLAKE_QUERY_EMBEDDINGS_PATH}")
            return emb, True
        print("[SnowflakeDense] 쿼리 임베딩 cache row 수 불일치. 재계산합니다.")
    encoder = SnowflakeDenseEncoder(SNOWFLAKE_MODEL_NAME)
    emb = encoder.encode_queries(query_texts, SNOWFLAKE_BATCH_SIZE)
    save_pickle(SNOWFLAKE_QUERY_EMBEDDINGS_PATH, emb)
    del encoder
    cleanup_memory()
    return emb, False



def get_chunk_subject_doc_embeddings(search_contents: List[str]) -> Tuple[Optional[np.ndarray], bool]:
    if not USE_CHUNK_SUBJECT_BRANCH:
        return None, False
    if CHUNK_SUBJECT_DOC_EMBEDDINGS_PATH.exists() and not RECOMPUTE_CHUNK_SUBJECT_DOC_EMBEDDINGS:
        emb = load_pickle(CHUNK_SUBJECT_DOC_EMBEDDINGS_PATH)
        if len(emb) == len(search_contents):
            print(f"[ChunkSubject] 기존 search unit 문서 임베딩 사용: {CHUNK_SUBJECT_DOC_EMBEDDINGS_PATH}")
            return emb, True
        print("[ChunkSubject] search unit 문서 임베딩 cache row 수 불일치. 재계산합니다.")
    encoder = QwenBiEncoder(EMBEDDING_MODEL_NAME, USE_FLASH_ATTENTION)
    emb = encoder.encode_documents(search_contents, EMBED_BATCH_SIZE)
    save_pickle(CHUNK_SUBJECT_DOC_EMBEDDINGS_PATH, emb)
    del encoder
    cleanup_memory()
    return emb, False


def get_chunk_subject_query_embeddings(query_texts: List[str]) -> Tuple[Optional[np.ndarray], bool]:
    if not USE_CHUNK_SUBJECT_BRANCH:
        return None, False
    if CHUNK_SUBJECT_QUERY_EMBEDDINGS_PATH.exists() and not RECOMPUTE_CHUNK_SUBJECT_QUERY_EMBEDDINGS:
        emb = load_pickle(CHUNK_SUBJECT_QUERY_EMBEDDINGS_PATH)
        if len(emb) == len(query_texts):
            print(f"[ChunkSubject] 기존 search unit 쿼리 임베딩 사용: {CHUNK_SUBJECT_QUERY_EMBEDDINGS_PATH}")
            return emb, True
        print("[ChunkSubject] search unit 쿼리 임베딩 cache row 수 불일치. 재계산합니다.")
    encoder = QwenBiEncoder(EMBEDDING_MODEL_NAME, USE_FLASH_ATTENTION)
    emb = encoder.encode_queries(query_texts, EMBED_BATCH_SIZE)
    save_pickle(CHUNK_SUBJECT_QUERY_EMBEDDINGS_PATH, emb)
    del encoder
    cleanup_memory()
    return emb, False

def build_biencoder_outputs(
    eval_ids: List[Any],
    query_texts: List[str],
    doc_ids: List[str],
    doc_contents: List[str],
    doc_scope_map: Dict[str, Dict[str, str]],
    similarities: np.ndarray,
    snowflake_similarities: Optional[np.ndarray],
    chunk_subject_similarities: Optional[np.ndarray],
    chunk_search_ids: Optional[List[str]],
    chunk_search_to_docid: Optional[Dict[str, str]],
    bm25_index: Any,
    bm25_use_rank_bm25: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    candidate_results: List[Dict[str, Any]] = []
    score_rows: List[Dict[str, Any]] = []
    voting_rows: List[Dict[str, Any]] = []
    hybrid_rows: List[Dict[str, Any]] = []
    hybrid_summary_rows: List[Dict[str, Any]] = []
    scope_prediction_rows: List[Dict[str, Any]] = []
    rescue_candidate_rows: List[Dict[str, Any]] = []
    chunk_subject_audit_rows: List[Dict[str, Any]] = []
    biencoder_submission: List[Dict[str, Any]] = []

    doc_id_to_idx = {d: i for i, d in enumerate(doc_ids)}
    voting_n = min(BIENCODER_VOTING_N, len(doc_ids))

    for i, (eval_id, q_text) in enumerate(tqdm(list(zip(eval_ids, query_texts)), desc="BiEncoder process")):
        dense_pairs_all = sorted(zip(doc_ids, similarities[i]), key=lambda x: x[1], reverse=True)
        dense_pairs = dense_pairs_all[:min(DENSE_TOPK, len(doc_ids))]
        dense_top1_score = float(dense_pairs_all[0][1]) if dense_pairs_all else 0.0
        blank_by_biencoder = bool(dense_pairs_all) and dense_top1_score <= DAILY_CHAT_BIENCODER_THRESHOLD

        q_tokens = tokenize_for_bm25(q_text)
        bm25_scores = np.asarray(bm25_index.get_scores(q_tokens), dtype=np.float32) if bm25_use_rank_bm25 else bm25_index.get_scores(q_tokens)
        bm25_raw = get_topk_from_scores(bm25_scores, doc_ids, BM25_TOPK, None, False, "bm25_score", "bm25_rank")
        bm25_pairs = [x for x in bm25_raw if (not FILTER_ZERO_BM25) or float(x["bm25_score"]) > 0.0]
        for rank, row in enumerate(bm25_pairs, 1):
            row["bm25_rank"] = rank
        bm25_zero_filtered_count = max(0, len(bm25_raw) - len(bm25_pairs))

        snowflake_pairs: List[Tuple[str, float]] = []
        if USE_SNOWFLAKE_DENSE and snowflake_similarities is not None:
            snowflake_pairs_all = sorted(zip(doc_ids, snowflake_similarities[i]), key=lambda x: x[1], reverse=True)
            snowflake_pairs = snowflake_pairs_all[:min(SNOWFLAKE_TOPK, len(doc_ids))]

        # 20_22: 40_09 chunk/subject search-unit branch.
        # search unit top100 안에서 parent docid 기준 best unit만 후보로 추가한다.
        chunk_subject_pairs: List[Dict[str, Any]] = []
        if (
            USE_CHUNK_SUBJECT_BRANCH
            and chunk_subject_similarities is not None
            and chunk_search_ids is not None
            and chunk_search_to_docid is not None
        ):
            unit_pairs_all = sorted(zip(chunk_search_ids, chunk_subject_similarities[i]), key=lambda x: x[1], reverse=True)
            seen_parent_docids = set()
            for unit_rank, (search_id, score) in enumerate(unit_pairs_all[:min(CHUNK_BRANCH_SEARCH_UNIT_TOPK, len(chunk_search_ids))], 1):
                parent_docid = chunk_search_to_docid[search_id]
                if parent_docid in seen_parent_docids:
                    continue
                seen_parent_docids.add(parent_docid)
                chunk_subject_pairs.append({
                    "doc_id": parent_docid,
                    "chunk_subject_rank": len(chunk_subject_pairs) + 1,
                    "chunk_subject_unit_rank": unit_rank,
                    "chunk_subject_score": float(score),
                    "chunk_subject_search_id": search_id,
                })

        scope_pred = predict_query_scopes(q_text)
        rescue_profile = get_rescue_profile(q_text, scope_pred)
        apply_rescue = bool(USE_SELECTIVE_RESCUE_RETRIEVAL and rescue_profile["apply_rescue"] and not blank_by_biencoder)
        predicted_domains = set(scope_pred["predicted_domains"])
        predicted_families = set(scope_pred["predicted_source_families"])
        anchor_terms = rescue_profile.get("anchor_terms", [])

        rescue_dense_pairs: List[Dict[str, Any]] = []
        rescue_bm25_pairs: List[Dict[str, Any]] = []
        if apply_rescue:
            rescue_dense_pairs = get_topk_from_scores(similarities[i], doc_ids, RESCUE_DENSE_TOPK, None, False, "dense_score", "dense_rank")
            rescue_bm25_pairs = get_topk_from_scores(bm25_scores, doc_ids, RESCUE_BM25_TOPK, None, FILTER_ZERO_BM25, "bm25_score", "bm25_rank")

        top_k = [] if blank_by_biencoder else dense_pairs_all[:FINAL_TOPK]
        refs = []
        for d, s in top_k:
            content = doc_contents[doc_id_to_idx[d]]
            refs.append({"score": float(s), "content": content if SAVE_FULL_REFERENCE_CONTENT else content[:REFERENCE_PREVIEW_CHARS]})
        biencoder_submission.append({"eval_id": eval_id, "standalone_query": q_text, "topk": [d for d, _ in top_k], "answer": "", "references": refs})

        for rank, (d, s) in enumerate(dense_pairs_all[:10], 1):
            score_rows.append({"eval_id": eval_id, "query": q_text, "doc_id": d, "score": float(s), "rank": rank})
        for rank, (d, s) in enumerate(dense_pairs_all[:voting_n], 1):
            voting_rows.append({"eval_id": eval_id, "item_id": d, "rank": rank, "cosine_similarity": float(s)})

        dense_map = {d: {"dense_rank": rank, "dense_score": float(s)} for rank, (d, s) in enumerate(dense_pairs, 1)}
        bm25_map = {x["doc_id"]: {"bm25_rank": int(x["bm25_rank"]), "bm25_score": float(x["bm25_score"])} for x in bm25_pairs}
        snowflake_map = {d: {"snowflake_rank": rank, "snowflake_score": float(s)} for rank, (d, s) in enumerate(snowflake_pairs, 1)}
        chunk_subject_map = {x["doc_id"]: x for x in chunk_subject_pairs}
        rescue_dense_map = {x["doc_id"]: {"rescue_dense_rank": int(x["dense_rank"])} for x in rescue_dense_pairs}
        rescue_bm25_map = {x["doc_id"]: {"rescue_bm25_rank": int(x["bm25_rank"])} for x in rescue_bm25_pairs}
        all_cands = set(dense_map) | set(bm25_map) | set(snowflake_map) | set(chunk_subject_map) | set(rescue_dense_map) | set(rescue_bm25_map)

        merged: List[Dict[str, Any]] = []
        for d in all_cands:
            dense_info = dense_map.get(d)
            bm25_info = bm25_map.get(d)
            snowflake_info = snowflake_map.get(d)
            chunk_subject_info = chunk_subject_map.get(d)
            rescue_dense_info = rescue_dense_map.get(d)
            rescue_bm25_info = rescue_bm25_map.get(d)

            dense_rank = dense_info["dense_rank"] if dense_info else None
            bm25_rank = bm25_info["bm25_rank"] if bm25_info else None
            snowflake_rank = snowflake_info["snowflake_rank"] if snowflake_info else None
            chunk_subject_rank = int(chunk_subject_info["chunk_subject_rank"]) if chunk_subject_info else None
            chunk_subject_unit_rank = int(chunk_subject_info["chunk_subject_unit_rank"]) if chunk_subject_info else None
            chunk_subject_search_id = chunk_subject_info.get("chunk_subject_search_id") if chunk_subject_info else None
            chunk_subject_score = float(chunk_subject_info["chunk_subject_score"]) if chunk_subject_info else None
            rescue_dense_rank = rescue_dense_info["rescue_dense_rank"] if rescue_dense_info else None
            rescue_bm25_rank = rescue_bm25_info["rescue_bm25_rank"] if rescue_bm25_info else None

            dense_rrf = 1.0 / (RRF_K + dense_rank) if dense_rank is not None else 0.0
            bm25_rrf = 1.0 / (RRF_K + bm25_rank) if bm25_rank is not None else 0.0
            snowflake_rrf = 1.0 / (RRF_K + snowflake_rank) if snowflake_rank is not None else 0.0
            chunk_subject_rrf = 1.0 / (RRF_K + chunk_subject_rank) if chunk_subject_rank is not None else 0.0
            rescue_dense_rrf = 1.0 / (RRF_K + rescue_dense_rank) if rescue_dense_rank is not None else 0.0
            rescue_bm25_rrf = 1.0 / (RRF_K + rescue_bm25_rank) if rescue_bm25_rank is not None else 0.0

            scope_meta = doc_scope_map.get(d, {"domain": "unknown", "source_family": "unknown", "src": ""})
            content = doc_contents[doc_id_to_idx[d]]
            lexical_bonus, anchor_overlap = compute_anchor_overlap_bonus(anchor_terms, content)
            in_predicted_domain = scope_meta.get("domain") in predicted_domains
            in_predicted_family = scope_meta.get("source_family") in predicted_families

            rescue_domain_bonus = RESCUE_DOMAIN_BONUS if (apply_rescue and in_predicted_domain) else 0.0
            rescue_lexical_bonus = lexical_bonus if apply_rescue else 0.0

            combined_score = (
                DENSE_RRF_WEIGHT * dense_rrf
                + BM25_RRF_WEIGHT * bm25_rrf
                + (SNOWFLAKE_RRF_WEIGHT * snowflake_rrf if USE_SNOWFLAKE_DENSE else 0.0)
                + (CHUNK_BRANCH_RRF_WEIGHT * chunk_subject_rrf if USE_CHUNK_SUBJECT_BRANCH else 0.0)
                + (RESCUE_DENSE_RRF_WEIGHT * rescue_dense_rrf if apply_rescue else 0.0)
                + (RESCUE_BM25_RRF_WEIGHT * rescue_bm25_rrf if apply_rescue else 0.0)
                + rescue_lexical_bonus
                + rescue_domain_bonus
            )

            source_parts = []
            if dense_info:
                source_parts.append("qwen_dense")
            if bm25_info:
                source_parts.append("bm25")
            if snowflake_info:
                source_parts.append("snowflake")
            if chunk_subject_info:
                source_parts.append("chunk_subject")
            if rescue_dense_info or rescue_bm25_info:
                source_parts.append("rescue")
            source = "+".join(source_parts) if source_parts else "unknown"

            merged.append({
                "item_id": d,
                "combined_score": float(combined_score),
                "dense_rank": dense_rank,
                "dense_score": float(dense_info["dense_score"]) if dense_info else None,
                "bm25_rank": bm25_rank,
                "bm25_score": float(bm25_info["bm25_score"]) if bm25_info else None,
                "snowflake_rank": snowflake_rank,
                "snowflake_score": float(snowflake_info["snowflake_score"]) if snowflake_info else None,
                "snowflake_rrf_score": float(snowflake_rrf),
                "chunk_subject_rank": chunk_subject_rank,
                "chunk_subject_unit_rank": chunk_subject_unit_rank,
                "chunk_subject_score": chunk_subject_score,
                "chunk_subject_rrf_score": float(chunk_subject_rrf),
                "chunk_subject_search_id": chunk_subject_search_id,
                "rescue_dense_rank": rescue_dense_rank,
                "rescue_bm25_rank": rescue_bm25_rank,
                "rescue_dense_rrf_score": float(rescue_dense_rrf),
                "rescue_bm25_rrf_score": float(rescue_bm25_rrf),
                "rescue_lexical_bonus": float(rescue_lexical_bonus),
                "rescue_domain_bonus": float(rescue_domain_bonus),
                "anchor_overlap": int(anchor_overlap),
                "source_family": scope_meta.get("source_family", "unknown"),
                "domain": scope_meta.get("domain", "unknown"),
                "src": scope_meta.get("src", ""),
                "in_predicted_domain": bool(in_predicted_domain),
                "in_predicted_source_family": bool(in_predicted_family),
                "source": source,
            })

        merged = sorted(merged, key=lambda x: x["combined_score"], reverse=True)[:min(CANDIDATE_TOPK, len(doc_ids))]

        cand_items: List[Dict[str, Any]] = []
        for rank, m in enumerate(merged, 1):
            added_by_snowflake = m["snowflake_rank"] is not None
            added_by_chunk_subject = m["chunk_subject_rank"] is not None
            snowflake_only = added_by_snowflake and (m["dense_rank"] is None) and (m["bm25_rank"] is None) and not added_by_chunk_subject
            chunk_subject_only = added_by_chunk_subject and (m["dense_rank"] is None) and (m["bm25_rank"] is None) and (m["snowflake_rank"] is None)
            added_by_rescue = (m["rescue_dense_rank"] is not None) or (m["rescue_bm25_rank"] is not None)
            cand = {
                "eval_id": eval_id,
                "item_id": m["item_id"],
                "rank": rank,
                "cosine_similarity": m["combined_score"],
                **m,
                "added_by_snowflake": added_by_snowflake,
                "added_by_chunk_subject": added_by_chunk_subject,
                "snowflake_only": snowflake_only,
                "chunk_subject_only": chunk_subject_only,
                "added_by_rescue": added_by_rescue,
            }
            cand_items.append(cand)
            hybrid_rows.append({"eval_id": eval_id, "query": q_text, "doc_id": m["item_id"], "combined_rank": rank, **cand})
            rescue_candidate_rows.append({
                "eval_id": eval_id,
                "query": q_text,
                "doc_id": m["item_id"],
                "final_candidate_rank": rank,
                "combined_score": m["combined_score"],
                "global_dense_rank": m["dense_rank"],
                "global_dense_score": m["dense_score"],
                "global_bm25_rank": m["bm25_rank"],
                "global_bm25_score": m["bm25_score"],
                "snowflake_rank": m["snowflake_rank"],
                "snowflake_score": m["snowflake_score"],
                "snowflake_rrf_score": m["snowflake_rrf_score"],
                "chunk_subject_rank": m["chunk_subject_rank"],
                "chunk_subject_unit_rank": m["chunk_subject_unit_rank"],
                "chunk_subject_score": m["chunk_subject_score"],
                "chunk_subject_rrf_score": m["chunk_subject_rrf_score"],
                "chunk_subject_search_id": m["chunk_subject_search_id"],
                "rescue_dense_rank": m["rescue_dense_rank"],
                "rescue_bm25_rank": m["rescue_bm25_rank"],
                "rescue_dense_rrf_score": m["rescue_dense_rrf_score"],
                "rescue_bm25_rrf_score": m["rescue_bm25_rrf_score"],
                "rescue_lexical_bonus": m["rescue_lexical_bonus"],
                "rescue_domain_bonus": m["rescue_domain_bonus"],
                "anchor_overlap": m["anchor_overlap"],
                "source_family": m["source_family"],
                "domain": m["domain"],
                "src": m["src"],
                "source": m["source"],
                "added_by_snowflake": added_by_snowflake,
                "added_by_chunk_subject": added_by_chunk_subject,
                "snowflake_only": snowflake_only,
                "chunk_subject_only": chunk_subject_only,
                "added_by_rescue": added_by_rescue,
                "in_predicted_domain": m["in_predicted_domain"],
                "in_predicted_source_family": m["in_predicted_source_family"],
            })

        hybrid_summary_rows.append({
            "eval_id": eval_id,
            "query": q_text,
            "dense_top1_doc": dense_pairs[0][0] if dense_pairs else None,
            "bm25_top1_doc": bm25_pairs[0]["doc_id"] if bm25_pairs else None,
            "snowflake_top1_doc": snowflake_pairs[0][0] if snowflake_pairs else None,
            "chunk_subject_top1_doc": chunk_subject_pairs[0]["doc_id"] if chunk_subject_pairs else None,
            "chunk_subject_top1_search_id": chunk_subject_pairs[0]["chunk_subject_search_id"] if chunk_subject_pairs else None,
            "hybrid_top1_doc": cand_items[0]["item_id"] if cand_items else None,
            "dense_bm25_overlap_count": sum(1 for m in merged if (m["dense_rank"] is not None and m["bm25_rank"] is not None)),
            "bm25_only_in_top100_count": sum(1 for m in merged if (m["bm25_rank"] is not None and m["dense_rank"] is None and m["snowflake_rank"] is None)),
            "snowflake_in_top100_count": sum(1 for m in merged if m["snowflake_rank"] is not None),
            "snowflake_only_in_top100_count": sum(1 for m in merged if (m["snowflake_rank"] is not None and m["dense_rank"] is None and m["bm25_rank"] is None and m["chunk_subject_rank"] is None)),
            "chunk_subject_in_top100_count": sum(1 for m in merged if m["chunk_subject_rank"] is not None),
            "chunk_subject_only_in_top100_count": sum(1 for m in merged if (m["chunk_subject_rank"] is not None and m["dense_rank"] is None and m["bm25_rank"] is None and m["snowflake_rank"] is None)),
            "rescue_only_in_top100_count": sum(1 for m in merged if m["source"] == "rescue"),
            "bm25_zero_filtered_count": bm25_zero_filtered_count,
            "dense_rank1_score": dense_top1_score,
            "blank_by_biencoder": blank_by_biencoder,
            "rescue_applied": apply_rescue,
            "rescue_anchor_terms": json.dumps(anchor_terms, ensure_ascii=False),
            "rescue_matched_types": json.dumps(rescue_profile.get("matched_types", []), ensure_ascii=False),
        })

        if chunk_subject_pairs:
            for cr in chunk_subject_pairs[:min(20, len(chunk_subject_pairs))]:
                chunk_subject_audit_rows.append({
                    "eval_id": eval_id,
                    "query": q_text,
                    "doc_id": cr["doc_id"],
                    "chunk_subject_rank": cr["chunk_subject_rank"],
                    "chunk_subject_unit_rank": cr["chunk_subject_unit_rank"],
                    "chunk_subject_score": cr["chunk_subject_score"],
                    "chunk_subject_search_id": cr["chunk_subject_search_id"],
                })

        scope_prediction_rows.append({
            "eval_id": eval_id,
            "query": q_text,
            "predicted_domains": json.dumps(scope_pred["predicted_domains"], ensure_ascii=False),
            "predicted_source_families": json.dumps(scope_pred["predicted_source_families"], ensure_ascii=False),
            "confidence": scope_pred["confidence"],
            "matched_rules": json.dumps(scope_pred["matched_rules"], ensure_ascii=False),
            "apply_scope_boost": False,
            "rescue_applied": apply_rescue,
            "rescue_anchor_terms": json.dumps(anchor_terms, ensure_ascii=False),
            "rescue_matched_types": json.dumps(rescue_profile.get("matched_types", []), ensure_ascii=False),
            "rescue_reason": rescue_profile.get("reason", ""),
            "dense_rank1_score": dense_top1_score,
            "blank_by_biencoder": blank_by_biencoder,
        })

        candidate_results.append({
            "eval_id": eval_id,
            "standalone_query": q_text,
            "dense_rank1_score": dense_top1_score,
            "scope_prediction": scope_pred,
            "rescue_profile": rescue_profile,
            "rescue_applied": apply_rescue,
            "candidates": cand_items,
        })

    write_jsonl(BIENCODER_SUBMISSION_PATH, biencoder_submission)
    pd.DataFrame(score_rows).to_csv(BIENCODER_SCORES_PATH, index=False, encoding="utf-8-sig")
    write_jsonl(BIENCODER_VOTING_PATH, voting_rows)
    write_jsonl(CANDIDATE_PATH, candidate_results)
    pd.DataFrame(hybrid_rows).to_csv(HYBRID_CANDIDATES_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(hybrid_summary_rows).to_csv(HYBRID_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(scope_prediction_rows).to_csv(SCOPE_PREDICTION_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(rescue_candidate_rows).to_csv(RESCUE_CANDIDATE_AUDIT_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(rescue_candidate_rows).to_csv(SCOPE_CANDIDATE_AUDIT_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(chunk_subject_audit_rows).to_csv(CHUNK_SUBJECT_BRANCH_AUDIT_PATH, index=False, encoding="utf-8-sig")
    return candidate_results, scope_prediction_rows


def _json_list(values: List[Any]) -> str:
    return json.dumps(values or [], ensure_ascii=False)


def _unique_topk(doc_ids: List[str], k: int = FINAL_TOPK) -> List[str]:
    seen = set()
    out = []
    for doc_id in doc_ids:
        if doc_id is None:
            continue
        doc_id = str(doc_id)
        if doc_id in seen:
            continue
        seen.add(doc_id)
        out.append(doc_id)
        if len(out) >= k:
            break
    return out


def _make_reference(doc_id: str, documents: Dict[str, str], score: Optional[float], biencoder_score: Optional[float], biencoder_rank: Optional[int]) -> Dict[str, Any]:
    content = documents.get(doc_id, "")
    ref = {
        "score": float(score) if score is not None else 0.0,
        "biencoder_score": float(biencoder_score) if biencoder_score is not None else 0.0,
        "biencoder_rank": int(biencoder_rank) if biencoder_rank is not None else -1,
        "content": content if SAVE_FULL_REFERENCE_CONTENT else content[:REFERENCE_PREVIEW_CHARS],
    }
    return ref


def _parse_predicted_domains(scope_prediction: Dict[str, Any]) -> List[str]:
    domains = scope_prediction.get("predicted_domains", []) if scope_prediction else []
    if isinstance(domains, str):
        try:
            parsed = json.loads(domains)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return list(domains) if isinstance(domains, (list, tuple, set)) else []


def _is_obvious_domain_mismatch(snowflake_cand: Dict[str, Any], qwen_cand: Dict[str, Any], predicted_domains: List[str]) -> bool:
    if not REPLACE_BLOCK_OBVIOUS_DOMAIN_MISMATCH:
        return False
    if not predicted_domains:
        return False
    snow_domain = snowflake_cand.get("domain", "unknown")
    qwen_domain = qwen_cand.get("domain", "unknown") if qwen_cand else "unknown"
    # Qwen top1이 예측 domain 안에 있는데 Snowflake top1만 밖이면, 도메인 이탈 위험으로 차단한다.
    if qwen_domain in predicted_domains and snow_domain not in predicted_domains:
        return True
    return False


def _safe_replace_query_keyword_hits(query_text: str) -> List[str]:
    """20_22 guard용 query type 감지.

    정답 키워드나 특정 eval_id/doc_id가 아니라, 질문 자체가 원인/이유/역할형인지 보는 일반 규칙이다.
    """
    query = str(query_text or "")
    return [kw for kw in SAFE_REPLACE_PROTECTED_QUERY_KEYWORDS if kw and kw in query]


def _should_block_safe_replace_after_chunk(
    query_text: str,
    qwen_top1_score: Optional[float],
    low_score: bool,
    low_gap: bool,
    qwen_anchor_overlap: int,
    snowflake_anchor_overlap: int,
) -> Tuple[bool, List[str], int]:
    """20_22 minimal guard for conditional Snowflake replacement.

    Block only when all conditions hold:
    - guard enabled
    - query is a protected query type such as cause/reason/role
    - Qwen top1 reranker score is already high
    - replacement is driven by low_gap, not by truly low Qwen confidence
    - Snowflake anchor advantage is small (< SAFE_REPLACE_ANCHOR_MARGIN_MIN)

    This keeps 20_21's Snowflake replacement available for low-confidence Qwen cases and for clear Snowflake wins.
    """
    hits = _safe_replace_query_keyword_hits(query_text)
    anchor_margin = int(snowflake_anchor_overlap) - int(qwen_anchor_overlap)
    if not USE_SAFE_REPLACE_AFTER_CHUNK_GUARD:
        return False, hits, anchor_margin
    if not hits:
        return False, hits, anchor_margin
    if qwen_top1_score is None or qwen_top1_score < SAFE_REPLACE_QWEN_TOP1_SCORE_MIN:
        return False, hits, anchor_margin
    if low_score:
        return False, hits, anchor_margin
    if not low_gap:
        return False, hits, anchor_margin
    if anchor_margin >= SAFE_REPLACE_ANCHOR_MARGIN_MIN:
        return False, hits, anchor_margin
    return True, hits, anchor_margin


def _directness_rescue_query_keyword_hits(query_text: str) -> List[str]:
    """20_23 residual rescue query type detection.

    This uses only general question-type words, not eval_id/doc_id or answer-keywords.
    """
    query = str(query_text or "")
    query_lower = query.lower()
    hits: List[str] = []
    for kw in DIRECTNESS_RESCUE_QUERY_KEYWORDS:
        if not kw:
            continue
        if re.search(r"[A-Za-z]", kw):
            if kw.lower() in query_lower:
                hits.append(kw)
        elif kw in query:
            hits.append(kw)
    return hits


def _safe_int_rank(value: Any, default: int = 10**9) -> int:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    try:
        return int(value)
    except Exception:
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return default


def _candidate_residual_directness_score(cand_meta: Dict[str, Any], cand_anchor_overlap: int) -> Tuple[int, int, int, int]:
    """Tie-break tuple for choosing a rescue candidate among final top2/top3.

    Higher is better. It intentionally uses broad retrieval signals only.
    """
    chunk_rank = _safe_int_rank(cand_meta.get("chunk_subject_rank"))
    chunk_unit_rank = _safe_int_rank(cand_meta.get("chunk_subject_unit_rank"))
    snowflake_rank = _safe_int_rank(cand_meta.get("snowflake_rank"))
    dense_rank = _safe_int_rank(cand_meta.get("dense_rank"))
    return (
        -chunk_rank,
        -chunk_unit_rank,
        int(cand_anchor_overlap),
        -min(snowflake_rank, dense_rank),
    )


def _apply_residual_directness_rescue(
    query_text: str,
    final_topk: List[str],
    pair_by_doc: Dict[str, Dict[str, Any]],
    candidate_meta_by_doc: Dict[str, Dict[str, Any]],
    documents: Dict[str, str],
    anchor_terms: List[str],
    rescue_applied_count: int,
) -> Tuple[List[str], bool, str, Dict[str, Any], int]:
    """20_23 minimal residual directness rescue.

    It only reorders within the already selected final top3.
    A top2/top3 candidate may become top1 when all conditions hold:
    - query is a directness-sensitive type such as principle/method/role/material
    - candidate has chunk_subject_rank <= 1 and better chunk rank than current top1
    - reranker score gap is small
    - candidate anchor overlap is not worse than current top1
    - max rescue count is not exceeded

    No eval_id/doc_id hardcoding and no answer keyword injection.
    """
    info: Dict[str, Any] = {
        "directness_rescue_query_keyword_hits": [],
        "directness_rescue_candidate": "",
        "directness_rescue_gap": None,
        "directness_rescue_top1_chunk_rank": None,
        "directness_rescue_candidate_chunk_rank": None,
        "directness_rescue_top1_anchor_overlap": None,
        "directness_rescue_candidate_anchor_overlap": None,
    }
    if not USE_RESIDUAL_DIRECTNESS_RESCUE:
        return final_topk, False, "disabled", info, rescue_applied_count
    if rescue_applied_count >= DIRECTNESS_RESCUE_MAX_APPLIED:
        return final_topk, False, "blocked_max_directness_rescue_applied", info, rescue_applied_count
    if len(final_topk) < 2:
        return final_topk, False, "blocked_topk_too_short", info, rescue_applied_count

    hits = _directness_rescue_query_keyword_hits(query_text)
    info["directness_rescue_query_keyword_hits"] = hits
    if not hits:
        return final_topk, False, "blocked_no_directness_query_type", info, rescue_applied_count

    top1_doc = final_topk[0]
    top1_pair = pair_by_doc.get(top1_doc, {})
    top1_meta = candidate_meta_by_doc.get(top1_doc, {})
    top1_score = _safe_float(top1_pair.get("reranker_score"), 0.0)
    top1_chunk_rank = _safe_int_rank(top1_meta.get("chunk_subject_rank"))
    _, top1_anchor_overlap = compute_anchor_overlap_bonus(anchor_terms, documents.get(top1_doc, ""))

    best_doc: Optional[str] = None
    best_payload: Dict[str, Any] = {}
    best_tuple: Optional[Tuple[int, int, int, int]] = None

    for cand_doc in final_topk[1:FINAL_TOPK]:
        cand_pair = pair_by_doc.get(cand_doc, {})
        cand_meta = candidate_meta_by_doc.get(cand_doc, {})
        cand_score = _safe_float(cand_pair.get("reranker_score"), 0.0)
        gap = top1_score - cand_score
        cand_chunk_rank = _safe_int_rank(cand_meta.get("chunk_subject_rank"))
        _, cand_anchor_overlap = compute_anchor_overlap_bonus(anchor_terms, documents.get(cand_doc, ""))

        if gap < 0 or gap > DIRECTNESS_RESCUE_MAX_GAP:
            continue
        if cand_chunk_rank > DIRECTNESS_RESCUE_MAX_CANDIDATE_CHUNK_RANK:
            continue
        if DIRECTNESS_RESCUE_REQUIRE_BETTER_CHUNK_RANK and not (cand_chunk_rank < top1_chunk_rank):
            continue
        if DIRECTNESS_RESCUE_REQUIRE_ANCHOR_NOT_WORSE and cand_anchor_overlap < top1_anchor_overlap:
            continue

        cand_tuple = _candidate_residual_directness_score(cand_meta, cand_anchor_overlap)
        if best_tuple is None or cand_tuple > best_tuple:
            best_tuple = cand_tuple
            best_doc = cand_doc
            best_payload = {
                "directness_rescue_candidate": cand_doc,
                "directness_rescue_gap": float(gap),
                "directness_rescue_top1_chunk_rank": None if top1_chunk_rank >= 10**9 else int(top1_chunk_rank),
                "directness_rescue_candidate_chunk_rank": None if cand_chunk_rank >= 10**9 else int(cand_chunk_rank),
                "directness_rescue_top1_anchor_overlap": int(top1_anchor_overlap),
                "directness_rescue_candidate_anchor_overlap": int(cand_anchor_overlap),
            }

    if not best_doc:
        info.update({
            "directness_rescue_top1_chunk_rank": None if top1_chunk_rank >= 10**9 else int(top1_chunk_rank),
            "directness_rescue_top1_anchor_overlap": int(top1_anchor_overlap),
        })
        return final_topk, False, "blocked_no_candidate_meeting_directness_conditions", info, rescue_applied_count

    new_topk = _unique_topk([best_doc] + final_topk, FINAL_TOPK)
    if new_topk == final_topk:
        return final_topk, False, "not_changed_after_dedup", info, rescue_applied_count

    info.update(best_payload)
    return new_topk, True, "applied_residual_directness_top3_reorder", info, rescue_applied_count + 1


def run_candidate_reranker(
    candidate_results: List[Dict[str, Any]],
    documents: Dict[str, str],
    chunk_search_raw_contents: Optional[Dict[str, str]] = None,
    chunk_doc_subjects: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Stable final selection with 20_22 safe conditional Snowflake replacement.

    20_22 keeps the full 20_21 candidate construction, including 40_09 chunk/subject branch.
    Only after Qwen top3 is selected, Snowflake top1 may replace the final top1 when:
    - daily-chat blank is not triggered
    - Qwen top1 confidence is low or top1-top2 gap is small
    - Snowflake top1 is different from Qwen top1
    - Snowflake top1 has stronger query-anchor overlap than Qwen top1
    - optional domain mismatch guard does not block the replacement
    - 20_22 safe guard does not block high-confidence Qwen cause/role-type cases

    No eval_id hardcoding, no doc_id hardcoding, no answer keyword injection.
    """
    reranker = QwenReranker(RERANKER_MODEL_NAME, USE_FLASH_ATTENTION)
    submission_results: List[Dict[str, Any]] = []
    score_rows: List[Dict[str, Any]] = []
    voting_rows: List[Dict[str, Any]] = []
    conditional_rows: List[Dict[str, Any]] = []
    directness_rows: List[Dict[str, Any]] = []
    replace_applied_count = 0
    directness_rescue_applied_count = 0

    for item in tqdm(candidate_results, desc="Candidate Reranker 쿼리"):
        eval_id = item["eval_id"]
        query_text = item["standalone_query"]
        candidates = item["candidates"]
        candidate_doc_ids = [c["item_id"] for c in candidates]
        candidate_docs = [
            build_chunk_reranker_document(
                doc_id=d,
                search_id=c.get("chunk_subject_search_id"),
                documents=documents,
                search_raw_contents=chunk_search_raw_contents,
                doc_subjects=chunk_doc_subjects,
            )
            for c, d in zip(candidates, candidate_doc_ids)
        ]
        blank_by_biencoder = float(item.get("dense_rank1_score", 0.0)) <= DAILY_CHAT_BIENCODER_THRESHOLD
        rescue_profile = item.get("rescue_profile", {}) or {}
        scope_prediction = item.get("scope_prediction", {}) or {}
        anchor_terms = rescue_profile.get("anchor_terms", []) or []
        predicted_domains = _parse_predicted_domains(scope_prediction)

        rerank_scores = reranker.rerank_documents(query_text, candidate_docs, RERANK_BATCH_SIZE)
        pairs = []
        candidate_meta_by_doc: Dict[str, Dict[str, Any]] = {}
        for cand, score in zip(candidates, rerank_scores):
            doc_id = cand["item_id"]
            candidate_meta_by_doc[doc_id] = cand
            pairs.append({
                "eval_id": eval_id,
                "query": query_text,
                "doc_id": doc_id,
                "biencoder_rank": cand["rank"],
                "biencoder_score": cand["cosine_similarity"],
                "reranker_score": float(score),
                "snowflake_rank": cand.get("snowflake_rank"),
                "snowflake_score": cand.get("snowflake_score"),
                "anchor_overlap": cand.get("anchor_overlap"),
                "domain": cand.get("domain"),
                "src": cand.get("src"),
                "source": cand.get("source"),
            })
        pairs = sorted(pairs, key=lambda x: x["reranker_score"], reverse=True)

        qwen_top_pairs = [] if blank_by_biencoder else pairs[:FINAL_TOPK]
        qwen_topk = [p["doc_id"] for p in qwen_top_pairs]
        final_topk = list(qwen_topk)
        replace_applied = False
        replace_reason = "not_checked"

        qwen_top1 = qwen_topk[0] if qwen_topk else None
        qwen_top2 = qwen_topk[1] if len(qwen_topk) > 1 else None
        qwen_top1_score = float(qwen_top_pairs[0]["reranker_score"]) if qwen_top_pairs else None
        qwen_top2_score = float(qwen_top_pairs[1]["reranker_score"]) if len(qwen_top_pairs) > 1 else None
        qwen_gap = (qwen_top1_score - qwen_top2_score) if (qwen_top1_score is not None and qwen_top2_score is not None) else None

        snowflake_candidates = [c for c in candidates if c.get("snowflake_rank") is not None]
        snowflake_candidates = sorted(snowflake_candidates, key=lambda c: int(c.get("snowflake_rank") or 10**9))
        snowflake_top1_cand = snowflake_candidates[0] if snowflake_candidates else None
        snowflake_topk = [c["item_id"] for c in snowflake_candidates[:FINAL_TOPK]]
        snowflake_top1 = snowflake_top1_cand["item_id"] if snowflake_top1_cand else None

        qwen_top1_cand = candidate_meta_by_doc.get(qwen_top1, {}) if qwen_top1 else {}
        qwen_anchor_overlap = 0
        snowflake_anchor_overlap = 0
        if qwen_top1:
            _, qwen_anchor_overlap = compute_anchor_overlap_bonus(anchor_terms, documents.get(qwen_top1, ""))
        if snowflake_top1:
            _, snowflake_anchor_overlap = compute_anchor_overlap_bonus(anchor_terms, documents.get(snowflake_top1, ""))

        low_score = bool(qwen_top1_score is not None and qwen_top1_score <= REPLACE_QWEN_TOP1_SCORE_MAX)
        low_gap = bool(qwen_gap is not None and qwen_gap <= REPLACE_QWEN_GAP_MAX)
        snowflake_better_anchor = bool(snowflake_anchor_overlap > qwen_anchor_overlap)
        snowflake_min_anchor_ok = bool(snowflake_anchor_overlap >= REPLACE_MIN_SNOWFLAKE_ANCHOR_OVERLAP)
        domain_mismatch = bool(snowflake_top1_cand and _is_obvious_domain_mismatch(snowflake_top1_cand, qwen_top1_cand, predicted_domains))
        safe_replace_block, safe_replace_query_hits, replace_anchor_margin = _should_block_safe_replace_after_chunk(
            query_text=query_text,
            qwen_top1_score=qwen_top1_score,
            low_score=low_score,
            low_gap=low_gap,
            qwen_anchor_overlap=int(qwen_anchor_overlap),
            snowflake_anchor_overlap=int(snowflake_anchor_overlap),
        )

        if blank_by_biencoder:
            replace_reason = "blocked_blank_by_biencoder"
        elif not USE_CONDITIONAL_SNOWFLAKE_REPLACE:
            replace_reason = "disabled"
        elif not qwen_topk:
            replace_reason = "blocked_empty_qwen_topk"
        elif not snowflake_top1:
            replace_reason = "blocked_empty_snowflake_topk"
        elif qwen_top1 == snowflake_top1:
            replace_reason = "blocked_same_top1"
        elif replace_applied_count >= MAX_REPLACE_APPLIED:
            replace_reason = "blocked_max_replace_applied"
        elif not (low_score or low_gap):
            replace_reason = "blocked_qwen_confident"
        elif safe_replace_block:
            replace_reason = "blocked_20_22_safe_high_qwen_score_protected_query_low_gap_small_anchor_margin"
        elif REPLACE_REQUIRE_SNOWFLAKE_BETTER_ANCHOR and not snowflake_better_anchor:
            replace_reason = "blocked_snowflake_anchor_not_better"
        elif not snowflake_min_anchor_ok:
            replace_reason = "blocked_snowflake_anchor_too_low"
        elif domain_mismatch:
            replace_reason = "blocked_domain_mismatch"
        else:
            final_topk = _unique_topk([snowflake_top1] + qwen_topk, FINAL_TOPK)
            replace_applied = final_topk != qwen_topk
            replace_reason = "applied_low_qwen_confidence_and_better_snowflake_anchor" if replace_applied else "not_changed_after_dedup"
            if replace_applied:
                replace_applied_count += 1

        before_directness_topk = list(final_topk)
        final_topk, directness_rescue_applied, directness_rescue_reason, directness_rescue_info, directness_rescue_applied_count = _apply_residual_directness_rescue(
            query_text=query_text,
            final_topk=final_topk,
            pair_by_doc={p["doc_id"]: p for p in pairs},
            candidate_meta_by_doc=candidate_meta_by_doc,
            documents=documents,
            anchor_terms=anchor_terms,
            rescue_applied_count=directness_rescue_applied_count,
        )

        directness_rows.append({
            "eval_id": eval_id,
            "query": query_text,
            "before_directness_topk": _json_list(before_directness_topk),
            "after_directness_topk": _json_list(final_topk),
            "before_directness_top1": before_directness_topk[0] if before_directness_topk else "",
            "after_directness_top1": final_topk[0] if final_topk else "",
            "directness_rescue_applied": bool(directness_rescue_applied),
            "directness_rescue_reason": directness_rescue_reason,
            "directness_rescue_query_keyword_hits": _json_list(directness_rescue_info.get("directness_rescue_query_keyword_hits", [])),
            "directness_rescue_candidate": directness_rescue_info.get("directness_rescue_candidate", ""),
            "directness_rescue_gap": directness_rescue_info.get("directness_rescue_gap", None),
            "directness_rescue_top1_chunk_rank": directness_rescue_info.get("directness_rescue_top1_chunk_rank", None),
            "directness_rescue_candidate_chunk_rank": directness_rescue_info.get("directness_rescue_candidate_chunk_rank", None),
            "directness_rescue_top1_anchor_overlap": directness_rescue_info.get("directness_rescue_top1_anchor_overlap", None),
            "directness_rescue_candidate_anchor_overlap": directness_rescue_info.get("directness_rescue_candidate_anchor_overlap", None),
        })

        references = []
        pair_by_doc = {p["doc_id"]: p for p in pairs}
        for doc_id in final_topk:
            p = pair_by_doc.get(doc_id)
            cand = candidate_meta_by_doc.get(doc_id, {})
            references.append(_make_reference(
                doc_id=doc_id,
                documents=documents,
                score=p.get("reranker_score") if p else None,
                biencoder_score=p.get("biencoder_score") if p else cand.get("cosine_similarity"),
                biencoder_rank=p.get("biencoder_rank") if p else cand.get("rank"),
            ))

        submission_results.append({"eval_id": eval_id, "standalone_query": query_text, "topk": final_topk, "answer": "", "references": references})

        conditional_rows.append({
            "eval_id": eval_id,
            "query": query_text,
            "qwen_topk": _json_list(qwen_topk),
            "snowflake_topk": _json_list(snowflake_topk),
            "final_topk": _json_list(final_topk),
            "qwen_top1": qwen_top1 or "",
            "snowflake_top1": snowflake_top1 or "",
            "final_top1": final_topk[0] if final_topk else "",
            "qwen_top1_score": qwen_top1_score,
            "qwen_top2_score": qwen_top2_score,
            "qwen_top1_top2_gap": qwen_gap,
            "qwen_anchor_overlap": int(qwen_anchor_overlap),
            "snowflake_anchor_overlap": int(snowflake_anchor_overlap),
            "replace_applied": bool(replace_applied),
            "replace_reason": replace_reason,
            "top1_changed": (qwen_top1 or "") != (final_topk[0] if final_topk else ""),
            "topk_changed": qwen_topk != final_topk,
            "blank_by_biencoder": bool(blank_by_biencoder),
            "low_score_condition": bool(low_score),
            "low_gap_condition": bool(low_gap),
            "snowflake_better_anchor": bool(snowflake_better_anchor),
            "domain_mismatch_block": bool(domain_mismatch),
            "safe_replace_after_chunk_block": bool(safe_replace_block),
            "safe_replace_query_keyword_hits": _json_list(safe_replace_query_hits),
            "replace_anchor_margin": int(replace_anchor_margin),
            "directness_rescue_applied": bool(directness_rescue_applied),
            "directness_rescue_reason": directness_rescue_reason,
            "directness_rescue_query_keyword_hits": _json_list(directness_rescue_info.get("directness_rescue_query_keyword_hits", [])),
            "directness_rescue_candidate": directness_rescue_info.get("directness_rescue_candidate", ""),
            "directness_rescue_gap": directness_rescue_info.get("directness_rescue_gap", None),
            "anchor_terms": _json_list(anchor_terms),
            "predicted_domains": _json_list(predicted_domains),
            "qwen_top1_domain": qwen_top1_cand.get("domain", "") if qwen_top1_cand else "",
            "snowflake_top1_domain": snowflake_top1_cand.get("domain", "") if snowflake_top1_cand else "",
            "qwen_top1_src": qwen_top1_cand.get("src", "") if qwen_top1_cand else "",
            "snowflake_top1_src": snowflake_top1_cand.get("src", "") if snowflake_top1_cand else "",
        })

        for rank, p in enumerate(pairs, 1):
            score_rows.append({**p, "reranker_rank": rank})
        for rank, p in enumerate(pairs[:RERANKER_VOTING_N], 1):
            voting_rows.append({
                "eval_id": eval_id,
                "item_id": p["doc_id"],
                "rank": rank,
                "cosine_similarity": float(p["reranker_score"]),
                "biencoder_rank": int(p["biencoder_rank"]),
                "biencoder_score": float(p["biencoder_score"]),
            })

    conditional_df = pd.DataFrame(conditional_rows)
    conditional_df.to_csv(CONDITIONAL_REPLACE_COMPARE_PATH, index=False, encoding="utf-8-sig")

    directness_df = pd.DataFrame(directness_rows)
    directness_df.to_csv(DIRECTNESS_RESCUE_COMPARE_PATH, index=False, encoding="utf-8-sig")
    directness_summary = {
        "experiment_name": "20_23_residual_directness_rescue",
        "num_rows": int(len(directness_df)),
        "num_directness_rescue_applied": int(directness_df["directness_rescue_applied"].fillna(False).astype(bool).sum()) if not directness_df.empty else 0,
        "directness_rescued_eval_ids": directness_df.loc[directness_df["directness_rescue_applied"].fillna(False).astype(bool), "eval_id"].tolist() if not directness_df.empty else [],
        "settings": {
            "use_residual_directness_rescue": USE_RESIDUAL_DIRECTNESS_RESCUE,
            "directness_rescue_query_keywords": DIRECTNESS_RESCUE_QUERY_KEYWORDS,
            "directness_rescue_max_gap": DIRECTNESS_RESCUE_MAX_GAP,
            "directness_rescue_max_candidate_chunk_rank": DIRECTNESS_RESCUE_MAX_CANDIDATE_CHUNK_RANK,
            "directness_rescue_require_better_chunk_rank": DIRECTNESS_RESCUE_REQUIRE_BETTER_CHUNK_RANK,
            "directness_rescue_require_anchor_not_worse": DIRECTNESS_RESCUE_REQUIRE_ANCHOR_NOT_WORSE,
            "directness_rescue_max_applied": DIRECTNESS_RESCUE_MAX_APPLIED,
        },
        "output_paths": {
            "residual_directness_rescue_compare": str(DIRECTNESS_RESCUE_COMPARE_PATH),
            "residual_directness_rescue_summary": str(DIRECTNESS_RESCUE_SUMMARY_PATH),
        },
    }
    save_json(DIRECTNESS_RESCUE_SUMMARY_PATH, directness_summary)

    hardcase_ids = [14, 16, 62, 206, 208, 221, 231, 237, 246, 268, 270, 309]
    hard_df = conditional_df[conditional_df["eval_id"].isin(hardcase_ids)].copy() if not conditional_df.empty else pd.DataFrame()
    hard_df.to_csv(HARDCASE_CONDITIONAL_CHECK_PATH, index=False, encoding="utf-8-sig")

    conditional_summary = {
        "experiment_name": "20_23_residual_directness_rescue",
        "num_rows": int(len(conditional_df)),
        "num_blank": int(conditional_df["blank_by_biencoder"].fillna(False).astype(bool).sum()) if not conditional_df.empty else 0,
        "num_replace_applied": int(conditional_df["replace_applied"].fillna(False).astype(bool).sum()) if not conditional_df.empty else 0,
        "replaced_eval_ids": conditional_df.loc[conditional_df["replace_applied"].fillna(False).astype(bool), "eval_id"].tolist() if not conditional_df.empty else [],
        "settings": {
            "use_conditional_snowflake_replace": USE_CONDITIONAL_SNOWFLAKE_REPLACE,
            "replace_qwen_top1_score_max": REPLACE_QWEN_TOP1_SCORE_MAX,
            "replace_qwen_gap_max": REPLACE_QWEN_GAP_MAX,
            "replace_min_snowflake_anchor_overlap": REPLACE_MIN_SNOWFLAKE_ANCHOR_OVERLAP,
            "replace_require_snowflake_better_anchor": REPLACE_REQUIRE_SNOWFLAKE_BETTER_ANCHOR,
            "replace_block_obvious_domain_mismatch": REPLACE_BLOCK_OBVIOUS_DOMAIN_MISMATCH,
            "max_replace_applied": MAX_REPLACE_APPLIED,
            "use_safe_replace_after_chunk_guard": USE_SAFE_REPLACE_AFTER_CHUNK_GUARD,
            "safe_replace_qwen_top1_score_min": SAFE_REPLACE_QWEN_TOP1_SCORE_MIN,
            "safe_replace_anchor_margin_min": SAFE_REPLACE_ANCHOR_MARGIN_MIN,
            "safe_replace_protected_query_keywords": SAFE_REPLACE_PROTECTED_QUERY_KEYWORDS,
            "daily_chat_biencoder_threshold": DAILY_CHAT_BIENCODER_THRESHOLD,
            "use_residual_directness_rescue": USE_RESIDUAL_DIRECTNESS_RESCUE,
            "directness_rescue_query_keywords": DIRECTNESS_RESCUE_QUERY_KEYWORDS,
            "directness_rescue_max_gap": DIRECTNESS_RESCUE_MAX_GAP,
            "directness_rescue_max_candidate_chunk_rank": DIRECTNESS_RESCUE_MAX_CANDIDATE_CHUNK_RANK,
            "directness_rescue_max_applied": DIRECTNESS_RESCUE_MAX_APPLIED,
        },
        "output_paths": {
            "conditional_replace_compare": str(CONDITIONAL_REPLACE_COMPARE_PATH),
            "hardcase_conditional_check": str(HARDCASE_CONDITIONAL_CHECK_PATH),
            "conditional_replace_summary": str(CONDITIONAL_REPLACE_SUMMARY_PATH),
        },
    }
    save_json(CONDITIONAL_REPLACE_SUMMARY_PATH, conditional_summary)

    pd.DataFrame(score_rows).to_csv(RERANKER_SCORES_PATH, index=False, encoding="utf-8-sig")
    write_jsonl(RERANKER_VOTING_PATH, voting_rows)
    write_jsonl(RERANKER_SUBMISSION_PATH, submission_results)
    write_jsonl(OUTPUT_PATH, submission_results)
    del reranker
    cleanup_memory()
    return submission_results

def append_blank_rows(submission_results: List[Dict[str, Any]], blank_queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not blank_queries:
        return submission_results
    blank_results = []
    for q in blank_queries:
        blank_results.append({"eval_id": q["eval_id"], "standalone_query": extract_query_text(q["msg"]), "topk": [], "answer": "", "references": []})
    return submission_results + blank_results

# ============================================================
# 6. Analysis artifacts
# ============================================================

def build_scope_boost_artifacts(submission_results: List[Dict[str, Any]], scope_prediction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    base_path = PROJECT_DIR / "20_03" / "results" / "candidate_reranker_submission.jsonl"
    eval_rows = load_eval_queries(EVAL_PATH)
    eval_query_map = {x["eval_id"]: extract_query_text(x["msg"]) for x in eval_rows}
    current_map = {x["eval_id"]: x for x in submission_results}
    scope_map = {x["eval_id"]: x for x in scope_prediction_rows}
    compare_rows: List[Dict[str, Any]] = []

    if base_path.exists():
        base_rows = load_jsonl(base_path)
        for base in base_rows:
            eval_id = base["eval_id"]
            cur = current_map.get(eval_id, {"topk": []})
            pred = scope_map.get(eval_id, {})
            topk_base = base.get("topk", [])
            topk_cur = cur.get("topk", [])
            compare_rows.append({
                "eval_id": eval_id,
                "query": eval_query_map.get(eval_id, ""),
                "topk_20_03": json.dumps(topk_base, ensure_ascii=False),
                "topk_20_23": json.dumps(topk_cur, ensure_ascii=False),
                "top1_20_03": topk_base[0] if topk_base else "",
                "top1_20_23": topk_cur[0] if topk_cur else "",
                "topk_changed": topk_base != topk_cur,
                "top1_changed": (topk_base[0] if topk_base else "") != (topk_cur[0] if topk_cur else ""),
                "scope_boost_applied": False,
                "rescue_applied": bool(pred.get("rescue_applied", False)),
                "rescue_anchor_terms": pred.get("rescue_anchor_terms", "[]"),
                "rescue_matched_types": pred.get("rescue_matched_types", "[]"),
                "predicted_domains": pred.get("predicted_domains", "[]"),
                "matched_rules": pred.get("matched_rules", "[]"),
                "is_blank_20_03": len(topk_base) == 0,
                "is_blank_20_23": len(topk_cur) == 0,
            })
    else:
        print(f"[WARN] 20_03 baseline submission missing, skip compare: {base_path}")
        for eval_id, cur in current_map.items():
            pred = scope_map.get(eval_id, {})
            topk_cur = cur.get("topk", [])
            compare_rows.append({
                "eval_id": eval_id,
                "query": eval_query_map.get(eval_id, ""),
                "topk_20_03": "[]",
                "topk_20_23": json.dumps(topk_cur, ensure_ascii=False),
                "top1_20_03": "",
                "top1_20_23": topk_cur[0] if topk_cur else "",
                "topk_changed": False,
                "top1_changed": False,
                "scope_boost_applied": False,
                "rescue_applied": bool(pred.get("rescue_applied", False)),
                "rescue_anchor_terms": pred.get("rescue_anchor_terms", "[]"),
                "rescue_matched_types": pred.get("rescue_matched_types", "[]"),
                "predicted_domains": pred.get("predicted_domains", "[]"),
                "matched_rules": pred.get("matched_rules", "[]"),
                "is_blank_20_03": None,
                "is_blank_20_23": len(topk_cur) == 0,
            })

    compare_df = pd.DataFrame(compare_rows).sort_values("eval_id") if compare_rows else pd.DataFrame()
    compare_df.to_csv(COMPARE_WITH_2003_PATH, index=False, encoding="utf-8-sig")

    hardcase_ids = [14, 16, 62, 206, 208, 220, 221, 231, 237, 246, 268, 270, 276, 283, 290, 295]
    conditional_df_for_hard = pd.read_csv(CONDITIONAL_REPLACE_COMPARE_PATH) if CONDITIONAL_REPLACE_COMPARE_PATH.exists() else pd.DataFrame()
    conditional_map = {}
    if not conditional_df_for_hard.empty and "eval_id" in conditional_df_for_hard.columns:
        conditional_map = {row["eval_id"]: row.to_dict() for _, row in conditional_df_for_hard.iterrows()}
    rescue_audit_df = pd.read_csv(RESCUE_CANDIDATE_AUDIT_PATH) if RESCUE_CANDIDATE_AUDIT_PATH.exists() else pd.DataFrame()
    top1_meta: Dict[Any, Dict[str, Any]] = {}
    if not rescue_audit_df.empty:
        for _, row in rescue_audit_df[rescue_audit_df["final_candidate_rank"] == 1].iterrows():
            top1_meta[row["eval_id"]] = row.to_dict()

    hard_rows = []
    for eval_id in hardcase_ids:
        if compare_df.empty:
            continue
        rows = compare_df[compare_df["eval_id"] == eval_id]
        if rows.empty:
            continue
        x = rows.iloc[0].to_dict()
        ctop1 = top1_meta.get(eval_id, {})
        cond = conditional_map.get(eval_id, {})
        hard_rows.append({
            "eval_id": eval_id,
            "query": x.get("query", ""),
            "qwen_topk": cond.get("qwen_topk", "[]"),
            "snowflake_topk": cond.get("snowflake_topk", "[]"),
            "final_topk": cond.get("final_topk", x.get("topk_20_23", "[]")),
            "qwen_top1": cond.get("qwen_top1", ""),
            "snowflake_top1": cond.get("snowflake_top1", ""),
            "final_top1": cond.get("final_top1", x.get("top1_20_23", "")),
            "qwen_top1_score": cond.get("qwen_top1_score", None),
            "qwen_top2_score": cond.get("qwen_top2_score", None),
            "qwen_top1_top2_gap": cond.get("qwen_top1_top2_gap", None),
            "qwen_anchor_overlap": cond.get("qwen_anchor_overlap", None),
            "snowflake_anchor_overlap": cond.get("snowflake_anchor_overlap", None),
            "replace_applied": cond.get("replace_applied", False),
            "replace_reason": cond.get("replace_reason", ""),
            "top1_changed": cond.get("top1_changed", x.get("top1_changed", False)),
            "topk_changed": cond.get("topk_changed", False),
            "topk_20_03": x.get("topk_20_03", "[]"),
            "topk_20_23": x.get("topk_20_23", "[]"),
            "top1_changed_vs_20_03": x.get("top1_changed", False),
            "top1_20_03": x.get("top1_20_03", ""),
            "top1_20_23": x.get("top1_20_23", ""),
            "predicted_domains": cond.get("predicted_domains", x.get("predicted_domains", "[]")),
            "anchor_terms": cond.get("anchor_terms", x.get("rescue_anchor_terms", "[]")),
            "matched_rules": x.get("matched_rules", "[]"),
            "new_top1_domain": ctop1.get("domain", ""),
            "new_top1_src": ctop1.get("src", ""),
            "note": "",
        })
    pd.DataFrame(hard_rows).to_csv(HARDCASE_SCOPE_CHECK_PATH, index=False, encoding="utf-8-sig")

    num_blank = int(sum(1 for x in submission_results if len(x.get("topk", [])) == 0))
    topk_changed = int(compare_df["topk_changed"].sum()) if (not compare_df.empty and "topk_changed" in compare_df) else 0
    top1_changed = int(compare_df["top1_changed"].sum()) if (not compare_df.empty and "top1_changed" in compare_df) else 0
    num_rescue_applied = int(sum(1 for x in scope_prediction_rows if bool(x.get("rescue_applied", False))))

    rescue_top100_added = 0
    snowflake_top100_rows = 0
    snowflake_only_top100_rows = 0
    chunk_subject_top100_rows = 0
    chunk_subject_only_top100_rows = 0
    if RESCUE_CANDIDATE_AUDIT_PATH.exists():
        try:
            rescue_df = pd.read_csv(RESCUE_CANDIDATE_AUDIT_PATH)
            if not rescue_df.empty and "added_by_rescue" in rescue_df.columns:
                rescue_top100_added = int(rescue_df["added_by_rescue"].fillna(False).astype(bool).sum())
            if not rescue_df.empty and "added_by_snowflake" in rescue_df.columns:
                snowflake_top100_rows = int(rescue_df["added_by_snowflake"].fillna(False).astype(bool).sum())
            if not rescue_df.empty and "snowflake_only" in rescue_df.columns:
                snowflake_only_top100_rows = int(rescue_df["snowflake_only"].fillna(False).astype(bool).sum())
            if not rescue_df.empty and "added_by_chunk_subject" in rescue_df.columns:
                chunk_subject_top100_rows = int(rescue_df["added_by_chunk_subject"].fillna(False).astype(bool).sum())
            if not rescue_df.empty and "chunk_subject_only" in rescue_df.columns:
                chunk_subject_only_top100_rows = int(rescue_df["chunk_subject_only"].fillna(False).astype(bool).sum())
        except Exception:
            rescue_top100_added = 0
            snowflake_top100_rows = 0
            snowflake_only_top100_rows = 0

    conditional_df = pd.read_csv(CONDITIONAL_REPLACE_COMPARE_PATH) if CONDITIONAL_REPLACE_COMPARE_PATH.exists() else pd.DataFrame()
    num_replace_applied = int(conditional_df["replace_applied"].fillna(False).astype(bool).sum()) if (not conditional_df.empty and "replace_applied" in conditional_df.columns) else 0
    replaced_eval_ids = conditional_df.loc[conditional_df["replace_applied"].fillna(False).astype(bool), "eval_id"].tolist() if (not conditional_df.empty and "replace_applied" in conditional_df.columns) else []

    summary = {
        "experiment_name": "20_23_residual_directness_rescue",
        "base_experiment": "20_22",
        "change_summary": "20_22 safe replace + conservative residual directness rescue within final top3",
        "use_scope_aware_boost": USE_SCOPE_AWARE_BOOST,
        "use_hard_filter": False,
        "use_soft_voting": False,
        "use_multi_query": False,
        "use_rule_rewrite": False,
        "use_openai_api": False,
        "use_snowflake_dense": USE_SNOWFLAKE_DENSE,
        "use_chunk_subject_branch": USE_CHUNK_SUBJECT_BRANCH,
        "chunk_branch_search_unit_topk": CHUNK_BRANCH_SEARCH_UNIT_TOPK,
        "chunk_branch_rrf_weight": CHUNK_BRANCH_RRF_WEIGHT,
        "chunk_sent_window": CHUNK_SENT_WINDOW,
        "chunk_sent_overlap": CHUNK_SENT_OVERLAP,
        "use_conditional_snowflake_replace": USE_CONDITIONAL_SNOWFLAKE_REPLACE,
        "snowflake_model": SNOWFLAKE_MODEL_NAME,
        "snowflake_topk": SNOWFLAKE_TOPK,
        "snowflake_rrf_weight": SNOWFLAKE_RRF_WEIGHT,
        "replace_qwen_top1_score_max": REPLACE_QWEN_TOP1_SCORE_MAX,
        "replace_qwen_gap_max": REPLACE_QWEN_GAP_MAX,
        "replace_min_snowflake_anchor_overlap": REPLACE_MIN_SNOWFLAKE_ANCHOR_OVERLAP,
        "replace_require_snowflake_better_anchor": REPLACE_REQUIRE_SNOWFLAKE_BETTER_ANCHOR,
        "replace_block_obvious_domain_mismatch": REPLACE_BLOCK_OBVIOUS_DOMAIN_MISMATCH,
        "max_replace_applied": MAX_REPLACE_APPLIED,
        "use_safe_replace_after_chunk_guard": USE_SAFE_REPLACE_AFTER_CHUNK_GUARD,
        "safe_replace_qwen_top1_score_min": SAFE_REPLACE_QWEN_TOP1_SCORE_MIN,
        "safe_replace_anchor_margin_min": SAFE_REPLACE_ANCHOR_MARGIN_MIN,
        "safe_replace_protected_query_keywords": SAFE_REPLACE_PROTECTED_QUERY_KEYWORDS,
        "use_residual_directness_rescue": USE_RESIDUAL_DIRECTNESS_RESCUE,
        "directness_rescue_query_keywords": DIRECTNESS_RESCUE_QUERY_KEYWORDS,
        "directness_rescue_max_gap": DIRECTNESS_RESCUE_MAX_GAP,
        "directness_rescue_max_candidate_chunk_rank": DIRECTNESS_RESCUE_MAX_CANDIDATE_CHUNK_RANK,
        "directness_rescue_max_applied": DIRECTNESS_RESCUE_MAX_APPLIED,
        "use_selective_rescue_retrieval": USE_SELECTIVE_RESCUE_RETRIEVAL,
        "rescue_dense_topk": RESCUE_DENSE_TOPK,
        "rescue_bm25_topk": RESCUE_BM25_TOPK,
        "rescue_dense_rrf_weight": RESCUE_DENSE_RRF_WEIGHT,
        "rescue_bm25_rrf_weight": RESCUE_BM25_RRF_WEIGHT,
        "rescue_lexical_bonus": RESCUE_LEXICAL_BONUS,
        "rescue_domain_bonus": RESCUE_DOMAIN_BONUS,
        "num_rescue_applied": num_rescue_applied,
        "rescue_top100_added_rows": rescue_top100_added,
        "snowflake_top100_rows": snowflake_top100_rows,
        "snowflake_only_top100_rows": snowflake_only_top100_rows,
        "num_queries": len(submission_results),
        "num_blank_queries": num_blank,
        "num_replace_applied": num_replace_applied,
        "replaced_eval_ids": replaced_eval_ids,
        "topk_changed_vs_20_03": topk_changed,
        "top1_changed_vs_20_03": top1_changed,
        "output_paths": {
            "scope_prediction_by_query": str(SCOPE_PREDICTION_PATH),
            "snowflake_candidate_audit": str(RESCUE_CANDIDATE_AUDIT_PATH),
            "compare_with_20_03": str(COMPARE_WITH_2003_PATH),
            "hardcase_conditional_check": str(HARDCASE_CONDITIONAL_CHECK_PATH),
            "conditional_replace_compare": str(CONDITIONAL_REPLACE_COMPARE_PATH),
            "conditional_replace_summary": str(CONDITIONAL_REPLACE_SUMMARY_PATH),
            "residual_directness_rescue_compare": str(DIRECTNESS_RESCUE_COMPARE_PATH),
            "residual_directness_rescue_summary": str(DIRECTNESS_RESCUE_SUMMARY_PATH),
            "submission": str(OUTPUT_PATH),
        },
    }
    save_json(SCOPE_BOOST_SUMMARY_PATH, summary)
    return summary


def build_summary(start_time: float, num_docs: int, num_queries: int, submission_results: List[Dict[str, Any]], doc_cache_used: bool, query_cache_used: bool) -> Dict[str, Any]:
    topk_lens = [len(r.get("topk", [])) for r in submission_results]
    summary = {
        "experiment": "20_23_residual_directness_rescue",
        "base_experiment": "20_22",
        "change_summary": "20_22 safe replace + conservative residual directness rescue within final top3",
        "use_hybrid_retrieval": True,
        "dense_topk": DENSE_TOPK,
        "bm25_topk": BM25_TOPK,
        "hybrid_candidate_topk": CANDIDATE_TOPK,
        "rrf_k": RRF_K,
        "dense_rrf_weight": DENSE_RRF_WEIGHT,
        "bm25_rrf_weight": BM25_RRF_WEIGHT,
        "use_scope_aware_boost": USE_SCOPE_AWARE_BOOST,
        "use_hard_filter": False,
        "use_soft_voting": False,
        "use_multi_query": False,
        "use_openai_api": False,
        "use_snowflake_dense": USE_SNOWFLAKE_DENSE,
        "use_chunk_subject_branch": USE_CHUNK_SUBJECT_BRANCH,
        "chunk_branch_search_unit_topk": CHUNK_BRANCH_SEARCH_UNIT_TOPK,
        "chunk_branch_rrf_weight": CHUNK_BRANCH_RRF_WEIGHT,
        "chunk_sent_window": CHUNK_SENT_WINDOW,
        "chunk_sent_overlap": CHUNK_SENT_OVERLAP,
        "use_conditional_snowflake_replace": USE_CONDITIONAL_SNOWFLAKE_REPLACE,
        "snowflake_model": SNOWFLAKE_MODEL_NAME,
        "snowflake_topk": SNOWFLAKE_TOPK,
        "snowflake_rrf_weight": SNOWFLAKE_RRF_WEIGHT,
        "replace_qwen_top1_score_max": REPLACE_QWEN_TOP1_SCORE_MAX,
        "replace_qwen_gap_max": REPLACE_QWEN_GAP_MAX,
        "replace_min_snowflake_anchor_overlap": REPLACE_MIN_SNOWFLAKE_ANCHOR_OVERLAP,
        "replace_require_snowflake_better_anchor": REPLACE_REQUIRE_SNOWFLAKE_BETTER_ANCHOR,
        "replace_block_obvious_domain_mismatch": REPLACE_BLOCK_OBVIOUS_DOMAIN_MISMATCH,
        "max_replace_applied": MAX_REPLACE_APPLIED,
        "use_safe_replace_after_chunk_guard": USE_SAFE_REPLACE_AFTER_CHUNK_GUARD,
        "safe_replace_qwen_top1_score_min": SAFE_REPLACE_QWEN_TOP1_SCORE_MIN,
        "safe_replace_anchor_margin_min": SAFE_REPLACE_ANCHOR_MARGIN_MIN,
        "safe_replace_protected_query_keywords": SAFE_REPLACE_PROTECTED_QUERY_KEYWORDS,
        "use_residual_directness_rescue": USE_RESIDUAL_DIRECTNESS_RESCUE,
        "directness_rescue_query_keywords": DIRECTNESS_RESCUE_QUERY_KEYWORDS,
        "directness_rescue_max_gap": DIRECTNESS_RESCUE_MAX_GAP,
        "directness_rescue_max_candidate_chunk_rank": DIRECTNESS_RESCUE_MAX_CANDIDATE_CHUNK_RANK,
        "directness_rescue_max_applied": DIRECTNESS_RESCUE_MAX_APPLIED,
        "use_selective_rescue_retrieval": USE_SELECTIVE_RESCUE_RETRIEVAL,
        "rescue_dense_topk": RESCUE_DENSE_TOPK,
        "rescue_bm25_topk": RESCUE_BM25_TOPK,
        "rescue_dense_rrf_weight": RESCUE_DENSE_RRF_WEIGHT,
        "rescue_bm25_rrf_weight": RESCUE_BM25_RRF_WEIGHT,
        "rescue_lexical_bonus": RESCUE_LEXICAL_BONUS,
        "rescue_domain_bonus": RESCUE_DOMAIN_BONUS,
        "recompute_doc_embeddings": RECOMPUTE_DOC_EMBEDDINGS,
        "recompute_query_embeddings": RECOMPUTE_QUERY_EMBEDDINGS,
        "filter_zero_bm25": FILTER_ZERO_BM25,
        "daily_chat_biencoder_threshold": DAILY_CHAT_BIENCODER_THRESHOLD,
        "run_public_only": RUN_PUBLIC_ONLY,
        "public_n_rows": PUBLIC_N_ROWS,
        "num_documents": num_docs,
        "num_queries": num_queries,
        "num_submission_rows": len(submission_results),
        "rows_with_topk": sum(1 for x in topk_lens if x > 0),
        "avg_topk_len": float(np.mean(topk_lens)) if topk_lens else 0.0,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker_model": RERANKER_MODEL_NAME,
        "task_description": TASK_DESCRIPTION,
        "candidate_topk": CANDIDATE_TOPK,
        "final_topk": FINAL_TOPK,
        "embed_max_length": EMBED_MAX_LENGTH,
        "rerank_max_length": RERANK_MAX_LENGTH,
        "embed_batch_size": EMBED_BATCH_SIZE,
        "rerank_batch_size": RERANK_BATCH_SIZE,
        "use_flash_attention": USE_FLASH_ATTENTION,
        "doc_embedding_cache_used": doc_cache_used,
        "query_embedding_cache_used": query_cache_used,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "output_path": str(OUTPUT_PATH),
        "elapsed_sec": round(time.time() - start_time, 2),
    }
    save_json(SUMMARY_PATH, summary)
    return summary


def print_summary(summary: Dict[str, Any], boost_summary: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print("[20_23 실행 요약]")
    print("=" * 80)
    print(f"전체 row 수             : {summary['num_submission_rows']}")
    print(f"topk 있는 row 수        : {summary['rows_with_topk']}")
    print(f"평균 topk 수            : {summary['avg_topk_len']:.2f}")
    print(f"문서 수                 : {summary['num_documents']}")
    print(f"쿼리 수                 : {summary['num_queries']}")
    print(f"doc cache 사용 여부     : {summary['doc_embedding_cache_used']}")
    print(f"query cache 사용 여부   : {summary['query_embedding_cache_used']}")
    print(f"blank topk count        : {boost_summary['num_blank_queries']}")
    print(f"snowflake 사용 여부     : {boost_summary.get('use_snowflake_dense', False)}")
    print(f"snowflake topk/weight   : {boost_summary.get('snowflake_topk', 0)} / {boost_summary.get('snowflake_rrf_weight', 0)}")
    print(f"chunk branch 사용 여부   : {boost_summary.get('use_chunk_subject_branch', False)}")
    print(f"chunk top100 rows       : {boost_summary.get('chunk_subject_top100_rows', 0)}")
    print(f"chunk only rows         : {boost_summary.get('chunk_subject_only_top100_rows', 0)}")
    print(f"조건부 교체 적용 수      : {boost_summary.get('num_replace_applied', 0)}")
    print(f"교체 eval_id            : {boost_summary.get('replaced_eval_ids', [])}")
    print(f"rescue 적용 query       : {boost_summary.get('num_rescue_applied', 0)}")
    print(f"rescue top100 rows      : {boost_summary.get('rescue_top100_added_rows', 0)}")
    print(f"topk changed vs 20_03   : {boost_summary['topk_changed_vs_20_03']}")
    print(f"top1 changed vs 20_03   : {boost_summary['top1_changed_vs_20_03']}")
    print(f"output path             : {summary['output_path']}")
    print(f"elapsed sec             : {summary['elapsed_sec']}")
    print("=" * 80)

# ============================================================
# 7. Main
# ============================================================

def main() -> None:
    start_time = time.time()
    ensure_dirs()
    print_env()
    validate_no_mojibake()

    doc_ids, doc_contents, documents, doc_scope_map = load_documents(DOCUMENTS_PATH)
    chunk_search_ids: Optional[List[str]] = None
    chunk_search_contents: Optional[List[str]] = None
    chunk_search_to_docid: Optional[Dict[str, str]] = None
    chunk_search_raw_contents: Optional[Dict[str, str]] = None
    chunk_doc_subjects: Optional[Dict[str, str]] = None
    if USE_CHUNK_SUBJECT_BRANCH:
        (
            chunk_search_ids,
            chunk_search_contents,
            chunk_search_to_docid,
            chunk_search_raw_contents,
            chunk_doc_subjects,
        ) = build_chunk_subject_search_units(doc_ids, doc_contents, doc_scope_map)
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

    doc_embeddings, doc_cache_used = get_doc_embeddings(doc_contents)
    query_embeddings, query_cache_used = get_query_embeddings(query_texts)
    snowflake_doc_embeddings, snowflake_doc_cache_used = get_snowflake_doc_embeddings(doc_contents)
    snowflake_query_embeddings, snowflake_query_cache_used = get_snowflake_query_embeddings(query_texts)
    chunk_subject_doc_embeddings, chunk_subject_doc_cache_used = get_chunk_subject_doc_embeddings(chunk_search_contents or [])
    chunk_subject_query_embeddings, chunk_subject_query_cache_used = get_chunk_subject_query_embeddings(query_texts)
    bm25_index, bm25_use_rank_bm25 = build_bm25_index(doc_contents)

    print(f"doc_embeddings shape             : {doc_embeddings.shape}")
    print(f"query_embeddings shape           : {query_embeddings.shape}")
    similarities = QwenBiEncoder.compute_similarities(query_embeddings, doc_embeddings)
    print(f"qwen similarities shape          : {similarities.shape}")

    chunk_subject_similarities = None
    if USE_CHUNK_SUBJECT_BRANCH and chunk_subject_doc_embeddings is not None and chunk_subject_query_embeddings is not None:
        print(f"chunk_subject_doc_embeddings shape   : {chunk_subject_doc_embeddings.shape}")
        print(f"chunk_subject_query_embeddings shape : {chunk_subject_query_embeddings.shape}")
        chunk_subject_similarities = QwenBiEncoder.compute_similarities(chunk_subject_query_embeddings, chunk_subject_doc_embeddings)
        print(f"chunk subject similarities shape     : {chunk_subject_similarities.shape}")

    snowflake_similarities = None
    if USE_SNOWFLAKE_DENSE and snowflake_doc_embeddings is not None and snowflake_query_embeddings is not None:
        print(f"snowflake_doc_embeddings shape   : {snowflake_doc_embeddings.shape}")
        print(f"snowflake_query_embeddings shape : {snowflake_query_embeddings.shape}")
        snowflake_similarities = SnowflakeDenseEncoder.compute_similarities(snowflake_query_embeddings, snowflake_doc_embeddings)
        print(f"snowflake similarities shape     : {snowflake_similarities.shape}")

    candidate_results, scope_prediction_rows = build_biencoder_outputs(
        eval_ids=eval_ids,
        query_texts=query_texts,
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        doc_scope_map=doc_scope_map,
        similarities=similarities,
        snowflake_similarities=snowflake_similarities,
        chunk_subject_similarities=chunk_subject_similarities,
        chunk_search_ids=chunk_search_ids,
        chunk_search_to_docid=chunk_search_to_docid,
        bm25_index=bm25_index,
        bm25_use_rank_bm25=bm25_use_rank_bm25,
    )

    del doc_embeddings, query_embeddings, similarities
    if snowflake_doc_embeddings is not None:
        del snowflake_doc_embeddings
    if snowflake_query_embeddings is not None:
        del snowflake_query_embeddings
    if snowflake_similarities is not None:
        del snowflake_similarities
    if chunk_subject_doc_embeddings is not None:
        del chunk_subject_doc_embeddings
    if chunk_subject_query_embeddings is not None:
        del chunk_subject_query_embeddings
    if chunk_subject_similarities is not None:
        del chunk_subject_similarities
    cleanup_memory()

    submission_results = run_candidate_reranker(
        candidate_results,
        documents,
        chunk_search_raw_contents=chunk_search_raw_contents,
        chunk_doc_subjects=chunk_doc_subjects,
    )
    submission_results = append_blank_rows(submission_results, blank_queries)
    write_jsonl(OUTPUT_PATH, submission_results)
    write_jsonl(RERANKER_SUBMISSION_PATH, submission_results)
    print(f"[Final] 최종 제출 저장: {OUTPUT_PATH} ({len(submission_results):,}행)")
    print(f"[Final] 최종 제출 row 수 220개 여부: {len(submission_results) == 220}")

    summary = build_summary(start_time, len(doc_ids), len(queries), submission_results, doc_cache_used, query_cache_used)
    boost_summary = build_scope_boost_artifacts(submission_results, scope_prediction_rows)
    print_summary(summary, boost_summary)


if __name__ == "__main__":
    main()