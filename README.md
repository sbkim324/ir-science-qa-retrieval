# FirstChain | Scientific Knowledge Question Answering Competition

부트캠프 IR/RAG 경진대회 **Information Retrieval** 프로젝트의 최종 코드 저장소입니다.  
과학 상식 질의응답 상황에서 주어진 질문에 맞는 근거 문서 ID를 찾고, 검색이 필요 없는 일반 대화는 `topk=[]`로 처리하는 **IR/RAG retrieval** 문제를 다룹니다. 기존 README의 기본 소개와 폴더 설명 형식을 유지하면서, 현재 최종 실험 구조와 실제 검색/재정렬/제출 파이프라인 기준으로 내용을 정리했습니다.

---

## 1) 프로젝트 개요

### 목표
- 과학/상식 질문에 대해 정답 문서를 `topK` 안에 정확하게 검색
- 일반 대화 또는 검색이 필요 없는 질문은 `topk=[]`로 처리
- query 처리, 후보 생성, reranking, 후처리까지 이어지는 재현 가능한 검색 파이프라인 구성

### 대회 정보
- 태스크: **IR / RAG Reference Retrieval**
- 제출 대상: **eval_id별 topK 문서 ID**
- 공식 평가 지표: **MAP / MRR**
- 데이터 구성: `documents.jsonl`, `eval.jsonl`, `sample_submission.csv`

### 문제 특성
IR/RAG retrieval 문제는 단순히 답변을 생성하는 것보다 아래 요소의 영향을 크게 받습니다.

- 멀티턴 대화에서 생략된 주어, 대상, 의도
- 과학 질문과 일반 대화의 혼재
- 검색이 필요 없는 질문에 대한 `topk=[]` 처리
- 긴 문서에서 핵심 문장이 묻히는 문제
- Dense retrieval과 keyword retrieval의 장단점 차이
- 후보군 품질에 크게 의존하는 reranker 구조

따라서 본 프로젝트는 **query rewrite**, **blank threshold**, **hybrid retrieval**, **chunk search unit**, **Qwen reranker**, **voting / conditional replace 후처리**를 핵심 전략으로 사용합니다.

---

## 2) 핵심 구현 내용

### 2-1. 검색 전략
`run.py` 기준 주요 검색 구성은 다음과 같습니다.

- 멀티턴 대화를 standalone query로 변환
- 일반 대화 여부를 판단하여 `topk=[]` 처리
- Qwen embedding 기반 dense retrieval
- BM25 기반 keyword retrieval
- Snowflake dense retrieval 후보 결합
- chunk / subject search unit 기반 후보 확장
- RRF 또는 voting 기반 후보 통합
- Qwen3-Reranker-8B 기반 최종 재정렬
- 최종 top3 문서 ID 저장

### 2-2. 일반 대화 처리
검색이 필요 없는 일반 대화에 문서를 억지로 넣으면 오히려 점수가 떨어질 수 있습니다.  
이를 줄이기 위해 biencoder score 기반 threshold를 사용했습니다.

주요 기준:
- `DAILY_CHAT_BIENCODER_THRESHOLD = 0.38`
- `FULL_DOCUMENT_BIENCODER_THRESHOLD = 0.39`

즉, 검색기가 봐도 관련 문서 점수가 낮은 질문은 실제 검색 질문이 아닐 가능성이 높다고 보고 `topk=[]`로 처리했습니다.

### 2-3. 입력 개선
검색에 들어가는 query와 document 표현을 개선했습니다.

주요 요소:
- 멀티턴 대화 → standalone query 변환
- 생략된 주어, 대상, 의도 복원
- LLM 기반 topic / keyword 생성
- 검색 prefix로 keyword 활용
- document washing으로 문서 표현 정제
- subject prefix 추가
- 3문장 window, overlap 1 기반 chunk 생성

즉, 단순히 모델만 바꾸는 것이 아니라 **검색기가 이해하기 쉬운 Query / Document 표현으로 변환**하는 것이 특징입니다.

### 2-4. 후보 생성 및 재정렬
후보 문서를 넓게 확보한 뒤, reranker로 정밀하게 재정렬했습니다.

주요 후보군:
- Qwen Dense Retrieval
- BM25 Retrieval
- Snowflake Dense Retrieval
- Chunk Search Unit Retrieval

재정렬:
- `Qwen/Qwen3-Reranker-8B`
- Top 50~150 후보 재정렬
- 질문-문서 관련성 기준 최종 top3 선택

본 프로젝트는 다양한 후보군을 확보한 뒤, reranker를 통해 최종 Top-K를 정밀하게 재정렬하는 전략을 중심으로 구성되었습니다

### 2-5. 실험 및 후처리
대회 후반에는 강한 제출 파일들을 비교하면서 보수적인 후처리를 적용했습니다.

적용 방식:
- voting 기반 후보 조정
- conditional replace
- top1 lock
- consensus 기반 top1 변경
- known blank eval_id 강제 blank 처리
- 제출 파일 간 topK 차이 비교

---

## 3) 폴더 구조

```text
scientific-knowledge-question-answering-ir-1/
├─ .github/                                                # GitHub 이슈/PR 템플릿 등 협업 설정
│
├─ 0_02/                                                   # 초기 baseline 변형 실험
├─ 0_05/                                                   # Elasticsearch baseline 개선 실험
├─ 2_04/                                                   # 후속 검색 파이프라인 실험
├─ 3_06/                                                   # Elasticsearch 기반 추가 검색 실험
├─ 4_01/                                                   # Qwen embedding / reranker 기반 실험
├─ 5_21/                                                   # 일반 대화 topk=[] 처리 기준 실험
├─ 6_06/                                                   # 제출 파일 기반 앙상블 최고 성능 실험
├─ 7_03/                                                   # 최종 앙상블 / 후처리 실험
│
├─ 20_18/                                                  # Qwen Dense + BM25 + Snowflake 안정 베이스 실험
├─ 20_23/                                                  # 개인 최고 성능 기준 실험
│
├─ 40_09/                                                  # chunk/subject branch 실험
├─ 40_12/                                                  # 후보 다양화 실험
├─ 40_17/                                                  # 최종 후보 실험
│
├─ data/                                                   # 데이터 폴더
│
├─ .gitignore                                              # Git 제외 규칙
├─ README.md                                               # 프로젝트 설명 문서
└─ requirements.txt                                        # 실행 환경 패키지 목록
```

---

## 4) 데이터 구조

실행 전 `data/` 폴더는 아래처럼 준비되어야 합니다.

```
data/
├─ documents.jsonl
├─ eval.jsonl
└─ sample_submission.csv
```

- `documents.jsonl`: 검색 대상 문서 집합
- `eval.jsonl`: 평가 대상 대화 및 질문 데이터
- `sample_submission.csv`: 제출 포맷 예시

---

## 5) 설치 방법

### 권장 환경
- Python 3.10 이상
- CUDA 환경 사용 권장
- GPU 추론 기준 PyTorch 설치 권장
- 대형 embedding / reranker 모델 사용 시 충분한 VRAM 필요

### 패키지 설치
```bash
pip install -r requirements.txt
```

> 참고: `torch`는 CUDA/OS 환경에 따라 설치 방식이 달라질 수 있으므로, 필요 시 PyTorch 공식 설치 명령으로 먼저 설치한 뒤 나머지 패키지를 설치하는 방법도 사용할 수 있습니다.

---

## 6) 학습 방법

본 프로젝트는 별도 학습 데이터로 모델을 학습하는 방식보다, 사전학습 embedding model, 검색엔진, reranker, LLM API를 조합하여 reference 문서를 찾는 방식으로 진행했습니다.

`20_23` 폴더 기준 실행 예시입니다.

### 기본 실행
```bash
cd 20_23

python run.py
```

### 기본 주요 설정
확인 가능한 주요 설정:
- `Embedding model`: `Qwen/Qwen3-Embedding-8B`
- `Reranker model`: `Qwen/Qwen3-Reranker-8B`
- `DENSE_TOPK`: `50`
- `BM25_TOPK`: `50`
- `CANDIDATE_TOPK`: `100`
- `RRF_K`: `60`
- `DAILY_CHAT_BIENCODER_THRESHOLD`: `0.38`

### API 사용
```bash
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
export UPSTAGE_API_KEY="YOUR_UPSTAGE_API_KEY"
```

---

## 7) 추론 방법

### 단일 실험 추론
```bash
cd 20_23

python run.py
```

### 다른 실험 실행
```bash
cd 40_12

python run.py
```

### 제출 파일 확인
실행 후 실험 폴더 또는 `results/`, `submission/` 폴더에서 결과 파일을 확인합니다.

```bash
ls -al
ls -al results
ls -al ../submission
```

---

## 8) 산출물

### 실험 결과
실험 폴더 내부에 아래 파일들이 저장될 수 있습니다.

- `*.csv`
- `submission.csv`
- `run_summary.json`
- `results/*.csv`
- `cache/*`
- embedding cache
- query cache

### 제출 결과
- `eval_id`
- `standalone_query`
- `topk`
- `answer`
- `references`

---

## 10) 향후 개선 방향

- 단순 제출 파일 앙상블을 넘어, 여러 실험의 후보군을 통합한 뒤 reranker를 재실행하는 candidate pool ensemble 구조로 고도화한다.
- Qwen Dense, BM25, Snowflake, chunk/subject branch 등 서로 다른 검색기의 장점을 살려 retrieval recall을 높이는 방향으로 개선한다.
- 최종 top3 투표 방식은 일정 수준에서 한계가 있었으므로, top4~top100 후보까지 다시 평가하는 후보 확장 기반 reranking을 추가로 실험한다.
- 일반 대화는 기존처럼 topk=[] 처리 기준을 유지하되, 과학/상식 질문에서는 query 유형별로 더 직접적인 문서를 top1에 올리는 후처리를 강화한다.
- 문서 제목, subject, chunk 단위 정보를 더 적극적으로 활용하여 긴 문서 안의 핵심 근거가 검색 과정에서 묻히지 않도록 개선한다.
- ColBERT branch는 후보 다양성 확대에는 효과가 있었지만 최종 top3 개선은 제한적이었으므로, 단독 강화보다는 보조 feature 또는 selective rerank 용도로 활용한다.
- 팀 시트와 실험 로그를 기반으로 성능이 검증된 강한 버전 중심으로만 앙상블하고, 낮은 성능의 실험 결과가 노이즈로 섞이지 않도록 관리한다.
- 최종 제출 전에는 public/private blank row, eval_id 중복, doc_id 매칭, 파일 형식 등을 자동 검증하는 submission validator를 추가한다.

---

## 11) 한 줄 요약

이 프로젝트는 **과학 질의응답 RAG 대회에서 reference 문서 검색 성능 향상을 목표로, query 처리 + blank 판단 + hybrid retrieval + chunk 검색 + Qwen reranker + 후처리를 통합한 최종 코드**입니다.

---

[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/eN4SJI82)
