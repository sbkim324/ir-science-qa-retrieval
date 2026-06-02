"""
6_06 ensemble script

Purpose
- E1-style strong 40-series rank-voting ensemble for Fastcampus AI LAB 24 IR competition.
- This is NOT eval_id hardcoding.
- Base/reference is 20_23_full.
- Uses full 220-row submissions only.
- Models: 20_23 + 40_09 + corrected 40_12 + corrected 40_17.
- Applies weighted rank voting to all non-blank rows.
- Preserves daily-chat blank rows exactly.
- Outputs .csv extension with JSONL contents, matching previous submission style.

Output
- /mnt/data/6_06/6_06.csv
- analysis CSVs and README
"""

import os
import zipfile
import json
import ast
import struct
import zlib
import shutil
from collections import defaultdict, Counter
from copy import deepcopy

import pandas as pd

OUT = "/mnt/data/6_06"
os.makedirs(OUT, exist_ok=True)

PUBLIC_N = 110
BASE = "20_23"
ALL_MODELS = ["20_18", "20_19", "20_20", "20_21", "20_22", "20_23", "40_09", "40_12", "40_17"]
VOTE_MODELS = ["20_23", "40_09", "40_12", "40_17"]

# E1 strong 40-series rank voting weights.
# 20_23 remains the strongest prior, but 40-series consensus is allowed to move ranks naturally.
# No eval_id whitelist/blacklist is used.
WEIGHTS = {
    "20_23": 1.35,
    "40_09": 1.15,
    "40_12": 1.10,
    "40_17": 1.10,
}
RANK_POINTS = {0: 3.0, 1: 2.0, 2: 1.0}

ZIP_PATHS = {
    "20_18": "/mnt/data/20_18~20_20.zip",
    "20_19": "/mnt/data/20_18~20_20.zip",
    "20_20": "/mnt/data/20_18~20_20.zip",
    "20_21": "/mnt/data/20_21~20_22.zip",
    "20_22": "/mnt/data/20_21~20_22.zip",
    "20_23": "/mnt/data/20_23,40_17.zip",
    "40_09": "/mnt/data/40_09,12.zip",
}
ZIP_MEMBERS = {
    "20_18": "20_18_full/results/candidate_reranker_submission.jsonl",
    "20_19": "20_19_full/results/candidate_reranker_submission.jsonl",
    "20_20": "20_20_full/results/candidate_reranker_submission.jsonl",
    "20_21": "20_21_full/results/candidate_reranker_submission.jsonl",
    "20_22": "20_22_full/results/candidate_reranker_submission.jsonl",
    "20_23": "20_23_full/results/candidate_reranker_submission.jsonl",
    "40_09": "40_09_full/results/candidate_reranker_submission.jsonl",
}
DIRECT_FILES = {
    "40_12": "/mnt/data/40_12_full.csv",
    "40_17": "/mnt/data/40_17_full.csv",
}
EVAL_PATH = "/mnt/data/eval.jsonl"
DOC_PATH = "/mnt/data/documents.jsonl"


def parse_topk(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
        return [s]
    return [str(x) for x in list(value)]


def load_jsonl_bytes(raw_bytes):
    rows = []
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        obj["topk"] = parse_topk(obj.get("topk", []))
        rows.append(obj)
    return rows


def extract_member_local(zip_path, member):
    with open(zip_path, "rb") as f:
        data = f.read()
    pos = 0
    while pos < len(data) - 30:
        if data[pos:pos + 4] != b"PK\x03\x04":
            nxt = data.find(b"PK\x03\x04", pos + 1)
            if nxt < 0:
                break
            pos = nxt
        _, _, _, comp, _, _, _, csize, _, nlen, xlen = struct.unpack_from("<IHHHHHIIIHH", data, pos)
        name = data[pos + 30:pos + 30 + nlen].decode("utf-8", "replace")
        start = pos + 30 + nlen + xlen
        end = start + csize
        if name == member:
            raw = data[start:end]
            if comp == 0:
                return raw
            if comp == 8:
                return zlib.decompress(raw, -15)
            raise ValueError(f"Unsupported zip compression type: {comp}")
        pos = end
    raise FileNotFoundError(member)


def load_model(model_name):
    if model_name in DIRECT_FILES:
        with open(DIRECT_FILES[model_name], "rb") as f:
            return load_jsonl_bytes(f.read()), DIRECT_FILES[model_name]
    zip_path = ZIP_PATHS[model_name]
    member = ZIP_MEMBERS[model_name]
    try:
        with zipfile.ZipFile(zip_path) as zf:
            raw = zf.read(member)
    except zipfile.BadZipFile:
        raw = extract_member_local(zip_path, member)
    return load_jsonl_bytes(raw), f"{zip_path}::{member}"


def write_jsonl_csv_extension(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


all_rows = {}
sources = {}
for model in ALL_MODELS:
    rows, src = load_model(model)
    all_rows[model] = rows
    sources[model] = src

base_rows = all_rows[BASE]
base_order = [row["eval_id"] for row in base_rows]
base_pos = {eval_id: i for i, eval_id in enumerate(base_order)}
by_id = {model: {row["eval_id"]: row for row in rows} for model, rows in all_rows.items()}

eval_rows = load_jsonl(EVAL_PATH)
doc_rows = load_jsonl(DOC_PATH)

eval_map = {}
for row in eval_rows:
    eval_id = row.get("eval_id", row.get("id", row.get("qid")))
    if eval_id is not None:
        eval_map[eval_id] = row

doc_map = {}
for row in doc_rows:
    doc_id = str(row.get("doc_id", row.get("id", row.get("document_id", ""))))
    if doc_id:
        doc_map[doc_id] = row


def get_query(eval_id):
    eval_row = eval_map.get(eval_id, {})
    for key in ["query", "question", "standalone_query", "input", "conversation", "messages"]:
        if key in eval_row:
            return str(eval_row[key])[:1200]
    base_row = by_id[BASE].get(eval_id, {})
    return str(base_row.get("standalone_query", base_row.get("query", "")))[:1200]


def doc_preview(doc_id):
    row = doc_map.get(str(doc_id), {})
    if not row:
        return ""
    parts = []
    for key in ["title", "subject", "content", "text", "body", "document", "src", "answer"]:
        if key in row and row[key] is not None:
            parts.append(f"{key}: {row[key]}")
    if not parts:
        parts = [str(row)]
    return "\n".join(parts)[:1600]


def score_docs(eval_id):
    scores = defaultdict(float)
    support_top1 = Counter()
    support_top3 = Counter()
    detail = defaultdict(list)

    for model in VOTE_MODELS:
        topk = by_id[model].get(eval_id, {}).get("topk") or []
        if topk:
            support_top1[topk[0]] += 1
        for rank, doc_id in enumerate(topk[:3]):
            inc = WEIGHTS[model] * RANK_POINTS[rank]
            scores[doc_id] += inc
            support_top3[doc_id] += 1
            detail[doc_id].append(f"{model}:r{rank + 1}/+{inc:.2f}")
    return scores, support_top1, support_top3, detail


def stable_rank_vote_order(eval_id):
    base_topk = by_id[BASE][eval_id].get("topk") or []
    if not base_topk:
        return []

    scores, support_top1, support_top3, detail = score_docs(eval_id)
    base_rank = {doc_id: rank for rank, doc_id in enumerate(base_topk)}

    # E1: strong 40-series weighted rank voting, no eval_id whitelist/blacklist.
    # Tie priority: higher weighted score -> more top1 support -> more top3 support -> 20_23 rank -> doc_id.
    candidates = list(scores.keys())
    candidates.sort(key=lambda d: (-scores[d], -support_top1[d], -support_top3[d], base_rank.get(d, 99), d))

    output = []
    for doc_id in candidates:
        if doc_id not in output:
            output.append(doc_id)
        if len(output) == 3:
            break

    for doc_id in base_topk:
        if len(output) == 3:
            break
        if doc_id not in output:
            output.append(doc_id)
    return output[:3]


submission = deepcopy(base_rows)
changed_rows = []
for row in submission:
    eval_id = row["eval_id"]
    old_topk = by_id[BASE][eval_id].get("topk") or []
    new_topk = stable_rank_vote_order(eval_id)
    if not old_topk:
        new_topk = []
    row["topk"] = new_topk
    if old_topk != new_topk:
        split = "public" if base_pos[eval_id] < PUBLIC_N else "private"
        changed_rows.append({
            "eval_id": eval_id,
            "split": split,
            "query": by_id[BASE][eval_id].get("standalone_query", "") or get_query(eval_id),
            "old_20_23_topk": "|".join(old_topk),
            "new_6_06_topk": "|".join(new_topk),
            "top1_changed": (old_topk[0] if old_topk else None) != (new_topk[0] if new_topk else None),
        })

submission_path = os.path.join(OUT, "6_06.csv")
write_jsonl_csv_extension(submission, submission_path)

lens = [len(row.get("topk") or []) for row in submission]
submission_by_id = {row["eval_id"]: row for row in submission}
validation = {
    "variant": "6_06_E1_strong_40series_weighted_rank_vote_no_evalid_hardcoding",
    "row_count": len(submission),
    "topk_row_count": sum(x > 0 for x in lens),
    "blank_row_count": sum(x == 0 for x in lens),
    "public_topk_rows": sum(len(row.get("topk") or []) > 0 for row in submission[:PUBLIC_N]),
    "public_blank_rows": sum(len(row.get("topk") or []) == 0 for row in submission[:PUBLIC_N]),
    "private_topk_rows": sum(len(row.get("topk") or []) > 0 for row in submission[PUBLIC_N:]),
    "private_blank_rows": sum(len(row.get("topk") or []) == 0 for row in submission[PUBLIC_N:]),
    "bad_topk_length_rows": sum(x not in (0, 3) for x in lens),
    "duplicate_eval_id_count": len(submission) - len(set(row["eval_id"] for row in submission)),
    "eval57_blank": len(submission_by_id.get(57, {}).get("topk") or []) == 0,
    "eval103_blank": len(submission_by_id.get(103, {}).get("topk") or []) == 0,
}
pd.DataFrame([validation]).to_csv(os.path.join(OUT, "6_06_validation_summary.csv"), index=False, encoding="utf-8-sig")

changed_df = pd.DataFrame(changed_rows)
if changed_df.empty:
    changed_df = pd.DataFrame(columns=["eval_id", "split", "query", "old_20_23_topk", "new_6_06_topk", "top1_changed"])
changed_df.to_csv(os.path.join(OUT, "6_06_changed_rows.csv"), index=False, encoding="utf-8-sig")

summary_rows = []
for split in ["public", "private", "all"]:
    df = changed_df if split == "all" else changed_df[changed_df["split"] == split]
    summary_rows.append({
        "split": split,
        "topk_changed_count": len(df),
        "top1_changed_count": int(df["top1_changed"].sum()) if len(df) else 0,
        "top2_or_top3_only_changed_count": int((~df["top1_changed"]).sum()) if len(df) else 0,
        "changed_eval_ids": ",".join(map(str, df["eval_id"].tolist())) if len(df) else "",
    })
pd.DataFrame(summary_rows).to_csv(os.path.join(OUT, "6_06_change_summary.csv"), index=False, encoding="utf-8-sig")

changed_df[changed_df["top1_changed"]].to_csv(os.path.join(OUT, "6_06_top1_change_details.csv"), index=False, encoding="utf-8-sig")

vote_detail_rows = []
for _, rec in changed_df[changed_df["split"] == "public"].iterrows():
    eval_id = rec["eval_id"]
    scores, support_top1, support_top3, detail = score_docs(eval_id)
    old_topk = by_id[BASE][eval_id].get("topk") or []
    new_topk = submission_by_id[eval_id].get("topk") or []
    docs = list(dict.fromkeys(old_topk + new_topk))
    for model in VOTE_MODELS:
        docs += [d for d in (by_id[model].get(eval_id, {}).get("topk") or [])[:3] if d not in docs]
    docs_sorted = sorted(docs, key=lambda d: (-scores.get(d, 0.0), -support_top1[d], -support_top3[d], old_topk.index(d) if d in old_topk else 99, d))
    vote_detail_rows.append({
        "eval_id": eval_id,
        "query": rec.get("query", ""),
        "old_20_23_topk": "|".join(old_topk),
        "new_6_06_topk": "|".join(new_topk),
        "top1_changed": rec.get("top1_changed", False),
        **{f"{model}_topk": "|".join(by_id[model].get(eval_id, {}).get("topk") or []) for model in VOTE_MODELS},
        "vote_scores": " ; ".join([f"{d}:{scores.get(d, 0.0):.2f}/top1={support_top1[d]}/top3={support_top3[d]}" for d in docs_sorted]),
        "vote_details": " ; ".join([f"{d}=>{','.join(detail.get(d, []))}" for d in docs_sorted]),
    })
pd.DataFrame(vote_detail_rows).to_csv(os.path.join(OUT, "6_06_public_changed_vote_details.csv"), index=False, encoding="utf-8-sig")

manual_rows = []
for _, rec in changed_df[changed_df["split"] == "public"].iterrows():
    eval_id = rec["eval_id"]
    old_topk = by_id[BASE][eval_id].get("topk") or []
    new_topk = submission_by_id[eval_id].get("topk") or []
    docs = []
    for doc_id in list(dict.fromkeys(old_topk + new_topk)):
        docs.append({
            "doc_id": doc_id,
            "old_rank": old_topk.index(doc_id) + 1 if doc_id in old_topk else "",
            "new_rank": new_topk.index(doc_id) + 1 if doc_id in new_topk else "",
            "doc_preview": doc_preview(doc_id),
        })
    manual_rows.append({
        "eval_id": eval_id,
        "query_from_eval": get_query(eval_id),
        "standalone_query": rec.get("query", ""),
        "old_20_23_topk": "|".join(old_topk),
        "new_6_06_topk": "|".join(new_topk),
        "top1_changed": rec.get("top1_changed", False),
        "review_note": "6_06은 E1 강한 40계열 weighted rank voting. eval_id별 whitelist/blacklist 없이 모델 결과만으로 앙상블.",
        "doc_previews": json.dumps(docs, ensure_ascii=False),
    })
pd.DataFrame(manual_rows).to_csv(os.path.join(OUT, "6_06_public_manual_review_with_docs.csv"), index=False, encoding="utf-8-sig")

with open(os.path.join(OUT, "README_6_06.txt"), "w", encoding="utf-8") as f:
    f.write("""6_06: E1 strong 40-series weighted rank voting ensemble

Submission file:
- 6_06.csv
- Extension is .csv, but contents are JSONL lines, matching the previous submission style.

Base/reference:
- 20_23_full

Models used:
- 20_23, 40_09, corrected 40_12, corrected 40_17

Policy:
1. If 20_23 topk is blank, keep topk=[].
2. No eval_id whitelist or blacklist.
3. Weighted rank voting across all non-blank rows, with stronger influence from 40-series consensus than 6_05.
4. Tie priority: weighted score -> top1 support -> top3 support -> original 20_23 rank.
5. This is a more general/stable ensemble than 6_02/6_03/6_04.

Weights:
- 20_23: 1.35
- 40_09: 1.15
- 40_12: 1.10
- 40_17: 1.10

Rank points:
- rank1: 3
- rank2: 2
- rank3: 1

Risk:
- Higher than 6_05 because 20_21 stabilizer is removed and 40-series consensus has more influence.
- Less public-overfit than 6_02/6_04 because it does not manually select specific eval_id changes.

Recommended interpretation:
- If 6_06 improves public, weighted rank voting is genuinely useful and likely more private-stable.
- If 6_06 is equal/worse, keep 6_02 as current best and move to a different ensemble family.
""")

try:
    shutil.copyfile(__file__, os.path.join(OUT, "run_6_06_ensemble.py"))
except Exception:
    pass

zip_path = "/mnt/data/6_06_package.zip"
if os.path.exists(zip_path):
    os.remove(zip_path)
shutil.make_archive("/mnt/data/6_06_package", "zip", OUT)

print("Created", submission_path)
print("Created", zip_path)
print(pd.DataFrame([validation]).to_string(index=False))
print(pd.DataFrame(summary_rows).to_string(index=False))
