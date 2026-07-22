#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Assignment-controlled inclusion-only literature screening labeling app.

Relative paths only:
  input:  ./screening_results_no_preprints_title_dedup.jsonl
  output: ./LabelResults/

Reviewer assignment:
  Admin: original records 1-50
  1:     original records 51-250
  2:     original records 251-450
  3:     original records 451-650
  4:     original records 651-850
  5:     original records 851-1050
  6:     original records 1051-1250
  7:     original records 1251-1450

Each inclusion criterion supports: yes / no / uncertain.

Decision rule requested:
  - if ANY inclusion criterion is uncertain -> uncertain
  - else if ANY inclusion criterion is no -> exclude
  - else -> include
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field


SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_relative_to_app(path_value: str | Path) -> Path:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        p = Path(p.name)
    return (SCRIPT_DIR / p).resolve()


INPUT_JSONL = resolve_relative_to_app(
    os.environ.get("AIPATIENT_REVIEW_INPUT_JSONL", "screening_results_no_preprints_title_dedup.jsonl")
)

OUTPUT_DIR = resolve_relative_to_app(os.environ.get("AIPATIENT_REVIEW_LABEL_OUTPUT_DIR", "LabelResults"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_JSONL = OUTPUT_DIR / "human_labels_inclusion_only.jsonl"
LABEL_LATEST_CSV = OUTPUT_DIR / "human_labels_inclusion_only_latest.csv"
LABEL_AUDIT_CSV = OUTPUT_DIR / "human_labels_inclusion_only_audit_all.csv"
ASSIGNMENT_CSV = OUTPUT_DIR / "reviewer_assignment_manifest.csv"

INDEX_HTML_PATH = SCRIPT_DIR / "index.html"
WRITE_LOCK = threading.RLock()

VALID_REVIEWER_IDS = ["Admin", "1", "2", "3", "4", "5", "6", "7"]

ASSIGNMENT_SLICES: Dict[str, Tuple[int, int]] = {
    "Admin": (0, 50),
    "1": (50, 250),
    "2": (250, 450),
    "3": (450, 650),
    "4": (650, 850),
    "5": (850, 1050),
    "6": (1050, 1250),
    "7": (1250, 1450),
}

INCLUSION_CRITERIA = {
    "I1": "Uses artificial intelligence, generative AI, or large language models to simulate, generate, or support patient interactions. (BERT or other NLP also counts as AI/NLP.)",
    "I2": "Involves simulated patients, virtual patients, standardized patients, synthetic patients, patient chatbots, patient avatars, or patient simulation systems.",
    "I3": "Addresses clinical, healthcare, biomedical, or health professions education tasks.",
    "I4": "Reports original empirical research, system development, evaluation, or implementation.",
    "I5": "Written in English.",
}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x)


def stable_hash(text: str, n: int = 18) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:n]


def safe_filename(text: Any, max_len: int = 80) -> str:
    s = safe_str(text)
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("._")
    return (s or "unknown_user")[:max_len]


def normalize_reviewer_id(reviewer_id: Any) -> str:
    s = safe_str(reviewer_id).strip()
    if s.lower() == "admin":
        return "Admin"
    return s


def validate_reviewer_id(reviewer_id: Any) -> str:
    reviewer_id = normalize_reviewer_id(reviewer_id)
    if reviewer_id not in VALID_REVIEWER_IDS:
        raise HTTPException(
            status_code=400,
            detail="Invalid reviewer ID. Use Admin or one of: 1, 2, 3, 4, 5, 6, 7.",
        )
    return reviewer_id


def normalize_inclusion_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    s = safe_str(value).strip().lower()
    if s in {"yes", "true", "1", "y"}:
        return "yes"
    if s in {"no", "false", "0", "n"}:
        return "no"
    if s in {"uncertain", "unclear", "maybe", "unsure", "u"}:
        return "uncertain"
    return "uncertain"


def compute_human_decision(inclusion: Dict[str, Any]) -> str:
    """
    User-requested priority:
      uncertain wins first; if any criterion is uncertain -> uncertain.
      otherwise, if any criterion is no -> exclude.
      otherwise include.
    """
    vals = {
        code: normalize_inclusion_value(inclusion.get(code, "uncertain"))
        for code in INCLUSION_CRITERIA
    }
    if any(v == "uncertain" for v in vals.values()):
        return "uncertain"
    if any(v == "no" for v in vals.values()):
        return "exclude"
    return "include"


def get_screening(record: Dict[str, Any]) -> Dict[str, Any]:
    scr = record.get("screening")
    return scr if isinstance(scr, dict) else {}


def get_assignment_range_label(reviewer_id: str) -> str:
    start, end = ASSIGNMENT_SLICES[reviewer_id]
    return f"{start + 1}-{end}"


def file_sig(path: Path) -> str:
    if not path.exists():
        return "missing"
    st = path.stat()
    return f"{st.st_mtime_ns}_{st.st_size}"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception as e:
                rows.append({
                    "record_id": f"BAD_JSONL_LINE_{line_no}",
                    "source": "parse_error",
                    "title": f"Malformed JSONL line {line_no}",
                    "summary": line[:1000],
                    "_parse_error": str(e),
                })
    return rows


_RECORD_CACHE: Dict[str, Any] = {"sig": "", "records": []}
_LABEL_CACHE: Dict[str, Any] = {"sig": "", "labels": []}


def load_records() -> List[Dict[str, Any]]:
    sig = file_sig(INPUT_JSONL)
    with WRITE_LOCK:
        if _RECORD_CACHE["sig"] == sig and _RECORD_CACHE["records"]:
            return list(_RECORD_CACHE["records"])
        rows = read_jsonl(INPUT_JSONL)
        _RECORD_CACHE["sig"] = sig
        _RECORD_CACHE["records"] = rows
        return list(rows)


def get_assigned_records(reviewer_id: str) -> List[Tuple[int, Dict[str, Any]]]:
    reviewer_id = validate_reviewer_id(reviewer_id)
    records = load_records()
    start, end = ASSIGNMENT_SLICES[reviewer_id]
    return [(i, records[i]) for i in range(start, min(end, len(records)))]


def load_labels_all() -> List[Dict[str, Any]]:
    sig = file_sig(LABEL_JSONL)
    with WRITE_LOCK:
        if _LABEL_CACHE["sig"] == sig:
            return list(_LABEL_CACHE["labels"])
        rows = read_jsonl(LABEL_JSONL)
        _LABEL_CACHE["sig"] = sig
        _LABEL_CACHE["labels"] = rows
        return list(rows)


def latest_labels_by_record_and_reviewer(reviewer_id: str = "") -> Dict[str, Dict[str, Any]]:
    reviewer_id = normalize_reviewer_id(reviewer_id)
    latest: Dict[str, Dict[str, Any]] = {}
    for row in load_labels_all():
        rid = safe_str(row.get("record_id"))
        rev = normalize_reviewer_id(row.get("reviewer_id"))
        if not rid:
            continue
        if reviewer_id and rev != reviewer_id:
            continue
        latest[rid] = row
    return latest


def flatten_record_for_frontend(
    record: Dict[str, Any],
    assigned_idx: int,
    original_idx: int,
    latest_label: Dict[str, Any] | None,
    reviewer_id: str,
) -> Dict[str, Any]:
    return {
        "assigned_idx": assigned_idx,
        "original_idx": original_idx,
        "original_row_number": original_idx + 1,
        "reviewer_id": reviewer_id,
        "record_id": safe_str(record.get("record_id")),
        "source": safe_str(record.get("source")),
        "title": safe_str(record.get("title")),
        "authors": safe_str(record.get("authors")),
        "published": safe_str(record.get("published")),
        "doi": safe_str(record.get("doi")),
        "link": safe_str(record.get("link")),
        "summary": safe_str(record.get("summary")),
        "latest_label": latest_label or {},
        "is_labeled": latest_label is not None,
    }


def write_jsonl_append(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def write_latest_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def flatten_label(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "label_id": row.get("label_id", ""),
        "record_idx": row.get("record_idx", ""),
        "assigned_idx": row.get("assigned_idx", ""),
        "assigned_row_number": row.get("assigned_row_number", ""),
        "assignment_range": row.get("assignment_range", ""),
        "record_id": row.get("record_id", ""),
        "reviewer_id": row.get("reviewer_id", ""),
        "labeled_at": row.get("labeled_at", ""),
        "labeled_at_unix": row.get("labeled_at_unix", ""),
        "source": row.get("source", ""),
        "title": row.get("title", ""),
        "authors": row.get("authors", ""),
        "published": row.get("published", ""),
        "doi": row.get("doi", ""),
        "link": row.get("link", ""),
        "human_decision": row.get("human_decision", ""),
        "human_notes": row.get("human_notes", ""),
    }

    inclusion = row.get("human_inclusion", {}) if isinstance(row.get("human_inclusion"), dict) else {}

    no_criteria = []
    uncertain_criteria = []
    yes_criteria = []

    for code in INCLUSION_CRITERIA:
        status = normalize_inclusion_value(inclusion.get(code, "uncertain"))
        out[f"{code}_human_status"] = status
        out[f"{code}_human_met"] = status == "yes"
        out[f"{code}_human_uncertain"] = status == "uncertain"
        if status == "yes":
            yes_criteria.append(code)
        elif status == "no":
            no_criteria.append(code)
        else:
            uncertain_criteria.append(code)

    out["human_yes_inclusion_criteria"] = ";".join(yes_criteria)
    out["human_failed_inclusion_criteria"] = ";".join(no_criteria)
    out["human_uncertain_inclusion_criteria"] = ";".join(uncertain_criteria)
    return out


def write_assignment_manifest() -> None:
    records = load_records()
    rows = []
    for reviewer_id in VALID_REVIEWER_IDS:
        start, end = ASSIGNMENT_SLICES[reviewer_id]
        available_end = min(end, len(records))
        rows.append({
            "reviewer_id": reviewer_id,
            "assigned_original_start_1based": start + 1,
            "assigned_original_end_1based": end,
            "n_expected": end - start,
            "n_available_in_input": max(0, available_end - start),
            "input_total_records": len(records),
        })
    pd.DataFrame(rows).to_csv(ASSIGNMENT_CSV, index=False)


def rebuild_label_csvs() -> None:
    labels = load_labels_all()

    audit_rows = [flatten_label(x) for x in labels]
    pd.DataFrame(audit_rows).to_csv(LABEL_AUDIT_CSV, index=False)

    latest: Dict[tuple, Dict[str, Any]] = {}
    for row in labels:
        key = (normalize_reviewer_id(row.get("reviewer_id")), safe_str(row.get("record_id")))
        if key[0] and key[1]:
            latest[key] = row

    latest_rows_raw = list(latest.values())
    latest_rows = [flatten_label(x) for x in latest_rows_raw]
    latest_df = pd.DataFrame(latest_rows)
    if not latest_df.empty:
        latest_df = latest_df.sort_values(["reviewer_id", "assigned_idx", "record_idx", "record_id"], ascending=[True, True, True, True])
    latest_df.to_csv(LABEL_LATEST_CSV, index=False)

    by_user: Dict[str, List[Dict[str, Any]]] = {}
    for row in latest_rows_raw:
        reviewer_id = normalize_reviewer_id(row.get("reviewer_id")) or "unknown_user"
        by_user.setdefault(reviewer_id, []).append(row)

    for reviewer_id, user_rows_raw in by_user.items():
        user_dir = OUTPUT_DIR / safe_filename(reviewer_id)
        user_dir.mkdir(parents=True, exist_ok=True)

        user_rows = [flatten_label(x) for x in user_rows_raw]
        user_df = pd.DataFrame(user_rows)
        if not user_df.empty:
            user_df = user_df.sort_values(["assigned_idx", "record_idx", "record_id"], ascending=[True, True, True])

        user_df.to_csv(user_dir / "human_labels_inclusion_only_latest.csv", index=False)
        write_latest_jsonl(user_dir / "human_labels_inclusion_only_latest.jsonl", user_rows_raw)

    write_assignment_manifest()


def save_label(payload: Dict[str, Any]) -> Dict[str, Any]:
    with WRITE_LOCK:
        write_jsonl_append(LABEL_JSONL, payload)
        _LABEL_CACHE["sig"] = ""
        _LABEL_CACHE["labels"] = []
        rebuild_label_csvs()

    reviewer_id = normalize_reviewer_id(payload.get("reviewer_id", "")) if isinstance(payload, dict) else ""
    user_dir = OUTPUT_DIR / safe_filename(reviewer_id or "unknown_user")

    return {
        "ok": True,
        "label_jsonl": str(LABEL_JSONL.relative_to(SCRIPT_DIR)),
        "latest_csv": str(LABEL_LATEST_CSV.relative_to(SCRIPT_DIR)),
        "audit_csv": str(LABEL_AUDIT_CSV.relative_to(SCRIPT_DIR)),
        "assignment_csv": str(ASSIGNMENT_CSV.relative_to(SCRIPT_DIR)),
        "user_latest_csv": str((user_dir / "human_labels_inclusion_only_latest.csv").relative_to(SCRIPT_DIR)),
        "user_latest_jsonl": str((user_dir / "human_labels_inclusion_only_latest.jsonl").relative_to(SCRIPT_DIR)),
    }


class LabelPayload(BaseModel):
    reviewer_id: str = Field(..., min_length=1)
    record_id: str = Field(..., min_length=1)
    human_inclusion: Dict[str, str]
    human_notes: str = ""


app = FastAPI(title="Assigned Inclusion-Only Literature Screening Labeling App")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if INDEX_HTML_PATH.exists():
        return HTMLResponse(INDEX_HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>index.html not found</h1>", status_code=500)


@app.get("/api/criteria")
def api_criteria() -> Dict[str, Any]:
    return {
        "inclusion": INCLUSION_CRITERIA,
        "decision_rule": (
            "Uncertain if any inclusion criterion is uncertain; "
            "otherwise exclude if any inclusion criterion is no; "
            "otherwise include."
        ),
    }


@app.get("/api/assignment/{reviewer_id}")
def api_assignment(reviewer_id: str) -> Dict[str, Any]:
    reviewer_id = validate_reviewer_id(reviewer_id)
    records = load_records()
    assigned = get_assigned_records(reviewer_id)
    labels = latest_labels_by_record_and_reviewer(reviewer_id)
    start, end = ASSIGNMENT_SLICES[reviewer_id]

    return {
        "ok": True,
        "reviewer_id": reviewer_id,
        "valid_reviewer_ids": VALID_REVIEWER_IDS,
        "input_total_records": len(records),
        "assigned_original_start_1based": start + 1,
        "assigned_original_end_1based": end,
        "assignment_range": get_assignment_range_label(reviewer_id),
        "n_assigned_available": len(assigned),
        "n_labeled": len(labels),
        "n_unlabeled": max(0, len(assigned) - len(labels)),
        "completion_pct": round(len(labels) / len(assigned) * 100, 2) if assigned else 0,
        "output_dir": str(OUTPUT_DIR.relative_to(SCRIPT_DIR)),
    }


@app.get("/api/health")
def health(reviewer_id: str = "") -> Dict[str, Any]:
    records = load_records()
    if reviewer_id:
        reviewer_id = validate_reviewer_id(reviewer_id)
        labels = latest_labels_by_record_and_reviewer(reviewer_id)
        n_assigned = len(get_assigned_records(reviewer_id))
    else:
        labels = {}
        n_assigned = 0

    return {
        "ok": True,
        "assignment_controlled": True,
        "valid_reviewer_ids": VALID_REVIEWER_IDS,
        "input_jsonl": str(INPUT_JSONL.relative_to(SCRIPT_DIR)),
        "input_exists": INPUT_JSONL.exists(),
        "input_total_records": len(records),
        "n_assigned": n_assigned,
        "n_labeled": len(labels),
        "output_dir": str(OUTPUT_DIR.relative_to(SCRIPT_DIR)),
        "label_jsonl": str(LABEL_JSONL.relative_to(SCRIPT_DIR)),
        "latest_csv": str(LABEL_LATEST_CSV.relative_to(SCRIPT_DIR)),
        "audit_csv": str(LABEL_AUDIT_CSV.relative_to(SCRIPT_DIR)),
        "assignment_csv": str(ASSIGNMENT_CSV.relative_to(SCRIPT_DIR)),
    }


@app.get("/api/records")
def api_records(reviewer_id: str, label_status: str = "all") -> Dict[str, Any]:
    reviewer_id = validate_reviewer_id(reviewer_id)
    assigned = get_assigned_records(reviewer_id)
    labels = latest_labels_by_record_and_reviewer(reviewer_id)

    label_status = safe_str(label_status).strip().lower()
    rows = []

    for assigned_idx, (original_idx, rec) in enumerate(assigned):
        rid = safe_str(rec.get("record_id"))
        latest = labels.get(rid)

        if label_status == "labeled" and latest is None:
            continue
        if label_status == "unlabeled" and latest is not None:
            continue

        rows.append({
            "assigned_idx": assigned_idx,
            "assigned_row_number": assigned_idx + 1,
            "record_idx": original_idx,
            "original_row_number": original_idx + 1,
            "record_id": rid,
            "source": safe_str(rec.get("source")),
            "published": safe_str(rec.get("published")),
            "title": safe_str(rec.get("title")),
            "is_labeled": latest is not None,
            "human_decision": safe_str((latest or {}).get("human_decision", "")),
        })

    return {
        "records": rows,
        "n": len(rows),
        "n_assigned_total": len(assigned),
        "n_labeled_total": len(labels),
        "reviewer_id": reviewer_id,
        "assignment_range": get_assignment_range_label(reviewer_id),
    }


@app.get("/api/record/{assigned_idx}")
def api_record(assigned_idx: int, reviewer_id: str) -> Dict[str, Any]:
    reviewer_id = validate_reviewer_id(reviewer_id)
    assigned = get_assigned_records(reviewer_id)
    if assigned_idx < 0 or assigned_idx >= len(assigned):
        raise HTTPException(
            status_code=404,
            detail=f"Assigned record index out of range for reviewer {reviewer_id}: {assigned_idx}",
        )

    original_idx, rec = assigned[assigned_idx]
    rid = safe_str(rec.get("record_id"))
    latest = latest_labels_by_record_and_reviewer(reviewer_id).get(rid)

    return flatten_record_for_frontend(
        record=rec,
        assigned_idx=assigned_idx,
        original_idx=original_idx,
        latest_label=latest,
        reviewer_id=reviewer_id,
    )


@app.post("/api/label")
def api_label(payload: LabelPayload) -> Dict[str, Any]:
    reviewer_id = validate_reviewer_id(payload.reviewer_id)
    assigned = get_assigned_records(reviewer_id)

    record = None
    original_idx = -1
    assigned_idx = -1

    for i, (orig_i, rec) in enumerate(assigned):
        if safe_str(rec.get("record_id")) == payload.record_id:
            record = rec
            original_idx = orig_i
            assigned_idx = i
            break

    if record is None:
        raise HTTPException(
            status_code=403,
            detail=f"Record {payload.record_id} is not assigned to reviewer {reviewer_id}.",
        )

    missing_i = [c for c in INCLUSION_CRITERIA if c not in payload.human_inclusion]
    if missing_i:
        raise HTTPException(status_code=400, detail=f"Missing inclusion criteria: {missing_i}")

    human_inclusion_normalized = {
        code: normalize_inclusion_value(payload.human_inclusion.get(code, "uncertain"))
        for code in INCLUSION_CRITERIA
    }

    human_decision = compute_human_decision(human_inclusion_normalized)
    label_id = stable_hash("|".join([reviewer_id, payload.record_id, now_iso(), str(time.time())]))
    scr = get_screening(record)

    row = {
        "label_id": label_id,
        "record_idx": original_idx,
        "assigned_idx": assigned_idx,
        "assigned_row_number": assigned_idx + 1,
        "assignment_range": get_assignment_range_label(reviewer_id),
        "record_id": payload.record_id,
        "reviewer_id": reviewer_id,
        "labeled_at": now_iso(),
        "labeled_at_unix": time.time(),

        "source": safe_str(record.get("source")),
        "title": safe_str(record.get("title")),
        "authors": safe_str(record.get("authors")),
        "published": safe_str(record.get("published")),
        "doi": safe_str(record.get("doi")),
        "link": safe_str(record.get("link")),
        "summary": safe_str(record.get("summary")),

        "human_inclusion": human_inclusion_normalized,
        "human_decision": human_decision,
        "human_notes": payload.human_notes,

        # Hidden comparison metadata for later QC only; not exposed in frontend.
        "ai_decision_hidden": safe_str(scr.get("decision", "")),
        "ai_confidence_hidden": safe_str(scr.get("confidence", "")),
    }

    saved = save_label(row)
    return {**saved, "label": row}


@app.get("/api/progress")
def api_progress(reviewer_id: str) -> Dict[str, Any]:
    reviewer_id = validate_reviewer_id(reviewer_id)
    assigned = get_assigned_records(reviewer_id)
    labels = latest_labels_by_record_and_reviewer(reviewer_id)

    n_total = len(assigned)
    n_labeled = len(labels)

    decision_counts: Dict[str, int] = {}
    for row in labels.values():
        dec = safe_str(row.get("human_decision"))
        decision_counts[dec] = decision_counts.get(dec, 0) + 1

    return {
        "reviewer_id": reviewer_id,
        "assignment_range": get_assignment_range_label(reviewer_id),
        "n_total": n_total,
        "n_labeled": n_labeled,
        "n_unlabeled": max(0, n_total - n_labeled),
        "completion_pct": round(n_labeled / n_total * 100, 2) if n_total else 0,
        "human_decision_counts": decision_counts,
        "outputs": {
            "jsonl": str(LABEL_JSONL.relative_to(SCRIPT_DIR)),
            "latest_csv": str(LABEL_LATEST_CSV.relative_to(SCRIPT_DIR)),
            "audit_csv": str(LABEL_AUDIT_CSV.relative_to(SCRIPT_DIR)),
            "assignment_csv": str(ASSIGNMENT_CSV.relative_to(SCRIPT_DIR)),
        },
    }


@app.post("/api/rebuild_csv")
def api_rebuild_csv() -> Dict[str, Any]:
    rebuild_label_csvs()
    return {
        "ok": True,
        "latest_csv": str(LABEL_LATEST_CSV.relative_to(SCRIPT_DIR)),
        "audit_csv": str(LABEL_AUDIT_CSV.relative_to(SCRIPT_DIR)),
        "assignment_csv": str(ASSIGNMENT_CSV.relative_to(SCRIPT_DIR)),
    }


@app.get("/download/latest_csv")
def download_latest_csv() -> FileResponse:
    if not LABEL_LATEST_CSV.exists():
        rebuild_label_csvs()
    return FileResponse(LABEL_LATEST_CSV, media_type="text/csv", filename="human_labels_inclusion_only_latest.csv")


@app.get("/download/audit_csv")
def download_audit_csv() -> FileResponse:
    if not LABEL_AUDIT_CSV.exists():
        rebuild_label_csvs()
    return FileResponse(LABEL_AUDIT_CSV, media_type="text/csv", filename="human_labels_inclusion_only_audit_all.csv")


@app.get("/download/jsonl")
def download_jsonl() -> FileResponse:
    if not LABEL_JSONL.exists():
        LABEL_JSONL.write_text("", encoding="utf-8")
    return FileResponse(LABEL_JSONL, media_type="application/jsonl", filename="human_labels_inclusion_only.jsonl")


@app.get("/download/assignment_csv")
def download_assignment_csv() -> FileResponse:
    if not ASSIGNMENT_CSV.exists():
        write_assignment_manifest()
    return FileResponse(ASSIGNMENT_CSV, media_type="text/csv", filename="reviewer_assignment_manifest.csv")
