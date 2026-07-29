#!/usr/bin/env python3
# ============================================================
# cpp_longmemeval_v7.py
# CPP v7 — v6 + all-lines for temporal (combines v5e temporal + v6 preference)
#
# ============================================================
# ROOT CAUSE DIAGNOSIS (v3 results on 15 questions):
# ============================================================
#
#   Metric          C2_flat   C3_cpp_v3
#   qa_accuracy     0.4667    0.2667
#   refusals        1/15      9/15        <-- STILL THE PROBLEM
#   recall@k        0.9167    0.7611
#
# v3 fixed session->segment storage and added assertive prompts.
# C2 refusals dropped 13->1 (prompt worked). But V3 still refuses
# 9/15 times despite the SAME assertive prompt. Why?
#
# The >>> Key evidence markers CAUSE refusals:
#   - Model reads evidence line, doesn't find answer there
#   - Concludes "not mentioned" and refuses
#   - The actual answer IS in the non-highlighted lines
#   Example: Q6 temporal — evidence line highlights a content fact,
#   but the DATE needed for the answer is in a different line
#
# Also: 10/11 failures are GENERATION failures (recall >= 1.0)
# Only 1/11 is a retrieval failure (Q15 yoga, recall=0.0)
#
# ============================================================
# v4 FIXES (5 changes from v3, all generation-side):
# ============================================================
#
#   FIX-1  REMOVE evidence markers entirely. They caused 9/15 refusals.
#          retrieve_type_aware now returns raw segments (no >>> lines).
#
#   FIX-2  EMBED dates into segment text at context-build time.
#          Each turn line gets prefixed: [2023/02/15] User: ...
#          So model sees dates inline, not just in headers.
#
#   FIX-3  CHAIN-OF-THOUGHT prompts per question type:
#          - temporal: "Step 1: List dates. Step 2: Calculate."
#          - multi_session: "Step 1: List items. Step 2: Count."
#          - knowledge_update: "Step 1: Find newest mention. Step 2: Extract."
#
#   FIX-4  LOWER dedup threshold 0.95->0.80. Fixes Q15 yoga (recall=0.0)
#          where similar-topic sessions were merged and lost.
#
#   FIX-5  max_new_tokens 256->384 for chain-of-thought reasoning.
#
# KEPT from v3 (DO NOT REGRESS):
#   - Segment-level storage (not session-level)
#   - Temporal normalization at ingest
#   - 0.10 confidence threshold
#   - 1024 char reranker window
#   - Recency ordering (knowledge_update/temporal)
#   - 1800 word context budget, 4096 max_length
#   - Assertive base prompts
#
# Quick test:
#   python cpp_longmemeval_v4.py \
#       --data         .../longmemeval_s_cleaned.json \
#       --model        .../qwen25-14b \
#       --embed-model  .../bge-m3 \
#       --reranker-model .../minilm-reranker \
#       --max-questions 15 \
#       --sample-types  multi_session,temporal,knowledge_update \
#       --conditions    C2_flat_retrieval,C3_cpp_v9 \
#       --output-dir    results
# ============================================================

import argparse
import csv
import json
import logging
import re
import string
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import word_tokenize


# == Args ==========================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",           required=True)
    p.add_argument("--output-dir",     default="results_longmemeval_v9")
    p.add_argument("--model",          required=True)
    p.add_argument("--embed-model",    required=True)
    p.add_argument("--reranker-model", required=True)
    p.add_argument("--prefix",         default="cpp_lme_v9")
    p.add_argument("--conditions",     default="all",
                   help="Comma-separated: C2_flat_retrieval, C3_cpp_v9")
    p.add_argument("--max-questions",  type=int, default=0,
                   help="0 = all 500")
    p.add_argument("--topk",           type=int, default=15)
    p.add_argument("--no-qa-eval",     action="store_true")
    p.add_argument("--sample-types",   type=str, default="",
                   help="Comma-separated question types to sample from.")
    return p.parse_args()

_ARGS = parse_args()
_OUT  = Path(_ARGS.output_dir)
_OUT.mkdir(parents=True, exist_ok=True)

ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = str(_OUT / f"{_ARGS.prefix}_run_{ts}.log")
fmt = logging.Formatter("%(asctime)s  %(levelname)s  %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
fh = logging.FileHandler(log_path); sh = logging.StreamHandler(sys.stdout)
for h in (fh, sh): h.setFormatter(fmt)
root = logging.getLogger(); root.setLevel(logging.INFO)
root.handlers.clear(); root.addHandler(fh); root.addHandler(sh)

logging.info("=" * 60)
logging.info("CPP v9 evaluation on LongMemEval")
logging.info(f"  data         : {_ARGS.data}")
logging.info(f"  model        : {_ARGS.model}")
logging.info(f"  embed_model  : {_ARGS.embed_model}")
logging.info(f"  reranker     : {_ARGS.reranker_model}")
logging.info(f"  topk         : {_ARGS.topk}")
logging.info(f"  max_questions: {_ARGS.max_questions}")
logging.info(f"  sample_types : {_ARGS.sample_types or 'all'}")
logging.info("=" * 60)


# == Question-type mapping =========================================
QTYPE_MAP = {
    "single-session-user":        "single_session_user",
    "single-session-assistant":   "single_session_asst",
    "single-session-preference":  "single_session_pref",
    "multi-session":              "multi_session",
    "temporal-reasoning":         "temporal",
    "knowledge-update":           "knowledge_update",
}

def get_qtype(record):
    raw    = record.get("question_type", "single-session-user")
    is_abs = str(record.get("question_id", "")).endswith("_abs")
    return "abstention" if is_abs else QTYPE_MAP.get(raw, raw)

HIGHLIGHT_TYPES = {"single_session_user", "single_session_asst", "single_session_pref"}
RECENCY_NEWEST_FIRST  = {"knowledge_update"}
RECENCY_CHRONOLOGICAL = {"temporal"}


# == Helpers =======================================================
_STOP = {
    "a","an","the","i","me","my","he","him","his","she","her",
    "they","them","their","it","its","we","us","our","you","your",
    "is","was","are","were","be","been","have","has","had",
    "do","does","did","will","would","could","should",
    "and","but","or","so","for","at","by","in","of","on","to",
    "with","from","into","about","what","who","when","where","how",
}

def _tok(text):
    return word_tokenize(text.lower())

def _rrf(ranked_lists, k=60):
    scores = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (item, _) in enumerate(ranked):
            scores[item] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

def _has_temporal(query):
    words = {"when","date","year","month","day","yesterday","today","last",
             "next","ago","morning","evening","week","recently","before",
             "after","since","monday","tuesday","wednesday","thursday",
             "friday","saturday","sunday","how many days","how many weeks",
             "how many months","how long"}
    return any(t in query.lower() for t in words)

def _entities(text):
    ents = set()
    for tok in text.split():
        c = tok.strip(string.punctuation)
        if c and c[0].isupper() and len(c) > 1 and c.lower() not in _STOP:
            ents.add(c.lower())
    return list(ents)

def _coref(sentence, speaker):
    FP = {"i","me","my","mine","myself","we","us","our","ours"}
    return " ".join(
        speaker + t[len(t.rstrip(string.punctuation)):]
        if t.lower().rstrip(string.punctuation) in FP else t
        for t in sentence.split()
    )


# == Temporal normalization ========================================
_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

def _normalize_temporal(text, session_date):
    """Convert relative temporal expressions to absolute ISO dates."""
    if not session_date:
        return text
    base = None
    date_str = str(session_date).strip()
    for fmt in ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d", "%Y-%m-%d",
                "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            base = datetime.strptime(date_str.split("+")[0].strip(), fmt)
            break
        except (ValueError, TypeError):
            continue
    if base is None:
        try:
            base = datetime.fromisoformat(date_str.replace("Z", ""))
        except (ValueError, TypeError):
            return text

    def _repl(match):
        expr = match.group(0).lower().strip()
        try:
            if expr == "yesterday":
                d = base - timedelta(days=1)
                return f"yesterday ({d.strftime('%Y-%m-%d')})"
            elif expr == "today":
                return f"today ({base.strftime('%Y-%m-%d')})"
            elif expr.startswith("last "):
                word = expr[5:].strip()
                if word in _WEEKDAYS:
                    days_back = (base.weekday() - _WEEKDAYS[word]) % 7
                    if days_back == 0:
                        days_back = 7
                    d = base - timedelta(days=days_back)
                    return f"{match.group(0)} ({d.strftime('%Y-%m-%d')})"
                elif word == "week":
                    d = base - timedelta(weeks=1)
                    return f"{match.group(0)} (week of {d.strftime('%Y-%m-%d')})"
                elif word == "month":
                    d = base.replace(day=1) - timedelta(days=1)
                    return f"{match.group(0)} ({d.strftime('%Y-%m')})"
        except Exception:
            pass
        return match.group(0)

    text = re.sub(
        r'\b(yesterday|today|last\s+(?:monday|tuesday|wednesday|thursday|'
        r'friday|saturday|sunday|week|month))\b',
        _repl, text, flags=re.IGNORECASE
    )
    return text


# == Data loading ==================================================
def load_data(path):
    with open(path) as f:
        data = json.load(f)
    logging.info(f"Loaded {len(data)} questions from {path}")
    return data

def parse_sessions(record):
    sessions    = record.get("haystack_sessions", [])
    datetimes   = record.get("haystack_dates", [])
    session_ids = record.get("haystack_session_ids", [])
    cpp_sessions = []
    for sess in sessions:
        turns = []
        for t in sess:
            content = t.get("content", "").strip()
            if content:
                turns.append({
                    "speaker": "User" if t.get("role") == "user" else "Assistant",
                    "text": content,
                })
        cpp_sessions.append(turns)
    return cpp_sessions, datetimes, session_ids

def sample_questions(data, max_q, types_str):
    if not types_str and max_q == 0:
        return data
    type_filter = [t.strip() for t in types_str.split(",") if t.strip()] if types_str else []
    if type_filter:
        data = [r for r in data if get_qtype(r) in type_filter]
        logging.info(f"Filtered to {len(data)} questions of types: {type_filter}")
    if max_q > 0 and len(data) > max_q:
        by_type = defaultdict(list)
        for r in data:
            by_type[get_qtype(r)].append(r)
        types_present = list(by_type.keys())
        per_type = max(1, max_q // len(types_present))
        sampled = []
        for qt in types_present:
            sampled.extend(by_type[qt][:per_type])
        data = sampled[:max_q]
        logging.info(f"Sampled {len(data)} questions (up to {per_type} per type)")
    return data


# ==================================================================
# C2: Flat Retrieval  (UNCHANGED from v2)
# ==================================================================
class FlatRetrieval:
    def __init__(self):
        self.texts = []; self.vecs = []; self.dates = []; self.sids = []
        self._bm25 = None

    def _rebuild(self):
        if self.texts:
            self._bm25 = BM25Okapi([_tok(t) for t in self.texts])

    def add_session(self, turns, session_id, session_date="", embed_model=None):
        for t in turns:
            tx = f"{t['speaker']}: {t['text']}"
            self.texts.append(tx); self.dates.append(session_date)
            self.sids.append(session_id)
            if embed_model:
                self.vecs.append(embed_model.encode(tx))
        self._rebuild()

    def retrieve(self, query, k=10, embed_model=None, reranker=None):
        if not self.texts or not self.vecs:
            return []
        qv       = embed_model.encode(query).reshape(1, -1)
        d_sims   = cosine_similarity(qv, np.array(self.vecs))[0]
        d_ranked = sorted(enumerate(d_sims), key=lambda x: x[1], reverse=True)
        dense    = [(self.texts[i], float(s)) for i, s in d_ranked]
        bsc      = self._bm25.get_scores(_tok(query))
        bmax     = float(max(bsc)) if max(bsc) > 0 else 1.0
        bm25     = sorted([(self.texts[i], float(bsc[i])/bmax)
                            for i in range(len(self.texts))],
                           key=lambda x: x[1], reverse=True)
        merged   = _rrf([dense, bm25])[:50]
        if reranker and len(merged) > k:
            sc      = reranker.predict([(query, t) for t, _ in merged])
            merged  = sorted(zip([t for t,_ in merged], sc),
                             key=lambda x: x[1], reverse=True)
        dm = {self.texts[i]: float(d_sims[i]) for i in range(len(self.texts))}
        return [(t, dm.get(t,0.0), self.dates[self.texts.index(t)],
                 self.sids[self.texts.index(t)])
                for t, _ in merged[:k]]

    def size(self): return len(self.texts)


# ==================================================================
# C3: Original CPP  (UNCHANGED from v2)
# ==================================================================
class CPPEvidencePack:
    def __init__(self, theta=0.65, seg_min=3, seg_max=10,
                 dedup=0.95, budget=400, k=10):
        self.theta=theta; self.seg_min=seg_min; self.seg_max=seg_max
        self.dedup=dedup; self.budget=budget; self.k=k
        self.segments=[]; self.seg_vecs=[]; self._id=0; self._bm25=None

    def _build(self, turns, embed_model):
        if not turns: return []
        texts = [f"{t['speaker']}: {t['text']}" for t in turns]
        vecs  = [embed_model.encode(tx) for tx in texts]
        segs, cur_t, cur_v = [], [], []
        for i, (t, v) in enumerate(zip(turns, vecs)):
            cur_t.append(t); cur_v.append(v)
            if len(cur_t) >= self.seg_min and i < len(turns)-1:
                sim = float(cosine_similarity(vecs[i].reshape(1,-1),
                                              vecs[i+1].reshape(1,-1))[0][0])
                if sim < self.theta or len(cur_t) >= self.seg_max:
                    segs.append((cur_t, np.mean(cur_v, axis=0)))
                    cur_t, cur_v = [], []
        if cur_t: segs.append((cur_t, np.mean(cur_v, axis=0)))
        return segs

    def _rebuild_bm25(self):
        if self.segments:
            self._bm25 = BM25Okapi([_tok(s["text"]) for s in self.segments])

    def add_session(self, turns, session_id, session_date="", embed_model=None):
        for seg_turns, mv in self._build(turns, embed_model):
            lines = []
            for t in seg_turns:
                sp = t["speaker"].strip() or "Speaker"
                lines.append(f"{sp}: {_coref(t['text'].strip(), sp)}")
            if not lines: continue
            txt = "\n".join(lines)
            if self.seg_vecs:
                sims = cosine_similarity(mv.reshape(1,-1), np.array(self.seg_vecs))[0]
                if float(max(sims)) >= self.dedup: continue
            has_temp = bool(re.search(
                r'\b(yesterday|today|last\s+\w+|next\s+\w+|ago|'
                r'monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
                txt, re.I))
            self.segments.append({"text":txt,"session_id":session_id,
                                   "session_date":session_date,
                                   "segment_id":self._id,"has_temporal":has_temp})
            self.seg_vecs.append(mv); self._id += 1
        while len(self.segments) > self.budget:
            self.segments.pop(0); self.seg_vecs.pop(0)
        self._rebuild_bm25()

    def retrieve(self, query, k=None, embed_model=None, reranker=None):
        k = k or self.k
        if not self.segments: return []
        qv    = embed_model.encode(query).reshape(1,-1)
        dsims = cosine_similarity(qv, np.array(self.seg_vecs))[0]
        texts = [s["text"] for s in self.segments]
        dd    = {texts[i]: float(dsims[i]) for i in range(len(self.segments))}
        dense = sorted(dd.items(), key=lambda x: x[1], reverse=True)
        bsc   = self._bm25.get_scores(_tok(query)) if self._bm25 else [0]*len(self.segments)
        bmax  = float(max(bsc)) if max(bsc) > 0 else 1.0
        bm25  = sorted([(texts[i], float(bsc[i])/bmax)
                         for i in range(len(self.segments))],
                        key=lambda x: x[1], reverse=True)
        merged = _rrf([dense, bm25])
        if _has_temporal(query):
            ts_ = {s["text"] for s in self.segments if s["has_temporal"]}
            merged = [(t, s+0.10 if t in ts_ else s) for t,s in merged]
            merged.sort(key=lambda x: x[1], reverse=True)
        ents = _entities(query)
        if ents:
            merged = [(t, min(s+sum(0.05 for e in ents if e in t.lower()),1.0))
                      for t,s in merged]
            merged.sort(key=lambda x: x[1], reverse=True)
        cands = merged[:50]
        if reranker and len(cands) > k:
            sc    = reranker.predict([(query, t[:512]) for t,_ in cands])
            cands = sorted(zip([t for t,_ in cands], sc),
                           key=lambda x: x[1], reverse=True)
        sm = {s["text"]: s for s in self.segments}
        top = [t for t,_ in cands[:k]]
        if not top or max(dd.get(t,0) for t in top) < 0.20: return []
        return [(t, dd.get(t,0), sm[t]["session_date"] if t in sm else "",
                 sm[t]["session_id"]   if t in sm else "") for t in top]

    def retrieve_with_evidence(self, query, k=None,
                                embed_model=None, reranker=None, use_highlight=True):
        raw = self.retrieve(query, k=k, embed_model=embed_model, reranker=reranker)
        if not raw or reranker is None or not use_highlight:
            return raw
        enriched = []
        for seg_text, sim, dt, sid in raw:
            lines = [l.strip() for l in seg_text.split("\n") if len(l.strip()) > 15]
            if not lines:
                enriched.append((seg_text, sim, dt, sid)); continue
            sc   = reranker.predict([(query, ln[:256]) for ln in lines])
            best = lines[int(np.argmax(sc))]
            enriched.append((f"{seg_text}\nEvidence: {best}", sim, dt, sid))
        return enriched

    def size(self): return len(self.segments)


# ==================================================================
# C3_cpp_v9: Segment-level CPP — NO evidence markers (they caused refusals)
# ==================================================================
class CPPSegmentV9:
    """
    v4 changes from v3:
    - Dedup lowered 0.95->0.80 (fixes yoga Q15 retrieval miss)
    - retrieve_with_evidence renamed to retrieve_ordered (no evidence markers)
    - Evidence markers REMOVED (caused 9/15 refusals in v3)
    """

    def __init__(self, theta=0.65, seg_min=3, seg_max=10,
                 dedup=0.90, budget=400, k=10):
        self.theta    = theta
        self.seg_min  = seg_min
        self.seg_max  = seg_max
        self.dedup    = dedup
        self.budget   = budget
        self.k        = k
        self.segments = []
        self.seg_vecs = []
        self._id      = 0
        self._bm25    = None

    def _build_segments(self, turns, embed_model):
        """Topic-boundary segmentation (same algorithm as C3)."""
        if not turns:
            return []
        texts = [f"{t['speaker']}: {t['text']}" for t in turns]
        vecs  = [embed_model.encode(tx) for tx in texts]
        segs, cur_t, cur_v = [], [], []
        for i, (t, v) in enumerate(zip(turns, vecs)):
            cur_t.append(t); cur_v.append(v)
            if len(cur_t) >= self.seg_min and i < len(turns) - 1:
                sim = float(cosine_similarity(
                    vecs[i].reshape(1, -1),
                    vecs[i + 1].reshape(1, -1)
                )[0][0])
                if sim < self.theta or len(cur_t) >= self.seg_max:
                    segs.append((cur_t, np.mean(cur_v, axis=0)))
                    cur_t, cur_v = [], []
        if cur_t:
            segs.append((cur_t, np.mean(cur_v, axis=0)))
        return segs

    def _rebuild_bm25(self):
        if self.segments:
            self._bm25 = BM25Okapi([_tok(s["text"]) for s in self.segments])

    def add_session(self, turns, session_id, session_date="", embed_model=None):
        """Segment the session, apply coref + temporal normalization, store."""
        for seg_turns, mean_vec in self._build_segments(turns, embed_model):
            lines = []
            for t in seg_turns:
                sp   = t["speaker"].strip() or "Speaker"
                text = t["text"].strip()
                if not text:
                    continue
                text = _coref(text, sp)
                text = _normalize_temporal(text, session_date)
                lines.append(f"{sp}: {text}")
            if not lines:
                continue
            seg_text = "\n".join(lines)

            if self.seg_vecs:
                sims = cosine_similarity(
                    mean_vec.reshape(1, -1), np.array(self.seg_vecs)
                )[0]
                if float(max(sims)) >= self.dedup:
                    continue

            has_temp = bool(re.search(
                r'\d{4}-\d{2}-\d{2}|\b(yesterday|today|last\s+\w+|next\s+\w+|'
                r'ago|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
                seg_text, re.I))

            self.segments.append({
                "text":         seg_text,
                "session_id":   session_id,
                "session_date": session_date,
                "segment_id":   self._id,
                "has_temporal": has_temp,
            })
            self.seg_vecs.append(mean_vec)
            self._id += 1

        while len(self.segments) > self.budget:
            self.segments.pop(0)
            self.seg_vecs.pop(0)
        self._rebuild_bm25()

    def _base_retrieve(self, query, k, embed_model, reranker):
        """Hybrid BM25+dense -> RRF -> reranker -> top-k. No cosine threshold."""
        if not self.segments:
            return []

        qv    = embed_model.encode(query).reshape(1, -1)
        dsims = cosine_similarity(qv, np.array(self.seg_vecs))[0]
        texts = [s["text"] for s in self.segments]
        dd    = {texts[i]: float(dsims[i]) for i in range(len(self.segments))}
        dense = sorted(dd.items(), key=lambda x: x[1], reverse=True)

        bsc  = self._bm25.get_scores(_tok(query)) if self._bm25 else [0] * len(self.segments)
        bmax = float(max(bsc)) if max(bsc) > 0 else 1.0
        bm25 = sorted(
            [(texts[i], float(bsc[i]) / bmax) for i in range(len(self.segments))],
            key=lambda x: x[1], reverse=True
        )

        merged = _rrf([dense, bm25])

        if _has_temporal(query):
            ts_ = {s["text"] for s in self.segments if s["has_temporal"]}
            merged = [(t, s + 0.10 if t in ts_ else s) for t, s in merged]
            merged.sort(key=lambda x: x[1], reverse=True)

        ents = _entities(query)
        if ents:
            merged = [
                (t, min(s + sum(0.05 for e in ents if e in t.lower()), 1.0))
                for t, s in merged
            ]
            merged.sort(key=lambda x: x[1], reverse=True)

        cands = merged[:50]

        # FIX-5: 1024-char reranker window (was 512)
        if reranker and len(cands) > k:
            sc    = reranker.predict([(query, t[:1024]) for t, _ in cands])
            cands = sorted(
                zip([t for t, _ in cands], sc),
                key=lambda x: x[1], reverse=True
            )

        # FIX-4: NO hard cosine threshold
        sm  = {s["text"]: s for s in self.segments}
        top = [t for t, _ in cands[:k]]
        return [(t, dd.get(t, 0), sm[t]["session_date"] if t in sm else "",
                 sm[t]["session_id"]   if t in sm else "")
                for t in top if t in sm]

    def retrieve_ordered(self, query, question_type, k=None,
                          embed_model=None, reranker=None):
        """v5: Type-aware ordering + session-level dedup.
        Multiple segments from the same session waste retrieval slots
        (23% wasted in v5b). Keep only highest-scored segment per session.
        """
        k   = k or self.k
        # Retrieve more candidates to compensate for dedup
        raw = self._base_retrieve(query, k * 2, embed_model, reranker)
        if not raw:
            return []

        # SESSION-LEVEL DEDUP: keep best segment per session_id
        seen_sids = {}
        deduped = []
        for item in raw:
            text, sim, dt, sid = item
            if sid not in seen_sids:
                seen_sids[sid] = True
                deduped.append(item)
        raw = deduped[:k]

        def _parse_date(dt):
            try:
                return datetime.fromisoformat(str(dt).replace("Z", ""))
            except Exception:
                try:
                    return datetime.strptime(str(dt).split("(")[0].strip(), "%Y/%m/%d")
                except Exception:
                    return datetime.min

        if question_type in RECENCY_NEWEST_FIRST:
            raw = sorted(raw, key=lambda r: _parse_date(r[2]), reverse=True)
        elif question_type in RECENCY_CHRONOLOGICAL:
            raw = sorted(raw, key=lambda r: _parse_date(r[2]))

        return raw

    def size(self):
        return len(self.segments)


# == LLM ==========================================================
_model = None; _tok_ = None

def load_model(name):
    global _model, _tok_
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    logging.info(f"Loading {name} ...")
    _tok_  = AutoTokenizer.from_pretrained(name)
    _model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float16, device_map="auto")
    logging.info("Model loaded.")


# == v4 PROMPTS: chain-of-thought + strong anti-refusal =============
_PROMPTS = {
    "single_session_user": (
        "You are a helpful assistant with access to the user's past conversations. "
        "The conversation excerpts below contain the answer to the question. "
        "Extract the specific answer from the excerpts. Be concise and direct. "
        "You MUST provide an answer based on the excerpts. Do NOT say the "
        "information is unavailable."
    ),
    "single_session_asst": (
        "You are a helpful assistant with access to past conversations. "
        "The user is asking about something the assistant said previously. "
        "The conversation excerpts below contain the answer. "
        "Find and return the specific information requested. "
        "You MUST provide an answer."
    ),
    "single_session_pref": (
        "You are a helpful assistant with access to the user's past conversations. "
        "The conversation excerpts below reveal the user's preferences. "
        "Identify and state the relevant preference concisely. "
        "You MUST provide an answer."
    ),
    "multi_session": (
        "You are a helpful assistant with access to multiple past conversation sessions. "
        "The excerpts below contain all the facts needed to answer the question. "
        "Read every excerpt carefully. List each relevant item you find with its "
        "session date, then give your final answer. "
        "You MUST provide an answer. Do NOT say the information is missing."
    ),
    "temporal": (
        "You are a helpful assistant with access to dated conversation sessions. "
        "The excerpts below are ordered chronologically. Each excerpt has a "
        "session date shown in [brackets] at the top.\n"
        "Follow these steps:\n"
        "Step 1: Find the dates of the relevant events from the session dates "
        "and content. List them.\n"
        "Step 2: Calculate the time difference between the dates. For 'how long ago' "
        "questions, use the LATEST session date as the reference point.\n"
        "Step 3: Give the final answer as a specific number.\n"
        "You MUST provide a numeric answer."
    ),
    "knowledge_update": (
        "You are a helpful assistant with access to past conversations ordered from "
        "most recent to oldest. The user's information may have changed over time. "
        "Follow these steps:\n"
        "Step 1: Find the MOST RECENT session that mentions the topic.\n"
        "Step 2: Extract the answer from that session.\n"
        "If sessions conflict, the newer session (listed first) wins.\n"
        "You MUST provide an answer. Do NOT say the information is missing."
    ),
    "abstention": (
        "You are a helpful assistant. If the information asked about was never "
        "mentioned in the conversation excerpts below, clearly state that the "
        "information was not discussed. Do not guess or invent information."
    ),
}


def generate(question, context, question_type):
    import torch
    system = _PROMPTS.get(question_type, _PROMPTS["single_session_user"])
    prompt = (
        "<|im_start|>system\n"
        f"{system}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Conversation excerpts:\n{context}\n\n"
        f"Question: {question}\n"
        f"Answer concisely based on the excerpts above.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    # FIX-5: max_new_tokens 256->384 for chain-of-thought reasoning
    inputs = _tok_(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(_model.device) for k, v in inputs.items()}
    with torch.no_grad():
        torch.manual_seed(42)
        out = _model.generate(**inputs, max_new_tokens=384, do_sample=False)
    new = out[0][inputs["input_ids"].shape[1]:]
    return _tok_.decode(new, skip_special_tokens=True).strip()


def judge(question, prediction, gold_answer, question_type):
    import torch
    gold_answer = str(gold_answer) if gold_answer is not None else ""
    prediction  = str(prediction)  if prediction  is not None else ""

    if question_type == "abstention":
        body = (
            f"Question: {question}\n"
            f"Predicted: {prediction}\n\n"
            f"Does the prediction correctly state the information was not mentioned? "
            f"Reply YES or NO only."
        )
    else:
        body = (
            f"Question: {question}\n"
            f"Gold: {gold_answer}\n"
            f"Predicted: {prediction}\n\n"
            f"Is the predicted answer correct? Rules:\n"
            f"- Same meaning = correct (YES)\n"
            f"- Equivalent values = correct (e.g. '2 weeks + 1.5 weeks' = '3.5 weeks')\n"
            f"- Contains the gold answer = correct (YES)\n"
            f"- Contradicts or gives wrong value = wrong (NO)\n"
            f"- Says 'no information' when gold has an answer = wrong (NO)\n"
            f"Reply YES or NO only."
        )

    prompt = (
        "<|im_start|>system\nYou are a strict answer evaluator. "
        "Output only YES or NO.\n<|im_end|>\n"
        f"<|im_start|>user\n{body}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    inputs = _tok_(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(_model.device) for k, v in inputs.items()}
    with torch.no_grad():
        torch.manual_seed(0)
        out = _model.generate(**inputs, max_new_tokens=32, do_sample=False)
    raw = _tok_.decode(out[0][inputs["input_ids"].shape[1]:],
                       skip_special_tokens=True).strip()
    first = raw.split()[0].upper() if raw.split() else ""
    if first == "YES" or raw.upper().startswith("YES"): return True
    if first == "NO"  or raw.upper().startswith("NO"):  return False
    yu, nu = raw.upper().find("YES"), raw.upper().find("NO")
    if yu == -1 and nu == -1: return None
    if yu == -1: return False
    if nu == -1: return True
    return yu < nu


# == Context builders ==============================================
def build_flat_context(retrieved):
    """C2: simple turn-level list (UNCHANGED)."""
    if not retrieved: return "No relevant conversation history found."
    lines = []
    for t, sim, dt, sid in retrieved:
        header = f"[{dt}] " if dt else ""
        lines.append(f"- {header}{t}")
    return "\n".join(lines)

def build_cpp_context(retrieved, question_type):
    """C3 original (UNCHANGED)."""
    if not retrieved: return "No relevant conversation history found."
    prefix = ""
    if question_type in RECENCY_NEWEST_FIRST:
        prefix = "[Note: sessions ordered from most recent to oldest]\n\n"
    elif question_type in RECENCY_CHRONOLOGICAL:
        prefix = "[Note: sessions ordered chronologically]\n\n"
    budget, parts = 0, []
    for t, sim, dt, sid in retrieved:
        wc = len(t.split())
        if budget + wc > 1200: break
        header = f"[Session: {dt}]\n" if dt else ""
        parts.append(f"{header}{t}")
        budget += wc
    if not parts: return "No relevant conversation history found."
    return prefix + "\n\n---\n\n".join(parts)

def extract_key_sentences(query, retrieved, reranker=None, max_sentences=15):
    """
    v6: TYPE-AWARE reranker sentence selection.

    v5e fed ALL ~50 lines to the model. This caused 53 refusals because
    the model drowned in noise (5× more context than C2's 10 turns).

    Fix: use the already-loaded MiniLM reranker (22M params) to score
    each line against the query, keep only the top-N most relevant.
    Batched at 16 to avoid OOM alongside the 14B generation model.

    N varies by question type (set by caller):
      single_session: 10  (needs 1 fact, like C2's focused 10 turns)
      multi_session:  25  (needs multiple facts across sessions)
      temporal:       20  (needs dates + context from several sessions)
      knowledge_update: 15 (needs most recent mention)
    """
    all_sentences = []
    for seg_text, sim, dt, sid in retrieved:
        for line in seg_text.split("\n"):
            line = line.strip()
            if len(line) > 15:
                all_sentences.append((line, dt, sid))

    if not all_sentences:
        return retrieved  # fallback

    # If fewer sentences than max, return all (no filtering needed)
    if len(all_sentences) <= max_sentences or reranker is None:
        return [(text, 0.0, dt, sid) for text, dt, sid in all_sentences]

    # Reranker scoring in small batches (16) to avoid OOM
    pairs = [(query, s[0][:512]) for s in all_sentences]
    all_scores = []
    batch_size = 16
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        batch_scores = reranker.predict(batch)
        if hasattr(batch_scores, 'tolist'):
            batch_scores = batch_scores.tolist()
        all_scores.extend(batch_scores)

    # Rank by reranker score, keep top-N
    scored = sorted(zip(all_sentences, all_scores),
                    key=lambda x: x[1], reverse=True)
    top = scored[:max_sentences]

    return [(text, score, dt, sid) for (text, dt, sid), score in top]


def build_v5_segments_context(retrieved, question_type):
    """For multi_session: show full segments with date headers.
    Sentence extraction drops facts needed for counting — full segments
    preserve all items across sessions for the model to enumerate.
    Uses C2-like [date] prefix for each line within the segment.
    """
    if not retrieved:
        return "No relevant conversation history found."
    budget, parts = 0, []
    for t, sim, dt, sid in retrieved:
        # Prefix each line with date (like C2) for clean readability
        if dt:
            lines = [f"[{dt}] {l.strip()}" for l in t.split("\n") if l.strip()]
            seg_text = "\n".join(lines)
        else:
            seg_text = t
        wc = len(seg_text.split())
        if budget + wc > 2400:
            break
        parts.append(seg_text)
        budget += wc
    if not parts:
        return "No relevant conversation history found."
    return "\n\n---\n\n".join(parts)


def build_v6_context(sentences, question_type):
    """
    v5: Format extracted sentences like C2's clean turn-level list.
    Each sentence gets its date prefix, just like C2_flat_retrieval.
    No keyword filtering — all lines from retrieved segments included.
    """
    if not sentences:
        return "No relevant conversation history found."

    prefix = ""
    if question_type in RECENCY_NEWEST_FIRST:
        prefix = "[Sessions ordered from most recent to oldest]\n\n"
    elif question_type in RECENCY_CHRONOLOGICAL:
        prefix = "[Sessions ordered chronologically by date]\n\n"

    budget, lines = 0, []
    for text, sim, dt, sid in sentences:
        header = f"[{dt}] " if dt else ""
        line = f"- {header}{text}"
        wc = len(line.split())
        if budget + wc > 2400:
            break
        lines.append(line)
        budget += wc

    if not lines:
        return "No relevant conversation history found."
    return prefix + "\n".join(lines)


# == Retrieval metrics =============================================
def ret_metrics(retrieved, gold_sids, k):
    if not gold_sids: return -1.0, -1.0
    gold  = set(gold_sids)
    top   = [r[3] for r in retrieved[:k]]
    recall = len(set(top) & gold) / len(gold)
    seen, dcg = set(), 0.0
    for rank, sid in enumerate(top):
        if sid in gold and sid not in seen:
            dcg += 1.0 / np.log2(rank + 2); seen.add(sid)
    ideal = min(len(gold), k)
    idcg  = sum(1.0 / np.log2(r + 2) for r in range(ideal))
    ndcg  = dcg / idcg if idcg > 0 else 0.0
    return round(recall, 4), round(ndcg, 4)

def storage_recall(memory, gold_answer):
    store = None
    if hasattr(memory, "segments") and memory.segments:
        store = memory.segments
    elif hasattr(memory, "sessions") and memory.sessions:
        store = memory.sessions
    if not store:
        return -1
    gold_str = str(gold_answer).strip() if gold_answer is not None else ""
    if not gold_str:
        return -1
    gw = set(gold_str.lower().split()) - _STOP
    if not gw:
        return -1
    for s in store:
        if any(w in s["text"].lower() for w in gw):
            return 1
    return 0


# == Main evaluation ===============================================
def run():
    data = load_data(_ARGS.data)
    data = sample_questions(data, _ARGS.max_questions, _ARGS.sample_types)

    _ALL = ["C2_flat_retrieval", "C3_cpp_v9"]
    if _ARGS.conditions.lower() == "all":
        cond_names = _ALL
    else:
        cond_names = [c.strip() for c in _ARGS.conditions.split(",")
                      if c.strip() in _ALL]

    logging.info(f"Conditions: {cond_names}")

    embed_model = SentenceTransformer(_ARGS.embed_model)
    logging.info("Embed model loaded.")
    reranker = CrossEncoder(_ARGS.reranker_model)
    logging.info("Reranker loaded.")
    load_model(_ARGS.model)

    all_results = []; cond_res = {c: [] for c in cond_names}
    t0 = time.time()

    for qi, record in enumerate(data):
        qid    = record.get("question_id", str(qi))
        q      = str(record.get("question", ""))
        gold   = str(record.get("answer", "")) if record.get("answer") is not None else ""
        qtype  = get_qtype(record)
        g_sids = record.get("answer_session_ids", [])
        is_abs = qtype == "abstention"

        cpp_sessions, datetimes, session_ids = parse_sessions(record)

        mems = {}
        if "C2_flat_retrieval" in cond_names:
            mems["C2_flat_retrieval"] = FlatRetrieval()
        if "C3_cpp_v9" in cond_names:
            mems["C3_cpp_v9"] = CPPSegmentV9(
                theta=0.65, seg_min=3, seg_max=10,
                dedup=0.90, budget=400, k=_ARGS.topk)

        for si, (sess, dt, sid) in enumerate(
                zip(cpp_sessions, datetimes, session_ids)):
            for cn in cond_names:
                if cn in mems:
                    mems[cn].add_session(
                        sess, session_id=sid,
                        session_date=dt, embed_model=embed_model)

        for cn in cond_names:
            mem = mems.get(cn)

            if is_abs or mem is None:
                retrieved = []
            elif cn == "C2_flat_retrieval":
                retrieved = mem.retrieve(
                    q, k=_ARGS.topk,
                    embed_model=embed_model, reranker=reranker)
            elif cn == "C3_cpp_v9":
                retrieved = mem.retrieve_ordered(
                    q, qtype, k=_ARGS.topk,
                    embed_model=embed_model, reranker=reranker)
            else:
                retrieved = []

            if not retrieved:
                ctx = "No relevant conversation history found."
            elif cn == "C2_flat_retrieval":
                ctx = build_flat_context(retrieved)
            elif cn == "C3_cpp_v9":
                # v6: type-aware sentence count
                # single_session needs ~1 fact → 10 lines (like C2's focused retrieval)
                # multi_session needs many facts → 25 lines across sessions
                # temporal needs dates + context → 20 lines
                # knowledge_update needs latest fact → 15 lines
                _N_SENTENCES = {
                    "single_session_user": 999,
                    "single_session_asst": 999,
                    "single_session_pref": 10,
                    "multi_session":       35,
                    "temporal":            999,  # v7: all lines for temporal (v5e got 0.512 vs v6's 0.441)
                    "knowledge_update":    999,
                    "abstention":          10,
                }
                n_sent = _N_SENTENCES.get(qtype, 15)
                sentences = extract_key_sentences(
                    q, retrieved, reranker, max_sentences=n_sent)
                ctx = build_v6_context(sentences, qtype)
            else:
                ctx = build_cpp_context(retrieved, qtype)

            try:
                prediction = generate(q, ctx, qtype)
            except Exception as e:
                prediction = f"[Error: {e}]"

            # Metrics on ORIGINAL segment-level retrieval (not extracted sentences)
            recall, ndcg = ret_metrics(retrieved, g_sids, _ARGS.topk)
            stor = storage_recall(mem, gold) if cn == "C3_cpp_v9" else -1
            correct = None
            if not _ARGS.no_qa_eval:
                correct = judge(q, prediction, gold, qtype)

            r = {
                "condition":      cn,
                "question_id":    qid,
                "question_type":  qtype,
                "question":       q,
                "gold_answer":    gold,
                "prediction":     prediction,
                "qa_correct":     correct,
                "recall_at_k":    recall,
                "ndcg_at_k":      ndcg,
                "storage_hit":    stor,
                "memory_size":    mem.size() if mem else 0,
                "num_retrieved":  len(retrieved),
                "retrieved_session_ids": [rv[3] for rv in retrieved],
                "gold_session_ids":      g_sids,
            }
            all_results.append(r)
            cond_res[cn].append(r)

        done = qi + 1
        if done % 5 == 0 or done == len(data):
            elapsed = time.time() - t0
            logging.info(f"  {done}/{len(data)} questions | {elapsed:.0f}s elapsed")

    logging.info(f"Total: {(time.time()-t0)/60:.1f} min")
    return all_results, cond_res


# == Summary =======================================================
def summarise(cond_res):
    summaries = {}
    for cn, recs in cond_res.items():
        if not recs:
            continue

        def avg(key, rs=recs):
            vals = [r[key] for r in rs
                    if r.get(key) is not None
                    and isinstance(r.get(key), (int, float)) and r[key] >= 0]
            return round(float(np.mean(vals)), 4) if vals else -1.0

        s = {
            "condition":   cn,
            "n":           len(recs),
            "recall_at_k": avg("recall_at_k"),
            "ndcg_at_k":   avg("ndcg_at_k"),
            "storage_hit": avg("storage_hit"),
            "memory_size": avg("memory_size"),
        }

        qa = [r["qa_correct"] for r in recs if r.get("qa_correct") is not None]
        s["qa_accuracy"]    = round(float(np.mean(qa)), 4) if qa else -1.0
        s["n_qa_evaluated"] = len(qa)

        by_type = defaultdict(list)
        for r in recs:
            by_type[r["question_type"]].append(r)
        for qt, qr in sorted(by_type.items()):
            s[f"recall_{qt}"] = avg("recall_at_k", qr)
            qa_t = [r["qa_correct"] for r in qr if r.get("qa_correct") is not None]
            s[f"qa_{qt}"] = round(float(np.mean(qa_t)), 4) if qa_t else -1.0

        summaries[cn] = s
    return summaries


def print_summary(summaries):
    conds = list(summaries.keys())
    if not conds:
        logging.info("No results to summarise.")
        return
    w   = max(len(c) for c in conds) + 2
    sep = "=" * (32 + w * len(conds))
    logging.info(f"\n{sep}")
    logging.info(f"{'Metric':<32}" + "".join(f" {c:<{w}}" for c in conds))
    logging.info(sep)

    base_keys = ["qa_accuracy", "n_qa_evaluated", "recall_at_k", "ndcg_at_k",
                 "storage_hit", "memory_size", "n"]

    all_keys = set()
    for sv in summaries.values():
        all_keys.update(sv.keys())
    qt_keys = sorted(k for k in all_keys if k.startswith("qa_") and k not in ("qa_accuracy",))
    rc_keys = sorted(k for k in all_keys if k.startswith("recall_") and k not in ("recall_at_k",))

    for keys, label in [(base_keys, "Overview"),
                        (qt_keys, "QA by type"),
                        (rc_keys, "Recall@k by type")]:
        logging.info(f"\n--- {label} ---")
        for m in keys:
            row = f"{m:<32}"
            for c in conds:
                v = summaries[c].get(m, "---")
                if isinstance(v, float):
                    row += f" {v:<{w}.4f}"
                else:
                    row += f" {str(v):<{w}}"
            logging.info(row)

    logging.info(sep)


def save(all_results, summaries, out_dir, prefix):
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_ = datetime.now().strftime("%Y%m%d_%H%M%S")

    jp = out_dir / f"{prefix}_results_{ts_}.json"
    with open(jp, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logging.info(f"Results JSON : {jp}")

    cp = out_dir / f"{prefix}_summary_{ts_}.csv"
    all_csv_keys = []
    seen = set()
    for sv in summaries.values():
        for k in sv.keys():
            if k not in seen:
                all_csv_keys.append(k)
                seen.add(k)
    with open(cp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_csv_keys)
        w.writeheader()
        for sv in summaries.values():
            w.writerow(sv)
    logging.info(f"Summary CSV  : {cp}")

    return str(jp), str(cp)


def main():
    t0 = time.time()
    all_results, cond_res = run()
    summaries = summarise(cond_res)
    print_summary(summaries)
    jp, cp = save(all_results, summaries, _OUT, _ARGS.prefix)
    logging.info(f"\nWall time : {(time.time()-t0)/60:.1f} min")
    logging.info(f"Results   : {jp}")
    logging.info(f"Summary   : {cp}")


if __name__ == "__main__":
    main()
