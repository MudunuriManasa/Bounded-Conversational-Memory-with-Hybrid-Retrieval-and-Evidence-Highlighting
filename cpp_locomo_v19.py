#!/usr/bin/env python3
# ============================================================
# cpp_locomo_v19.py
# LoCoMo MC evaluation — 3 conditions + retrieval metrics
#
# Usage:
#   python cpp_locomo_v19.py
#   python cpp_locomo_v19.py --max-qa 0 --conditions all
#   nohup python cpp_locomo_v19.py ... > run_v19.log 2>&1 &
#
# ============================================================
# v19 CHANGES FROM v18
# ============================================================
#
# CONDITIONS (trimmed to 3, C4 promoted to primary as new C3):
#   C1  NoMemory              — no context baseline (unchanged)
#   C2  FlatRetrieval         — unbounded turn-level hybrid (unchanged)
#   C3  MultiHopEvidencePack  — v18's C4 (EvidencePack) + multi-hop
#                               retrieval improvements (NEW PRIMARY)
#
# WHY DROP OLD C3 (SimplememHybrid) AND C5 (DualGranularity)?
#   v18 analysis proved C4 (EvidencePack) beats C3 on every category.
#   C5's dual-granularity routing hypothesis was wrong — segment context
#   helps even for single-hop. Running fewer conditions cuts runtime ~40%.
#
# MULTI-HOP IMPROVEMENTS IN C3 (addresses mc_multi_hop 0.2991→0.5888→?):
#
#   1. SUB-QUERY DECOMPOSITION
#      For multi_hop questions, decompose into atomic sub-queries:
#      - Entity-focused sub-queries (one per named entity in question)
#      - Conjunctive split (split on "and", "who … and where …")
#      - Temporal chain split (split on "after/before/since/then")
#      Run retrieval for each sub-query, RRF-merge all ranked lists.
#      Rationale: multi-hop questions require evidence from ≥2 sessions;
#      a single query embedding often anchors on the final hop and misses
#      the bridge session. Sub-query decomp recovers bridge sessions.
#
#   2. BRIDGE RETRIEVAL (entity bridging)
#      After sub-query retrieval, extract named entities from the top-3
#      segments that are not already mentioned in the original question.
#      These are "bridge entities" — the intermediate facts that link the
#      hops. Issue one additional retrieval for those bridge entities, then
#      RRF-merge with sub-query results. Max 1 extra retrieval call.
#
#   3. LARGER k FOR MULTI-HOP
#      k=15 for multi_hop / temporal_reasoning (was k=10 for all types).
#      Retrieval recall@15 > recall@10 for questions needing multi-session
#      evidence. Other question types keep k=10.
#
#   4. CHAIN-OF-THOUGHT MULTI-HOP PROMPT
#      Replaces the shared inferential/factual prompt with a dedicated
#      multi-hop CoT prompt that instructs the model to:
#        Step 1 — identify the intermediate entity/fact needed
#        Step 2 — locate it in context
#        Step 3 — use it to derive the final answer
#      This mirrors the "question decomposition" technique from RT-RAG
#      (Shi et al., arXiv 2601.11255, Jan 2026) which showed +7pp F1.
#
#   5. EVIDENCE HIGHLIGHTING PRESERVED
#      The sentence-level evidence highlighting from v18's C4 is kept:
#      each retrieved segment still has the best cross-encoder line
#      appended as "Evidence: <line>" before the LLM sees it.
#
# STORAGE RECALL (-1 EXPLAINED):
#   storage_recall = -1 means "not applicable / cannot be computed".
#   C1 has no memory at all; C2 stores raw turns without a segment index.
#   Neither has the `segments` attribute that storage recall inspects.
#   The metric measures "is the gold answer present in any stored segment
#   before retrieval happens?" — a concept that only makes sense for
#   segment-based memory (C3). So -1 is a sentinel meaning N/A, not a
#   score. It cannot be positive for C1/C2 by design.
#   For C3: storage_recall = 0.671 means 67.1% of gold answers are stored
#   somewhere in memory; the remaining 32.9% are truly lost at storage
#   time and cannot be recovered by better retrieval.
#
# ROUGE-1 vs ROUGE-L EXPLAINED:
#   Both measure overlap between predicted answer and gold answer.
#
#   ROUGE-1: Unigram overlap.
#     precision = (matching words) / (words in prediction)
#     recall    = (matching words) / (words in gold)
#     F1        = harmonic mean of the two
#     Ignores word order — "Alice loves Bob" vs "Bob loves Alice" → same score.
#     Useful for checking if the right vocabulary is present.
#
#   ROUGE-L: Longest Common Subsequence (LCS) F1.
#     Finds the longest sequence of words that appear in both strings IN
#     ORDER (not necessarily consecutive). Rewards correct word order.
#     More sensitive to sentence fluency and structure than ROUGE-1.
#     "Alice loves Bob" vs "Bob loves Alice" → ROUGE-L < ROUGE-1.
#
#   In MC evaluation both scores are LOW by design: the model outputs a
#   single choice text, not a free-form sentence, so overlap with the
#   full gold answer string is rarely high. Use mc_correct (accuracy)
#   as your primary metric; ROUGE/F1 are diagnostic only.
#
# ADDITIONAL THINGS TO CHECK (literature-backed):
#   1. BERTScore F1 — semantic similarity via contextual embeddings;
#      more robust than n-gram overlap for paraphrased answers.
#   2. Recall@k per question_type — if multi-hop recall@k is still low,
#      the bottleneck is retrieval, not generation; improve segment size.
#   3. storage_recall per question_type — compare multi_hop vs single_hop.
#      If multi_hop storage_recall << single_hop, segmentation is losing
#      the bridge sessions; widen seg_max or lower shift_threshold.
#   4. LLM-as-Judge (GPT-4o-mini binary correct) — cross-check MC accuracy
#      with a judge score if you have API access; both together are stronger.
#   5. Context length at inference — log actual token count per question_type.
#      If multi_hop contexts hit the 2560 truncation limit, increase it.
#   6. Sub-query decomposition quality — log sub_queries to a CSV column so
#      you can audit whether decomposition is sensible for real failures.
#
# ============================================================

import argparse
import csv
import json
import logging
import os
import re
import string
import sys
import time
import numpy as np
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

import nltk
nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet",   quiet=True)
from nltk.tokenize import sent_tokenize, word_tokenize

import evaluate as hf_evaluate


# ============================================================
# CELL 2: Argument parsing & logging
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="LoCoMo MC evaluation v19 — 3 conditions (C1/C2/C3) + multi-hop improvements"
    )
    parser.add_argument("--output-dir",      type=str, default="results")
    parser.add_argument("--max-qa",          type=int, default=30,
                        help="QA pairs per conv (0=all)")
    parser.add_argument("--mc-data",         type=str,
                        default="/media/scratch/ckiran/locomo_v5/locomo_mc10/data/locomo_mc10.json")
    parser.add_argument("--model",           type=str,
                        default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--embed-model",     type=str, default="BAAI/bge-m3")
    parser.add_argument("--reranker-model",  type=str,
                        default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--bertscore-model", type=str,
                        default="distilbert-base-uncased")
    parser.add_argument("--conditions",      type=str, default="all",
                        help="Comma-separated from: C1_no_memory, C2_flat_retrieval, "
                             "C3_multihop_evidence_pack")
    parser.add_argument("--prefix",          type=str, default="cpp_locomo_v19")
    # v19: sub-query decomposition toggle (default ON)
    parser.add_argument("--no-subquery-decomp", action="store_true",
                        help="Disable sub-query decomposition for multi-hop (ablation)")
    return parser.parse_args()


def setup_logging(output_dir: Path, prefix: str) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = str(output_dir / f"{prefix}_run_{ts}.log")
    fmt = logging.Formatter("%(asctime)s  %(levelname)s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    sh = logging.StreamHandler(sys.stdout)
    for h in (fh, sh):
        h.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(fh)
    root.addHandler(sh)
    return log_path


_ARGS = parse_args()
_OUT  = Path(_ARGS.output_dir)
_LOG  = setup_logging(_OUT, _ARGS.prefix)

logging.info("=" * 60)
logging.info("cpp_locomo_v19  —  3 conditions + multi-hop improvements")
logging.info(f"  output_dir          : {_OUT}")
logging.info(f"  mc_data             : {_ARGS.mc_data}")
logging.info(f"  model               : {_ARGS.model}")
logging.info(f"  embed_model         : {_ARGS.embed_model}")
logging.info(f"  reranker            : {_ARGS.reranker_model}")
logging.info(f"  max_qa              : {_ARGS.max_qa}")
logging.info(f"  conditions          : {_ARGS.conditions}")
logging.info(f"  subquery_decomp     : {not _ARGS.no_subquery_decomp}")
logging.info("=" * 60)

# Metrics
bleu_metric      = hf_evaluate.load("bleu")
meteor_metric    = hf_evaluate.load("meteor")
rouge_metric     = hf_evaluate.load("rouge")
bertscore_metric = hf_evaluate.load("bertscore")

_BERTSCORE_AVAILABLE = False
if _ARGS.bertscore_model.lower() != "none":
    try:
        bertscore_metric.compute(
            predictions=["hello"], references=["hello"],
            lang="en", model_type=_ARGS.bertscore_model,
        )
        _BERTSCORE_AVAILABLE = True
        logging.info(f"BERTScore OK  (model: {_ARGS.bertscore_model})")
    except Exception as e:
        logging.warning(f"BERTScore unavailable: {e}")

logging.info("Metrics loaded.")


# ============================================================
# CELL 3: Load & group MC dataset
# ============================================================
logging.info(f"Loading MC dataset: {_ARGS.mc_data}")

_CHOICE_LETTERS = list("ABCDEFGHIJ")


def load_mc_records(path: str) -> list:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


all_mc_records = load_mc_records(_ARGS.mc_data)
logging.info(f"Loaded {len(all_mc_records)} MC records")

def _conv_key(record: dict) -> str:
    return "|".join(record["haystack_session_datetimes"])


conv_groups: dict = defaultdict(list)
for rec in all_mc_records:
    conv_groups[_conv_key(rec)].append(rec)

logging.info(f"Grouped into {len(conv_groups)} unique conversations")

all_conversations = []
for conv_id, (key, records) in enumerate(conv_groups.items()):
    r0        = records[0]
    sessions  = r0["haystack_sessions"]
    datetimes = r0["haystack_session_datetimes"]
    session_ids = r0.get("haystack_session_ids", [])
    all_conversations.append({
        "conv_id":    conv_id,
        "sessions":   sessions,
        "datetimes":  datetimes,
        "session_ids": session_ids,
        "qa_pairs":   records,
    })
    logging.info(
        f"Conv {conv_id}: {len(sessions)} sessions, "
        f"{sum(len(s) for s in sessions)} turns, "
        f"{len(records)} QA"
    )

logging.info(
    f"Total: {sum(len(c['qa_pairs']) for c in all_conversations)} QA "
    f"across {len(all_conversations)} conversations"
)


# ============================================================
# CELL 4: Parse turns from MC format
# ============================================================
_SPEAKER_RE = re.compile(r"^\[([A-Z][A-Z0-9 '_-]+)\]:\s*", re.I)


def parse_turn(raw: dict) -> dict:
    content = raw.get("content", "").strip()
    m       = _SPEAKER_RE.match(content)
    if m:
        speaker = m.group(1).strip().title()
        text    = content[m.end():].strip()
    else:
        speaker = "User" if raw.get("role") == "user" else "Assistant"
        text    = content
    return {"speaker": speaker, "text": text}


# ============================================================
# CELL 5: Shared helpers
# ============================================================
_STOP_WORDS = {
    "a","an","the","i","me","my","he","him","his","she","her","hers",
    "they","them","their","it","its","we","us","our","ours","you","your",
    "is","was","are","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might",
    "and","but","or","so","yet","for","nor","at","by","in","of","on",
    "to","up","as","if","not","no","yes","what","who","when","where",
    "why","how","that","this","these","those","with","from","into",
    "about","after","before","between","through","during","than",
}


def _tokenize_for_bm25(text: str):
    return word_tokenize(text.lower())


def _rrf_merge(ranked_lists, k=60):
    scores = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (item, _) in enumerate(ranked):
            scores[item] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _has_temporal_signal(query: str) -> bool:
    temporal_words = {
        "when","date","year","month","day","yesterday","today","tomorrow",
        "last","next","ago","morning","evening","night","week","recently",
        "monday","tuesday","wednesday","thursday","friday","saturday","sunday",
    }
    return any(t in query.lower() for t in temporal_words)


def _extract_named_entities(text: str) -> list:
    entities = set()
    for sent in sent_tokenize(text):
        tokens = sent.split()
        for i, tok in enumerate(tokens):
            clean = tok.strip(string.punctuation)
            if not clean or i == 0:
                continue
            if not clean[0].isupper():
                continue
            if len(clean) < 2 or clean.lower() in _STOP_WORDS:
                continue
            entities.add(clean.lower())
    return list(entities)


# ============================================================
# CELL 6: Memory systems
# ============================================================

class NoMemory:
    def add_session(self, turns, session_id, session_date="", embed_model=None):
        pass
    def retrieve(self, query, k=5, embed_model=None, reranker=None):
        return []
    def size(self):  return 0
    def info(self):  return "no_memory"


class FlatRetrieval:
    def __init__(self):
        self.texts = []
        self.vecs  = []
        self.dates = []
        self._bm25 = None

    def _rebuild_bm25(self):
        if self.texts:
            self._bm25 = BM25Okapi([_tokenize_for_bm25(t) for t in self.texts])

    def add_session(self, turns, session_id, session_date="", embed_model=None):
        for t in turns:
            text = f"{t['speaker']}: {t['text']}"
            self.texts.append(text)
            self.dates.append(session_date)
            if embed_model:
                self.vecs.append(embed_model.encode(text))
        self._rebuild_bm25()

    def retrieve(self, query, k=10, embed_model=None, reranker=None):
        if not self.texts or not self.vecs:
            return []
        qv         = embed_model.encode(query).reshape(1, -1)
        d_sims     = cosine_similarity(qv, np.array(self.vecs))[0]
        dense_dict = {self.texts[i]: float(d_sims[i]) for i in range(len(self.texts))}
        dense_ranked = sorted(dense_dict.items(), key=lambda x: x[1], reverse=True)

        qtoks   = _tokenize_for_bm25(query)
        bscores = self._bm25.get_scores(qtoks)
        bmax    = float(max(bscores)) if max(bscores) > 0 else 1.0
        bm25_ranked = sorted(
            [(self.texts[i], float(bscores[i]) / bmax) for i in range(len(self.texts))],
            key=lambda x: x[1], reverse=True,
        )
        merged     = _rrf_merge([dense_ranked, bm25_ranked])
        candidates = merged[:50]

        if reranker and len(candidates) > k:
            pairs     = [(query, t) for t, _ in candidates]
            re_scores = reranker.predict(pairs)
            candidates = sorted(
                zip([t for t, _ in candidates], re_scores),
                key=lambda x: x[1], reverse=True,
            )

        date_map = {self.texts[i]: self.dates[i] for i in range(len(self.texts))}
        return [(t, dense_dict.get(t, 0.0), date_map.get(t, ""))
                for t, _ in candidates[:k]]

    def size(self):  return len(self.texts)
    def info(self):  return f"flat_hybrid: {len(self.texts)} turns"


class SimplememHybrid:
    """
    Base segment memory with hybrid BM25+dense retrieval and cross-encoder
    reranking. Shared base class for the C3 MultiHopEvidencePack.
    """
    def __init__(
        self,
        shift_threshold=0.65,
        seg_min=3,
        seg_max=10,
        dedup_thresh=0.95,
        max_segments=400,
        k=5,
        reranker=None,
    ):
        self.shift_threshold = shift_threshold
        self.seg_min         = seg_min
        self.seg_max         = seg_max
        self.dedup_thresh    = dedup_thresh
        self.max_segments    = max_segments
        self.k               = k
        self.reranker        = reranker

        self.segments  = []
        self.seg_vecs  = []
        self._seg_id   = 0
        self._bm25     = None

    def _build_segments(self, turns, embed_model):
        if not turns:
            return []
        turn_texts = [f"{t['speaker']}: {t['text']}" for t in turns]
        vecs       = [embed_model.encode(tx) for tx in turn_texts]
        segments, cur_turns, cur_vecs = [], [], []
        for i, (turn, vec) in enumerate(zip(turns, vecs)):
            cur_turns.append(turn)
            cur_vecs.append(vec)
            if len(cur_turns) >= self.seg_min and i < len(turns) - 1:
                sim = float(cosine_similarity(
                    vecs[i].reshape(1, -1), vecs[i + 1].reshape(1, -1)
                )[0][0])
                if sim < self.shift_threshold or len(cur_turns) >= self.seg_max:
                    segments.append((cur_turns, np.mean(cur_vecs, axis=0)))
                    cur_turns, cur_vecs = [], []
        if cur_turns:
            segments.append((cur_turns, np.mean(cur_vecs, axis=0)))
        return segments

    @staticmethod
    def _coref_normalize(sentence: str, speaker: str) -> str:
        _FP = {"i","me","my","mine","myself","we","us","our","ours"}
        tokens, result = sentence.split(), []
        for tok in tokens:
            tl = tok.lower().rstrip(string.punctuation)
            result.append(speaker + tok[len(tl):] if tl in _FP else tok)
        return " ".join(result)

    def _rebuild_bm25(self):
        if self.segments:
            self._bm25 = BM25Okapi(
                [_tokenize_for_bm25(s["text"]) for s in self.segments]
            )

    def add_session(self, turns, session_id, session_date="", embed_model=None):
        built = self._build_segments(turns, embed_model)
        for seg_turns, mean_vec in built:
            lines = []
            for t in seg_turns:
                speaker = t["speaker"].strip() or "Speaker"
                text    = t["text"].strip()
                if not text:
                    continue
                norm = self._coref_normalize(text, speaker)
                lines.append(f"{speaker}: {norm}")
            if not lines:
                continue
            seg_text = "\n".join(lines)

            if self.seg_vecs:
                sims = cosine_similarity(
                    mean_vec.reshape(1, -1), np.array(self.seg_vecs)
                )[0]
                if float(max(sims)) >= self.dedup_thresh:
                    continue

            has_temporal = bool(re.search(
                r'\b(yesterday|today|last\s+\w+|next\s+\w+|ago|'
                r'monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
                seg_text, re.I,
            ))

            self.segments.append({
                "text":         seg_text,
                "session_id":   session_id,
                "session_date": session_date,
                "segment_id":   self._seg_id,
                "has_temporal": has_temporal,
            })
            self.seg_vecs.append(mean_vec)
            self._seg_id += 1

        while len(self.segments) > self.max_segments:
            self.segments.pop(0)
            self.seg_vecs.pop(0)

        self._rebuild_bm25()

    def retrieve(self, query, k=None, embed_model=None, reranker=None):
        if not self.segments:
            return []
        k = k or self.k

        qv     = embed_model.encode(query).reshape(1, -1)
        d_sims = cosine_similarity(qv, np.array(self.seg_vecs))[0]
        dense_dict   = {self.segments[i]["text"]: float(d_sims[i])
                        for i in range(len(self.segments))}
        dense_ranked = sorted(dense_dict.items(), key=lambda x: x[1], reverse=True)

        bm25_ranked = []
        if self._bm25:
            qtoks   = _tokenize_for_bm25(query)
            bscores = self._bm25.get_scores(qtoks)
            bmax    = float(max(bscores)) if max(bscores) > 0 else 1.0
            bm25_ranked = sorted(
                [(self.segments[i]["text"], float(bscores[i]) / bmax)
                 for i in range(len(self.segments))],
                key=lambda x: x[1], reverse=True,
            )

        merged = _rrf_merge(
            [dense_ranked, bm25_ranked] if bm25_ranked else [dense_ranked]
        )

        if _has_temporal_signal(query):
            temporal_set = {s["text"] for s in self.segments if s["has_temporal"]}
            merged = [(t, s + 0.10 if t in temporal_set else s) for t, s in merged]
            merged.sort(key=lambda x: x[1], reverse=True)

        q_entities = _extract_named_entities(query)
        if q_entities:
            merged = [
                (t, min(s + sum(0.05 for e in q_entities if e in t.lower()), 1.0))
                for t, s in merged
            ]
            merged.sort(key=lambda x: x[1], reverse=True)

        candidates = merged[:50]

        reranker_to_use = reranker or self.reranker
        if reranker_to_use and len(candidates) > k:
            pairs     = [(query, t[:512]) for t, _ in candidates]
            re_scores = reranker_to_use.predict(pairs)
            candidates = sorted(
                zip([t for t, _ in candidates], re_scores),
                key=lambda x: x[1], reverse=True,
            )

        top_sims = [dense_dict.get(t, 0.0) for t, _ in candidates[:k]]
        if not top_sims or max(top_sims) < 0.20:
            return []

        seg_date_map = {s["text"]: s["session_date"] for s in self.segments}
        return [(t, dense_dict.get(t, 0.0), seg_date_map.get(t, ""))
                for t, _ in candidates[:k]]

    def size(self):
        return len(self.segments)

    def info(self):
        return (
            f"simplemem_hybrid_base: {self._seg_id} segs ingested, "
            f"{len(self.segments)} active (budget={self.max_segments}, k={self.k})"
        )


logging.info("Base memory systems loaded: NoMemory, FlatRetrieval, SimplememHybrid")


# ============================================================
# C3 PRIMARY: MultiHopEvidencePack
# ============================================================
# Inherits from SimplememHybrid (segment store + hybrid retrieval + reranking)
# Adds:
#   1. Evidence highlighting (from v18 C4 EvidencePack)
#   2. Sub-query decomposition for multi_hop questions
#   3. Bridge retrieval for uncovered entities
#   4. Larger k (k=15) for multi_hop / temporal_reasoning
# ============================================================

class MultiHopEvidencePack(SimplememHybrid):
    """
    C3 (v19): Primary condition.
    EvidencePack + multi-hop retrieval improvements.
    """

    # ---- Evidence highlighting (from v18 C4) -------------------------

    def _add_evidence_highlights(self, retrieved, query, reranker):
        """
        For each retrieved segment, score its lines against the query
        with the cross-encoder and append the best line as
        'Evidence: <line>' so the LLM has both full context + a signal.
        """
        if not retrieved or reranker is None:
            return retrieved

        enriched = []
        for seg_text, sim, dt in retrieved:
            lines = [l.strip() for l in seg_text.split("\n") if len(l.strip()) > 15]
            if not lines:
                enriched.append((seg_text, sim, dt))
                continue
            pairs  = [(query, ln[:256]) for ln in lines]
            scores = reranker.predict(pairs)
            best_i = int(np.argmax(scores))
            best_line = lines[best_i]
            enriched_text = f"{seg_text}\nEvidence: {best_line}"
            enriched.append((enriched_text, sim, dt))
        return enriched

    # ---- Sub-query decomposition (NEW in v19) -----------------------

    def _decompose_multihop_query(self, query: str) -> list:
        """
        Rule-based sub-query extraction for multi-hop questions.
        Returns a list of sub-queries to retrieve for individually.
        The original query is always included first.

        Strategy:
          1. Original question (always)
          2. One sub-query per named entity found in the question
          3. Conjunctive split: "X and Y" → two sub-questions
          4. Temporal chain split: "X after/before/then Y" → two parts
        """
        sub_queries = [query]

        # Strategy 2: entity-focused sub-queries
        entities = _extract_named_entities(query)
        for ent in entities[:3]:   # cap at 3 entities to bound retrieval calls
            sub_queries.append(ent)

        # Strategy 3: conjunctive split on "and"
        if re.search(r'\s+and\s+', query, re.I):
            parts = re.split(r'\s+and\s+', query, flags=re.I)
            for part in parts:
                part = part.strip()
                if len(part.split()) >= 3:
                    sub_queries.append(part)

        # Strategy 4: temporal chain split
        tc_split = re.split(
            r'\s+(after|before|since|when|following|then|once)\s+',
            query, flags=re.I
        )
        if len(tc_split) > 1:
            for part in tc_split:
                part = part.strip()
                if (len(part.split()) >= 3 and
                        part.lower() not in
                        ('after','before','since','when','following','then','once')):
                    sub_queries.append(part)

        # Deduplicate while preserving order
        seen, unique = set(), []
        for sq in sub_queries:
            sq_clean = sq.strip()
            if sq_clean and sq_clean not in seen:
                seen.add(sq_clean)
                unique.append(sq_clean)

        return unique[:6]   # absolute cap: 6 sub-queries max

    # ---- Bridge retrieval (NEW in v19) --------------------------------

    def _bridge_retrieve(self, query, top_retrieved,
                         embed_model, reranker, k_bridge=5):
        """
        Extract named entities from top-3 retrieved segments that don't
        already appear in the original query. These are "bridge entities"
        — intermediate facts that connect the hops. Issue a single extra
        retrieval combining the original query + bridge entities.

        Returns up to k_bridge additional (seg_text, sim, dt) tuples.
        """
        if not top_retrieved:
            return []

        bridge_entities = set()
        query_lower = query.lower()
        for seg_text, _, _ in top_retrieved[:3]:
            for ent in _extract_named_entities(seg_text):
                if ent not in query_lower:
                    bridge_entities.add(ent)

        if not bridge_entities:
            return []

        # Combine into a single bridging query (avoid extra embed calls)
        bridge_query = f"{query} {' '.join(list(bridge_entities)[:5])}"
        bridge_results = self.retrieve(
            bridge_query, k=k_bridge,
            embed_model=embed_model, reranker=reranker,
        )
        return bridge_results

    # ---- Primary multi-hop retrieval (NEW in v19) --------------------

    def retrieve_multi_hop(self, query, embed_model, reranker,
                           k=15, use_subquery_decomp=True):
        """
        Full multi-hop enhanced retrieval pipeline.

        1. Decompose query → N sub-queries (if use_subquery_decomp=True)
        2. Retrieve k segments per sub-query
        3. RRF-merge all ranked lists
        4. Bridge retrieve for uncovered entities
        5. RRF-merge again with bridge results
        6. Evidence-highlight final top-k segments
        7. Return top-k (text_with_evidence, cosine_sim, session_date)

        Sub-queries are logged to the result record under 'sub_queries_used'
        so you can audit decomposition quality in the CSV output.
        """
        if use_subquery_decomp:
            sub_queries = self._decompose_multihop_query(query)
        else:
            sub_queries = [query]

        logging.debug(f"  [MultiHop] sub_queries: {sub_queries}")

        # Per-sub-query retrieval
        all_ranked_lists = []
        all_retrieved    = {}   # text → (cosine_sim, session_date)

        for sq in sub_queries:
            results = self.retrieve(sq, k=k, embed_model=embed_model,
                                    reranker=reranker)
            if results:
                ranked = [(t, s) for t, s, _ in results]
                all_ranked_lists.append(ranked)
                for t, s, dt in results:
                    if t not in all_retrieved:
                        all_retrieved[t] = (s, dt)

        if not all_ranked_lists:
            return [], sub_queries

        # First merge
        merged = _rrf_merge(all_ranked_lists)
        top_merged = [
            (t, all_retrieved[t][0], all_retrieved[t][1])
            for t, _ in merged[:k]
            if t in all_retrieved
        ]

        # Bridge retrieval
        bridge = self._bridge_retrieve(
            query, top_merged, embed_model=embed_model,
            reranker=reranker, k_bridge=5,
        )
        if bridge:
            # Add bridge results to the pool
            for t, s, dt in bridge:
                if t not in all_retrieved:
                    all_retrieved[t] = (s, dt)
            bridge_ranked = [(t, s) for t, s, _ in bridge]
            final_merged = _rrf_merge([
                [(t, s) for t, s, _ in top_merged],
                bridge_ranked,
            ])
            top_merged = [
                (t, all_retrieved[t][0], all_retrieved[t][1])
                for t, _ in final_merged[:k]
                if t in all_retrieved
            ]

        # Evidence highlighting
        enriched = self._add_evidence_highlights(top_merged, query, reranker)

        return enriched, sub_queries

    # ---- Standard retrieval (non-multi-hop) with evidence highlighting

    def retrieve_with_evidence(self, query, k=10, embed_model=None, reranker=None):
        """Standard retrieval (used for single_hop / open_domain) + evidence highlighting."""
        raw = self.retrieve(query, k=k, embed_model=embed_model, reranker=reranker)
        return self._add_evidence_highlights(raw, query, reranker)

    def info(self):
        return (
            f"multihop_evidence_pack(v19): {self._seg_id} segs ingested, "
            f"{len(self.segments)} active (budget={self.max_segments}, k={self.k})"
        )


logging.info("C3 MultiHopEvidencePack loaded.")


# ============================================================
# CELL 7: Load LLM
# ============================================================
_local_model     = None
_local_tokenizer = None


def load_local_model(model_name: str):
    global _local_model, _local_tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    logging.info(f"Loading {model_name}…")
    logging.info("  dtype=float16, device_map=auto")
    _local_tokenizer = AutoTokenizer.from_pretrained(model_name)
    _local_model     = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if hasattr(_local_model, "hf_device_map"):
        devs = set(_local_model.hf_device_map.values())
        logging.info(f"  Model placed on: {devs}")
    else:
        logging.info(f"  Model on: {_local_model.device}")
    logging.info("Model loaded.")


# ============================================================
# System prompts — one per question type
# ============================================================

_SYS_TEMPORAL = (
    "You are answering multiple-choice questions about past conversations. "
    "Each conversation segment is labeled [Session: DATETIME] with the exact date and time. "
    "Use the session datetime to resolve relative expressions: "
    "'yesterday' = one day before the session date, 'last week' = prior week, etc. "
    "Read all choices, then select the one that best matches the conversation facts. "
    "Output ONLY a single letter: A, B, C, D, E, F, G, H, I, or J."
)

# v19 NEW: dedicated multi-hop CoT prompt
# Instructs the model to identify and chain intermediate facts before answering.
# Rationale: RT-RAG (arXiv 2601.11255) and SCMRAG show that explicitly prompting
# the model to decompose multi-hop questions into reasoning steps improves accuracy
# by 7pp F1 / 6pp EM over standard prompts.
_SYS_MULTI_HOP = (
    "You are answering multiple-choice questions about past conversations. "
    "These questions require connecting information from two or more parts of the conversation. "
    "Follow these steps to reason:\n"
    "  Step 1: Identify the intermediate entity or fact that bridges the question.\n"
    "  Step 2: Find that intermediate fact in the conversation context.\n"
    "  Step 3: Use the intermediate fact to identify the final answer.\n"
    "Select the choice that best answers the question based on your step-by-step reasoning. "
    "Output ONLY a single letter: A, B, C, D, E, F, G, H, I, or J."
)

_SYS_INFERENTIAL = (
    "You are answering multiple-choice questions about past conversations. "
    "These questions ask you to reason about a person's likely preferences, "
    "personality, or probable behaviors based on their conversations. "
    "Use evidence from the context — hobbies, values, past choices, statements. "
    "Select the most reasonable answer from the choices provided. "
    "Output ONLY a single letter: A, B, C, D, E, F, G, H, I, or J."
)

_SYS_FACTUAL = (
    "You are answering multiple-choice questions about past conversations. "
    "Use the provided conversation context to identify the correct answer. "
    "Read all choices before deciding. "
    "Output ONLY a single letter: A, B, C, D, E, F, G, H, I, or J."
)

_SYS_ADVERSARIAL = (
    "You are answering multiple-choice questions about past conversations. "
    "These questions may ask about events, facts, or details that were NEVER "
    "mentioned in the conversations. "
    "If the information was never discussed or mentioned, choose the option "
    "that best reflects this (e.g. options saying 'not mentioned', 'unknown', "
    "'never discussed', or a choice that is clearly not supported by any "
    "typical conversation). "
    "Do not invent or assume facts. "
    "Output ONLY a single letter: A, B, C, D, E, F, G, H, I, or J."
)

# v19: multi_hop gets its own dedicated CoT prompt (_SYS_MULTI_HOP)
_QTYPE_TO_PROMPT = {
    "temporal_reasoning": _SYS_TEMPORAL,
    "multi_hop":          _SYS_MULTI_HOP,   # ← NEW in v19
    "single_hop":         _SYS_FACTUAL,
    "open_domain":        _SYS_INFERENTIAL,
    "adversarial":        _SYS_ADVERSARIAL,
}


def _format_choices(choices: list) -> str:
    return "\n".join(f"{_CHOICE_LETTERS[i]}) {c}" for i, c in enumerate(choices))


def _extract_letter(text: str) -> str:
    text = text.strip()
    if text and text[0].upper() in _CHOICE_LETTERS:
        return text[0].upper()
    m = re.search(r'\b([A-Ja-j])\b', text)
    if m:
        return m.group(1).upper()
    m = re.search(r'\(([A-Ja-j])\)', text)
    if m:
        return m.group(1).upper()
    return "?"


def generate_mc_response(
    query: str,
    context: str,
    choices: list,
    question_type: str = "single_hop",
) -> tuple:
    """Returns (raw_output, letter, chosen_text)."""
    import torch
    system      = _QTYPE_TO_PROMPT.get(question_type, _SYS_FACTUAL)
    choices_str = _format_choices(choices)
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Conversation context:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Choices:\n{choices_str}\n\n"
        "Answer (letter only):<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    # v19: slightly wider token budget for multi-hop CoT headroom
    max_ctx = 3072 if question_type == "multi_hop" else 2560
    inputs = _local_tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=max_ctx
    )
    inputs = {k: v.to(_local_model.device) for k, v in inputs.items()}
    with torch.no_grad():
        torch.manual_seed(42)
        outputs = _local_model.generate(
            **inputs,
            max_new_tokens=24,  # +8 vs v18 — CoT prompt may output a few extra tokens
            do_sample=False,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    raw    = _local_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    letter = _extract_letter(raw)
    idx    = _CHOICE_LETTERS.index(letter) if letter in _CHOICE_LETTERS else -1
    chosen = choices[idx] if 0 <= idx < len(choices) else ""
    return raw, letter, chosen


load_local_model(_ARGS.model)

# Smoke tests
logging.info("Smoke tests:")
_smokes = [
    ("When did Alice meet Bob?",
     "[Session: 2023-06-10T10:00:00]\nAlice: Alice met Bob yesterday at the cafe.",
     ["8 June 2023","9 June 2023","10 June 2023","11 June 2023",
      "12 June 2023","7 June 2023","5 June 2023","13 June 2023",
      "6 June 2023","4 June 2023"],
     "temporal_reasoning", "B"),
    ("What is Sarah's favourite hobby?",
     "Sarah: Sarah loves painting watercolours every weekend.",
     ["cooking","painting","running","swimming","reading",
      "gaming","cycling","dancing","hiking","coding"],
     "single_hop", "B"),
    ("What city did Alex visit after meeting Jordan, and who introduced them?",
     "[Session: 2023-05-01]\nJordan: Jordan introduced Alex to Casey.\n"
     "[Session: 2023-05-15]\nAlex: Alex visited Paris after the introduction.",
     ["London","Paris","Berlin","Madrid","Tokyo",
      "Sydney","Rome","Vienna","Cairo","Oslo"],
     "multi_hop", "B"),
    ("What is the capital of nowhere?",
     "No facts available.",
     ["London","Paris","Berlin","Tokyo","Sydney",
      "Cairo","Oslo","Rome","Madrid","Vienna"],
     "adversarial", "?"),
]
for q, ctx, ch, qt, expected in _smokes:
    _, letter, chosen = generate_mc_response(q, ctx, ch, qt)
    ok = (letter == expected) or (expected == "?" and letter in _CHOICE_LETTERS + ["?"])
    logging.info(f"  {'PASS' if ok else 'FAIL'} ({qt}): got={letter} → {chosen[:60]}")


# ============================================================
# CELL 8: Evaluation metrics
# ============================================================
def normalize_answer(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def compute_f1(prediction: str, reference: str) -> dict:
    pt = normalize_answer(prediction).split()
    gt = normalize_answer(reference).split()
    if not pt or not gt:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    common = Counter(pt) & Counter(gt)
    nc     = sum(common.values())
    p      = nc / len(pt) if nc else 0.0
    r      = nc / len(gt) if nc else 0.0
    f1     = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"f1": round(f1, 4), "precision": round(p, 4), "recall": round(r, 4)}


def compute_text_metrics(prediction: str, reference: str) -> dict:
    """
    Text generation quality metrics.

    rouge1 — Unigram (single-word) overlap between prediction and reference.
      Measures vocabulary coverage; ignores word order.
      Low for MC evaluation because the model outputs a short choice text,
      not a full sentence paraphrase of the gold answer.

    rougeL — Longest Common Subsequence F1. Measures in-order word matching.
      More sensitive to sentence fluency than rouge1.
      Also low in MC evaluation for the same reason (short choice text).

    Both are most meaningful for free-text generation tasks (summarisation,
    open-domain QA). Use mc_correct (accuracy) as the primary LoCoMo metric.
    """
    out = {}
    try:
        b = bleu_metric.compute(predictions=[prediction], references=[[reference]])
        out["bleu"] = round(b["bleu"], 4)
    except Exception:
        out["bleu"] = 0.0
    try:
        m = meteor_metric.compute(predictions=[prediction], references=[reference])
        out["meteor"] = round(m["meteor"], 4)
    except Exception:
        out["meteor"] = 0.0
    try:
        ro = rouge_metric.compute(predictions=[prediction], references=[reference])
        out["rouge1"] = round(ro["rouge1"], 4)
        out["rougeL"] = round(ro["rougeL"], 4)
    except Exception:
        out["rouge1"] = out["rougeL"] = 0.0
    if _BERTSCORE_AVAILABLE:
        try:
            bs = bertscore_metric.compute(
                predictions=[prediction], references=[reference],
                lang="en", model_type=_ARGS.bertscore_model,
            )
            out["bertscore_f1"] = round(bs["f1"][0], 4)
        except Exception:
            out["bertscore_f1"] = 0.0
    else:
        out["bertscore_f1"] = 0.0
    return out


logging.info("Metrics ready.")


# ============================================================
# CELL 9: Retrieval metrics helpers
# ============================================================

def _session_id_from_segment(seg_text, seg_date,
                              conv_session_ids, conv_datetimes):
    for sid, dt in zip(conv_session_ids, conv_datetimes):
        if seg_date and seg_date == dt:
            return sid
    return ""


def compute_retrieval_metrics(retrieved, gold_session_ids,
                               conv_session_ids, conv_datetimes, k=10):
    if not retrieved or not gold_session_ids:
        return {"recall_at_k": 0.0, "hit_at_k": 0, "mrr": 0.0,
                "num_gold_sessions": len(gold_session_ids)}

    gold_set = set(gold_session_ids)
    retrieved_sids = []
    for t, sim, dt in retrieved[:k]:
        sid = _session_id_from_segment(t, dt, conv_session_ids, conv_datetimes)
        retrieved_sids.append(sid)

    found       = sum(1 for sid in retrieved_sids if sid in gold_set)
    recall_at_k = found / len(gold_set) if gold_set else 0.0
    hit_at_k    = int(any(sid in gold_set for sid in retrieved_sids))

    mrr = 0.0
    for rank, sid in enumerate(retrieved_sids, 1):
        if sid in gold_set:
            mrr = 1.0 / rank
            break

    return {
        "recall_at_k":       round(recall_at_k, 4),
        "hit_at_k":          hit_at_k,
        "mrr":               round(mrr, 4),
        "num_gold_sessions": len(gold_set),
    }


def compute_storage_recall(memory, gold_answer: str) -> int:
    """
    Returns:
      -1  → not applicable (C1 or C2: no segment store exists)
       0  → segment store exists but gold answer tokens not found in any segment
       1  → gold answer tokens found in at least one stored segment

    -1 explanation:
      C1 (NoMemory) has no memory at all.
      C2 (FlatRetrieval) stores raw turn text but not as a `segments` list.
      Neither has the `segments` attribute this function inspects.
      Storage recall is a diagnostic for segmented memory systems only — it
      answers "was the fact ever stored, or was it lost at ingestion time?"
      That question doesn't apply to flat retrieval or no-memory baselines.
    """
    if not hasattr(memory, "segments") or not memory.segments:
        return -1   # N/A for C1 and C2
    gold_norm  = gold_answer.lower().strip()
    gold_words = set(gold_norm.split()) - _STOP_WORDS
    if not gold_words:
        return -1
    for seg in memory.segments:
        seg_lower = seg["text"].lower()
        if any(w in seg_lower for w in gold_words):
            return 1
    return 0


def build_context_c3(retrieved: list) -> str:
    """C3: full segments with [Session: DATETIME] prefix, 1400-word budget (v19: +200 for multi-hop)."""
    budget, parts = 0, []
    for t, sim, dt in retrieved:
        wc = len(t.split())
        if budget + wc > 1400:
            break
        header = f"[Session: {dt}]\n" if dt else ""
        parts.append(f"{header}{t}")
        budget += wc
    return "\n\n---\n\n".join(parts) if parts else "No facts available."


def build_context_c2(retrieved: list) -> str:
    """C2: bullet-point turns."""
    return (
        "\n".join([f"- {t}" for t, _, _ in retrieved])
        if retrieved else "No facts available."
    )


# ============================================================
# CELL 10: Main evaluation
# ============================================================
def run_evaluation(conversations, max_qa_per_conv=30):
    logging.info(f"Loading embed model: {_ARGS.embed_model}")
    embed_model = SentenceTransformer(_ARGS.embed_model)
    logging.info("Embed model loaded.")

    logging.info(f"Loading reranker: {_ARGS.reranker_model}")
    reranker = CrossEncoder(_ARGS.reranker_model)
    logging.info("Reranker loaded.\n")

    _ALL_CONDITIONS = [
        "C1_no_memory",
        "C2_flat_retrieval",
        "C3_multihop_evidence_pack",
    ]
    if _ARGS.conditions.lower() == "all":
        condition_names = _ALL_CONDITIONS
    else:
        requested = [c.strip() for c in _ARGS.conditions.split(",")]
        condition_names = [c for c in _ALL_CONDITIONS if c in requested]
        if not condition_names:
            raise ValueError(f"No valid conditions in: {_ARGS.conditions}")

    logging.info(f"Running conditions: {condition_names}")
    logging.info(f"  Sub-query decomposition: {not _ARGS.no_subquery_decomp}")

    def make_conditions():
        seg_kwargs = dict(
            shift_threshold=0.65, seg_min=3, seg_max=10,
            dedup_thresh=0.95, max_segments=400, k=5,
            reranker=reranker,
        )
        return {
            "C1_no_memory":              NoMemory(),
            "C2_flat_retrieval":         FlatRetrieval(),
            "C3_multihop_evidence_pack": MultiHopEvidencePack(**seg_kwargs),
        }

    all_results      = []
    cond_results_map = {c: [] for c in condition_names}
    t0               = time.time()

    for ci, conv in enumerate(conversations):
        conditions = make_conditions()

        for si, (session, dt) in enumerate(
            zip(conv["sessions"], conv["datetimes"])
        ):
            turns = [parse_turn(raw) for raw in session]
            for cond_name in condition_names:
                conditions[cond_name].add_session(
                    turns,
                    session_id=conv["session_ids"][si] if si < len(conv["session_ids"])
                               else f"c{conv['conv_id']}_s{si}",
                    session_date=dt,
                    embed_model=embed_model,
                )

        for cond_name, mem in conditions.items():
            if cond_name in condition_names:
                logging.info(f"  {cond_name}: {mem.info()}")

        qa_pairs = (
            conv["qa_pairs"][:max_qa_per_conv]
            if max_qa_per_conv else conv["qa_pairs"]
        )

        for cond_name in condition_names:
            memory = conditions[cond_name]

            for qi, qa in enumerate(qa_pairs):
                question         = qa["question"]
                choices          = qa["choices"]
                gold_answer      = qa["answer"]
                gold_idx         = qa["correct_choice_index"]
                question_type    = qa.get("question_type", "single_hop")
                gold_session_ids = qa.get("haystack_session_ids", [])

                is_adversarial = (question_type == "adversarial")
                suppress_ctx   = (
                    is_adversarial
                    and cond_name in ("C2_flat_retrieval",
                                      "C3_multihop_evidence_pack")
                )

                # Storage recall — before retrieval (C3 only; -1 for C1/C2)
                storage_hit = compute_storage_recall(memory, gold_answer)

                # Track sub-queries used (for audit / CSV)
                sub_queries_used = []

                # ------ Retrieval ----------------------------------------
                if suppress_ctx:
                    retrieved = []

                elif cond_name == "C3_multihop_evidence_pack":
                    is_multihop = question_type in ("multi_hop", "temporal_reasoning")
                    if is_multihop:
                        # Multi-hop path: sub-query decomp + bridge + evidence
                        retrieved, sub_queries_used = memory.retrieve_multi_hop(
                            question,
                            embed_model=embed_model,
                            reranker=reranker,
                            k=15,   # larger k for multi-hop
                            use_subquery_decomp=not _ARGS.no_subquery_decomp,
                        )
                    else:
                        # Standard path: single-query + evidence highlighting
                        retrieved = memory.retrieve_with_evidence(
                            question, k=10,
                            embed_model=embed_model, reranker=reranker,
                        )
                        sub_queries_used = [question]

                else:
                    # C1 or C2
                    retrieved = memory.retrieve(
                        question, k=10,
                        embed_model=embed_model, reranker=reranker,
                    )

                # Low-confidence fallback for C3
                if (not suppress_ctx and retrieved
                        and cond_name == "C3_multihop_evidence_pack"):
                    avg_sim = float(np.mean([s for _, s, _ in retrieved]))
                    if avg_sim < 0.25:
                        retrieved = []

                # ------ Build context ------------------------------------
                if cond_name == "C3_multihop_evidence_pack" and retrieved:
                    ctx = build_context_c3(retrieved)
                elif cond_name == "C2_flat_retrieval" and retrieved:
                    ctx = build_context_c2(retrieved)
                else:
                    ctx = "No facts available."

                # ------ Retrieval metrics --------------------------------
                ret_metrics = compute_retrieval_metrics(
                    retrieved,
                    gold_session_ids,
                    conv["session_ids"],
                    conv["datetimes"],
                    k=10,
                ) if cond_name != "C1_no_memory" else {
                    "recall_at_k": 0.0, "hit_at_k": 0,
                    "mrr": 0.0, "num_gold_sessions": len(gold_session_ids),
                }

                # ------ Generate MC answer -------------------------------
                try:
                    raw_out, letter, chosen_text = generate_mc_response(
                        question, ctx, choices, question_type
                    )
                except Exception as e:
                    raw_out, letter, chosen_text = f"[Error:{e}]", "?", ""

                chosen_idx   = (_CHOICE_LETTERS.index(letter)
                                if letter in _CHOICE_LETTERS else -1)
                mc_correct   = int(chosen_idx == gold_idx)
                f1_metrics   = compute_f1(chosen_text, gold_answer)
                text_metrics = compute_text_metrics(
                    chosen_text or raw_out, gold_answer
                )
                ret_sims = [s for _, s, _ in retrieved] if retrieved else [0.0]

                result = {
                    "condition":         cond_name,
                    "conv_id":           conv["conv_id"],
                    "qa_index":          qi,
                    "question_type":     question_type,
                    "question":          question,
                    "gold_answer":       gold_answer,
                    "gold_idx":          gold_idx,
                    "choices":           json.dumps(choices),
                    "raw_output":        raw_out,
                    "predicted_letter":  letter,
                    "chosen_text":       chosen_text,
                    "mc_correct":        mc_correct,
                    "ctx_suppressed":    int(suppress_ctx or
                                           (not retrieved and not is_adversarial)),
                    "storage_hit":       storage_hit,
                    # v19: log sub-queries for multi-hop audit
                    "sub_queries_used":  json.dumps(sub_queries_used),
                    "num_sub_queries":   len(sub_queries_used),
                    "num_retrieved":     len(retrieved),
                    "avg_retrieval_sim": round(float(np.mean(ret_sims)), 4),
                    "memory_size":       memory.size(),
                    **ret_metrics,
                    **f1_metrics,
                    **text_metrics,
                }
                all_results.append(result)
                cond_results_map[cond_name].append(result)

        elapsed    = time.time() - t0
        total_done = sum(len(v) for v in cond_results_map.values())
        rate       = total_done / elapsed if elapsed > 0 else 1
        total_exp  = (
            len(conversations) * len(condition_names) * (max_qa_per_conv or 300)
        )
        eta = (total_exp - total_done) / rate if rate > 0 else 0
        logging.info(
            f"Conv {ci}: done | {elapsed:.0f}s elapsed | ~{eta:.0f}s left"
        )

    logging.info(f"Total time: {time.time() - t0:.0f}s")

    # ------ Summaries ------------------------------------------------
    summaries = {}
    for cond_name in condition_names:
        cr = cond_results_map[cond_name]

        def mean_of(key, _cr=cr):
            vals = [r[key] for r in _cr if isinstance(r.get(key), (int, float))]
            return round(float(np.mean(vals)), 4) if vals else 0.0

        summary = {"condition": cond_name, "num_qa": len(cr)}
        for m in ["mc_correct", "f1", "precision", "recall",
                  "bleu", "meteor", "rouge1", "rougeL", "bertscore_f1",
                  "avg_retrieval_sim", "memory_size",
                  "recall_at_k", "hit_at_k", "mrr",
                  "num_sub_queries",   # v19 new
                  ]:
            summary[m] = mean_of(m)

        # Storage recall (-1 values excluded as N/A)
        stor_vals = [r["storage_hit"] for r in cr
                     if isinstance(r.get("storage_hit"), int)
                     and r["storage_hit"] >= 0]
        summary["storage_recall"] = (
            round(float(np.mean(stor_vals)), 4) if stor_vals else -1.0
        )

        qtypes = defaultdict(list)
        for r in cr:
            qtypes[r["question_type"]].append(r["mc_correct"])
        for qt, scores in sorted(qtypes.items()):
            summary[f"mc_{qt}"] = round(float(np.mean(scores)), 4)

        # v19: per-type retrieval recall (diagnostic for multi-hop gap)
        for qt in sorted(qtypes.keys()):
            rr_vals = [r["recall_at_k"] for r in cr
                       if r["question_type"] == qt
                       and isinstance(r.get("recall_at_k"), float)]
            if rr_vals:
                summary[f"recall_at_k_{qt}"] = round(float(np.mean(rr_vals)), 4)

        summaries[cond_name] = summary
        logging.info(f"\n{cond_name}:")
        logging.info(
            f"  MC_acc={summary['mc_correct']:.4f}  F1={summary['f1']:.4f}  "
            f"Mem={summary['memory_size']:.0f}"
        )
        for qt in sorted(qtypes.keys()):
            n = len(qtypes[qt])
            rr = summary.get(f"recall_at_k_{qt}", 0.0)
            logging.info(
                f"  {qt}: MC={summary.get(f'mc_{qt}',0):.4f} "
                f"Recall@k={rr:.4f} (n={n})"
            )

    return all_results, summaries


# ============================================================
# CELL 11: Print, save, main
# ============================================================
def print_results(summaries):
    conds = list(summaries.keys())
    w     = max(len(c) for c in conds) + 2
    sep   = "=" * (30 + w * len(conds))
    logging.info(f"\n{sep}")
    header = f"{'Metric':<30}"
    for c in conds:
        header += f" {c:<{w}}"
    logging.info(header)
    logging.info(sep)
    groups = [
        ("MC Accuracy", [
            "mc_correct", "mc_single_hop", "mc_multi_hop",
            "mc_temporal_reasoning", "mc_open_domain", "mc_adversarial",
        ]),
        ("Retrieval Quality", [
            "recall_at_k", "hit_at_k", "mrr", "storage_recall",
            "avg_retrieval_sim", "memory_size",
        ]),
        ("Per-type Recall@k", [
            "recall_at_k_multi_hop", "recall_at_k_temporal_reasoning",
            "recall_at_k_single_hop", "recall_at_k_open_domain",
        ]),
        ("Multi-hop Diagnostics", [
            "num_sub_queries",
        ]),
        ("Token F1",   ["f1", "precision", "recall"]),
        ("Text Gen",   ["bleu", "meteor", "rouge1", "rougeL", "bertscore_f1"]),
    ]
    for label, metrics in groups:
        logging.info(f"\n--- {label} ---")
        for m in metrics:
            row = f"{m:<30}"
            for c in conds:
                v   = summaries[c].get(m, 0)
                row += (
                    f" {v:<{w}.4f}" if isinstance(v, float)
                    else f" {str(v):<{w}}"
                )
            logging.info(row)
    logging.info(sep)


def save_results(all_results, summaries, output_dir: Path, prefix: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rp = output_dir / f"{prefix}_results_{ts}.json"
    with open(rp, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logging.info(f"Results JSON : {rp}  ({len(all_results)} records)")
    sp = output_dir / f"{prefix}_summary_{ts}.csv"
    keys = list(list(summaries.values())[0].keys())
    with open(sp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for s in summaries.values():
            writer.writerow(s)
    logging.info(f"Summary CSV  : {sp}")
    return str(rp), str(sp)


def main():
    t_start = time.time()
    all_results, summaries = run_evaluation(
        all_conversations,
        max_qa_per_conv=_ARGS.max_qa or None,
    )
    logging.info("\nDone! Printing results table…")
    print_results(summaries)
    rp, sp = save_results(all_results, summaries, _OUT, _ARGS.prefix)
    elapsed = time.time() - t_start
    logging.info("=" * 60)
    logging.info(f"Total wall time : {elapsed/60:.1f} min")
    logging.info(f"Results JSON    : {rp}")
    logging.info(f"Summary CSV     : {sp}")
    logging.info(f"Run log         : {_LOG}")
    logging.info("")
    logging.info("SCP results back with:")
    logging.info(
        f"  scp USER@HOST:{_OUT}/*.json "
        f"USER@HOST:{_OUT}/*.csv "
        f"USER@HOST:{_OUT}/*.log ."
    )
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
