"""
句子分句与关键词筛选模块
========================
功能：
1. 将年报文本按中文标点分句（仅以 。！？ 为句子边界，不用 \\n）
2. 逐句匹配关键词词典，筛选候选句
3. 为每个候选句提取上下文窗口（前后各N句）
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from keywords import ALL_KEYWORDS, CATEGORIES


_SENTENCE_END = re.compile(r"[。！？；]")
_NEWLINE_PAT = re.compile(r"[\r\n]+")
_BLANK_PAT = re.compile(r"[\t ]+")


@dataclass
class CandidateSentence:
    sentence_index: int
    text: str
    matched_keywords: list[str]
    matched_categories: list[str]
    line_start: int
    line_end: int

    stock_id: str = ""
    year: str = ""
    source_file: str = ""

    context_before: list[str] = field(default_factory=list)
    context_after: list[str] = field(default_factory=list)
    full_context: str = ""


def split_sentences(text: str) -> list[str]:
    """
    中文分句：仅以 。！？ 作为句子边界。
    年报中的 \\n 只是排版换行，不能作为句子边界，
    否则会把"公司积极推进\\n数字化转型"切成两个不完整的片段。
    
    使用 finditer 定位每个句末标点，保证输出句子完整、包含句末标点。
    """
    normalized = re.sub(r"\n\s*\n", "。", text)
    normalized = _NEWLINE_PAT.sub("", normalized)
    normalized = re.sub(r"。{2,}", "。", normalized)

    result: list[str] = []
    start = 0

    for m in _SENTENCE_END.finditer(normalized):
        end = m.end()
        raw = normalized[start:end]
        parts = _BLANK_PAT.split(raw)
        parts = [p for p in parts if p]
        sentence = "".join(parts)
        if sentence and sentence != "。" and not re.fullmatch(r"[。，、；：！？\s]+", sentence):
            result.append(sentence)
        start = end

    if start < len(normalized):
        tail = normalized[start:]
        tail = _BLANK_PAT.sub("", tail)
        if tail and tail != "。" and not re.fullmatch(r"[。，、；：！？\s]+", tail):
            result.append(tail)

    return result


def _match_keywords(sentence: str) -> tuple[list[str], list[str]]:
    matched_kw: list[str] = []
    matched_cat: list[str] = []
    for cat in CATEGORIES:
        for kw in cat.keywords:
            if kw in sentence:
                if kw not in matched_kw:
                    matched_kw.append(kw)
                if cat.name not in matched_cat:
                    matched_cat.append(cat.name)
    return matched_kw, matched_cat


def _build_context(
    all_sentences: list[str],
    idx: int,
    window: int = 3,
) -> tuple[list[str], list[str], str]:
    before = all_sentences[max(0, idx - window):idx]
    after = all_sentences[idx + 1:idx + 1 + window]
    parts = before + [all_sentences[idx]] + after
    full = "。".join(parts)
    return before, after, full


def extract_candidates(
    text: str,
    context_window: int = 3,
) -> list[CandidateSentence]:
    sentences = split_sentences(text)
    candidates: list[CandidateSentence] = []

    for idx, sent in enumerate(sentences):
        matched_kw, matched_cat = _match_keywords(sent)
        if not matched_kw:
            continue

        before, after, full_ctx = _build_context(sentences, idx, context_window)

        candidates.append(CandidateSentence(
            sentence_index=idx,
            text=sent,
            matched_keywords=matched_kw,
            matched_categories=matched_cat,
            line_start=idx,
            line_end=idx,
            context_before=before,
            context_after=after,
            full_context=full_ctx,
        ))

    return candidates


def extract_candidates_from_file(
    filepath: str,
    context_window: int = 3,
    stock_id: str = "",
    year: str = "",
) -> list[CandidateSentence]:
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    source_name = str(Path(filepath).name)
    candidates = extract_candidates(text, context_window)
    for c in candidates:
        c.stock_id = stock_id
        c.year = year
        c.source_file = source_name
    return candidates
