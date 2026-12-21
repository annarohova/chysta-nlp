"""Code-switching and linguistic interference metrics for chysta-nlp.

Implements:
- CMI (Code-Mixing Index): message-level and corpus-level (CMI-all / CMI-mixed)
- M-index (Multilingual Index): Gini-based corpus balance across language tags
- I-index (Integration Index): probability of a language switch between adjacent tokens
- LE (Language Entropy): Shannon entropy (in bits) over language tag distribution
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

# Language-independent tag excluded from CMI, M-index, and LE denominators
DEFAULT_UNIV_TAG = "UNIV"


@dataclass(frozen=True, slots=True)
class MessageMetricsResult:
    """Computed code-switching metrics for a single message."""

    total_tokens: int
    lang_tokens: int
    univ_tokens: int
    cmi_score: float
    i_index: float
    is_mixed: bool
    dominant_lang: str | None


@dataclass(frozen=True, slots=True)
class CorpusMetricsResult:
    """Aggregated code-switching metrics across a corpus or role subset."""

    message_count: int
    mixed_message_count: int
    cmi_all: float
    cmi_mixed: float
    m_index: float
    i_index_mean: float
    language_entropy: float
    tag_counts: dict[str, int]


def compute_cmi(
    lang_tags: Sequence[str],
    univ_tag: str = DEFAULT_UNIV_TAG,
) -> float:
    """Compute Code-Mixing Index (CMI) for a single message in [0, 100).

    Formula:
        CMI = (sum(w_i) - max(w_i)) / (n - u) * 100

    where:
        w_i = count of tokens belonging to language tag i (excluding univ_tag)
        n   = total number of tokens
        u   = number of language-independent (UNIV) tokens
    """
    n = len(lang_tags)
    if n == 0:
        return 0.0

    counts = Counter(tag for tag in lang_tags if tag != univ_tag)
    if not counts:
        return 0.0

    lang_total = sum(counts.values())
    if lang_total == 0:
        return 0.0

    max_count = max(counts.values())
    return ((lang_total - max_count) / lang_total) * 100.0


def compute_i_index(
    lang_tags: Sequence[str],
    *,
    ignore_univ: bool = False,
    univ_tag: str = DEFAULT_UNIV_TAG,
) -> float:
    """Compute Integration Index (I-index) for a single token sequence.

    Formula:
        I-index = (1 / (n - 1)) * sum_{i=1}^{n-1} S(l_i, l_{i+1})

    where S(l_i, l_{i+1}) = 1 if l_i != l_{i+1}, else 0.
    """
    seq = [t for t in lang_tags if t != univ_tag] if ignore_univ else list(lang_tags)
    n = len(seq)
    if n < 2:
        return 0.0

    switches = sum(1 for i in range(n - 1) if seq[i] != seq[i + 1])
    return switches / (n - 1)


def compute_m_index(
    tag_counts: dict[str, int],
    *,
    num_languages: int | None = None,
    univ_tag: str = DEFAULT_UNIV_TAG,
) -> float:
    """Compute Multilingual Index (M-index) in [0, 1].

    Formula:
        M-index = (1 - sum(p_j^2)) / ((k - 1) * sum(p_j^2))

    where k > 1 is the number of language layers, and p_j is the proportion
    of tokens in language j among all non-UNIV tokens.
    """
    filtered = {k: v for k, v in tag_counts.items() if k != univ_tag and v > 0}
    total = sum(filtered.values())
    if total == 0:
        return 0.0

    k = num_languages if num_languages is not None else len(filtered)
    if k <= 1:
        return 0.0

    sum_p_sq = sum((count / total) ** 2 for count in filtered.values())
    if sum_p_sq == 0:
        return 0.0

    raw = (1.0 - sum_p_sq) / ((k - 1) * sum_p_sq)
    # Clamp slight floating-point drift
    return max(0.0, min(1.0, raw))


def compute_language_entropy(
    tag_counts: dict[str, int],
    *,
    univ_tag: str = DEFAULT_UNIV_TAG,
) -> float:
    """Compute Language Entropy (LE) in bits.

    Formula:
        LE = - sum(p_i * log2(p_i))
    """
    filtered = [v for k, v in tag_counts.items() if k != univ_tag and v > 0]
    total = sum(filtered)
    if total == 0:
        return 0.0

    entropy = 0.0
    for count in filtered:
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def score_message(
    lang_tags: Sequence[str],
    *,
    univ_tag: str = DEFAULT_UNIV_TAG,
    ignore_univ_for_i_index: bool = True,
) -> MessageMetricsResult:
    """Calculate all message-level metrics for a single sequence of language tags."""
    total_tokens = len(lang_tags)
    lang_counts = Counter(tag for tag in lang_tags if tag != univ_tag)
    lang_tokens = sum(lang_counts.values())
    univ_tokens = total_tokens - lang_tokens

    cmi_score = compute_cmi(lang_tags, univ_tag=univ_tag)
    i_index = compute_i_index(
        lang_tags,
        ignore_univ=ignore_univ_for_i_index,
        univ_tag=univ_tag,
    )
    dominant_lang = lang_counts.most_common(1)[0][0] if lang_counts else None
    is_mixed = len(lang_counts) > 1

    return MessageMetricsResult(
        total_tokens=total_tokens,
        lang_tokens=lang_tokens,
        univ_tokens=univ_tokens,
        cmi_score=cmi_score,
        i_index=i_index,
        is_mixed=is_mixed,
        dominant_lang=dominant_lang,
    )


def score_corpus(
    messages_tags: Iterable[Sequence[str]],
    *,
    univ_tag: str = DEFAULT_UNIV_TAG,
    ignore_univ_for_i_index: bool = True,
) -> CorpusMetricsResult:
    """Aggregate CMI-all, CMI-mixed, M-index, I-index, and LE over a corpus."""
    total_counts: Counter[str] = Counter()
    cmi_scores: list[float] = []
    mixed_cmi_scores: list[float] = []
    i_indices: list[float] = []

    for tags in messages_tags:
        res = score_message(
            tags,
            univ_tag=univ_tag,
            ignore_univ_for_i_index=ignore_univ_for_i_index,
        )
        cmi_scores.append(res.cmi_score)
        if res.is_mixed:
            mixed_cmi_scores.append(res.cmi_score)
        i_indices.append(res.i_index)
        total_counts.update(tags)

    msg_count = len(cmi_scores)
    if msg_count == 0:
        return CorpusMetricsResult(
            message_count=0,
            mixed_message_count=0,
            cmi_all=0.0,
            cmi_mixed=0.0,
            m_index=0.0,
            i_index_mean=0.0,
            language_entropy=0.0,
            tag_counts={},
        )

    cmi_all = sum(cmi_scores) / msg_count
    cmi_mixed = sum(mixed_cmi_scores) / len(mixed_cmi_scores) if mixed_cmi_scores else 0.0
    i_index_mean = sum(i_indices) / msg_count
    counts_dict = dict(total_counts)

    return CorpusMetricsResult(
        message_count=msg_count,
        mixed_message_count=len(mixed_cmi_scores),
        cmi_all=cmi_all,
        cmi_mixed=cmi_mixed,
        m_index=compute_m_index(counts_dict, univ_tag=univ_tag),
        i_index_mean=i_index_mean,
        language_entropy=compute_language_entropy(counts_dict, univ_tag=univ_tag),
        tag_counts=counts_dict,
    )
