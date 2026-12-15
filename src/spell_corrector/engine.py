from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .corpus import DEFAULT_BIGRAMS, DEFAULT_WEIGHTED_LEXICON
from .distance import damerau_levenshtein, edits_distance_one, generate_delete_keys

WORD_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
STREAM_TOKEN_RE = re.compile(r"([A-Za-z]+(?:'[A-Za-z]+)?)")

# Noisy-channel error penalty per edit step: P(typo | candidate) ~ ERROR_STEP ^ dist
ERROR_STEP_PROB = 0.015


@dataclass(frozen=True, slots=True)
class CandidateScore:
    word: str
    edit_distance: int
    frequency: int
    log_score: float


@dataclass(frozen=True, slots=True)
class SpellCorrectionResult:
    original: str
    corrected: str
    changed: bool
    edit_distance: int
    candidates: tuple[CandidateScore, ...]


def preserve_case_pattern(original: str, replacement: str) -> str:
    """Transfers ALL-CAPS or Title-Case style from `original` to `replacement`."""
    if not original or not replacement:
        return replacement
    if len(original) > 1 and original.isupper():
        return replacement.upper()
    if original[0].isupper() and original[1:].islower():
        return replacement.capitalize()
    return replacement


class SpellCorrector:
    """
    Hybrid SymSpell Symmetric-Delete + Bayesian Noisy-Channel Spell Corrector:
    1. Indexes every dictionary entry by its 0..2 character deletions (`_delete_index`)
       so edit-distance <= 2 lookup runs in O(L^2) deletes rather than 300,000+ brute
       force 2-edit alphabet expansions!
    2. Scores candidates via log P(w | prev_word) + log P(observed | w, distance).
    """

    def __init__(
        self, use_default_corpus: bool = True, max_edit_distance: int = 2
    ) -> None:
        self.max_edit_distance = max(1, min(2, max_edit_distance))
        self.unigrams: Counter[str] = Counter()
        self.bigrams: Counter[tuple[str, str]] = Counter()
        self._delete_index: dict[str, set[str]] = {}
        self._total_tokens = 0

        if use_default_corpus:
            for word, count in DEFAULT_WEIGHTED_LEXICON.items():
                self._add_word_count(word.lower(), count)
            for pair, count in DEFAULT_BIGRAMS.items():
                self.bigrams[pair] += count

    def _add_word_count(self, word: str, count: int) -> None:
        if not word or count <= 0:
            return
        is_new = word not in self.unigrams
        self.unigrams[word] += count
        self._total_tokens += count

        if is_new:
            for del_key in generate_delete_keys(word, self.max_edit_distance):
                bucket = self._delete_index.get(del_key)
                if bucket is None:
                    self._delete_index[del_key] = {word}
                else:
                    bucket.add(word)

    def train_from_text(self, text: str) -> int:
        """Ingests raw prose into unigram and bigram frequency tables."""
        tokens = [m.group(0).lower() for m in WORD_TOKEN_RE.finditer(text)]
        for tok in tokens:
            self._add_word_count(tok, 1)
        for prev_w, curr_w in zip(tokens[:-1], tokens[1:], strict=False):
            self.bigrams[(prev_w, curr_w)] += 1
        return len(tokens)

    def train_from_file(self, path: str | Path) -> int:
        content = Path(path).read_text(encoding="utf-8", errors="ignore")
        return self.train_from_text(content)

    def vocabulary_size(self) -> int:
        return len(self.unigrams)

    def word_probability(self, word: str, prev_word: str | None = None) -> float:
        """Computes smoothed unigram P(w) or interpolated P(w | prev_word)."""
        total = max(1, self._total_tokens)
        vocab = max(1, len(self.unigrams))
        uni_prob = (self.unigrams.get(word, 0) + 0.5) / (total + 0.5 * vocab)

        if not prev_word:
            return uni_prob

        prev_low = prev_word.lower()
        prev_count = self.unigrams.get(prev_low, 0)
        bi_count = self.bigrams.get((prev_low, word), 0)
        if prev_count > 0 and bi_count > 0:
            bi_prob = bi_count / prev_count
            return 0.65 * bi_prob + 0.35 * uni_prob

        return uni_prob

    def _gather_candidates(self, query_lower: str) -> dict[str, int]:
        """
        Retrieves valid dictionary candidates within `max_edit_distance` paired
        with their exact Damerau-Levenshtein edit distance.
        """
        candidates: dict[str, int] = {}

        if query_lower in self.unigrams:
            candidates[query_lower] = 0

        # SymSpell O(L^2) delete-index lookup covers all edit-distance 1 & 2 words
        for del_key in generate_delete_keys(query_lower, self.max_edit_distance):
            matched_words = self._delete_index.get(del_key)
            if not matched_words:
                continue
            for cand in matched_words:
                if cand in candidates:
                    continue
                if abs(len(cand) - len(query_lower)) > self.max_edit_distance:
                    continue
                dist = damerau_levenshtein(query_lower, cand)
                if dist <= self.max_edit_distance:
                    candidates[cand] = dist

        # Short-word direct distance-1 fallback guard
        if not candidates and len(query_lower) <= 4:
            for e1 in edits_distance_one(query_lower):
                if e1 in self.unigrams:
                    candidates[e1] = 1

        return candidates

    def suggest(
        self,
        word: str,
        top_k: int = 5,
        prev_word: str | None = None,
    ) -> list[CandidateScore]:
        """Returns top-k Bayesian noisy-channel ranked spelling suggestions."""
        clean = word.strip()
        if not clean:
            return []

        lower = clean.lower()
        cand_map = self._gather_candidates(lower)
        if not cand_map:
            return [
                CandidateScore(
                    word=lower,
                    edit_distance=0,
                    frequency=0,
                    log_score=-99.0,
                )
            ]

        scored: list[CandidateScore] = []
        for cand, dist in cand_map.items():
            lm_prob = self.word_probability(cand, prev_word)
            channel_prob = 0.96 if dist == 0 else (ERROR_STEP_PROB**dist)
            log_score = round(math.log(lm_prob) + math.log(channel_prob), 4)
            scored.append(
                CandidateScore(
                    word=cand,
                    edit_distance=dist,
                    frequency=self.unigrams[cand],
                    log_score=log_score,
                )
            )

        scored.sort(
            key=lambda s: (s.log_score, s.frequency, -s.edit_distance),
            reverse=True,
        )
        return scored[: max(1, top_k)]

    def correct_word(
        self,
        word: str,
        prev_word: str | None = None,
        top_k: int = 5,
    ) -> SpellCorrectionResult:
        """Corrects a single word while preserving ALL-CAPS / Title-Case formatting."""
        # Skip short ALL-CAPS technical acronyms (e.g., TCP, UDP, DNS, API, SQL)
        if len(word) <= 4 and len(word) >= 2 and word.isupper():
            return SpellCorrectionResult(
                original=word,
                corrected=word,
                changed=False,
                edit_distance=0,
                candidates=(),
            )

        ranked = self.suggest(word, top_k=top_k, prev_word=prev_word)
        if not ranked:
            return SpellCorrectionResult(
                original=word,
                corrected=word,
                changed=False,
                edit_distance=0,
                candidates=(),
            )

        best = ranked[0]
        formatted = preserve_case_pattern(word, best.word)
        return SpellCorrectionResult(
            original=word,
            corrected=formatted,
            changed=(formatted != word),
            edit_distance=best.edit_distance,
            candidates=tuple(ranked),
        )

    def correct_text(self, text: str) -> str:
        """
        Corrects an entire sentence or multi-line document while keeping punctuation,
        numbers, whitespace, and bigram word context intact.
        """
        parts = STREAM_TOKEN_RE.split(text)
        out: list[str] = []
        prev_word: str | None = None

        for idx, segment in enumerate(parts):
            if idx % 2 == 1 and segment:
                res = self.correct_word(segment, prev_word=prev_word, top_k=3)
                out.append(res.corrected)
                prev_word = res.corrected.lower()
            else:
                out.append(segment)
                if any(ch in segment for ch in ".!?\n"):
                    prev_word = None

        return "".join(out)
