"""Select the most 'important' short-worthy segments from a transcript.

Strategy
--------
1. Build candidate windows by walking sentence boundaries and growing each
   window until it reaches the target duration (default 30s, clamped to a
   min/max range).
2. Score every window by information density, hook words, questions, numbers,
   named entities (capitalized tokens) and speaking rate.
3. Greedily pick the top non-overlapping windows (1-3).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .transcription import Transcript, TranscriptSegment

# Words that tend to mark a memorable / punchy moment.
HOOK_WORDS = {
    "amazing", "incredible", "secret", "never", "always", "best", "worst",
    "important", "critical", "surprising", "shocking", "biggest", "powerful",
    "problem", "solution", "mistake", "warning", "avoid", "must", "proven",
    "results", "impact", "breakthrough", "key", "essential", "crucial",
    "remember", "finally", "actually", "truth", "reason", "because", "how",
    "why", "what", "money", "time", "fast", "easy", "free", "new", "first",
    "failure", "success", "risk", "save", "boost", "increase", "reduce",
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "of", "to", "in",
    "on", "at", "for", "with", "as", "by", "from", "into", "about", "is", "are",
    "was", "were", "be", "been", "being", "am", "do", "does", "did", "have",
    "has", "had", "having", "will", "would", "can", "could", "should", "shall",
    "may", "might", "must", "this", "that", "these", "those", "it", "its", "i",
    "you", "he", "she", "we", "they", "me", "him", "her", "us", "them", "my",
    "your", "his", "our", "their", "who", "whom", "which", "there", "here",
    "just", "very", "really", "also", "too", "not", "no", "yes", "up", "down",
    "out", "over", "under", "again", "more", "most", "some", "any", "all",
    "one", "two", "get", "got", "go", "going", "gonna", "like", "know", "think",
    "well", "okay", "ok", "yeah", "um", "uh", "right", "now", "thing", "things",
    "gonna", "want", "make", "made", "see", "said", "say", "says", "let", "lot",
}

WORD_RE = re.compile(r"[A-Za-z']+")
NUMBER_RE = re.compile(r"\b\d+([.,]\d+)?%?\b")


@dataclass
class Candidate:
    start: float
    end: float
    text: str
    score: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def _score_text(text: str, duration: float) -> float:
    tokens = _tokenize(text)
    if not tokens:
        return 0.0

    content = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    unique_content = set(content)

    # Information density: unique meaningful words per second.
    density = len(unique_content) / max(duration, 1.0)

    hooks = sum(1 for t in tokens if t in HOOK_WORDS)
    questions = text.count("?")
    numbers = len(NUMBER_RE.findall(text))
    # Capitalized mid-sentence tokens ~ named entities / products / tools.
    entities = len(re.findall(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-zA-Z]{2,}", text))

    speaking_rate = len(tokens) / max(duration, 1.0)
    # Reward natural speaking pace (~2-4 words/sec), penalise sparse audio.
    rate_bonus = 1.0 if 1.8 <= speaking_rate <= 4.5 else 0.4

    score = (
        density * 6.0
        + hooks * 3.0
        + questions * 2.5
        + numbers * 1.5
        + min(entities, 6) * 1.2
        + len(unique_content) * 0.15
    ) * rate_bonus
    return score


def _split_sentences(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Split transcript segments into sentence-ish units with timestamps."""
    units: list[TranscriptSegment] = []
    for seg in segments:
        if not seg.words:
            units.append(seg)
            continue
        cur_words = []
        for w in seg.words:
            cur_words.append(w)
            if re.search(r"[.!?]$", w.text.strip()):
                units.append(
                    TranscriptSegment(
                        start=cur_words[0].start,
                        end=cur_words[-1].end,
                        text="".join(x.text for x in cur_words).strip(),
                        words=list(cur_words),
                    )
                )
                cur_words = []
        if cur_words:
            units.append(
                TranscriptSegment(
                    start=cur_words[0].start,
                    end=cur_words[-1].end,
                    text="".join(x.text for x in cur_words).strip(),
                    words=list(cur_words),
                )
            )
    return units


def select_segments(
    transcript: Transcript,
    target_duration: float = 30.0,
    min_duration: float = 15.0,
    max_duration: float = 60.0,
    max_clips: int = 3,
) -> list[Candidate]:
    """Return up to ``max_clips`` non-overlapping high-scoring windows."""
    units = _split_sentences(transcript.segments)
    if not units:
        return []

    candidates: list[Candidate] = []
    n = len(units)
    for i in range(n):
        start = units[i].start
        j = i
        # Grow window until it reaches at least the target duration.
        while j < n and (units[j].end - start) < target_duration:
            j += 1
        j = min(j, n - 1)
        end = units[j].end
        # Skip windows that cannot reach a sensible minimum.
        if end - start < min_duration:
            continue
        # Clamp overly long windows back toward the max.
        if end - start > max_duration:
            k = i
            while k < n and (units[k].end - start) <= max_duration:
                k += 1
            k = max(i, k - 1)
            end = units[k].end
            j = k
        text = " ".join(u.text for u in units[i : j + 1]).strip()
        score = _score_text(text, end - start)
        # Slight preference for clips close to the target duration.
        dur_penalty = 1.0 - min(abs((end - start) - target_duration) / target_duration, 0.5)
        candidates.append(Candidate(start=start, end=end, text=text, score=score * dur_penalty))

    candidates.sort(key=lambda c: c.score, reverse=True)

    selected: list[Candidate] = []
    for cand in candidates:
        if len(selected) >= max_clips:
            break
        overlap = any(
            not (cand.end <= s.start or cand.start >= s.end) for s in selected
        )
        if overlap:
            continue
        selected.append(cand)

    # Return in chronological order for a natural viewing sequence.
    selected.sort(key=lambda c: c.start)
    return selected
