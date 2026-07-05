"""Generate clickbait metadata (title, description, tags) for each Short.

Uses Azure OpenAI (authenticated with Microsoft Entra ID) when an endpoint and
deployment are configured, and falls back to transcript-driven heuristics
otherwise. All outputs respect the YouTube limits requested:
- Title:       <= 90 characters
- Description:  <= 3200 characters
- Tags:         comma-separated, no '#'
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass

from .analyzer import STOPWORDS

TITLE_MAX = 90
DESC_MAX = 3200
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+")

# Extra low-value words to keep out of titles/tags (question/filler words and
# common contractions that survive the base stopword list).
EXTRA_STOP = {
    "what", "why", "how", "when", "where", "who", "let", "lets", "im", "ive",
    "dont", "doesnt", "cant", "thats", "theres", "youre", "were", "going",
    "want", "wanted", "use", "used", "using", "tell", "telling", "give",
    "given", "maybe", "good", "great", "really", "actually", "basically",
    "thing", "things", "stuff", "kind", "sort", "bit", "way", "ways", "need",
    "needs", "look", "looking", "come", "comes", "put", "take", "takes",
    "run", "running", "check", "please", "could", "would", "should", "lot",
    "yeah", "okay", "gonna", "wanna", "something", "someone", "everything",
}

CLICKBAIT_TEMPLATES = [
    "The {kw} Secret Nobody Told You",
    "Why {kw} Changes Everything",
    "{kw}: What You NEED To Know",
    "This {kw} Trick Actually Works",
    "The Truth About {kw}",
    "Stop Doing {kw} Wrong",
    "{kw} Explained In 30 Seconds",
    "You're Doing {kw} All Wrong",
]


@dataclass
class ShortMetadata:
    title: str
    description: str
    tags: str  # comma-separated, no '#'


def _clean_token(t: str) -> str:
    return t.strip("'-").lower()


def _keywords(text: str, top: int = 12) -> list[str]:
    tokens = [_clean_token(w) for w in WORD_RE.findall(text)]
    content = [
        t
        for t in tokens
        if t not in STOPWORDS
        and t not in EXTRA_STOP
        and len(t) > 2
        and "'" not in t
    ]
    unigrams = Counter(content)

    # Bigrams of consecutive content words.
    bigrams: Counter = Counter()
    for a, b in zip(content, content[1:]):
        bigrams[f"{a} {b}"] += 1

    ranked: list[str] = []
    for phrase, _ in bigrams.most_common(top):
        if bigrams[phrase] > 1:
            ranked.append(phrase)
    for word, _ in unigrams.most_common(top * 2):
        if word not in " ".join(ranked):
            ranked.append(word)
        if len(ranked) >= top:
            break
    return ranked[:top]


def _titlecase_phrase(phrase: str) -> str:
    return " ".join(w.capitalize() for w in phrase.split())


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,.;:-")


def _heuristic_metadata(segment_text: str, video_title_hint: str) -> ShortMetadata:
    kws = _keywords(segment_text)
    primary = _titlecase_phrase(kws[0]) if kws else (video_title_hint or "This")

    # Pick the template that best fits within the char budget.
    title = ""
    for tmpl in CLICKBAIT_TEMPLATES:
        cand = tmpl.format(kw=primary)
        if len(cand) <= TITLE_MAX:
            title = cand
            break
    if not title:
        title = _clip(f"{primary}: What You NEED To Know", TITLE_MAX)

    # Description: hook + 2-3 sentence summary from the transcript itself.
    sentences = re.split(r"(?<=[.!?])\s+", segment_text.strip())
    summary = " ".join(sentences[:4]).strip()
    hook = f"{primary} — here's the part everyone rewinds. 👀"
    lines = [
        hook,
        "",
        summary,
        "",
        "▶ Watch the full breakdown and let me know your thoughts in the comments!",
        "",
        "If this helped, LIKE & SUBSCRIBE for more.",
    ]
    description = _clip("\n".join(lines), DESC_MAX)

    # Tags: keywords + a few evergreen shorts tags, comma separated, no '#'.
    tag_pool = kws + [
        "shorts", "youtube shorts", "viral", "explained", "tutorial",
        video_title_hint.lower() if video_title_hint else "",
    ]
    seen: set[str] = set()
    tags: list[str] = []
    for t in tag_pool:
        t = t.strip().lstrip("#").strip()
        if t and t not in seen and len(t) <= 60:
            seen.add(t)
            tags.append(t)
    tags_str = ", ".join(tags[:20])
    # Keep the tag string within YouTube's ~500 char limit.
    while len(tags_str) > 480 and tags:
        tags.pop()
        tags_str = ", ".join(tags)

    return ShortMetadata(title=title, description=description, tags=tags_str)


def _azure_openai_metadata(
    segment_text: str,
    video_title_hint: str,
    endpoint: str,
    deployment: str,
    api_version: str,
) -> ShortMetadata:
    """Call Azure OpenAI using a Microsoft Entra ID bearer token (no API key)."""
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    from openai import AzureOpenAI

    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://cognitiveservices.azure.com/.default",
    )
    client = AzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=token_provider,
        api_version=api_version,
    )
    prompt = (
        "You are a viral YouTube Shorts strategist. Based on the transcript "
        "excerpt below, craft metadata for a single Short.\n\n"
        "Return STRICT JSON with keys: title, description, tags.\n"
        f"- title: an irresistible clickbait title, MAX {TITLE_MAX} characters, no hashtags.\n"
        f"- description: engaging, MAX {DESC_MAX} characters, may include emojis, no hashtags.\n"
        "- tags: 12-20 relevant keywords as a single comma-separated string, "
        "NO '#' symbols.\n\n"
        f"Video topic hint: {video_title_hint or 'n/a'}\n\n"
        f"Transcript excerpt:\n\"\"\"\n{segment_text[:4000]}\n\"\"\""
    )
    resp = client.chat.completions.create(
        model=deployment,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        response_format={"type": "json_object"},
    )
    data = json.loads(resp.choices[0].message.content)
    title = _clip(str(data.get("title", "")).replace("#", ""), TITLE_MAX)
    description = _clip(str(data.get("description", "")).replace("#", ""), DESC_MAX)
    tags_raw = data.get("tags", "")
    if isinstance(tags_raw, list):
        tags_raw = ", ".join(str(t) for t in tags_raw)
    tags = ", ".join(
        t.strip().lstrip("#").strip()
        for t in str(tags_raw).split(",")
        if t.strip()
    )
    if not title:
        raise ValueError("empty title from model")
    return ShortMetadata(title=title, description=description, tags=tags)


def generate_metadata(
    segment_text: str,
    video_title_hint: str = "",
    azure_endpoint: str | None = None,
    azure_deployment: str | None = None,
    api_version: str = "2024-10-21",
) -> ShortMetadata:
    """Generate metadata, preferring Azure OpenAI (Entra ID) when configured.

    Falls back to offline heuristics if Azure OpenAI is not configured or the
    call fails. Configuration may be passed directly or via environment
    variables ``AZURE_OPENAI_ENDPOINT`` and ``AZURE_OPENAI_DEPLOYMENT``.
    """
    endpoint = azure_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
    deployment = azure_deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
    version = os.environ.get("AZURE_OPENAI_API_VERSION", api_version)
    if endpoint and deployment:
        try:
            return _azure_openai_metadata(
                segment_text, video_title_hint, endpoint, deployment, version
            )
        except Exception:
            # Any auth/API/parse failure falls back to heuristics.
            pass
    return _heuristic_metadata(segment_text, video_title_hint)
