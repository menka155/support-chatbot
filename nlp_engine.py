"""NLP engine: NLTK preprocessing, TF-IDF intent matching and context tracking."""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import nltk
import numpy as np
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config

logger = logging.getLogger(__name__)
nltk.data.path.insert(0, str(config.NLTK_DATA_DIR))

# --------------------------------------------------------------------------
# NLTK resource handling (safe download + offline fallbacks)
# --------------------------------------------------------------------------
_FALLBACK_STOPWORDS = frozenset(
    "a an the and or but if of at by for with about to from in out on off over "
    "under is are was were be been being am do does did doing have has had i me "
    "my myself we our you your he she it its they them their what which who whom "
    "this that these those how when where why can could will would should shall "
    "may might just so than too very there here as into up down then once some "
    "any all each s t".split()
)
_KEEP_WORDS = frozenset({"not", "no", "nor", "cannot"})  # negations carry meaning
_EXTRA_STOPWORDS = frozenset({"please", "kindly", "pls", "want", "need", "tell",
                              "know", "let"})
_IRREGULAR = {"paid": "pay", "sent": "send", "bought": "buy", "got": "get",
              "cancelled": "cancel", "cancelling": "cancel"}


def _probe_ok(probe: Callable[[], Any]) -> bool:
    try:
        probe()
        return True
    except (LookupError, OSError):
        return False


def _ensure_nltk(packages: Sequence[str], probe: Callable[[], Any]) -> bool:
    """Return True if the resource works; try a local download if allowed."""
    if _probe_ok(probe):
        return True
    if not config.NLTK_AUTO_DOWNLOAD:
        return False
    for pkg in packages:
        try:
            config.NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
            nltk.download(pkg, download_dir=str(config.NLTK_DATA_DIR), quiet=True)
        except Exception as exc:  # network down, permissions, etc.
            logger.warning("NLTK download of %r failed: %s", pkg, exc)
            continue
        if _probe_ok(probe):
            return True
    return False


def _rule_lemma(word: str) -> str:
    """Tiny rule-based lemmatizer/stemmer used when WordNet is unavailable."""
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    else:
        for suffix in ("ing", "ed"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                stem = word[: -len(suffix)]
                if stem[-1] == stem[-2] and stem[-1] in "bdgmnprt":
                    stem = stem[:-1]
                word = stem
                break
        else:
            if word.endswith("sses"):
                word = word[:-2]
            elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
                word = word[:-1]
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


class TextPreprocessor:
    """Lowercase, tokenize, strip punctuation/stopwords and lemmatize."""

    _tokenizer = RegexpTokenizer(r"[a-z0-9]+")

    def __init__(self) -> None:
        self._stopwords = self._load_stopwords()
        self._lemmatizer = self._load_lemmatizer()

    @staticmethod
    def _load_stopwords() -> frozenset:
        from nltk.corpus import stopwords

        if _ensure_nltk(["stopwords"], lambda: stopwords.words("english")):
            words = set(stopwords.words("english"))
        else:
            logger.warning("NLTK stopwords unavailable; using built-in list.")
            words = set(_FALLBACK_STOPWORDS)
        return frozenset((words - _KEEP_WORDS) | _EXTRA_STOPWORDS)

    @staticmethod
    def _load_lemmatizer() -> Optional[Any]:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        if _ensure_nltk(["wordnet", "omw-1.4"], lambda: lemmatizer.lemmatize("tests")):
            return lemmatizer
        logger.warning("WordNet unavailable; using rule-based lemmatizer.")
        return None

    def _lemma(self, word: str) -> str:
        if self._lemmatizer is None:
            return _rule_lemma(word)
        try:
            return self._lemmatizer.lemmatize(self._lemmatizer.lemmatize(word, "v"), "n")
        except LookupError:
            return _rule_lemma(word)

    def raw_words(self, text: str) -> List[str]:
        """Lowercased word tokens without punctuation (stopwords kept)."""
        text = text.lower().replace("\u2019", "'")
        text = re.sub(r"\bcan't\b", "can not", text)
        text = re.sub(r"\bwon't\b", "will not", text)
        text = re.sub(r"n't\b", " not", text)
        text = re.sub(r"'(?:s|re|ve|ll|d|m)\b", "", text)
        text = text.replace("'", "")
        return self._tokenizer.tokenize(text)

    def tokens(self, text: str) -> List[str]:
        """Content-word lemmas (stopwords and 1-letter tokens removed)."""
        return [
            self._lemma(w)
            for w in self.raw_words(text)
            if w not in self._stopwords and (len(w) > 1 or w.isdigit())
        ]


# --------------------------------------------------------------------------
# Conversation context
# --------------------------------------------------------------------------
@dataclass
class ConversationContext:
    """Per-session state used to resolve follow-up questions."""

    topic: Optional[str] = None
    last_intent: Optional[str] = None
    last_tokens: List[str] = field(default_factory=list)
    turns: Deque[Tuple[str, Optional[str]]] = field(
        default_factory=lambda: deque(maxlen=config.CONTEXT_TURNS)
    )
    last_seen: float = field(default_factory=time.time)


class ContextStore:
    """Thread-safe in-memory session store with TTL and size cap."""

    def __init__(self, ttl: int = config.SESSION_TTL_SECONDS,
                 max_sessions: int = config.MAX_SESSIONS) -> None:
        self._data: Dict[str, ConversationContext] = {}
        self._ttl, self._max = ttl, max_sessions
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Tuple[ConversationContext, bool]:
        """Return (context, created_now)."""
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._data.items() if now - v.last_seen > self._ttl]
            for key in expired:
                del self._data[key]
            if len(self._data) >= self._max:
                oldest = min(self._data, key=lambda k: self._data[k].last_seen)
                del self._data[oldest]
            ctx = self._data.get(session_id)
            created = ctx is None
            if ctx is None:
                ctx = self._data[session_id] = ConversationContext()
            ctx.last_seen = now
            return ctx, created


# --------------------------------------------------------------------------
# Chat engine
# --------------------------------------------------------------------------
@dataclass
class BotReply:
    """Result of one chatbot turn."""

    response: str
    intent: str
    topic: Optional[str]
    confidence: float
    is_followup: bool
    suggestions: List[str]


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:  # leave unknown placeholders intact
        return "{" + key + "}"


_FOLLOWUP_WORDS = frozenset({"that", "this", "it", "those", "these", "they", "them",
                             "its", "also", "else", "too", "same", "one", "ones"})
_FOLLOWUP_PHRASES = ("what about", "how about", "and what", "and how", "what if")


class ChatEngine:
    """TF-IDF + cosine-similarity FAQ matcher with follow-up awareness."""

    def __init__(self, faqs: List[Dict[str, Any]]) -> None:
        if not faqs:
            raise ValueError("ChatEngine requires at least one FAQ entry.")
        self.faqs = faqs
        self.pre = TextPreprocessor()
        self._by_intent = {f["intent"]: f for f in faqs}

        docs: List[str] = []
        owners: List[int] = []
        for idx, faq in enumerate(faqs):
            for question in faq["questions"]:
                toks = self.pre.tokens(question)
                if toks:
                    docs.append(" ".join(toks))
                    owners.append(idx)
        if not docs:
            raise ValueError("No usable FAQ questions after preprocessing.")
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(docs)
        self.owners = np.array(owners)

        seen: set = set()
        self._default_suggestions: List[str] = []
        for faq in faqs:
            if faq["topic"] not in seen and faq["topic"] not in ("smalltalk", "support"):
                seen.add(faq["topic"])
                self._default_suggestions.append(faq["questions"][0])
        self._default_suggestions = self._default_suggestions[:4]

    # ---- scoring --------------------------------------------------------
    def _scores(self, tokens: Sequence[str]) -> np.ndarray:
        """Per-intent max cosine similarity for the given tokens."""
        scores = np.zeros(len(self.faqs))
        vec = self.vectorizer.transform([" ".join(tokens)])
        if vec.nnz == 0:
            return scores
        sims = cosine_similarity(vec, self.matrix).ravel()
        np.maximum.at(scores, self.owners, sims)
        return scores

    def _is_followup(self, text: str, words: List[str], tokens: List[str],
                     ctx: ConversationContext, best_standalone: float) -> bool:
        if ctx.last_intent is None or ctx.topic is None:
            return False
        if best_standalone >= config.FOLLOWUP_STANDALONE_SCORE:
            return False
        if set(words) & _FOLLOWUP_WORDS:
            return True
        if any(p in text for p in _FOLLOWUP_PHRASES):
            return True
        return len(tokens) <= 2

    def _format(self, template: str) -> str:
        return template.format_map(_SafeDict(
            company=config.COMPANY_NAME, email=config.SUPPORT_EMAIL,
            phone=config.SUPPORT_PHONE))

    def _fallback(self, confidence: float, followup: bool) -> BotReply:
        text = self._format(
            "Sorry, I couldn't find an answer to that. Could you rephrase it? "
            "You can also reach our team at {email} or {phone}.")
        return BotReply(text, "fallback", None, round(confidence, 4), followup,
                        list(self._default_suggestions))

    # ---- public API -----------------------------------------------------
    def respond(self, message: str, ctx: ConversationContext) -> BotReply:
        """Answer ``message`` and update ``ctx`` with the new conversation state."""
        text = message.strip()
        words = self.pre.raw_words(text)
        tokens = self.pre.tokens(text)

        # Nothing the model knows -> fallback (prevents gibberish from inheriting
        # the previous turn's context and matching with a false 100% score).
        vocab = self.vectorizer.vocabulary_
        if not any(t in vocab for t in tokens):
            ctx.turns.append((text, "fallback"))
            return self._fallback(0.0, False)

        base = self._scores(tokens)
        followup = self._is_followup(text.lower(), words, tokens, ctx, float(base.max()))
        scores = base
        if followup:
            aug = self._scores(tokens * 2 + ctx.last_tokens)
            boost = np.array([config.TOPIC_BOOST if f["topic"] == ctx.topic else 0.0
                              for f in self.faqs])
            scores = np.maximum(base, aug + boost * (aug > 0))

        best = int(scores.argmax())
        confidence = float(min(scores[best], 1.0))
        if confidence < config.CONFIDENCE_LOW:
            ctx.turns.append((text, "fallback"))
            return self._fallback(confidence, followup)

        faq = self.faqs[best]
        answer = self._format(faq["answer"])
        if confidence < config.CONFIDENCE_HIGH:
            answer = "I think this is what you're asking about:\n" + answer

        # Update context (small talk never changes the active topic).
        ctx.last_intent = faq["intent"]
        if faq["topic"] != "smalltalk":
            ctx.topic = faq["topic"]
            ctx.last_tokens = (list(dict.fromkeys(tokens + ctx.last_tokens))[:8]
                               if followup else list(tokens))
        ctx.turns.append((text, faq["intent"]))

        order = np.argsort(-scores)
        suggestions = [self.faqs[i]["questions"][0] for i in order
                       if i != best and scores[i] > 0.08
                       and self.faqs[i]["topic"] != "smalltalk"][:3]
        return BotReply(answer, faq["intent"], faq["topic"], round(confidence, 4),
                        followup, suggestions)

    def hydrate(self, ctx: ConversationContext, rows: List[Dict[str, Any]]) -> None:
        """Rebuild context from logged turns (e.g. after a server restart)."""
        for row in rows:
            intent, msg = row.get("matched_intent"), row["user_message"]
            ctx.turns.append((msg, intent))
            faq = self._by_intent.get(intent or "")
            if faq:
                ctx.last_intent = faq["intent"]
                if faq["topic"] != "smalltalk":
                    ctx.topic = faq["topic"]
                    ctx.last_tokens = self.pre.tokens(msg)
