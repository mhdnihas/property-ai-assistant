"""Instant replies for small talk ("hi", "thanks", "who are you?") without retrieval or an LLM call.

Why: greetings carry no property question, so searching the index and calling a
rate-limited free LLM only adds latency and spends quota. A deterministic reply is
instant, free and consistent.

Rule: only messages that are *entirely* small talk are handled here. "Hi, villas in
Riyadh under 2M" still goes to the RAG pipeline, so real questions are never swallowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PUNCT = re.compile(r"[^\w\s؀-ۿ]")  # keep letters/digits/_ and Arabic
_SPACES = re.compile(r"\s+")


def _normalise(text: str) -> str:
    text = _PUNCT.sub(" ", text.lower())
    return _SPACES.sub(" ", text).strip()


def _pattern(*alternatives: str) -> str:
    return "(?:" + "|".join(alternatives) + ")"


# Building blocks (matched against normalised, lower-case text)
GREETING = _pattern(
    r"hi+",
    r"hel+o+w?",  # hello, helo, helloo, hellow
    r"hl+o",  # hllo
    r"hey+",
    r"hai",
    r"hiya",
    r"howdy",
    r"hola",
    r"bonjour",
    r"namaste",
    r"namaskar(?:am)?",
    r"ciao",
    r"hallo",
    r"yo",
    r"greetings",
    r"good (?:morning|afternoon|evening|day)",
    r"(?:as )?sala+m(?: alaikum| alaykum| alikum)?",
    r"assalamu? ?alaikum",
    r"marhaba",
    r"السلام عليكم",
    r"سلام",
    r"مرحبا",
    r"اهلا",
    r"أهلا",
)
ADDRESSEE = _pattern(r"there", r"bot", r"assistant", r"team", r"all", r"everyone", r"friend")
HOW_ARE_YOU = _pattern(
    r"how are (?:you|u)(?: doing)?(?: today)?",
    r"how r u",
    r"hows it going",
    r"how is it going",
    r"how do you do",
    r"whats up",
    r"what s up",
    r"sup",
    r"كيف حالك",
)
THANKS = _pattern(
    r"tha?nks?(?: you)?(?: (?:so|very) much)?(?: a lot)?",  # thanks, thnks, thank
    r"thanx",
    r"thnx",
    r"tnx",
    r"thanku",
    r"thankyou",
    r"tq",
    r"thank u",
    r"thx",
    r"ty",
    r"tysm",
    r"many thanks",
    r"appreciate it",
    r"much appreciated",
    r"شكرا(?: جزيلا)?",
)
BYE = _pattern(
    r"bye+",
    r"goodbye",
    r"good bye",
    r"see (?:you|ya)(?: later| soon)?",
    r"take care",
    r"have a (?:nice|good|great) day",
    r"good night",
    r"مع السلامة",
)
IDENTITY = _pattern(
    r"who are (?:you|u)",
    r"what are (?:you|u)",
    r"what can (?:you|u) do",
    r"what do you do",
    r"help",
    r"help me",
    r"how does this work",
    r"how do (?:i|you) use (?:this|you)",
    r"what is this",
    r"what can i ask(?: you)?",
    r"introduce yourself",
)
ACK = _pattern(
    r"ok+",
    r"okay",
    r"k",
    r"cool",
    r"nice",
    r"great",
    r"awesome",
    r"perfect",
    r"got it",
    r"sounds good",
    r"alright",
    r"fine",
    r"good",
)

YOU = r"(?:you|u)"
ABOUT: dict[str, str] = {
    "about_name": _pattern(
        r"(?:what is|whats|what s) (?:your|ur) name", r"your name", r"name please"
    ),
    "about_bot": _pattern(
        rf"are {YOU} (?:a |an )?(?:bot|robot|human|real|real person|person|ai|chatgpt|gpt)",
        r"is this (?:a )?(?:bot|human|real person|chatgpt)",
    ),
    "about_creator": _pattern(
        rf"who (?:made|built|created|developed|designed|trained) (?:{YOU}|this)",
        r"who is your (?:creator|developer|owner|maker)",
    ),
    "about_model": _pattern(
        rf"what (?:model|llm|ai model|ai) (?:are {YOU}|do {YOU} use|is this)",
        rf"which (?:model|llm|ai|ai model) (?:are {YOU}|do {YOU} use|is this)(?: using)?",
        rf"what are {YOU} (?:built|made|powered) (?:with|on|by)",
    ),
    "about_data": _pattern(
        rf"how do {YOU} work",
        r"how does it work",
        r"where does (?:your|the) (?:data|information|info) come from",
        rf"where do {YOU} get (?:your|the) (?:data|information|info)",
        rf"what data do {YOU} (?:have|use)",
        r"what (?:is|are) your (?:data|source|sources)",
        r"how (?:up to date|current|recent|fresh) is (?:your|the|this) data",
    ),
    "about_free": _pattern(
        r"is (?:this|it|this service|this app) free",
        r"do i (?:have|need) to pay",
        r"how much does (?:this|it) cost",
    ),
    "about_language": _pattern(
        rf"(?:can|do) {YOU} (?:speak|understand|reply in) (?:arabic|english|hindi|malayalam|french)",
        r"arabic please",
    ),
}

_INTENTS: list[tuple[str, re.Pattern[str]]] = [
    # order matters: the first full match wins
    ("greeting", re.compile(rf"^{GREETING}(?: {ADDRESSEE})?(?: {HOW_ARE_YOU})?$")),
    ("how_are_you", re.compile(rf"^{HOW_ARE_YOU}$")),
    ("thanks", re.compile(rf"^(?:{ACK} )?{THANKS}(?: {ADDRESSEE})?(?: {BYE})?$")),
    ("bye", re.compile(rf"^(?:{ACK} )?(?:{THANKS} )?{BYE}$")),
    *[(name, re.compile(rf"^(?:{GREETING} )?{pat}$")) for name, pat in ABOUT.items()],
    ("identity", re.compile(rf"^(?:{GREETING} )?{IDENTITY}$")),
    ("ack", re.compile(rf"^{ACK}(?: {ACK})?$")),
]

_ARABIC = re.compile(r"[؀-ۿ]")

_CAPABILITIES = (
    "- **DarGlobal projects**: details, amenities, delivery dates, projects by country\n"
    "- **Saudi listings from Wasalt**: search by city, sale or rent, type, bedrooms and budget\n"
    "- **Investment and residency** information, and **market insights** such as typical prices\n\n"
    'Try: *"Villas for sale in Riyadh under 2 million SAR"* or '
    '*"Which DarGlobal projects are in Oman?"*'
)

_REPLIES = {
    "greeting": "Hello! 👋 I'm the **Property AI Assistant**. I can help you with:\n\n"
    + _CAPABILITIES,
    "how_are_you": "I'm doing well, thanks for asking! I'm ready to help with property questions:\n\n"
    + _CAPABILITIES,
    "thanks": "You're welcome! Let me know if you'd like to look at another project, city or budget.",
    "bye": "Thanks for visiting. Good luck with your property search! 👋",
    "identity": "I'm the **Property AI Assistant**, a chatbot that answers from data collected from "
    "the DarGlobal and Wasalt websites, with a link to the source for every fact. I can help with:\n\n"
    + _CAPABILITIES,
    "ack": "Great! What would you like to look at next: a DarGlobal project, or listings in a "
    "Saudi city?",
    "about_name": "I'm the **Property AI Assistant** 🙂. Ask me about DarGlobal projects or Saudi "
    "property listings.",
    "about_bot": "I'm an **AI assistant**, not a human. I search information collected from the "
    "DarGlobal and Wasalt websites, and a language model writes the answer using only those "
    "sources, with a link for every fact.",
    "about_creator": "I was built by **Muhammed Nihas** as an AI engineering project, using data "
    "collected from the public DarGlobal and Wasalt websites.",
    "about_model": "Answers are written by a free large language model through **OpenRouter** "
    "(NVIDIA Nemotron by default, with automatic fallback to other free models). Before the model "
    "writes anything, I search about 1,500 documents with hybrid keyword + vector search, and the "
    "model may only use those sources.",
    "about_data": "I use **Retrieval-Augmented Generation (RAG)**:\n\n"
    "1. Your question is turned into filters (city, sale or rent, type, bedrooms, budget).\n"
    "2. I search about 1,500 documents collected from **darglobal.co.uk** (projects, FAQ, investment "
    "information) and **wasalt.sa** (Saudi listings, FAQs, market guides).\n"
    "3. A language model writes the answer only from what was found, citing each source.\n\n"
    "The data is a snapshot from November 2026, so always check the linked page for the latest "
    "details.",
    "about_free": "Yes, it's free to use. Just ask a question. (Answers are for information only, "
    "not financial advice.)",
    "about_language": "I understand simple Arabic greetings, but property search currently works best "
    'in **English**. Try: *"Villas for sale in Riyadh under 2 million SAR"*.',
}

_ARABIC_GREETING = (
    "وعليكم السلام، أهلاً بك! 👋\n\n"
    "I'm the **Property AI Assistant**. I currently answer best in English. I can help you with:\n\n"
    + _CAPABILITIES
)


@dataclass(slots=True, frozen=True)
class SmallTalk:
    intent: str
    reply: str


_WAVE = set("👋🙋🤚✋🖐")
_THANKS_EMOJI = set("🙏❤♥💙💚💛🤝")


def _emoji_only(message: str) -> SmallTalk | None:
    """Messages made only of emoji/symbols ("👋", "🙏", "👍") have no words to match."""
    chars = [c for c in message if not c.isspace() and c not in "\ufe0f\u200d"]
    if not chars or any(c.isalnum() for c in chars):
        return None
    if any(c in _WAVE for c in chars):
        return SmallTalk("greeting", _REPLIES["greeting"])
    if any(c in _THANKS_EMOJI for c in chars):
        return SmallTalk("thanks", _REPLIES["thanks"])
    if all(c.isascii() for c in chars):  # "?", "...", "??" -> they probably want help
        return SmallTalk("identity", _REPLIES["identity"])
    return SmallTalk("ack", _REPLIES["ack"])


def detect_smalltalk(message: str) -> SmallTalk | None:
    """Return an instant reply if the whole message is small talk, else None."""
    text = _normalise(message)
    if not text:
        return _emoji_only(message)
    if len(text.split()) > 8:  # anything longer is treated as a real question
        return None
    for intent, pattern in _INTENTS:
        if pattern.fullmatch(text):
            if intent in ("greeting", "how_are_you") and _ARABIC.search(text):
                return SmallTalk(intent, _ARABIC_GREETING)
            return SmallTalk(intent, _REPLIES[intent])
    return None
