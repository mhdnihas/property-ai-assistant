import pytest

from app.rag.smalltalk import detect_smalltalk


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        ("hi", "greeting"),
        ("Hi!", "greeting"),
        ("hello there", "greeting"),
        ("Hey 👋", "greeting"),
        ("hiii", "greeting"),
        ("good morning", "greeting"),
        ("Hi, how are you?", "greeting"),
        ("salam alaikum", "greeting"),
        ("السلام عليكم", "greeting"),
        ("مرحبا", "greeting"),
        ("how are you", "how_are_you"),
        ("what's up?", "how_are_you"),
        ("thanks", "thanks"),
        ("Thank you so much!", "thanks"),
        ("great, thanks", "thanks"),
        ("thx", "thanks"),
        ("bye", "bye"),
        ("ok bye", "bye"),
        ("have a nice day", "bye"),
        ("who are you?", "identity"),
        ("what can you do", "identity"),
        ("help", "identity"),
        ("hi, what can you do?", "identity"),
        ("ok", "ack"),
        ("cool", "ack"),
    ],
)
def test_small_talk_is_detected(message: str, intent: str) -> None:
    talk = detect_smalltalk(message)
    assert talk is not None, message
    assert talk.intent == intent
    assert talk.reply


@pytest.mark.parametrize(
    "message",
    [
        "Hi, villas for sale in Riyadh under 2 million",  # greeting + real question
        "hello, tell me about Trump Tower Jeddah",
        "thanks, what about Jeddah?",
        "Tell me about Trump Tower Jeddah",
        "Which DarGlobal projects are in Oman?",
        "help me find a villa in Riyadh",
        "good villas in Jeddah",
        "what is the price of a penthouse on the moon",
        "",
        "   ",
    ],
)
def test_real_questions_are_not_small_talk(message: str) -> None:
    assert detect_smalltalk(message) is None


def test_arabic_greeting_gets_arabic_reply() -> None:
    talk = detect_smalltalk("السلام عليكم")
    assert talk is not None
    assert "وعليكم السلام" in talk.reply


def test_greeting_reply_suggests_example_questions() -> None:
    talk = detect_smalltalk("hello")
    assert talk is not None
    assert "DarGlobal" in talk.reply and "Wasalt" in talk.reply
    assert "Riyadh" in talk.reply  # gives the user a concrete next step


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        # common typos and other languages
        ("helo", "greeting"),
        ("hllo", "greeting"),
        ("bonjour", "greeting"),
        ("namaste", "greeting"),
        ("thnks", "thanks"),
        ("thanku", "thanks"),
        ("tq", "thanks"),
        # emoji / symbols only
        ("👋", "greeting"),
        ("🙏", "thanks"),
        ("❤️", "thanks"),
        ("👍", "ack"),
        ("?", "identity"),
        # questions about the bot
        ("what is your name?", "about_name"),
        ("are you a bot?", "about_bot"),
        ("hi, are you human?", "about_bot"),
        ("who built you", "about_creator"),
        ("what model are you", "about_model"),
        ("which AI do you use", "about_model"),
        ("how do you work?", "about_data"),
        ("where does your data come from", "about_data"),
        ("is this free?", "about_free"),
        ("can you speak arabic", "about_language"),
    ],
)
def test_typos_emoji_and_questions_about_the_bot(message: str, intent: str) -> None:
    talk = detect_smalltalk(message)
    assert talk is not None, message
    assert talk.intent == intent


@pytest.mark.parametrize(
    "message",
    [
        "who are DarGlobal's partners?",
        "what is the name of the Oman project",
        "are there villas in Jeddah under 2M",
        "is this villa still available",
        "how do I buy property in Dubai as a foreigner",
        "where is Trump Tower Jeddah",
    ],
)
def test_bot_questions_do_not_swallow_property_questions(message: str) -> None:
    assert detect_smalltalk(message) is None


def test_model_answer_names_openrouter() -> None:
    talk = detect_smalltalk("what model are you")
    assert talk is not None
    assert "OpenRouter" in talk.reply
