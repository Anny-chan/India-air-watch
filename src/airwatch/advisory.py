"""Plain-language air-quality notices in English, Bengali and Hindi.

The numbers in a notice always come from the forecast, never from a language model. Two ways of
writing the words are supported:

1. fixed templates (always available, deterministic, reviewed by a human);
2. optionally, a language model given only the structured facts and told to use no other number.

Whatever a model writes is checked by :func:`check_advisory` (every number must come from the
facts, all expected values must appear, the right script and city name, no links or markdown).
If any check fails, the template is published instead and the failure is recorded. So a wrong
number can never reach the dashboard because a model made it up.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import pandas as pd

from . import naqi
from .config import City
from .http import ApiError, BudgetExhausted
from .llm import LLMClient

log = logging.getLogger(__name__)

LABELS = ("today", "tomorrow", "day_after")
TREND_RATIO = (
    1.15  # +15 % between the first and the last day counts as rising (and -13 % as falling)
)
LANGUAGE_NAMES = {"en": "English", "bn": "Bengali", "hi": "Hindi"}

# Text for each language. Band names follow the CPCB's own wording. Bengali and Hindi were written
# by an AI assistant and should be proofread by a native speaker.
TEXT = {
    "en": {
        "bands": ("Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"),
        "months": (
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ),
        "trend": {
            "rising": "Levels are expected to rise.",
            "falling": "Levels are expected to fall.",
            "steady": "Levels stay about the same.",
        },
        "guidance": (
            "Air quality is good; no special precautions are needed.",
            "Sensitive people may feel minor breathing discomfort.",
            "People with asthma or heart disease, children and older adults should limit "
            "long outdoor exertion.",
            "Avoid prolonged time outdoors; people with heart or lung disease should take "
            "extra care.",
            "Avoid outdoor exercise; sensitive people should stay indoors as much as possible.",
            "Stay indoors where you can and avoid outdoor activity; everyone may be affected.",
        ),
        "sentence": (
            "{city}: PM2.5 is expected to average about {t_exp} µg/m³ today ({t_band}; likely "
            "{t_low}-{t_high}), {m_exp} tomorrow ({m_band}) and {a_exp} on {a_date} ({a_band}). "
            "{trend} {guidance}"
        ),
    },
    "bn": {
        "bands": ("ভালো", "সন্তোষজনক", "মাঝারি", "খারাপ", "অত্যন্ত খারাপ", "গুরুতর"),
        "months": (
            "জানুয়ারি",
            "ফেব্রুয়ারি",
            "মার্চ",
            "এপ্রিল",
            "মে",
            "জুন",
            "জুলাই",
            "আগস্ট",
            "সেপ্টেম্বর",
            "অক্টোবর",
            "নভেম্বর",
            "ডিসেম্বর",
        ),  # fmt: skip
        "trend": {
            "rising": "মাত্রা বাড়ার সম্ভাবনা আছে।",
            "falling": "মাত্রা কমার সম্ভাবনা আছে।",
            "steady": "মাত্রা প্রায় একই থাকবে।",
        },
        "guidance": (
            "বাতাসের মান ভালো; বিশেষ সতর্কতার প্রয়োজন নেই।",
            "সংবেদনশীল মানুষের শ্বাস নিতে সামান্য অস্বস্তি হতে পারে।",
            "হাঁপানি বা হৃদরোগে আক্রান্ত, শিশু ও বয়স্করা বাইরে দীর্ঘ সময় পরিশ্রম এড়িয়ে চলুন।",
            "দীর্ঘক্ষণ বাইরে থাকা এড়িয়ে চলুন; হৃদরোগ বা ফুসফুসের রোগীরা বিশেষ সতর্ক থাকুন।",
            "বাইরে ব্যায়াম এড়িয়ে চলুন; সংবেদনশীল মানুষ যতটা সম্ভব ঘরের ভেতরে থাকুন।",
            "যতটা সম্ভব ঘরের ভেতরে থাকুন এবং বাইরের কাজ এড়িয়ে চলুন; সবার ওপরই প্রভাব পড়তে পারে।",
        ),
        "sentence": (
            "{city}: আজ PM2.5-এর গড় প্রায় {t_exp} µg/m³ থাকার পূর্বাভাস (মান: {t_band}; সম্ভাব্য পরিসর "
            "{t_low}-{t_high}), আগামীকাল {m_exp} (মান: {m_band}) এবং {a_date} তারিখে {a_exp} "
            "(মান: {a_band})। {trend} {guidance}"
        ),
    },
    "hi": {
        "bands": ("अच्छा", "संतोषजनक", "मध्यम", "खराब", "बहुत खराब", "गंभीर"),
        "months": (
            "जनवरी",
            "फ़रवरी",
            "मार्च",
            "अप्रैल",
            "मई",
            "जून",
            "जुलाई",
            "अगस्त",
            "सितंबर",
            "अक्टूबर",
            "नवंबर",
            "दिसंबर",
        ),  # fmt: skip
        "trend": {
            "rising": "स्तर बढ़ने की संभावना है।",
            "falling": "स्तर घटने की संभावना है।",
            "steady": "स्तर लगभग वैसा ही रहेगा।",
        },
        "guidance": (
            "हवा अच्छी है; किसी खास सावधानी की ज़रूरत नहीं।",
            "संवेदनशील लोगों को साँस लेने में हल्की तकलीफ़ हो सकती है।",
            "अस्थमा या हृदय रोग वाले लोग, बच्चे और बुज़ुर्ग बाहर लंबे समय तक मेहनत वाला काम न करें।",
            "बाहर लंबे समय तक रहने से बचें; हृदय या फेफड़ों के रोगी विशेष सावधानी रखें।",
            "बाहर कसरत न करें; संवेदनशील लोग जितना हो सके घर के अंदर रहें।",
            "जहाँ तक हो सके घर के अंदर रहें और बाहर की गतिविधियाँ टालें; सभी पर असर पड़ सकता है।",
        ),
        "sentence": (
            "{city}: आज PM2.5 का औसत लगभग {t_exp} µg/m³ रहने का अनुमान है "
            "(श्रेणी: {t_band}; संभावित दायरा "
            "{t_low}-{t_high}), कल {m_exp} (श्रेणी: {m_band}) और {a_date} को {a_exp} "
            "(श्रेणी: {a_band})। {trend} {guidance}"
        ),
    },
}


@dataclass(frozen=True)
class DayFacts:
    label: str
    date: pd.Timestamp
    low: int
    expected: int
    high: int
    band: int


@dataclass(frozen=True)
class CityFacts:
    city: City
    issue_date: pd.Timestamp
    days: tuple[DayFacts, ...]
    trend: str

    @property
    def worst_band(self) -> int:
        return max(d.band for d in self.days)


def build_facts(city: City, forecasts: pd.DataFrame, issue_date: pd.Timestamp) -> CityFacts:
    """Facts for one city from its forecast rows (columns lead, target_date, p10, p50, p90)."""
    days = []
    for (_, row), label in zip(forecasts.sort_values("lead").iterrows(), LABELS, strict=False):
        expected = round(float(row["p50"]))
        low = min(round(float(row["p10"])), expected)
        high = max(round(float(row["p90"])), expected)
        days.append(
            DayFacts(
                label,
                pd.Timestamp(row["target_date"]),
                low,
                expected,
                high,
                naqi.band_index(expected),
            )
        )
    if len(days) != len(LABELS):
        raise ValueError(f"need forecasts for {len(LABELS)} days, got {len(days)}")
    first, last = days[0].expected, days[-1].expected
    ratio = (last / first) if first > 0 else 1.0
    trend = (
        "rising" if ratio >= TREND_RATIO else "falling" if ratio <= 1 / TREND_RATIO else "steady"
    )
    return CityFacts(city, pd.Timestamp(issue_date), tuple(days), trend)


def _date_text(date: pd.Timestamp, lang: str) -> str:
    return f"{date.day} {TEXT[lang]['months'][date.month - 1]}"


def render_template(facts: CityFacts, lang: str) -> str:
    text = TEXT[lang]
    today, tomorrow, after = facts.days
    return text["sentence"].format(
        city=facts.city.local_name(lang),
        t_exp=today.expected, t_low=today.low, t_high=today.high, t_band=text["bands"][today.band],
        m_exp=tomorrow.expected, m_band=text["bands"][tomorrow.band],
        a_exp=after.expected, a_band=text["bands"][after.band], a_date=_date_text(after.date, lang),
        trend=text["trend"][facts.trend], guidance=text["guidance"][facts.worst_band],
    )  # fmt: skip


# -- checking a text written by a model ---------------------------------------------------------

_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯०१२३४५६७८९", "01234567890123456789")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_SCRIPTS = {"bn": (0x0980, 0x09FF), "hi": (0x0900, 0x097F)}
MIN_CHARS, MAX_CHARS = 40, 800


def numbers_in(text: str) -> list[float]:
    return [float(m) for m in _NUMBER.findall(text.translate(_DIGITS))]


def allowed_numbers(facts: CityFacts) -> set[float]:
    allowed = {2.5, 24.0}  # "PM2.5" and "24-hour"
    for d in facts.days:
        allowed.update({float(d.low), float(d.expected), float(d.high), float(d.date.day)})
    return allowed


def check_advisory(text: str, facts: CityFacts, lang: str) -> list[str]:
    """Reasons the text must not be published; an empty list means it passed."""
    problems = []
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        problems.append(f"length {len(text)} outside {MIN_CHARS}-{MAX_CHARS}")
    found = numbers_in(text)
    stray = sorted({n for n in found if n not in allowed_numbers(facts)})
    if stray:
        problems.append(f"numbers not in the forecast: {stray}")
    missing = sorted({d.expected for d in facts.days if float(d.expected) not in found})
    if missing:
        problems.append(f"expected values missing: {missing}")
    names = {facts.city.name, facts.city.local_name(lang)}
    if not any(name in text for name in names):
        problems.append("city name missing")
    if re.search(r"https?://|www\.|[*#`_]|[\U0001F000-\U0001FFFF]", text):
        problems.append("contains a link, markdown or emoji")
    letters = [c for c in text if c.isalpha()]
    if letters:
        if lang in _SCRIPTS:
            low, high = _SCRIPTS[lang]
            share = sum(low <= ord(c) <= high for c in letters) / len(letters)
            if share < 0.4:
                problems.append(
                    f"only {share:.0%} of the letters are in the {LANGUAGE_NAMES[lang]} script"
                )
        elif sum(ord(c) < 128 for c in letters) / len(letters) < 0.9:
            problems.append("not written in English")
    return problems


# -- the language-model path --------------------------------------------------------------------


def prompt_for(facts: CityFacts, lang: str) -> tuple[str, str]:
    """System and user message: the facts as JSON and strict rules for using them."""
    text = TEXT[lang]
    payload = {
        "city": facts.city.local_name(lang),
        "days": [
            {
                "when": d.label.replace("_", " "),
                "date": _date_text(d.date, lang),
                "expected_pm25_ug_m3": d.expected,
                "likely_range": [d.low, d.high],
                "category": text["bands"][d.band],
            }
            for d in facts.days
        ],
        "trend": text["trend"][facts.trend],
        "health_guidance": text["guidance"][facts.worst_band],
    }
    system = (
        f"You write a short public air-quality notice in {LANGUAGE_NAMES[lang]} for a news app. "
        "Rules: use ONLY the facts in the JSON; every number you write must appear in the JSON "
        "(dates by day number and month name only); give the expected PM2.5 for each of the three "
        "days with its category, the likely range for today, the trend and the health guidance "
        "(you may rephrase the guidance but add no other medical advice); never invent causes, "
        f"sources or forecasts. Start with the city name. At most 70 words. Plain text only: no "
        "markdown, no lists, no emoji, no links. Write only the notice."
    )
    return system, json.dumps(payload, ensure_ascii=False)


@dataclass
class Advisory:
    lang: str
    text: str
    source: str  # "template" or "llm:<model>"
    llm_attempted: bool = False
    problems: list[str] = field(default_factory=list)  # why a model text was rejected


def write_advisories(
    facts: CityFacts, languages: tuple[str, ...], llm: LLMClient | None = None
) -> dict[str, Advisory]:
    """One advisory per language: the model's text if it passes every check, else the template."""
    out: dict[str, Advisory] = {}
    client = llm
    for lang in languages:
        advisory = Advisory(lang, render_template(facts, lang), "template")
        if client is not None:
            advisory.llm_attempted = True
            try:
                system, user = prompt_for(facts, lang)
                candidate = " ".join(client.complete(system, user).split())
            except BudgetExhausted as error:
                advisory.problems.append(f"model unavailable: {error}")
                client = None  # do not keep asking within this run
            except ApiError as error:
                advisory.problems.append(f"model error: {error}")
            else:
                problems = check_advisory(candidate, facts, lang)
                if problems:
                    advisory.problems = problems
                else:
                    advisory.text, advisory.source = candidate, f"llm:{client.model}"
        out[lang] = advisory
    return out
