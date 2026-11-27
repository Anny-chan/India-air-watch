import json

import pandas as pd
import pytest

from airwatch import advisory as adv
from airwatch.http import ApiError, BudgetExhausted, HttpClient
from airwatch.llm import LLMClient, LLMSettings, clean_completion, settings_from_env
from tests.helpers import FakeResponse, FakeSession, make_config

CITY = make_config().city("kolkata")
ISSUE = pd.Timestamp("2026-11-27")


def forecast(p50=(62, 71, 88), spread=(0.75, 1.3)) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lead": [0, 1, 2],
            "target_date": [ISSUE + pd.Timedelta(days=k) for k in range(3)],
            "p10": [v * spread[0] for v in p50],
            "p50": list(p50),
            "p90": [v * spread[1] for v in p50],
        }
    )


def facts(**kwargs) -> adv.CityFacts:
    return adv.build_facts(CITY, forecast(**kwargs), ISSUE)


# -- facts ------------------------------------------------------------------------------------


def test_facts_round_the_numbers_and_place_them_in_cpcb_bands():
    f = facts(p50=(29.6, 60.4, 250.4))
    assert [d.expected for d in f.days] == [30, 60, 250]
    assert [d.band for d in f.days] == [0, 1, 4]  # 30 is Good, 60 Satisfactory, 250 Very Poor
    assert [d.label for d in f.days] == ["today", "tomorrow", "day_after"]
    assert f.worst_band == 4
    assert all(d.low <= d.expected <= d.high for d in f.days)


@pytest.mark.parametrize(
    ("p50", "trend"),
    [((50, 60, 70), "rising"), ((90, 80, 70), "falling"), ((60, 62, 64), "steady")],
)
def test_the_trend_compares_the_last_day_with_the_first(p50, trend):
    assert facts(p50=p50).trend == trend


def test_facts_need_three_days():
    with pytest.raises(ValueError, match="need forecasts for 3 days"):
        adv.build_facts(CITY, forecast().iloc[:2], ISSUE)


# -- templates --------------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "bn", "hi"])
def test_every_template_states_the_forecast_and_passes_its_own_checks(lang):
    f = facts()
    text = adv.render_template(f, lang)
    assert adv.check_advisory(text, f, lang) == []
    assert CITY.local_name(lang) in text
    for d in f.days:
        assert str(d.expected) in text
    assert adv.TEXT[lang]["bands"][2] in text  # all three days are "Moderate" here


def test_the_english_template_reads_well():
    text = adv.render_template(facts(), "en")
    assert text.startswith(
        "Kolkata: PM2.5 is expected to average about 62 µg/m³ today (Moderate; likely 46-81)"
    )
    assert "88 on 29 Nov (Moderate)" in text
    assert "Levels are expected to rise." in text


def test_every_language_has_complete_text():
    for lang, text in adv.TEXT.items():
        assert (
            len(text["bands"]) == 6 and len(text["guidance"]) == 6 and len(text["months"]) == 12
        ), lang
        assert set(text["trend"]) == {"rising", "falling", "steady"}


def test_templates_cover_every_band_without_crashing():
    for value in (5, 45, 75, 105, 180, 300):
        f = facts(p50=(value, value, value))
        for lang in adv.TEXT:
            assert adv.check_advisory(adv.render_template(f, lang), f, lang) == []


# -- the checker -----------------------------------------------------------------------------------


GOOD = (
    "Kolkata: PM2.5 around 62 today (likely 46-81), 71 tomorrow and 88 on 29 Nov, "
    "so levels are rising; limit long outdoor effort."
)


def test_a_faithful_text_passes():
    assert adv.check_advisory(GOOD, facts(), "en") == []


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (GOOD.replace("71", "75"), "numbers not in the forecast: [75.0]"),
        (GOOD.replace("tomorrow and 88", "tomorrow and 90"), "numbers not in the forecast: [90.0]"),
        (
            GOOD.replace("62 today", "62 today (and 7 more)").replace(" and 88", " and 88"),
            "numbers not in the forecast: [7.0]",
        ),
        (
            "Kolkata: PM2.5 around 62 today, likely 46-81; wear an N95 mask outdoors, "
            "71 tomorrow, 88 on 29 Nov.",
            "[95.0]",
        ),
        (GOOD.replace("88 on 29 Nov", "high later"), "expected values missing: [88]"),
        (GOOD.replace("Kolkata", "The city"), "city name missing"),
        (GOOD + " See https://example.com", "link, markdown or emoji"),
        (GOOD.replace("levels", "**levels**"), "link, markdown or emoji"),
        (GOOD + " 😷", "link, markdown or emoji"),
        ("Kolkata 62 71 88", "length"),
    ],
)
def test_unfaithful_or_malformed_texts_are_rejected(text, problem):
    problems = adv.check_advisory(text, facts(), "en")
    assert any(problem in p for p in problems), problems


def test_the_script_must_match_the_language():
    f = facts()
    english_as_bengali = adv.check_advisory(GOOD, f, "bn")
    assert any("Bengali script" in p for p in english_as_bengali)
    bengali_as_english = adv.check_advisory(adv.render_template(f, "bn"), f, "en")
    assert any("not written in English" in p for p in bengali_as_english)


def test_digits_in_bengali_and_hindi_script_are_read_as_numbers():
    assert adv.numbers_in("৬২ µg ६२ 2.5") == [62.0, 62.0, 2.5]


# -- the language-model path ---------------------------------------------------------------------


def chat_reply(text: str) -> FakeResponse:
    return FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": text}}]})


def make_llm(replies) -> tuple[LLMClient, FakeSession]:
    session = FakeSession(replies)
    http = HttpClient(
        name="llm", session=session, headers={"Authorization": "Bearer k"}, sleep=lambda s: None
    )
    return LLMClient(LLMSettings(api_key="k", model="test-model"), http), session


def test_the_prompt_contains_the_facts_and_the_rules_but_nothing_else():
    system, user = adv.prompt_for(facts(), "hi")
    payload = json.loads(user)
    assert payload["city"] == "कोलकाता"
    assert [d["expected_pm25_ug_m3"] for d in payload["days"]] == [62, 71, 88]
    assert payload["days"][2]["date"] == "29 नवंबर"
    assert "Hindi" in system and "ONLY the facts" in system and "At most 70 words" in system


def test_a_good_model_text_is_published_and_attributed_to_the_model():
    llm, session = make_llm([chat_reply(GOOD)])
    out = adv.write_advisories(facts(), ("en",), llm)
    assert out["en"].text == GOOD and out["en"].source == "llm:test-model"
    assert out["en"].llm_attempted and out["en"].problems == []
    request = session.calls[0]
    assert request["url"].endswith("/chat/completions") and request["json"]["model"] == "test-model"
    assert request["json"]["messages"][0]["role"] == "system"


def test_a_model_text_with_an_invented_number_is_replaced_by_the_template():
    llm, _ = make_llm([chat_reply(GOOD.replace("71", "75"))])
    out = adv.write_advisories(facts(), ("en",), llm)
    assert out["en"].source == "template" and out["en"].text == adv.render_template(facts(), "en")
    assert out["en"].llm_attempted and "numbers not in the forecast" in out["en"].problems[0]


def test_a_model_error_falls_back_to_the_template():
    llm, _ = make_llm([FakeResponse(500, text="boom")] * 5)
    out = adv.write_advisories(facts(), ("en",), llm)
    assert out["en"].source == "template" and "model error" in out["en"].problems[0]


def test_when_the_model_runs_out_of_quota_the_other_languages_are_not_tried():
    llm, session = make_llm(
        [FakeResponse(429, headers={"x-ratelimit-reset": "9999"}, text="quota")]
    )
    out = adv.write_advisories(facts(), ("en", "bn", "hi"), llm)
    assert [a.source for a in out.values()] == ["template"] * 3
    assert [a.llm_attempted for a in out.values()] == [True, False, False]
    assert len(session.calls) == 1
    assert "model unavailable" in out["en"].problems[0]


def test_without_a_model_every_advisory_is_a_template():
    out = adv.write_advisories(facts(), ("en", "bn", "hi"), None)
    assert all(a.source == "template" and not a.llm_attempted for a in out.values())


def test_settings_come_from_the_environment_and_blank_means_unset():
    assert settings_from_env({}) is None
    assert settings_from_env({"LLM_API_KEY": "  "}) is None
    s = settings_from_env({"LLM_API_KEY": "k", "LLM_MODEL": "", "LLM_REASONING_EFFORT": "LOW"})
    assert s.base_url.startswith("https://api.groq.com") and s.model == "openai/gpt-oss-120b"
    assert s.reasoning_effort == "low"
    custom = settings_from_env(
        {"LLM_API_KEY": "k", "LLM_BASE_URL": "https://x.test/v1", "LLM_MODEL": "m"}
    )
    assert (custom.base_url, custom.model) == ("https://x.test/v1", "m")


def test_odd_model_answers_are_cleaned_or_rejected():
    assert clean_completion('<think>hmm</think>\n"Kolkata: fine."') == "Kolkata: fine."
    for payload in ({"choices": []}, {"choices": [{"message": {"content": ""}}]}, {"oops": 1}):
        llm, _ = make_llm([FakeResponse(200, payload)])
        with pytest.raises(ApiError):
            llm.complete("s", "u")


def test_the_reasoning_effort_is_only_sent_when_set():
    session = FakeSession([chat_reply("ok"), chat_reply("ok")])
    http = HttpClient(name="llm", session=session, sleep=lambda s: None)
    LLMClient(LLMSettings(api_key="k"), http).complete("s", "u")
    LLMClient(LLMSettings(api_key="k", reasoning_effort="low"), http).complete("s", "u")
    assert "reasoning_effort" not in session.calls[0]["json"]
    assert session.calls[1]["json"]["reasoning_effort"] == "low"


def test_budget_errors_are_distinct_from_api_errors():
    assert issubclass(BudgetExhausted, ApiError)
