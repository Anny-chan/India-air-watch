import pytest

from airwatch.reports import replay_season_note, replay_span


def test_the_note_names_the_winter_months_that_the_replay_lacks():
    assert replay_season_note("2026-02-21", "2026-11-27") == (
        "The replay has no days in December or January, when PM2.5 in north India is usually "
        "highest, so these numbers say little about the winter smog."
    )
    assert "no days in December, when" in replay_season_note("2025-01-01", "2025-04-30")
    assert "no days in January, when" in replay_season_note("2025-11-01", "2025-12-31")
    assert replay_season_note("2025-11-01", "2026-03-31") == (
        "The replay includes December and January, when PM2.5 in north India is usually highest."
    )


def test_a_replay_longer_than_a_year_covers_every_month():
    assert "includes December and January" in replay_season_note("2025-02-01", "2026-11-30")


def test_the_span_is_the_earliest_start_and_the_latest_end_of_any_replay():
    summary = {
        "cities": {
            "kolkata": {
                "0": {"n": 10, "first_target": "2026-02-21", "last_target": "2026-11-27"},
                "1": {"n": 9, "first_target": "2026-02-22", "last_target": "2026-11-26"},
            },
            "delhi": {"0": {"n": 0}},
        }
    }
    assert replay_span(summary) == ("2026-02-21", "2026-11-27")


@pytest.mark.parametrize("summary", [{}, {"cities": {}}, {"cities": {"a": {"0": {"n": 0}}}}])
def test_without_a_replay_there_is_no_span(summary):
    assert replay_span(summary) is None
