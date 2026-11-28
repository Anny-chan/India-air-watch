from pathlib import Path

import pytest
import yaml

from airwatch.config import ConfigError, config_from_dict, load_config

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def base() -> dict:
    return yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))


def test_the_shipped_configuration_is_valid():
    cfg = load_config(REPO_CONFIG)
    assert [c.id for c in cfg.cities] == ["kolkata", "delhi", "bengaluru"]
    assert cfg.start.year == 2024
    assert cfg.model.leads == (0, 1, 2)
    assert cfg.city("delhi").min_stations == 5
    assert cfg.city("kolkata").local_name("bn") == "কলকাতা"
    assert cfg.city("kolkata").local_name("en") == "Kolkata"
    assert all(d.year >= 2024 for d in cfg.diwali_days)


def test_a_misspelt_setting_is_reported_with_the_valid_names():
    raw = base()
    raw["qc"]["flatline_hour"] = 12
    with pytest.raises(ConfigError, match=r"qc.*flatline_hour.*flatline_hours"):
        config_from_dict(raw)


def test_an_unknown_top_level_setting_is_reported():
    raw = base()
    raw["colour"] = "blue"
    with pytest.raises(ConfigError, match="colour"):
        config_from_dict(raw)


def test_a_lead_needs_a_forecast_made_far_enough_ahead():
    raw = base()
    raw["model"]["leads"] = [0, 1, 2, 3]  # lead 3 needs the 4-day-ahead forecast
    with pytest.raises(ConfigError, match="previous_days"):
        config_from_dict(raw)


def test_the_interval_level_must_match_the_outer_quantiles():
    raw = base()
    raw["backtest"]["interval_alpha"] = 0.1
    with pytest.raises(ConfigError, match="interval_alpha"):
        config_from_dict(raw)


def test_duplicate_city_ids_are_rejected():
    raw = base()
    raw["cities"].append(dict(raw["cities"][0]))
    with pytest.raises(ConfigError, match="duplicate"):
        config_from_dict(raw)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"radius_m": 30000}, "radius_m"),
        ({"lat": 123.0}, "lat/lon"),
        ({"id": "New Delhi"}, "id must be"),
        ({"min_stations": 0}, "min_stations"),
    ],
)
def test_bad_city_values_are_rejected(change, message):
    raw = base()
    raw["cities"][0].update(change)
    with pytest.raises(ConfigError, match=message):
        config_from_dict(raw)


def test_a_missing_file_has_a_clear_message(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_unsupported_weather_variables_and_languages_are_rejected():
    raw = base()
    raw["weather"]["variables"] = ["temperature_2m", "boundary_layer_height"]
    with pytest.raises(ConfigError, match="boundary_layer_height"):
        config_from_dict(raw)
    raw = base()
    raw["advisory"]["languages"] = ["bn"]
    with pytest.raises(ConfigError, match="'en'"):
        config_from_dict(raw)


def test_the_city_lookup_names_the_known_cities():
    cfg = load_config(REPO_CONFIG)
    with pytest.raises(ConfigError, match="kolkata"):
        cfg.city("atlantis")


def test_the_weather_start_date_must_be_a_date():
    raw = base()
    raw["weather"]["history_start"] = "last spring"
    with pytest.raises(ConfigError, match="weather.history_start"):
        config_from_dict(raw)
    raw["weather"]["history_start"] = "2025-01-01"
    assert config_from_dict(raw).weather.history_start == "2025-01-01"
