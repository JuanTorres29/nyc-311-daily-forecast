"""The rules this project can't break. They run before every forecast: if one fails, nothing is published."""
import datetime as dt
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import forecast as f  # noqa: E402

N = 900


@pytest.fixture
def city():
    """A made-up city: a weekly rhythm, a slow rise and a little noise."""
    rng, days = np.random.default_rng(3), pd.date_range("2024-01-01", periods=N)
    week = np.array([1.1, 1.05, 1, 1, .95, .85, .8])[days.day_of_week]
    history = pd.DataFrame({a: (base * week * (1 + np.arange(N) / 5000) * rng.normal(1, .02, N)).astype(int)
                            for a, base in zip(f.AGENCIES, (4000, 2500, 1200, 900, 700, 1500))}, index=days)
    made, ahead = np.repeat(np.arange(N + 5), f.DAYS), np.tile(np.arange(f.DAYS), N + 5)
    calendar = pd.date_range("2024-01-01", periods=N + 5 + f.DAYS)
    weather = pd.DataFrame({"made": calendar[made], "day": calendar[made + ahead], "high": 60 + 20 * np.sin(made / 58),
                            "low": 45 + 20 * np.sin(made / 58), "rain": 0.0, "snow": 0.0})
    return history, weather


def calendar_of(history, weather):
    return f.Calendar(history, weather, history.index[-1] + pd.Timedelta(days=f.DAYS + f.DELAY))


def test_nothing_from_the_future_is_used(city):
    history, weather = city
    made, day = f.pairs(np.array([700]))
    counts = history.NYPD.to_numpy(float)
    x, usual = f.features(calendar_of(history, weather), counts, made, made - f.DELAY, day)

    changed, later = counts.copy(), weather.copy()
    changed[700 - f.DELAY + 1:] *= 50                                     # anything after the last full day
    later.loc[later.made > history.index[700], ["high", "low", "rain", "snow"]] = 999    # any later weather forecast
    x2, usual2 = f.features(calendar_of(history, later), changed, made, made - f.DELAY, day)
    np.testing.assert_allclose(x, x2)
    np.testing.assert_allclose(usual, usual2)


def test_training_stops_where_it_should(city, monkeypatch):
    history, weather = city
    seen = {}
    monkeypatch.setattr(f.lgb, "train", lambda params, data, rounds: seen.setdefault("rows", data.label.size if hasattr(data.label, "size") else len(data.label)))
    f.fit(calendar_of(history, weather), history.NYPD.to_numpy(float), until=800)
    assert seen["rows"] == (800 - f.DAYS + 2 - 400) * f.DAYS              # the last morning's seventh day is day 800


def test_the_usual_level_is_the_last_four_of_that_weekday(city):
    history, weather = city
    counts = history.HPD.to_numpy(float)
    made, day = f.pairs(np.array([600]))
    _, usual = f.features(calendar_of(history, weather), counts, made, made - f.DELAY, day)
    np.testing.assert_allclose(usual[0], np.log(counts[[593, 586, 579, 572]]).mean())
    np.testing.assert_allclose(usual[6], np.log(counts[[592, 585, 578, 571]]).mean())    # 599 had not finished yet


def test_the_forecast_is_close_adds_up_and_has_a_range(city):
    history, weather = city
    calendar = calendar_of(history, weather)
    parts, low, high = f.forecast(calendar, history.iloc[:N], N - 1 + f.DELAY)
    total = parts.sum(0)
    expected = history.sum(axis=1).iloc[-28:].mean()
    assert parts.shape == (len(f.AGENCIES), f.DAYS)
    assert (low < total).all() and (total < high).all()
    assert abs(total.mean() / expected - 1) < .05


def run_checks(history, weather, **kwargs):
    today = history.index[-1] + pd.Timedelta(days=kwargs.pop("age", f.DELAY))
    return {r["name"]: r["passed"] for r in f.check(history, history.iloc[-45:], weather, today, **kwargs)}


def test_checks_pass_on_a_normal_morning(city):
    history, weather = city
    history.attrs["before"] = history.copy()
    assert all(run_checks(history, weather, expected=history.iloc[-1].sum()).values())


@pytest.mark.parametrize("name, spoil", [
    ("The city's data is up to date", dict(age=4)),
    ("No day is missing", dict(drop=300)),
    ("The latest day looks normal", dict(expected=100_000)),
    ("Every agency is reporting", dict(silence="DSNY")),
    ("Past days have not been rewritten", dict(rewrite=.9)),
    ("The weather forecast arrived", dict(weather=False)),
])
def test_each_check_catches_its_problem(city, name, spoil):
    history, weather = city
    before = history.copy()
    if "drop" in spoil:
        history = history.drop(history.index[spoil["drop"]])
    if "silence" in spoil:
        history.loc[history.index[-7:], spoil["silence"]] = 0
    if "rewrite" in spoil:
        before = (before * spoil["rewrite"]).astype(int)
    if "weather" in spoil:
        weather = weather[weather.made < history.index[-1]]
    history.attrs["before"] = before
    passed = run_checks(history, weather, expected=spoil.get("expected", history.iloc[-1].sum()), age=spoil.get("age", f.DELAY))
    assert [n for n, ok in passed.items() if not ok] == [name]


def test_the_weather_of_each_morning(tmp_path):
    runs = pd.to_datetime(["2026-12-20 19:00", "2026-12-21 07:00", "2026-12-21 13:00"])
    rows = pd.DataFrame([dict(runtime=run, ftime=time, tmp=30, txn=40 + i if time.hour == 0 else 20 + i, q12=10, s12=5)
                         for run in runs for i, time in enumerate(pd.date_range("2026-12-22 00:00", periods=20, freq="12h"))])
    table = f.morning_forecasts(rows)
    morning = table[table.made == "2026-12-21"]
    assert len(morning) == f.DAYS                                          # today and six more, from the 7:00 run
    assert morning.iloc[0].to_dict() == {"made": pd.Timestamp("2026-12-21"), "day": pd.Timestamp("2026-12-21"),
                                         "high": 40, "low": 21, "rain": .2, "snow": 1.0}


def test_holidays():
    marks = f.holidays(2026)
    for month, day in ((1, 19), (2, 16), (5, 25), (9, 7), (10, 12), (11, 26), (11, 27)):
        assert dt.date(2026, month, day) in marks
    assert len(marks) == 14
