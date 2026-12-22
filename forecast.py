"""New York's 311 requests for the next seven days: download, check, forecast, publish.

    python forecast.py               this morning's run
    python forecast.py --backtest    measure the last year again (results/)
    python forecast.py --drill       pretend the city's data stopped, to see the alert work
"""
import argparse
import datetime as dt
import io
import json
import pathlib
import shutil
import time
import urllib.parse
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
DATA, RESULTS = HERE / "data", HERE / "results"
CITY = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
WEATHER = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"

AGENCIES = ["NYPD", "HPD", "DSNY", "DOT", "DEP", "Other"]
DAYS = 7           # today and the six days after
DELAY = 2          # the city publishes at night, so the last full day is two days old
RANGE = (.1, .9)   # the forecast range should hold 8 days out of 10
MODEL = dict(objective="l1", learning_rate=.04, num_leaves=15, min_data_in_leaf=60, feature_fraction=.7,
             bagging_fraction=.8, bagging_freq=1, lambda_l2=5, seed=1, deterministic=True, verbose=-1)
ROUNDS = 300


# ---------------------------------------------------------------- download

def get(url, **params):
    """Read a URL. If the server is busy, wait and try again."""
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": "nyc-311-daily-forecast"})
    for wait in (15, 45, 90, 180, None):
        try:
            return urllib.request.urlopen(request, timeout=180).read().decode()
        except OSError as error:
            if wait is None:
                raise
            print(f"{error}. Trying again in {wait} seconds")
            time.sleep(wait)


def download_requests(since):
    """Requests per day and agency. The last day in the file is left out: it is still filling up."""
    rows = pd.read_csv(io.StringIO(get(CITY, **{
        "$select": "date_trunc_ymd(created_date) as day, agency, count(*) as requests",
        "$where": f"created_date >= '{since}'", "$group": "day, agency", "$limit": 50000})), parse_dates=["day"])
    rows["agency"] = rows.agency.where(rows.agency.isin(AGENCIES), "Other")
    table = rows.pivot_table(index="day", columns="agency", values="requests", aggfunc="sum", fill_value=0)
    return table.reindex(columns=AGENCIES, fill_value=0).astype(int).sort_index().iloc[:-1]


def download_weather(first, last):
    """The forecast for Central Park that was available on each morning, from the National Weather Service (NBM)."""
    text = get(WEATHER, station="KNYC", model="NBE", format="csv",
               sts=f"{first - dt.timedelta(days=1)}T18:00Z", ets=f"{last}T08:00Z")
    rows = pd.read_csv(io.StringIO(text), parse_dates=["runtime", "ftime"])
    return morning_forecasts(rows)


def morning_forecasts(rows):
    """One line per morning and day: high, low of the following night, and rain and snow from 7 am to 7 am."""
    rows = rows.assign(made=(rows.runtime + pd.Timedelta(hours=16)).dt.normalize())        # 8 am UTC closes the morning
    rows = rows[rows.runtime >= rows.made - pd.Timedelta(hours=6)]                         # runs from 6 pm UTC on
    rows = rows[rows.runtime == rows.groupby("made").runtime.transform("max")]
    rows = rows.assign(day=(rows.ftime - pd.Timedelta(hours=13)).dt.normalize(), night=rows.ftime.dt.hour == 12,
                       temp=rows.txn.fillna(rows.tmp), q12=rows.q12.where(rows.q12 >= 0), s12=rows.s12.where(rows.s12 >= 0))   # -99 is "no value"
    both = rows.groupby(["made", "day"]).agg(rain=("q12", "sum"), snow=("s12", "sum"), periods=("night", "size"))
    both["high"] = rows[~rows.night].groupby(["made", "day"]).temp.first()
    both["low"] = rows[rows.night].groupby(["made", "day"]).temp.first()
    both = both[both.periods == 2].drop(columns="periods").reset_index()
    ahead = (both.day - both.made).dt.days
    both["rain"], both["snow"] = both.rain / 100, both.snow / 10                           # inches
    return both.loc[(ahead >= 0) & (ahead < DAYS), ["made", "day", "high", "low", "rain", "snow"]].reset_index(drop=True)


# ---------------------------------------------------------------- calendar and features

def holidays(year):
    """The dates that change how people call. Similar ones share a number."""
    def nth(month, weekday, n):
        first = dt.date(year, month, 1)
        return first + dt.timedelta((weekday - first.weekday()) % 7 + 7 * (n - 1))
    def last_monday_of_may():
        return dt.date(year, 5, 31) - dt.timedelta(dt.date(year, 5, 31).weekday())
    thanksgiving = nth(11, 3, 4)
    return {dt.date(year, 1, 1): 1, nth(1, 0, 3): 2, nth(2, 0, 3): 2, dt.date(year, 6, 19): 2, nth(10, 0, 2): 2,
            dt.date(year, 11, 11): 2, last_monday_of_may(): 3, nth(9, 0, 1): 3, dt.date(year, 7, 4): 4,
            thanksgiving: 5, dt.date(year, 12, 25): 5, thanksgiving + dt.timedelta(1): 6,
            dt.date(year, 12, 24): 7, dt.date(year, 12, 31): 7}


class Calendar:
    """Every day from the first one on file to the last one we forecast, by position."""

    def __init__(self, history, weather, until):
        self.days = pd.date_range(history.index[0], until)
        self.known = len(history)
        marks = {day: mark for year in range(self.days[0].year - 1, self.days[-1].year + 2) for day, mark in holidays(year).items()}
        self.holiday = np.array([marks.get(day.date(), 0) for day in self.days] + [0])
        self.weekday = self.days.day_of_week.to_numpy()
        self.season = 2 * np.pi * self.days.day_of_year.to_numpy() / 365.25
        self.weather = np.full((len(self.days), DAYS, 4), np.nan)
        made, day = self.at(weather.made), self.at(weather.day)
        ok = (made >= 0) & (day >= 0)
        self.weather[made[ok], (day - made)[ok]] = weather.loc[ok, ["high", "low", "rain", "snow"]].to_numpy()

    def at(self, days):
        return self.days.get_indexer(pd.DatetimeIndex(days))


def mean_until(values, last, days):
    """Average of the `days` values that end at `last`."""
    total = np.concatenate([[0], np.cumsum(values)])
    return (total[last + 1] - total[last + 1 - days]) / days


def features(calendar, counts, made, last, day):
    """What was known on the morning of `made`, with requests up to `last`, about the requests of `day`.

    Returns the features and the usual level for that weekday, both in logs: the model learns the gap between them.
    """
    y = np.log(np.maximum(counts, 1))
    ahead = day - last
    same = day[:, None] - 7 * np.ceil(ahead / 7).astype(int)[:, None] - 7 * np.arange(4)   # the last four of that weekday
    usual, week, month = y[same].mean(1), mean_until(y, last, 7), mean_until(y, last, 28)
    c = calendar
    today = np.stack([c.weather[made - back, 0, :2] for back in range(DAYS)])
    recent = np.where(np.isnan(today).all(0), np.nan, np.nansum(today, 0) / np.maximum((~np.isnan(today)).sum(0), 1))
    lead = np.clip(day - made, 0, DAYS - 1)
    high, low, rain, snow = c.weather[made, lead].T
    return np.column_stack([
        np.minimum(ahead, DELAY + DAYS - 1), c.weekday[day], np.sin(c.season[day]), np.cos(c.season[day]),
        c.holiday[day], c.holiday[day - 1], c.holiday[day + 1], c.holiday[same].max(1), c.holiday[day - 364],
        week - month, y[same[:, 0]] - usual, usual - month, y[day - 364] - mean_until(y, last - 364, 28),
        high, low, high - recent[:, 0], low - recent[:, 1], rain, snow, recent[:, 1]]), usual


# ---------------------------------------------------------------- model

def fit(calendar, counts, until, since=400):
    """A model trained with every morning whose seven days had already happened by `until`."""
    made, day = pairs(np.arange(since, until - DAYS + 2))
    x, usual = features(calendar, counts, made, made - DELAY, day)
    return lgb.train(MODEL, lgb.Dataset(x, np.log(np.maximum(counts[day], 1)) - usual), ROUNDS)


def predict(model, calendar, counts, made, last, day):
    x, usual = features(calendar, counts, made, last, day)
    return np.exp(usual + model.predict(x))


def pairs(mornings):
    """Each morning with each of its seven days."""
    return np.repeat(mornings, DAYS), (mornings[:, None] + np.arange(DAYS)).ravel()


def forecast(calendar, history, made, recent=180):
    """The next seven days by agency, and the range for the total from the misses of the last months."""
    last = calendar.known - 1
    day = made + np.arange(DAYS)
    past, target = pairs(np.arange(last - recent, last - DAYS + 2))
    parts, before = [], []
    for agency in AGENCIES:
        counts = history[agency].to_numpy(float)
        before.append(predict(fit(calendar, counts, last - recent - 1), calendar, counts, past, past - DELAY, target))
        parts.append(predict(fit(calendar, counts, last), calendar, counts, np.full(DAYS, made), np.full(DAYS, last), day))
    parts, total = np.array(parts), history.sum(axis=1).to_numpy(float)
    miss = np.log(total[target] / np.sum(before, 0)).reshape(-1, DAYS)
    low, high = np.exp(np.quantile(miss, RANGE, axis=0)) * parts.sum(0)
    return parts, low, high


# ---------------------------------------------------------------- checks

def check(history, fresh, weather, today, parts=None, low=None, high=None, expected=None):
    """Each check: what it looks at, whether it passed, and the number behind the answer."""
    last, results = history.index[-1], []
    def add(name, passed, detail):
        results.append({"name": name, "passed": bool(passed), "detail": detail})
    late = (today - last).days - DELAY
    add("The city's data is up to date", late <= 0,
        f"Last full day: {last:%b} {last.day}" + (f", {late} day{'s' * (late > 1)} late" if late > 0 else ""))
    gaps = pd.date_range(history.index[0], last).difference(history.index)
    empty = history.index[history.sum(axis=1) == 0]
    add("No day is missing", len(gaps) + len(empty) == 0, f"{len(history):,} days in a row" if len(gaps) + len(empty) == 0 else f"{len(gaps) + len(empty)} missing")
    latest = int(history.iloc[-1].sum())
    if expected:
        off = latest / expected - 1
        add("The latest day looks normal", abs(off) < .35, f"{latest:,} requests, {abs(off):.0%} {'above' if off > 0 else 'below'} the forecast")
    share = history[AGENCIES].iloc[-7:].sum() / history[AGENCIES].iloc[-35:-7].sum() * 4
    odd = [agency for agency in AGENCIES if not .4 < share[agency] < 2.5]
    add("Every agency is reporting", not odd, "All six groups, last seven days" if not odd else "Out of line: " + ", ".join(odd))
    old = fresh.index[:-7].intersection(history.index)
    if "before" in history.attrs and len(old):
        moved = abs(fresh.loc[old].sum(axis=1).sum() / history.attrs["before"].reindex(old).sum(axis=1).sum() - 1)
        add("Past days have not been rewritten", moved < .02, f"{moved:.1%} change in {len(old)} days")
    ready = weather[weather.made == today]
    add("The weather forecast arrived", len(ready) == DAYS, f"{len(ready)} of {DAYS} days")
    if parts is not None:
        total = parts.sum(0)
        good = np.isfinite(parts).all() and (parts > 0).all() and (low < total).all() and (total < high).all()
        add("The forecast makes sense", good, "Seven days, each inside its range" if good else "A number is out of place")
    return results


# ---------------------------------------------------------------- daily run

def run(today, drill=False):
    """This morning's forecast. A drill pretends the city stopped publishing three days ago, and saves nothing."""
    history = pd.read_csv(DATA / "requests.csv", index_col="day", parse_dates=True)
    weather = pd.read_csv(DATA / "weather.csv", parse_dates=["made", "day"])
    published = pd.read_csv(DATA / "forecasts.csv").astype({"made": "datetime64[us]", "day": "datetime64[us]"})

    fresh = download_requests((history.index[-1] - pd.Timedelta(days=45)).date())
    if drill:
        history, fresh = history.iloc[:-3], fresh.iloc[:-3]
    before = history.copy()
    history = pd.concat([history[history.index < fresh.index[0]], fresh])
    history.attrs["before"] = before
    try:
        since = min(weather.made.max() + pd.Timedelta(days=1), today)
        new = download_weather(max(since, today - pd.Timedelta(days=10)).date(), today.date())
        weather = pd.concat([weather[~weather.made.isin(new.made)], new]).sort_values(["made", "day"])
    except (OSError, ValueError, AttributeError) as error:      # the forecast still runs, and the check below fails
        print("No weather today:", error)

    calendar = Calendar(history, weather, today + pd.Timedelta(days=DAYS))
    parts, low, high = forecast(calendar, history, calendar.at([today])[0])
    results = check(history, fresh, weather, today, parts, low, high, day_before(published).get(history.index[-1]))

    lines = pd.DataFrame(parts.T.round().astype(int), columns=AGENCIES)
    lines.insert(0, "made", today)
    lines.insert(1, "day", today + pd.to_timedelta(np.arange(DAYS), "D"))
    lines["total"], lines["low"], lines["high"] = lines[AGENCIES].sum(axis=1), low.round().astype(int), high.round().astype(int)
    published = pd.concat([published[published.made != today], lines]).sort_values(["made", "day"])

    if drill:
        return history, weather, published, results
    history.to_csv(DATA / "requests.csv", date_format="%Y-%m-%d", lineterminator="\n")
    weather.to_csv(DATA / "weather.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    published.to_csv(DATA / "forecasts.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    return history, weather, published, results


def day_before(published):
    """For each day, the total forecast the morning before. Until the project went live, from the backtest."""
    tested = pd.read_csv(RESULTS / "backtest.csv", parse_dates=["made", "day"]).rename(columns={"model": "total"})
    both = pd.concat([tested[["made", "day", "total"]], published[["made", "day", "total"]]])
    return both[(both.day - both.made).dt.days == 1].drop_duplicates("day", keep="last").set_index("day").total.sort_index()


def score(published, history):
    """How the published forecasts did, against repeating last week, on the days that already happened."""
    total = history.sum(axis=1)
    done = published[published.day.isin(total.index) & (published.day >= published.made)].copy()
    if done.empty:
        return None
    done["real"] = done.day.map(total)
    done["week"] = [total[day - pd.Timedelta(days=7 if (day - made).days <= 7 - DELAY else 14)] for made, day in zip(done.made, done.day)]
    return {"since": f"{done.made.min():%Y-%m-%d}", "days": int(done.day.nunique()),
            "model": float(abs(done.total - done.real).sum() / done.real.sum()),
            "week": float(abs(done.week - done.real).sum() / done.real.sum()),
            "inside": float(((done.real >= done.low) & (done.real <= done.high)).mean())}


def build_page(history, weather, published, results, now):
    made = published.made.max()
    latest, total = published[published.made == made], history.sum(axis=1)
    ahead = day_before(published)[history.index[-56]:]
    page = {
        "updated": f"{now:%Y-%m-%dT%H:%M}", "made": f"{made:%Y-%m-%d}", "checks": results,
        "past": [[f"{day:%Y-%m-%d}", int(n)] for day, n in total.iloc[-56:].items()],
        "before": [[f"{day:%Y-%m-%d}", int(n)] for day, n in ahead.items()], "launch": f"{published.made.min():%Y-%m-%d}",
        "next": [{"day": f"{r.day:%Y-%m-%d}", "total": int(r.total), "low": int(r.low), "high": int(r.high),
                  **{a: int(getattr(r, a)) for a in AGENCIES}} for r in latest.itertuples()],
        "weather": weather[weather.made == made][["high", "low", "rain", "snow"]].round(2).to_dict("records"),
        "agencies": {a: [int(latest[a].sum()), int(history[a].iloc[-7:].sum())] for a in AGENCIES},
        "backtest": json.loads((RESULTS / "backtest.json").read_text(encoding="utf8")), "live": score(published, history)}
    site = HERE / "site"
    shutil.copytree(HERE / "fonts", site / "fonts", dirs_exist_ok=True)
    template = (HERE / "page.html").read_text(encoding="utf8")
    (site / "index.html").write_text(template.replace("/*DATA*/null", json.dumps(page, separators=(",", ":"))), encoding="utf8", newline="\n")
    return page


# ---------------------------------------------------------------- backtest

def backtest(year=365, block=30):
    """A year of mornings. Every 30 days the model is trained again, only with what was known by then."""
    history = pd.read_csv(DATA / "requests.csv", index_col="day", parse_dates=True)
    weather = pd.read_csv(DATA / "weather.csv", parse_dates=["made", "day"])
    calendar = Calendar(history, weather, history.index[-1] + pd.Timedelta(days=DAYS + DELAY))
    n, total = len(history), history.sum(axis=1).to_numpy(float)
    rows = []
    for start in range(n - year - 180, n, block):                     # the first 180 days only feed the range
        made, day = pairs(np.arange(start, min(start + block, n)))
        made, day = made[day < n], day[day < n]                        # the last mornings have not seen their whole week
        parts = []
        for agency in AGENCIES:
            counts = history[agency].to_numpy(float)
            parts.append(predict(fit(calendar, counts, start - DELAY), calendar, counts, made, made - DELAY, day))
        rows.append(pd.DataFrame(np.array(parts).T, columns=AGENCIES).assign(made=made, day=day))
        print(f"{calendar.days[start]:%Y-%m-%d}", flush=True)
    t = pd.concat(rows, ignore_index=True)
    t["ahead"], t["model"], t["real"] = t.day - t.made, t[AGENCIES].sum(axis=1), total[t.day]
    first = np.where(t.ahead <= 7 - DELAY, 7, 14)
    t["week"] = total[t.day - first]
    t["four"] = np.mean([total[t.day - first - 7 * i] for i in range(4)], axis=0)
    miss = np.log(t.real / t.model)
    for made in t.made.unique():                                       # the range that would have been published
        seen = (t.day <= made - DELAY) & (t.made > made - 190)
        for ahead in range(DAYS):
            here, before = (t.made == made) & (t.ahead == ahead), miss[seen & (t.ahead == ahead)]
            if here.any() and len(before) > 100:
                t.loc[here, ["low", "high"]] = np.exp(np.quantile(before, RANGE)) * t.loc[here, "model"].iloc[0]
    t = t[t.made >= n - year].copy()
    def error(name, of=t):
        return float(abs(of[name] - of.real).sum() / of.real.sum())
    summary = {"from": f"{calendar.days[t.made.min()]:%Y-%m-%d}", "to": f"{calendar.days[t.day.max()]:%Y-%m-%d}", "mornings": int(t.made.nunique()),
               "average": float(t.real[t.ahead == 0].mean()), **{name: error(name) for name in ("model", "four", "week")},
               "inside": float(((t.real >= t.low) & (t.real <= t.high))[t.low.notna()].mean()),
               "by_day": [{name: error(name, t[t.ahead == a]) for name in ("model", "four", "week")} for a in range(DAYS)]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "backtest.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf8", newline="\n")
    out = t[["made", "day", "model", "low", "high", "four", "week", "real"]].copy()
    out["made"], out["day"] = calendar.days[t.made], calendar.days[t.day]
    out.to_csv(RESULTS / "backtest.csv", index=False, date_format="%Y-%m-%d", float_format="%.0f", lineterminator="\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_day"}, indent=1))
    print("By days ahead:", [round(100 * d["model"], 1) for d in summary["by_day"]])


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--backtest", action="store_true", help="measure the last year again")
    options.add_argument("--drill", action="store_true", help="pretend the city's data stopped, to see the alert work")
    options = options.parse_args()
    if options.backtest:
        backtest()
    else:
        now = pd.Timestamp.now("America/New_York").tz_localize(None)
        *tables, results = run(now.normalize(), options.drill)
        build_page(*tables, results, now)
        (HERE / "site" / "checks.json").write_text(json.dumps(results, indent=1), encoding="utf8")
        for r in results:
            print("ok  " if r["passed"] else "LOOK", r["name"], "-", r["detail"])
