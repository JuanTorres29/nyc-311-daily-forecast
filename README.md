# New York's 311, seven days ahead

A forecast that runs on its own. Every morning it downloads the city's 311 requests, checks them, forecasts the next seven days for each agency, publishes the page and raises an alert if something looks wrong. Nobody has to open it for it to work.

**[Open the page](https://juantorres29.github.io/nyc-311-daily-forecast/)** · [Every forecast it has published](data/forecasts.csv)

![The page](page.png)

## Is it better than a simple rule?

A year of mornings, December 2025 to December 2026. Each forecast was made only with what was known that day, and compared with two rules anyone could use.

| | Average miss | Today | Six days ahead |
|---|---:|---:|---:|
| **This forecast** | **6.8%** | **6.6%** | **7.1%** |
| The usual day: average of the last four of that weekday | 9.2% | 9.3% | 9.5% |
| Last week again | 10.5% | 10.6% | 10.9% |

It misses by a quarter less than the usual day. The range on the page promises to hold 8 days out of 10: over that year it held 80%.

Weather is worth the trouble. Without it, the miss goes up by about one point. The program learns from the weather *forecast* of each morning, not from the weather that finally came, because that is all anyone has at 6:40 am.

## What happens every morning

1. **Test.** Thirteen tests run first. If one fails, nothing is published.
2. **Download.** The last 45 days of requests, because the city corrects past days, and the National Weather Service forecast for Central Park.
3. **Forecast.** One LightGBM model per agency, trained again each morning on almost six years. It doesn't predict the number itself, but how far the day will be from the last four of that weekday: that gap is what the calendar, the holidays, the trend and the weather explain.
4. **Check.** Seven checks, each with its number, shown on the page.
5. **Publish.** The page, the day's data and the forecast. Past forecasts are never edited, so anyone can measure them.
6. **Warn.** If a check fails, an issue opens in this repository and GitHub notifies the owner. When everything passes again, it closes itself.

| Check | It warns when |
|---|---|
| The city's data is up to date | the last full day is more than two days old |
| No day is missing | there is a gap or an empty day |
| The latest day looks normal | it is 35% above or below its forecast |
| Every agency is reporting | one falls below 40% of its usual volume, or goes above 250% |
| Past days have not been rewritten | the total of the last weeks moves by 2% |
| The weather forecast arrived | any of the seven days is missing |
| The forecast makes sense | a number is missing, negative or outside its own range |

The alert has been practiced: `--drill` pretends the city stopped publishing three days ago. [This is the issue it opened](https://github.com/JuanTorres29/nyc-311-daily-forecast/issues?q=label%3Aalert).

## Where it falls short

- **The days after a snowstorm.** February 24, 2026 had 22,805 requests and the forecast said 12,607. There are one or two storms like that a year, too few to learn from. Adding the snow already on the ground didn't help.
- **Holidays that move people around.** The day after Thanksgiving came in 25% above the forecast.
- **It counts requests, not urgency.** A blocked driveway and a building without heat weigh the same.
- The backtest uses the counts as they stand today. The city sometimes adds requests days later, so the live miss can be a little higher. The page shows it once there are seven days to measure.

## Run it

```bash
pip install -r requirements.txt
python forecast.py               # this morning's run, about half a minute
python forecast.py --backtest    # measure the last year again
python -m pytest                 # the rules it can't break
```

The page is left in `site/`. No keys or accounts are needed.

| File | What it is |
|---|---|
| `forecast.py` | The whole program: download, features, model, checks, page and backtest |
| `page.html` | The page, waiting for the day's numbers |
| `alert.sh` | Opens, updates and closes the alert |
| `.github/workflows/daily.yml` | The schedule: every day at 6:40 am in New York |
| `data/` | Requests by day and agency since 2020, the weather forecast of each morning since August 2020, and every forecast published |
| `results/` | The backtest, morning by morning |

## Sources

- [311 Service Requests](https://data.cityofnewyork.us/d/erm2-nwe9), NYC Open Data. Only daily counts by agency are used.
- National Blend of Models, National Weather Service, through the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/mos/), which keeps what was forecast each morning.
