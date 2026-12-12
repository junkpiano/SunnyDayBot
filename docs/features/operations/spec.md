# Operations — spec

## Purpose

Keep the site up to date by itself, and never publish worse data than it already has.

## Behaviour

- **Schedule (JST):** 07:17 after the US close, for the day's estimates; 13:17 after MUFG has
  published the day's TTM; every hour from 19:17 to 23:17, as NAVs come out (fund companies in
  the evening, the Investment Trusts Association late at night).
- **Publishing:** each run rebuilds the whole site and publishes it as a static site at
  <https://junkpiano.github.io/SunnyDayBot/>: the page, `history.json`, `funds.json`,
  `history/<fund_id>.json` per fund and `<market>_forecast.png` per market.
- **Deploying:** a change on `main` reaches the site at the next scheduled run, once its tests
  have passed.
- **Failures:** a market or fund whose data fails is left out of that run; if the published
  estimate history can't be read, the run stops rather than publish an empty one.

## Contract: data sources

| Data | Source |
|---|---|
| Index, ETF, gold, Bitcoin and USD/JPY prices | Yahoo Finance chart API: `https://query1.finance.yahoo.com/v8/finance/chart/<ticker>?interval=<1d or 60m>&range=<5y, 5d or 1mo>`; closes in `chart.result[0].indicators.quote[0].close`, bar start times in `timestamp` |
| MSCI index levels (MSCI ACWI `892400`, MSCI World `990100`) | MSCI: `https://app2.msci.com/products/service/index/indexmaster/getLevelDataForGraph?currency_symbol=USD&index_variant=NETR&start_date=<yyyymmdd>&end_date=<yyyymmdd>&data_frequency=DAILY&index_codes=<code>`; levels in `indexes.INDEX_LEVELS[]` as `{level_eod, calc_date: yyyymmdd}` |
| Fund NAVs since inception | Each fund's CSV ([funds](../funds/spec.md)): one row per day, first column the date (`2026/11/02` or `2026年11月02日`), second the NAV |
| USD TTM | MUFG: `https://www.murc-kawasesouba.jp/fx/past/index.php?id=<yymmdd>`; the page for that day says `As of <Month> <D>, <YYYY>`, and its USD row has TTS then TTB; a day not archived yet shows another date |

Yahoo is retried twice on HTTP 429, after 2 s and 4 s.

## Contract: estimate history (`history.json`)

Published at the site root and read back by every run, so any implementation must read and write
exactly this format:

```json
{"<fund name>": [
  {"base": "2026-11-02", "runs": [["2026-11-03T22:17:00Z", 37306.2], ...], "estimate": null, "actual": null},
  {"base": "2026-10-30", "estimate": 37100.0, "actual": 37090.0}
]}
```

- `base` is the NAV date the estimate starts from. While the next NAV is pending, every run
  appends `[time, estimate]` to `runs`.
- Once that NAV is out, `runs` is replaced by the chosen `estimate` and the `actual` NAV.
- Up to 2,500 entries are kept per fund; the card's error averages the latest 120.
- Estimates are kept here rather than read back from each published history file: in a trial,
  GitHub Pages answered 503 for 9 of 34 such reads, and a file that can't be read can't be
  rewritten safely.

## Contract: fund list (`funds.json`)

Published at the site root by every run, for other readers such as the SunnyDay iOS app:

```json
[{"name": "eMAXIS Slim 全世界株式（オール・カントリー）", "group": "MSCI", "id": "253425",
  "nav": 35610.0, "nav_date": "2026-11-27", "high": 39019.0, "high_date": "2026-08-14",
  "drawdown_pct": -8.74}, ...]
```

- A JSON array, always the full list: every fund the bot estimates, whether or not its data was
  available that run, in the page's order (a group's funds are next to each other, groups in the
  order they first appear).
- `name` (unique; the key used in `history.json`), `group` (the page's group heading) and `id`
  (the file name of its `history/<id>.json`, without `.json`) are strings and always present.
- `nav` and `nav_date` are the latest published NAV; `high` and `high_date` the highest NAV since
  inception (the latest day of equal highs); `drawdown_pct` = (nav ÷ high − 1) × 100, 2 decimals.
  All five are null when the fund's data failed in that run.

## Acceptance

- OPS-1: Every change is tested automatically before it can reach the site, and the site is
  generated only from a change whose tests passed.
- OPS-2: A failure to read the live estimate history other than "not found" stops the run before
  anything is written.
- OPS-3: Up to 2,500 estimates are kept per fund.
- OPS-4: Every run publishes `funds.json`: each fund's name, group and id, in the page's order.
- OPS-5: Each `funds.json` entry has the latest NAV, the high since inception and its date (the
  app's high line), and the drawdown from it to 2 decimals; null when the
  fund's data failed in that run.
- OPS-6: Every run publishes `privacy.html`, the privacy policy of 投信予報 (app and page): no
  personal data collected, favorites and data only on the device (leaving it only in a file the user exports
  from the app), GitHub Pages' access logs,
  contact through GitHub Issues; and the disclaimer (information, not a solicitation; no
  guarantee of accuracy; no liability for losses). The app's App Store listing links to it.

## Non-functional

- NFR-1: A static site, rebuilt on the schedule above, with no server of its own. Met.

## Not doing

- Describing one particular host's setup in the repository.
