# GlobalTrade Intelligence AI — Data Inventory

## Purpose

Record the datasets required by V1, their sources, availability,
limitations, intended use, and collection status.

The objective is to collect reliable, time-correct information,
not the largest possible quantity of data.

## Initial Prediction Scope

- Instrument: XAU/USD
- Trading style: Intraday
- Source candle interval: 15 minutes
- Prediction horizon: 1 hour
- Initial data budget: Free sources

## Data Inventory

| Data group | Initial source | Frequency | Intended use | Status |
|---|---|---|---|---|
| XAU/USD BID/ASK | Dukascopy | M1 | Market prices and execution-side analysis | Sample downloaded |
| XAU/USD M15 | Derived from M1 | 15 minutes | Model input and historical testing | BID/ASK transformations validated |
| USD indicators | FRED | Daily | Macro conditions | Planned |
| US Treasury yields | FRED | Daily | Interest-rate environment | Planned |
| US inflation | BLS / FRED | Monthly | Macro conditions | Planned |
| US employment | BLS / FRED | Monthly | Macro conditions | Planned |
| Federal Reserve decisions | Federal Reserve | Event-based | Monetary policy events | Planned |
| Technical features | Derived from market prices | 15 minutes | Trend, volatility and price structure | Planned |
| Strategy signals | Defined and tested internally | 15 minutes | Test trading hypotheses | Planned |
| COT positioning | CFTC | Weekly | Futures positioning | Planned |
| Gold ETF flows | World Gold Council | Weekly / monthly | Investment demand | Planned |
| Financial news | To be selected | Event-based | News and sentiment features | Deferred |
| Analyst forecasts | To be selected | Publication-based | External forecast comparison | Deferred |

## Data Quality Requirements

For each dataset, record:

1. Original source and instrument or series identifier.
2. Timestamp and timezone.
3. Publication time and actual availability time.
4. Historical coverage and missing observations.
5. Update frequency.
6. Revisions and historical data vintages.
7. Units and definitions.
8. Licensing and access limitations.
9. Validation checks.
10. Intended model or system use.

## Point-in-Time Rule

A feature must only use information that was available at the prediction timestamp.

Do not use:
- Future candles.
- Economic releases before publication.
- Revised macroeconomic values as though they were originally published.
- News articles before their publication time.
- Analyst forecasts that were published after the prediction timestamp.

## Research Rule

A strategy or feature is a hypothesis until it has been tested.

Compare additional information against a simpler baseline using chronological out-of-sample evaluation and realistic trading costs.

Do not optimize for win rate alone.

## Current Status

Initial Dukascopy BID and ASK M1-to-M15 transformations have been independently validated on the downloaded two-day sample.

The original feed, historical coverage, session gaps, and execution assumptions still require further validation.

## Selected Macroeconomic Data — Initial V1 Scope

| Dataset | Provider | Series ID | Frequency | Intended use |
|---|---|---|---|---|
| 10-year real Treasury yield | FRED | DFII10 | Daily | Real interest-rate environment |
| 10-year nominal Treasury yield | FRED | DGS10 | Daily | Nominal interest-rate environment |
| Broad US dollar index | FRED | DTWEXBGS | Daily | USD strength |
| Consumer Price Index | FRED / BLS | CPIAUCSL | Monthly | Inflation conditions |
| Unemployment rate | FRED / BLS | UNRATE | Monthly | Labor-market conditions |
| Nonfarm payroll employment | FRED / BLS | PAYEMS | Monthly | Employment changes |
| Federal Reserve policy announcements | Federal Reserve | FOMC events | Event-based | Monetary policy decisions |

## Macroeconomic Data Timing Rules

For every observation, distinguish:

- observation_date: the period described by the economic value.
- release_datetime: when the information became public.
- available_at: when the system could actually use it.
- vintage_date: the historical version of the value.

Do not expose a macroeconomic observation to the model before its public release and actual availability.

Use historical data vintages where revisions matter.

Daily data must not automatically be treated as available at the start of its observation date.

Monthly data must not be forward-filled into historical predictions before its release.

Federal Reserve policy decisions must be recorded using their actual announcement timestamps.

## Initial Collection Decision

Start with the six selected economic series and FOMC announcements.

Do not add more macroeconomic indicators until we have tested the usefulness of these initial datasets.

All macroeconomic features are research candidates, not proven profitable trading signals.

### Missing Data Findings — Initial FRED Collection

**Collection period:** 2020-01-01 onward  
**Source:** Federal Reserve Economic Data (FRED)  
**Status:** Initial collection and response-completeness validation passed.

| Series | Missing observations | Finding |
|---|---:|---|
| DFII10 | 76 | Missing dates largely align with US Treasury non-publication days. |
| DGS10 | 76 | Same missing-date pattern as DFII10. |
| DTWEXBGS | 77 | Has a different publication/missing-date pattern from Treasury yields. |
| CPIAUCSL | 1 | October 2025 missing due to the federal government shutdown and disrupted BLS data collection. |
| UNRATE | 1 | October 2025 missing because the Current Population Survey did not collect the data. |
| PAYEMS | 0 | No missing observations in this initial collection. |

**Data handling rules:**

1. The FRED value `"."` represents a missing observation, not zero.
2. Preserve genuine missing observations.
3. Do not invent missing economic values through interpolation.
4. Do not assume all economic series share the same publication calendar.
5. Observation dates are not necessarily publication dates.
6. Do not use macroeconomic observations in historical model predictions before their actual public availability.
7. Historical revisions and data vintages must be considered before backtesting.

**Current limitation:** The collected FRED observations are raw research data. They are not yet safe for direct historical alignment with XAU/USD M15 candles because actual information-availability timestamps and historical data vintages have not yet been fully established.