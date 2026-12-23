# Financial News Sentiment and Stock Price Prediction

Stock price prediction with NLP and deep learning: LSTM vs Transformer, explained with SHAP.

The system combines a stock's daily market data and technical indicators with FinBERT sentiment from
financial news headlines. It tunes and trains LSTM and Transformer models to predict the next day's
closing price, compares them with MAE, RMSE and R², and uses SHAP to explain which features drove each
prediction. A Streamlit dashboard shows everything, including live prices and headlines.

Project report and review slides are in [`docs/`](docs/).

## Setup

Requires Python 3.10 or newer (tested with 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The FinBERT model (~440 MB) downloads automatically the first time it runs.

## Usage

**Dashboard.** Enter a ticker, run the analysis and explore the results:

```bash
streamlit run app.py
```

Tabs: Prediction, Live market (refreshes every minute), News sentiment, Model comparison (with
tuning results), Explainability (SHAP), About. The dashboard follows the system's light or dark mode;
switch it from the menu at the top right.

**Notebook.** [`stock_prediction.ipynb`](stock_prediction.ipynb) runs the method one stage at a time
with Matplotlib charts. Open it with `jupyter notebook`, or in
[Google Colab](https://colab.research.google.com/github/Praisser/FinBERT/blob/main/stock_prediction.ipynb),
where its first cell installs everything.

**Command line.** Runs the full pipeline and writes results to `artifacts/<TICKER>/`:

```bash
python -m stockpred AAPL
python -m stockpred RELIANCE.NS --years 3 --query "Reliance Jio"
```

News is searched by company name, looked up on Yahoo Finance (`"Reliance Industries"`, `Apple stock`).
Use `--query`, or the **News search** field on the dashboard, to search for something else.

**Multi-stock experiment.** Tests whether the models have real skill, with walk-forward validation on the
seven stocks listed in `config.py`:

```bash
python -m stockpred.experiment              # or name stocks: python -m stockpred.experiment AAPL TCS.NS
```

The first run for a stock takes several minutes, mostly collecting and scoring five years of headlines. Later runs
only fetch news published since the last run, so they only take as long as the training.

## How it works

| Stage | Module | What happens |
|---|---|---|
| 1. Data collection | `collect.py`, `ingest.py`, `db.py` | Daily OHLCV from Yahoo Finance; headlines from Google News, one week at a time. Both are stored in a SQLite database (`data/market.db`), and only missing periods are fetched |
| 2. Sentiment analysis | `sentiment.py` | FinBERT (`ProsusAI/finbert`) gives each new headline positive / negative / neutral probabilities, stored with the headline |
| 3. Feature engineering | `features.py` | RSI, MACD, SMA, EMA, volume ratio, returns; headlines averaged into a daily sentiment score |
| 4. Data integration | `features.py` | Market features and daily sentiment merged into one dataset, aligned by trading day |
| 5. Pre-processing | `dataset.py` | 30-day sliding windows, chronological 70/15/15 train/val/test split, scaling fitted on training data only |
| 6. Training and tuning | `models.py`, `train.py` | LSTM and Transformer encoder (PyTorch). A grid search over model size and depth keeps the setting with the lowest validation loss. That setting is then trained from 5 random seeds and the forecasts are averaged |
| Baselines | `baselines.py` | A naive forecast (tomorrow's close equals today's) and ridge regression on the same input windows |
| 7. Evaluation | `evaluate.py` | MAE, RMSE, R² on the test period, **with and without** sentiment, plus skill against the naive baseline, R² on returns, directional accuracy and a Diebold-Mariano significance test |
| Experiment | `experiment.py` | Walk-forward validation over several stocks: 5 consecutive test blocks each, tuned separately |
| 8. Explainability | `explain.py` | SHAP (GradientExplainer): contribution of every feature to every prediction |
| Dashboard | `app.py`, `dashboard/` | Prediction and next-day forecast, live market, news sentiment, model comparison, SHAP, and an About page. The look is defined in `dashboard/style.css` and `.streamlit/config.toml` |
| Report figures | `plots.py` | Matplotlib charts saved as PNG files with every run and shown in the notebook |

`pipeline.py` runs the stages in order. All settings (window length, split sizes, tuning grid,
feature lists, live refresh interval) are in `config.py`.

### Real-time data

The dashboard's **Live market** tab refreshes every 60 seconds. Each refresh downloads 1-minute prices
and the last 24 hours of headlines. New headlines are scored with FinBERT and saved to the database.
The forecast is made at the last close, so headlines published after it cannot change it, even if the model
is run again. They count toward the next trading session and are used once that session has closed.

### Design notes

- **No look-ahead.** A headline published after the exchange's close (4 pm New York for US stocks,
  3:30 pm IST for NSE and BSE), or on a non-trading day, counts toward the next trading session. Google News gives
  most older headlines a date but no time. Those are treated as published at the end of that day, because
  they may have appeared after the close. Scalers are fitted on training data only. The split is
  chronological. Tuning uses the validation split, never the test split.
- **Finished days only.** While the exchange is open, and for 15 minutes after it closes, today's price is
  left out, so forecasts always start from a real close.
- **Return-based target.** Models predict the next day's log return, which is converted back to a
  price (`close_today × e^return`). Metrics are reported on that price. Price features are expressed as
  returns and ratios (for example close vs SMA). This keeps the inputs on a stable scale even when a
  stock trades far above its historical range.
- **High R² is not skill.** Prices move little from one day to the next, so repeating today's price already
  gives an R² close to 1. The skill score, `1 - RMSE_model / RMSE_naive`, shows whether a model does better
  than that: above 0 is better.
- **Clear differences only.** Results are called better or worse only when a Diebold-Mariano test gives
  p < 0.05 after Holm's correction for making several comparisons.
- **SHAP units.** SHAP explains the averaged forecast. Values are reported in percentage points of predicted next-day return. A
  feature's value is summed over the 30-day input window.

## Results

From `python -m stockpred.experiment` on 23 Dec 2026: AAPL, MSFT, JPM, XOM, RELIANCE.NS, TCS.NS and
HDFCBANK.NS, about 600 test days each, 5 walk-forward blocks and 5 random seeds.

| Change in RMSE against the naive baseline (positive is worse) | With sentiment | Without sentiment |
|---|---|---|
| Ridge regression | +0.39% | +0.24% |
| LSTM | +1.03% | +0.74% |
| Transformer | +1.38% | +1.29% |

- **No model beat the naive baseline**, on any of the seven stocks. Over all stocks together, both networks
  were clearly worse than it (p < 0.01).
- **News sentiment made no measurable difference.** The changes were +0.15% (ridge), +0.28% (LSTM) and
  +0.10% (Transformer), none of them statistically clear.
- **LSTM and Transformer did not differ measurably.** The LSTM had the lower error on 6 of 7 stocks, by
  0.35% on average with sentiment, but this is not statistically clear (p = 0.18).

How firm these are:

- The first two hold on every check made. The LSTM results depend on one stock: on TCS.NS it did unusually
  badly (4.7% worse than naive). Leaving that stock out, the LSTM is level with naive and clearly better than
  the Transformer. It stays in the results, because removing a stock after seeing its numbers would bias them.
- Transformer results are not exactly repeatable. Yahoo's prices differ by about 0.00003% between downloads, and
  training magnifies this: a second run changed AAPL's Transformer figure from +0.86% to +0.13%. Differences
  under about 1% on a single stock should not be read as real.

R² on price was between 0.96 and 0.99 for every model, and for the naive baseline too. This agrees with the
view that daily prices of large companies are very hard to predict from public data.

## Output files

`data/market.db` holds the collected data. It is only a cache: when a new version of the code changes its
layout, it is emptied and everything is downloaded again. It has three tables:
- `prices`: daily OHLCV per ticker
- `news`: headlines with their FinBERT scores; a headline repeated on another day is kept
- `news_weeks`: weeks already collected for each news search; a week that failed to download is retried on the next run

`artifacts/<TICKER>/`:

| File | Contents |
|---|---|
| `dataset.csv` | The integrated dataset: OHLCV, indicators, daily sentiment, target |
| `predictions.csv` | Actual, LSTM, Transformer and naive close over the test period |
| `shap_LSTM.csv`, `shap_Transformer.csv` | Per-feature SHAP values for each test prediction and the forecast |
| `summary.json` | Model comparison with baselines, effect of sentiment, every tuning trial, and the next-day forecast |
| `figures/*.png` | Prediction, sentiment, model comparison and SHAP charts for reports |

`artifacts/experiment/` holds the multi-stock experiment: `summary.md` (the answers), `results.csv` (metrics
per stock, fold and model) and `predictions.csv` (every prediction).

## Limitations

- Google News returns only about 1 to 3 headlines per trading day for older periods, and many more for
  the last few weeks. Days without news get a neutral sentiment of 0. Headline counts are not used as
  a feature, because they would reflect how old the data is rather than market activity.
- Closing times are set in `config.py` for US, NSE and BSE stocks. Other exchanges use their own time
  zone with an assumed 4 pm close, and the run logs a warning. Early-closing days, such as the US
  session after Thanksgiving, are treated as normal days.
- Results are for research and education. They are not investment advice.
