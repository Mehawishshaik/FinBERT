"""Exchange lookup and price downloads."""

from datetime import date

import pandas as pd
import pytest

from stockpred import collect
from stockpred.config import INDIA, US


@pytest.fixture
def yahoo(monkeypatch):
    """A fake yfinance.Ticker. Set yahoo.metadata and yahoo.prices to choose its answers."""

    class Yahoo:
        metadata, prices = {}, pd.DataFrame()

        def __call__(self, ticker):
            return self

        def get_history_metadata(self):
            return self.metadata

        def history(self, **kwargs):
            return self.prices

    fake = Yahoo()
    monkeypatch.setattr(collect.yf, "Ticker", fake)
    collect.exchange_for.cache_clear()
    yield fake
    collect.exchange_for.cache_clear()


@pytest.mark.parametrize(("ticker", "exchange"), [("AAPL", US), ("BRK-B", US), ("RELIANCE.NS", INDIA), ("reliance.bo", INDIA)])
def test_known_exchanges_need_no_lookup(ticker, exchange):
    assert collect.exchange_for(ticker) == exchange


def test_unknown_exchange_uses_yahoos_time_zone_and_warns(yahoo, caplog):
    yahoo.metadata = {"exchangeTimezoneName": "Europe/London"}
    exchange = collect.exchange_for("VOD.L")
    assert (exchange.timezone, exchange.close.hour) == ("Europe/London", 16)
    assert "VOD.L" in caplog.text


def test_index_in_a_known_time_zone_uses_that_exchanges_close(yahoo):
    yahoo.metadata = {"exchangeTimezoneName": "Asia/Kolkata"}
    assert collect.exchange_for("^NSEI") == INDIA


def test_exchange_without_a_time_zone_is_an_error(yahoo):
    with pytest.raises(ValueError, match="time zone"):
        collect.exchange_for("VOD.L")
