"""Which trading session each headline counts toward."""

import pandas as pd
import pytest

from stockpred.config import INDIA, US
from stockpred.features import daily_sentiment

# Mon 2 to Fri 13 Nov 2026, with Wed 11 Nov removed to act as an exchange holiday
SESSIONS = pd.bdate_range("2026-11-02", "2026-11-13").drop(pd.Timestamp("2026-11-11"))


def session_of(moment: str, exchange) -> str | None:
    """The session that a headline published at `moment` (exchange time) counts toward."""
    published = pd.Timestamp(moment, tz=exchange.timezone).tz_convert("UTC")
    news = pd.DataFrame({"published": [published], "positive": [0.9], "negative": [0.1]})
    daily = daily_sentiment(news, SESSIONS, exchange)
    hit = daily[daily != 0]
    assert len(hit) <= 1
    return f"{hit.index[0]:%a %d}" if len(hit) else None


@pytest.mark.parametrize(
    ("exchange", "moment", "session"),
    [
        (US, "2026-11-03 09:00", "Tue 03"),
        (US, "2026-11-03 15:59", "Tue 03"),  # just before the close
        (US, "2026-11-03 16:00", "Wed 04"),  # at the close
        (US, "2026-11-03 23:59", "Wed 04"),
        (US, "2026-11-06 17:00", "Mon 09"),  # Friday evening
        (US, "2026-11-07 12:00", "Mon 09"),  # weekend
        (US, "2026-11-11 10:00", "Thu 12"),  # holiday
        (US, "2026-11-10 18:00", "Thu 12"),  # evening before a holiday
        (INDIA, "2026-11-03 09:00", "Tue 03"),
        (INDIA, "2026-11-03 15:29", "Tue 03"),
        (INDIA, "2026-11-03 15:30", "Wed 04"),
        (INDIA, "2026-11-03 16:00", "Wed 04"),  # used to count as Tuesday
        (INDIA, "2026-11-03 20:00", "Wed 04"),
        (INDIA, "2026-11-03 23:59", "Wed 04"),
        (INDIA, "2026-11-07 12:00", "Mon 09"),
        (INDIA, "2026-11-11 10:00", "Thu 12"),
    ],
)
def test_headline_counts_toward_the_first_session_closing_after_it(exchange, moment, session):
    assert session_of(moment, exchange) == session


def test_news_after_the_last_close_reaches_no_session():
    assert session_of("2026-11-13 16:00", US) is None


def test_daily_sentiment_is_the_mean_of_the_days_headlines():
    news = pd.DataFrame(
        {
            "published": pd.to_datetime(["2026-11-03 15:00", "2026-11-03 16:00"], utc=True),
            "positive": [0.8, 0.1],
            "negative": [0.2, 0.5],
        }
    )
    daily = daily_sentiment(news, SESSIONS, US)
    assert daily.loc["2026-11-03"] == pytest.approx((0.6 - 0.4) / 2)
    assert daily.drop(pd.Timestamp("2026-11-03")).eq(0).all()
