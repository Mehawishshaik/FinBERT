"""Shared fixtures. Every test runs offline, on a temporary database, with a fake FinBERT."""

import pandas as pd
import pytest
import torch

from stockpred import collect, db, sentiment

torch.set_num_threads(1)  # fastest for networks this small, and leaves the other cores free


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        raise AssertionError("tests must not use the network")

    def fake_finbert(headlines):
        row = {"positive": 0.6, "negative": 0.1, "neutral": 0.3, "label": "positive"}
        return pd.DataFrame([row] * len(headlines))

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "market.db")
    monkeypatch.setattr(collect.requests, "get", no_network)
    monkeypatch.setattr(collect.yf, "Ticker", no_network)
    monkeypatch.setattr(sentiment, "score_headlines", fake_finbert)
