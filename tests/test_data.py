from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hedgefund.data import MarketData, SyntheticProvider, validate_bars
from hedgefund.data.cache import CachingProvider
from hedgefund.data.csv_provider import CsvProvider
from hedgefund.errors import DataUnavailableError, DataValidationError


def _good_frame(n: int = 30) -> pd.DataFrame:
    index = pd.bdate_range("2021-01-04", periods=n)
    close = np.linspace(100.0, 120.0, n)
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        },
        index=index,
    )


def test_valid_frame_passes():
    out = validate_bars(_good_frame(), "AAA")
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.is_monotonic_increasing


def test_missing_column():
    frame = _good_frame().drop(columns=["volume"])
    with pytest.raises(DataValidationError, match="missing column"):
        validate_bars(frame, "AAA")


def test_duplicate_timestamps():
    frame = _good_frame()
    frame = pd.concat([frame, frame.iloc[[5]]])
    with pytest.raises(DataValidationError, match="duplicate timestamp"):
        validate_bars(frame, "AAA")


def test_unsorted_index_is_sorted_not_rejected():
    frame = _good_frame().iloc[::-1]
    out = validate_bars(frame, "AAA")
    assert out.index.is_monotonic_increasing


def test_negative_price_rejected():
    frame = _good_frame()
    frame.iloc[3, frame.columns.get_loc("low")] = -1.0
    with pytest.raises(DataValidationError, match="non-positive price"):
        validate_bars(frame, "AAA")


def test_negative_volume_rejected():
    frame = _good_frame()
    frame.iloc[3, frame.columns.get_loc("volume")] = -5.0
    with pytest.raises(DataValidationError, match="negative volume"):
        validate_bars(frame, "AAA")


def test_high_below_close_rejected():
    frame = _good_frame()
    frame.iloc[7, frame.columns.get_loc("high")] = frame["close"].iloc[7] - 5.0
    with pytest.raises(DataValidationError, match="high below"):
        validate_bars(frame, "AAA")


def test_low_above_open_rejected():
    frame = _good_frame()
    # Above open and close but still under high, so the high check does not fire first.
    frame.iloc[7, frame.columns.get_loc("low")] = frame["close"].iloc[7] + 0.5
    with pytest.raises(DataValidationError, match="low above"):
        validate_bars(frame, "AAA")


def test_too_many_missing_closes_rejected():
    frame = _good_frame(20)
    frame.iloc[:5, frame.columns.get_loc("close")] = np.nan
    with pytest.raises(DataValidationError, match="missing"):
        validate_bars(frame, "AAA", max_missing_frac=0.02)


def test_infinite_value_rejected():
    frame = _good_frame()
    frame.iloc[2, frame.columns.get_loc("close")] = np.inf
    with pytest.raises(DataValidationError, match="infinite"):
        validate_bars(frame, "AAA")


def test_empty_frame_rejected():
    with pytest.raises(DataValidationError, match="no bars"):
        validate_bars(pd.DataFrame(), "AAA")


# -- MarketData -----------------------------------------------------------
def test_panel_aligns_ragged_history():
    a = _good_frame(30)
    b = _good_frame(30).iloc[5:]
    md = MarketData.from_frames({"A": a, "B": b})
    assert md.index.equals(b.index)
    assert md.close.notna().all().all()


def test_panel_rejects_disjoint_history():
    a = _good_frame(10)
    b = _good_frame(10)
    b.index = pd.bdate_range("2023-01-02", periods=10)
    with pytest.raises(DataValidationError, match="no overlapping history"):
        MarketData.from_frames({"A": a, "B": b})


def test_forward_fill_will_not_bridge_a_long_gap():
    a = _good_frame(60)
    b = _good_frame(60).drop(index=_good_frame(60).index[10:40])
    md = MarketData.from_frames({"A": a, "B": b}, max_stale_bars=3)
    # 10 bars before the hole, 3 bars of permitted staleness, 20 after: the
    # remaining 27 bars of the hole are dropped rather than papered over.
    assert len(md.index) == 33
    assert not md.index.intersection(a.index[13:40]).size


def test_panel_forward_fills_gaps_only_from_the_past():
    a = _good_frame(10)
    b = _good_frame(10)
    b = b.drop(index=b.index[4])
    md = MarketData.from_frames({"A": a, "B": b})
    filled = md.bars["B"].loc[a.index[4], "close"]
    assert filled == pytest.approx(b["close"].iloc[3])


def test_field_and_returns():
    md = MarketData.from_frames({"A": _good_frame(10), "B": _good_frame(10)})
    assert md.field("close").shape == (10, 2)
    assert md.returns().iloc[0].isna().all()
    with pytest.raises(KeyError):
        md.field("vwap")


# -- providers ------------------------------------------------------------
def test_synthetic_provider_is_deterministic():
    a = SyntheticProvider(seed=3).fetch(["X", "Y"], "2021-01-01", "2021-06-30")
    b = SyntheticProvider(seed=3).fetch(["X", "Y"], "2021-01-01", "2021-06-30")
    pd.testing.assert_frame_equal(a["X"], b["X"])
    c = SyntheticProvider(seed=4).fetch(["X"], "2021-01-01", "2021-06-30")
    assert not np.allclose(a["X"]["close"], c["X"]["close"])


def test_synthetic_provider_output_is_self_consistent():
    frames = SyntheticProvider(seed=5).fetch(["X"], "2021-01-01", "2021-12-31")
    frame = frames["X"]
    assert (frame["high"] >= frame[["open", "close", "low"]].max(axis=1)).all()
    assert (frame["low"] <= frame[["open", "close", "high"]].min(axis=1)).all()
    assert (frame[["open", "high", "low", "close"]] > 0).all().all()


def test_csv_provider_roundtrip(tmp_path):
    frame = _good_frame(40)
    frame.index.name = "date"
    frame.to_csv(tmp_path / "AAA.csv")
    provider = CsvProvider(str(tmp_path))
    out = provider.fetch(["AAA"], "2021-01-04", "2021-02-26")
    assert not out["AAA"].empty


def test_csv_provider_missing_file(tmp_path):
    with pytest.raises(DataUnavailableError, match="no such file"):
        CsvProvider(str(tmp_path)).fetch(["ZZZ"], "2021-01-01", "2021-12-31")


def test_csv_provider_back_adjusts_for_splits(tmp_path):
    frame = _good_frame(10)
    frame["adj_close"] = frame["close"] / 2.0
    frame.index.name = "date"
    frame.to_csv(tmp_path / "SPL.csv")
    out = CsvProvider(str(tmp_path)).fetch(["SPL"], "2021-01-01", "2021-12-31")["SPL"]
    assert out["close"].iloc[0] == pytest.approx(frame["close"].iloc[0] / 2.0)
    assert out["volume"].iloc[0] == pytest.approx(frame["volume"].iloc[0] * 2.0)


def test_cache_serves_second_call_without_the_inner_provider(tmp_path):
    class CountingProvider:
        def __init__(self):
            self.calls = 0

        def fetch(self, symbols, start, end):
            self.calls += 1
            return SyntheticProvider(seed=1).fetch(symbols, start, end)

    inner = CountingProvider()
    cache = CachingProvider(inner, cache_dir=str(tmp_path))
    first = cache.fetch(["A"], "2021-01-01", "2021-03-31")
    second = cache.fetch(["A"], "2021-01-01", "2021-03-31")
    assert inner.calls == 1
    pd.testing.assert_frame_equal(first["A"], second["A"], check_freq=False)


def test_cache_survives_a_corrupt_entry(tmp_path):
    cache = CachingProvider(SyntheticProvider(seed=1), cache_dir=str(tmp_path))
    cache.fetch(["A"], "2021-01-01", "2021-03-31")
    for path in tmp_path.glob("*.csv"):
        path.write_text("this is not a csv\x00\x00")
    assert not cache.fetch(["A"], "2021-01-01", "2021-03-31")["A"].empty
