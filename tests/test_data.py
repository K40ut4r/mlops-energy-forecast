"""Ingestion, loading, validation and cleaning."""

from __future__ import annotations

import hashlib

import httpx
import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import CleanConfig, TargetConfig, load_params
from energy_forecast.data import ingest, load, validate
from energy_forecast.data.clean import clean_report, clean_series, fault_mask
from energy_forecast.utils import sha256_file


# ----------------------------------------------------------------- ingest
def _mock(content: bytes) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=content))
    )


def test_download_verifies_checksum(tmp_path):
    data = b"parquet bytes"
    dest = tmp_path / "f.parquet"
    ingest.download_file("https://x/f", dest, hashlib.sha256(data).hexdigest(), _mock(data))
    assert dest.read_bytes() == data


def test_download_rejects_corrupted_file(tmp_path):
    dest = tmp_path / "f.parquet"
    with pytest.raises(ingest.ChecksumError):
        ingest.download_file("https://x/f", dest, "0" * 64, _mock(b"tampered"))
    assert not dest.exists() and not dest.with_suffix(".parquet.part").exists()


def test_ingest_skips_intact_files_and_downloads_missing(fresh_params, tmp_path):
    cfg = fresh_params.data
    raw = fresh_params.path(cfg.raw_dir)
    status = ingest.ingest(cfg, raw, client=_mock(b""))
    assert set(status.values()) == {"cached"}

    target = raw / "dim/dim_asset.parquet"
    content = target.read_bytes()
    target.unlink()
    status = ingest.ingest(cfg, raw, client=_mock(content))
    assert status["dim/dim_asset.parquet"] == "downloaded"
    assert sha256_file(target) == cfg.files["dim/dim_asset.parquet"]


def test_file_url_is_pinned_to_revision():
    p = load_params()
    url = ingest.file_url(p.data, "fact/fact_energy_15m.parquet")
    assert p.data.revision in url and "/resolve/" in url


# ------------------------------------------------------------------- load
def test_loader_reads_only_the_target_asset_and_signal(fresh_params):
    """Wrong-target-column bug: another asset's rows must never reach the model."""
    raw = load.load_target_raw(fresh_params.path(fresh_params.data.raw_dir), fresh_params.target)
    assert set(raw["asset_id"]) == {"mi_a"}
    assert set(raw["signal_id"]) == {4}
    assert list(raw.columns) == load.RAW_COLUMNS
    assert raw["time"].is_monotonic_increasing


def test_resolve_signal_id_rejects_unknown_signal(fresh_params):
    signals = pd.read_parquet(fresh_params.path(fresh_params.data.raw_dir) / load.SIGNALS)
    assert load.resolve_signal_id(signals, "energy_kwh_15m", "ALL") == 4
    with pytest.raises(KeyError):
        load.resolve_signal_id(signals, "energy_kwh_15m", "L4")


def test_events_and_assets(fresh_params):
    raw = fresh_params.path(fresh_params.data.raw_dir)
    assert load.load_events(raw, "mi_a").empty
    assert len(load.load_events(raw, "comp_a")) == 1
    assert len(load.load_assets(raw)) == 2


# -------------------------------------------------------------- validate
@pytest.fixture()
def raw_rows(fresh_params):
    return load.load_target_raw(fresh_params.path(fresh_params.data.raw_dir), fresh_params.target)


def test_raw_suite_passes_on_good_data(raw_rows):
    s = validate.validate_raw(raw_rows, TargetConfig(), CleanConfig())
    assert s.success and s.evaluated == s.successful == 10


def test_raw_suite_catches_duplicates_and_wrong_asset(raw_rows):
    bad = pd.concat([raw_rows, raw_rows.head(3)])
    bad.loc[bad.index[:2], "asset_id"] = "comp_a"
    s = validate.validate_raw(bad, TargetConfig(), CleanConfig(), raise_on_fail=False)
    assert not s.success
    assert "expect_column_values_to_be_unique(time)" in s.failed
    assert "expect_column_values_to_be_in_set(asset_id)" in s.failed
    with pytest.raises(validate.DataValidationError):
        validate.validate_raw(bad, TargetConfig(), CleanConfig())


def test_raw_suite_catches_misaligned_timestamps(raw_rows):
    bad = raw_rows.copy()
    bad.loc[5, "time"] = bad.loc[5, "time"] + pd.Timedelta("7min")
    s = validate.validate_raw(bad, TargetConfig(), CleanConfig(), raise_on_fail=False)
    assert "aligned_to_grid" in s.failed


def test_clean_suite_requires_a_regular_grid(raw_rows):
    good = clean_series(raw_rows, pd.DataFrame(columns=["issue_start", "issue_end"]), CleanConfig())
    frame = good.reset_index()
    assert validate.validate_clean(frame, CleanConfig()).success
    gappy = frame.drop(index=[10, 11])
    s = validate.validate_clean(gappy, CleanConfig(), raise_on_fail=False)
    assert "regular_grid" in s.failed


def test_features_suite_rejects_missing_target():
    df = pd.DataFrame(
        {"time": pd.date_range("2025-01-01", periods=200, freq="15min"), "y": 1.0, "a": 2.0}
    )
    assert validate.validate_features(df, ["a"]).success
    df.loc[3, "y"] = np.nan
    assert not validate.validate_features(df, ["a"], raise_on_fail=False).success


# ----------------------------------------------------------------- clean
def test_cleaning_rules_and_priorities():
    t = pd.date_range("2025-01-01", periods=8, freq="15min")
    raw = pd.DataFrame(
        {
            "time": t.delete(2),  # window 2 missing
            "value_float": [10, 11, 900, -5, 12, 13, 14],
            "is_reliable_window": [1, 1, 1, 1, 0, 1, 1],
        }
    )
    events = pd.DataFrame({"issue_start": [t[6]], "issue_end": [t[6]]})
    out = clean_series(raw, events, CleanConfig(min_kwh=0, max_kwh=500))
    assert list(out["status"]) == [
        "ok",
        "ok",
        "missing",
        "out_of_range",
        "out_of_range",
        "unreliable",
        "fault",
        "ok",
    ]
    assert out["kwh"].isna().sum() == 5  # nothing is interpolated
    rep = clean_report(out)
    assert rep["usable"] == 3 and rep["largest_gap_windows"] == 5


def test_fault_mask_covers_event_bounds():
    t = pd.date_range("2025-01-01", periods=5, freq="15min")
    ev = pd.DataFrame({"issue_start": [t[1]], "issue_end": [t[3]]})
    assert fault_mask(t, ev).tolist() == [False, True, True, True, False]


def test_clean_rejects_empty_input():
    with pytest.raises(ValueError):
        clean_series(
            pd.DataFrame(columns=["time", "value_float", "is_reliable_window"]),
            pd.DataFrame(),
            CleanConfig(),
        )
