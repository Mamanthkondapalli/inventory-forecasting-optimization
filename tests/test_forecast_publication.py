"""Transactional publication and recoverable legacy JSON export."""
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import forecast
from src.generate_data import build_database
from src.optimize import compute_policies

ROOT = Path(__file__).resolve().parent.parent


def _cli(db, *args):
    return subprocess.run([sys.executable, "-m", "src.forecast", "--db", str(db), *args],
                          cwd=ROOT, capture_output=True, text=True)


def _snapshot(db):
    with sqlite3.connect(db) as con:
        tables = ("forecasts", "forecast_metrics", "inventory_policy")
        existing = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return {table: con.execute(f"SELECT * FROM {table} ORDER BY 1,2,3").fetchall()
                if table in existing else None for table in tables}


def _assert_unchanged(db, old, export, old_json):
    assert _snapshot(db) == old
    assert export.read_bytes() == old_json
    assert not list(export.parent.glob(".forecast-metrics-*"))


@pytest.fixture(scope="module")
def actual_batch(tmp_path_factory):
    directory = tmp_path_factory.mktemp("actual-batch")
    db = directory / "inventory.db"
    build_database(db)
    # Actual fitted models via the public CLI, not mocked forecasts.
    result = _cli(db, "--as-of", "2025-12-30")
    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == 5
    export = directory / "mape_results.json"
    state = _snapshot(db)
    assert len(state["forecasts"]) == 280
    assert len(state["forecast_metrics"]) == 5
    assert all(0 <= row[4] <= row[3] <= row[5] for row in state["forecasts"])
    assert {row[1] for row in state["forecasts"]} == set(
        pd.date_range("2025-12-31", periods=28).strftime("%Y-%m-%d"))
    assert {(row[0], row[2]) for row in state["forecasts"]} == {
        (f"SKU-{i:03d}", scenario) for i in range(1, 6)
        for scenario in ("baseline", "promo")}
    assert json.loads(export.read_text()) == [
        {"product_id": pid, "weekly_mape": score, "seasonal_naive_weekly_mape": base}
        for pid, score, base in state["forecast_metrics"]
    ]
    # The optimizer still runs as a distinct explicit step.
    assert state["inventory_policy"] == []
    compute_policies(db)
    return db, export


@pytest.fixture
def prior(actual_batch, tmp_path):
    source, source_export = actual_batch
    db = tmp_path / "inventory.db"
    export = tmp_path / "mape_results.json"
    shutil.copyfile(source, db)
    shutil.copyfile(source_export, export)
    return db, export


def _fake_product(product_id, db_path, step=123):
    last = forecast.load_sales(product_id, db_path)["ds"].iloc[-1]
    rows = [
        (product_id, (last + pd.Timedelta(days=day)).date().isoformat(), scenario,
         float(step), float(step-1), float(step+1))
        for scenario in ("baseline", "promo")
        for day in range(1, 29)
    ]
    return rows, {"product_id": product_id, "weekly_mape": float(step),
                  "seasonal_naive_weekly_mape": float(step+1)}


def test_real_later_fit_failure_preserves_prior_batch(prior, monkeypatch):
    db, export = prior
    old, old_json = _snapshot(db), export.read_bytes()
    calls = []
    original = forecast._fit

    def fail_later(train):
        calls.append(len(train))
        if len(calls) == 3:
            raise RuntimeError("injected later fit fault")
        return original(train)

    monkeypatch.setattr(forecast, "_fit", fail_later)
    with pytest.raises(forecast.ForecastPublicationError) as failure:
        forecast.run_all(db, as_of="2025-12-30")
    assert failure.value.report == {
        "schema_version": 1, "status": "blocked", "reason": "forecast_preparation_failed",
        "database_committed": False, "product_id": "SKU-002",
    }
    assert len(calls) == 3  # first SKU's actual holdout + full fit completed
    _assert_unchanged(db, old, export, old_json)


@pytest.mark.parametrize("table", ["forecasts", "forecast_metrics"])
def test_late_sql_abort_rolls_back_forecasts_and_metrics(prior, monkeypatch, table):
    db, export = prior
    with sqlite3.connect(db) as con:
        con.execute(f"""CREATE TRIGGER abort_last BEFORE INSERT ON {table}
                     WHEN NEW.product_id='SKU-005'
                     BEGIN SELECT RAISE(ABORT,'injected late write'); END""")
    old, old_json = _snapshot(db), export.read_bytes()
    monkeypatch.setattr(forecast, "evaluate_product", _fake_product)
    with pytest.raises(forecast.ForecastPublicationError) as failure:
        forecast.run_all(db)
    assert failure.value.report["reason"] == "database_publication_failed"
    assert not failure.value.report["database_committed"]
    _assert_unchanged(db, old, export, old_json)


def test_legacy_table_creation_is_transactional(prior, monkeypatch):
    db, export = prior
    with sqlite3.connect(db) as con:
        con.execute("DROP TABLE forecast_metrics")
        con.execute("""CREATE TRIGGER abort_last BEFORE INSERT ON forecasts
                   WHEN NEW.product_id='SKU-005'
                   BEGIN SELECT RAISE(ABORT,'injected late write'); END""")
    old, old_json = _snapshot(db), export.read_bytes()
    monkeypatch.setattr(forecast, "evaluate_product", _fake_product)
    with pytest.raises(forecast.ForecastPublicationError):
        forecast.run_all(db)
    _assert_unchanged(db, old, export, old_json)
    with sqlite3.connect(db) as con:
        con.execute("DROP TRIGGER abort_last")
    results = forecast.run_all(db)
    assert len(_snapshot(db)["forecast_metrics"]) == len(results) == 5
    assert json.loads(export.read_text()) == results


@pytest.mark.parametrize("fault", ["missing", "duplicate", "nan", "interval", "negative_metric"])
def test_invalid_staged_batch_never_writes(prior, monkeypatch, fault):
    db, export = prior
    old, old_json = _snapshot(db), export.read_bytes()

    def broken(pid, path):
        rows, metrics = _fake_product(pid, path)
        if pid == "SKU-005":
            if fault == "missing":
                rows.pop()
            if fault == "duplicate":
                rows[-1] = rows[0]
            if fault == "nan":
                rows[-1] = (*rows[-1][:3], float("nan"), 0.0, 999.0)
            if fault == "interval":
                rows[-1] = (*rows[-1][:3], 5.0, 6.0, 7.0)
            if fault == "negative_metric":
                metrics["weekly_mape"] = -1.0
        return rows, metrics

    monkeypatch.setattr(forecast, "evaluate_product", broken)
    with pytest.raises(forecast.ForecastPublicationError) as failure:
        forecast.run_all(db)
    assert not failure.value.report["database_committed"]
    _assert_unchanged(db, old, export, old_json)


def test_export_preparation_failure_leaves_sql_and_json_intact(prior, monkeypatch):
    db, export = prior
    old, old_json = _snapshot(db), export.read_bytes()
    monkeypatch.setattr(forecast, "evaluate_product", _fake_product)
    monkeypatch.setattr(forecast, "_prepare_export",
                        lambda *_: (_ for _ in ()).throw(OSError("fault")))
    with pytest.raises(forecast.ForecastPublicationError) as failure:
        forecast.run_all(db)
    assert failure.value.report == {
        "schema_version": 1, "status": "blocked",
        "reason": "metrics_export_preparation_failed", "database_committed": False,
    }
    _assert_unchanged(db, old, export, old_json)


def test_postcommit_export_failure_has_recovery_not_false_rollback(prior, monkeypatch):
    db, export = prior
    old, old_json = _snapshot(db), export.read_bytes()
    monkeypatch.setattr(forecast, "evaluate_product", _fake_product)
    with monkeypatch.context() as patch:
        patch.setattr(forecast.os, "replace",
                      lambda *_: (_ for _ in ()).throw(OSError("fault")))
        with pytest.raises(forecast.ForecastPublicationError) as failure:
            forecast.run_all(db)
    assert failure.value.report == {
        "schema_version": 1, "status": "committed_export_failed",
        "reason": "metrics_export_failed", "database_committed": True,
    }
    current = _snapshot(db)
    assert current["forecasts"] != old["forecasts"]
    assert current["forecast_metrics"] != old["forecast_metrics"]
    assert len(current["forecasts"]) == 280 and len(current["forecast_metrics"]) == 5
    assert current["inventory_policy"] == old["inventory_policy"]
    assert export.read_bytes() == old_json
    assert not list(export.parent.glob(".forecast-metrics-*"))
    before_repair = db.read_bytes()
    repaired = _cli(db, "--export-metrics-only")
    assert repaired.returncode == 0, repaired.stderr
    assert len(repaired.stdout.splitlines()) == 5
    assert db.read_bytes() == before_repair
    assert json.loads(export.read_text()) == [
        {"product_id": pid, "weekly_mape": score, "seasonal_naive_weekly_mape": base}
        for pid, score, base in current["forecast_metrics"]
    ]


def test_stale_prepared_export_cannot_overwrite_newer_sql_batch(prior, monkeypatch):
    db, export = prior
    previous = json.loads(export.read_text())
    prepared = forecast._prepare_export(export, previous)
    monkeypatch.setattr(forecast, "evaluate_product", _fake_product)
    newest = forecast.run_all(db)
    assert newest != previous
    with sqlite3.connect(db) as con:
        assert forecast._export_current(con, export, prepared=prepared,
                                        prepared_results=previous) == newest
    assert json.loads(export.read_text()) == newest and not prepared.exists()


def test_sales_snapshot_is_reserved_during_preparation(prior, monkeypatch):
    db, _ = prior
    attempted = []

    def check_lock(pid, path):
        with sqlite3.connect(path, timeout=0) as con:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                con.execute("UPDATE daily_sales SET units_sold=units_sold+1")
        attempted.append(pid)
        return _fake_product(pid, path)

    monkeypatch.setattr(forecast, "evaluate_product", check_lock)
    forecast.run_all(db)
    assert attempted == [f"SKU-{i:03d}" for i in range(1, 6)]


def test_export_only_refuses_legacy_or_missing_db(prior, tmp_path):
    db, export = prior
    with sqlite3.connect(db) as con:
        con.execute("DROP TABLE forecast_metrics")
    before = db.read_bytes(), export.read_bytes()
    result = _cli(db, "--export-metrics-only")
    assert result.returncode == 2 and not result.stdout
    assert json.loads(result.stderr)["reason"] == "committed_metrics_unavailable"
    assert (db.read_bytes(), export.read_bytes()) == before
    missing = tmp_path / "missing.db"
    assert _cli(missing, "--export-metrics-only").returncode == 2
    assert _cli(missing).returncode == 2
    assert not missing.exists()


def test_export_only_refuses_incomplete_coverage(prior):
    db, export = prior
    with sqlite3.connect(db) as con:
        con.execute("DELETE FROM forecasts WHERE product_id='SKU-005' AND scenario='promo'")
    old_json = export.read_bytes()
    result = _cli(db, "--export-metrics-only")
    assert result.returncode == 2 and not result.stdout
    assert json.loads(result.stderr)["reason"] == "committed_metrics_unavailable"
    assert export.read_bytes() == old_json


def test_cli_late_write_failure_has_no_partial_stdout_or_outputs(prior):
    db, export = prior
    with sqlite3.connect(db) as con:
        # Changing the actual input makes a partially updated first SKU obvious.
        con.execute("UPDATE daily_sales SET units_sold=units_sold*2")
        con.execute("""CREATE TRIGGER abort_last BEFORE INSERT ON forecasts
                    WHEN NEW.product_id='SKU-005'
                    BEGIN SELECT RAISE(ABORT,'injected late write'); END""")
    old, old_json = _snapshot(db), export.read_bytes()
    failed = _cli(db, "--as-of", "2025-12-30")
    assert failed.returncode == 2 and not failed.stdout
    assert json.loads(failed.stderr) == {
        "schema_version": 1, "status": "blocked",
        "reason": "database_publication_failed", "database_committed": False,
    }
    _assert_unchanged(db, old, export, old_json)


def test_cli_postcommit_file_fault_reports_exit_three(prior, monkeypatch, capsys):
    db, export = prior
    old, old_json = _snapshot(db), export.read_bytes()
    monkeypatch.setattr(forecast, "evaluate_product", _fake_product)
    monkeypatch.setattr(sys, "argv", ["forecast", "--db", str(db)])
    monkeypatch.setattr(forecast.os, "replace",
                        lambda *_: (_ for _ in ()).throw(OSError("fault")))
    assert forecast.main() == 3
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err) == {
        "schema_version": 1, "status": "committed_export_failed",
        "reason": "metrics_export_failed", "database_committed": True,
    }
    assert _snapshot(db)["forecast_metrics"] != old["forecast_metrics"]
    assert export.read_bytes() == old_json
    assert not list(export.parent.glob(".forecast-metrics-*"))


def test_incomplete_silent_sql_write_is_not_a_success(prior, monkeypatch):
    db, export = prior
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TRIGGER ignore_last BEFORE INSERT ON forecasts
                    WHEN NEW.product_id='SKU-005'
                    BEGIN SELECT RAISE(IGNORE); END""")
    old, old_json = _snapshot(db), export.read_bytes()
    monkeypatch.setattr(forecast, "evaluate_product", _fake_product)
    with pytest.raises(forecast.ForecastPublicationError) as failure:
        forecast.run_all(db)
    assert failure.value.report["reason"] == "database_publication_incomplete"
    _assert_unchanged(db, old, export, old_json)


def test_cli_dependency_logs_do_not_pollute_failure_json(prior, monkeypatch, capsys):
    import logging

    db, export = prior
    old, old_json = _snapshot(db), export.read_bytes()
    previous = logging.root.manager.disable

    def noisy_failure(*_):
        logging.getLogger("cmdstanpy").error("injected raw provider detail")
        logging.getLogger("prophet").warning("injected provider warning")
        raise RuntimeError("fault")

    monkeypatch.setattr(forecast, "evaluate_product", noisy_failure)
    monkeypatch.setattr(sys, "argv", ["forecast", "--db", str(db)])
    assert forecast.main() == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err)["reason"] == "forecast_preparation_failed"
    assert "provider" not in captured.err
    assert logging.root.manager.disable == previous
    _assert_unchanged(db, old, export, old_json)


def test_named_database_keeps_separate_json_mirror(prior, monkeypatch):
    db, export = prior
    original_db, original_json = db.read_bytes(), export.read_bytes()
    alternate = db.parent / "experiment.db"
    alternate_export = db.parent / "experiment.db.mape_results.json"
    shutil.copyfile(db, alternate)
    monkeypatch.setattr(forecast, "evaluate_product", _fake_product)
    results = forecast.run_all(alternate)
    assert json.loads(alternate_export.read_text()) == results
    assert (db.read_bytes(), export.read_bytes()) == (original_db, original_json)
    alternate_export.unlink()
    repaired = _cli(alternate, "--export-metrics-only")
    assert repaired.returncode == 0, repaired.stderr
    assert json.loads(alternate_export.read_text()) == results
    assert (db.read_bytes(), export.read_bytes()) == (original_db, original_json)


def test_cli_dependency_warnings_are_scoped_and_do_not_pollute_json(
    prior, monkeypatch, capsys,
):
    import warnings

    db, export = prior
    old, old_json = _snapshot(db), export.read_bytes()

    def noisy_failure(*_):
        warnings.warn("injected model-library warning", RuntimeWarning, stacklevel=1)
        raise RuntimeError("fault")

    monkeypatch.setattr(forecast, "evaluate_product", noisy_failure)
    monkeypatch.setattr(sys, "argv", ["forecast", "--db", str(db)])
    # Even with warnings explicitly enabled by the calling process, main()
    # emits only the structured CLI diagnostic and restores its filters.
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        previous = list(warnings.filters)
        assert forecast.main() == 2
        assert warnings.filters == previous
        warnings.warn("outside CLI", RuntimeWarning, stacklevel=1)
    assert [str(w.message) for w in observed] == ["outside CLI"]
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err)["reason"] == "forecast_preparation_failed"
    assert "model-library warning" not in captured.err
    # The programmatic API must still expose dependency warnings.
    with pytest.warns(RuntimeWarning, match="injected model-library warning"):
        with pytest.raises(forecast.ForecastPublicationError):
            forecast.run_all(db)
    _assert_unchanged(db, old, export, old_json)
