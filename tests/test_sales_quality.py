import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.generate_data import build_database
from src.quality import MIN_HISTORY_DAYS, SalesQualityError, check_sales


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "inventory.db"
    build_database(path, days=70)
    return path


def mutate(db, statement, args=()):
    with sqlite3.connect(db) as con:
        con.execute(statement, args)


def test_clean_snapshot_is_deterministic_and_read_only(db):
    before = db.read_bytes()
    report = check_sales(db)
    assert report["status"] == "pass" and report["issues"] == []
    assert report["dataset_last_day"] == "2024-03-10"
    assert [p["row_count"] for p in report["products"]] == [70] * 5
    assert report == check_sales(db)
    assert db.read_bytes() == before


@pytest.mark.parametrize(("statement", "code", "product"), [
    ("DELETE FROM daily_sales WHERE product_id='SKU-005' AND sale_date='2024-01-10'",
     "missing_days", "SKU-005"),
    ("DELETE FROM daily_sales WHERE product_id='SKU-005' AND sale_date='2024-03-10'",
     "stale_product", "SKU-005"),
    ("UPDATE daily_sales SET units_sold=-1 WHERE product_id='SKU-005' AND sale_date='2024-01-10'",
     "invalid_units", "SKU-005"),
    ("UPDATE daily_sales SET units_sold='bad' WHERE product_id='SKU-005' AND sale_date='2024-01-10'",
     "invalid_units", "SKU-005"),
    ("UPDATE daily_sales SET on_promo=2 WHERE product_id='SKU-005' AND sale_date='2024-01-10'",
     "invalid_promo", "SKU-005"),
    ("UPDATE daily_sales SET sale_date='2024-01-10T00:00:00' WHERE product_id='SKU-005' AND sale_date='2024-01-10'",
     "invalid_date", "SKU-005"),
    ("DELETE FROM daily_sales WHERE product_id='SKU-005'", "no_sales", "SKU-005"),
    ("DELETE FROM daily_sales WHERE product_id='SKU-005' AND sale_date<'2024-02-11'",
     "insufficient_history", "SKU-005"),
    ("UPDATE daily_sales SET units_sold=0 WHERE product_id='SKU-005' AND sale_date>='2024-02-12'",
     "zero_holdout_demand", "SKU-005"),
    ("INSERT INTO daily_sales VALUES ('NOT-A-SKU','2024-01-10',1,0)",
     "unknown_product", None),
])
def test_sales_contract_detects_faults(db, statement, code, product):
    mutate(db, statement)
    before = db.read_bytes()
    report = check_sales(db)
    assert report["status"] == "blocked"
    assert any(i["code"] == code and i.get("product_id") == product
               for i in report["issues"])
    assert report["minimum_history_days"] == MIN_HISTORY_DAYS
    assert db.read_bytes() == before


def test_missing_database_is_not_created_and_empty_schema_fails(tmp_path):
    missing = tmp_path / "missing.db"
    assert check_sales(missing)["issues"] == [{"code": "database_unreadable"}]
    assert not missing.exists()
    with sqlite3.connect(missing):
        pass
    assert check_sales(missing)["status"] == "blocked"


def test_no_products_is_not_success(db):
    mutate(db, "DELETE FROM products")
    report = check_sales(db)
    assert report["status"] == "blocked"
    assert {i["code"] for i in report["issues"]} == {"no_products", "unknown_product"}


def test_batch_blocks_before_fit_or_forecast_write(db, monkeypatch):
    from src import forecast

    mutate(db, "INSERT INTO forecasts VALUES ('SKU-001','2024-04-01','baseline',123,100,150)")
    mutate(db, "DELETE FROM daily_sales WHERE product_id='SKU-005' AND sale_date='2024-01-10'")
    before = db.read_bytes()
    monkeypatch.setattr(forecast, "evaluate_product",
                        lambda *_: pytest.fail("preflight must precede all model fits"))
    with pytest.raises(SalesQualityError) as error:
        forecast.run_all(db)
    assert error.value.report["status"] == "blocked"
    assert db.read_bytes() == before


def test_cli_reports_fail_closed(db):
    args = [sys.executable, "-m", "src.quality", "--db", str(db)]
    clean = subprocess.run(args, capture_output=True, text=True, check=True)
    assert json.loads(clean.stdout)["status"] == "pass"
    mutate(db, "DELETE FROM daily_sales WHERE product_id='SKU-005' AND sale_date='2024-01-10'")
    fail = subprocess.run(args, capture_output=True, text=True)
    assert fail.returncode == 2
    assert json.loads(fail.stdout)["issues"] == [
        {"code": "missing_days", "product_id": "SKU-005", "count": 1}]

def test_forecast_cli_blocks_and_preserves_existing_outputs(db, tmp_path):
    root = Path(__file__).resolve().parent.parent
    checkout = tmp_path / "isolated"
    shutil.copytree(root / "src", checkout / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    data = checkout / "data"
    data.mkdir()
    target = data / "inventory.db"
    shutil.copyfile(db, target)
    mutate(target, "INSERT INTO forecasts VALUES ('SKU-001','2024-04-01','baseline',123,100,150)")
    mutate(target, "DELETE FROM daily_sales WHERE product_id='SKU-005' AND sale_date='2024-01-10'")
    artifact = data / "mape_results.json"
    artifact.write_text('[{"previous_run": true}]')
    before = target.read_bytes(), artifact.read_bytes()
    result = subprocess.run([sys.executable, "-m", "src.forecast"],
                            cwd=checkout, capture_output=True, text=True)
    assert result.returncode == 2 and not result.stdout
    assert json.loads(result.stderr)["issues"] == [
        {"code": "missing_days", "product_id": "SKU-005", "count": 1}]
    assert (target.read_bytes(), artifact.read_bytes()) == before


def test_as_of_matches_latest_and_legacy_report_is_unchanged(db):
    before = db.read_bytes()
    legacy = check_sales(db)
    assert list(legacy) == ["schema_version", "status", "dataset_last_day",
                            "minimum_history_days", "products", "issues"]
    assert legacy["schema_version"] == 1
    report = check_sales(db, as_of="2024-03-10")
    assert report == {**legacy, "schema_version": 2, "as_of": "2024-03-10"}
    assert report == check_sales(db, as_of="2024-03-10")
    assert db.read_bytes() == before


def test_as_of_blocks_uniform_staleness_and_future_only(db):
    assert check_sales(db)["status"] == "pass"
    stale = check_sales(db, as_of="2024-03-12")
    assert stale["status"] == "blocked"
    assert stale["issues"] == [
        {"code": "stale_product", "product_id": f"SKU-{i:03d}", "days_behind": 2}
        for i in range(1, 6)]
    future = check_sales(db, as_of="2024-03-08")
    assert future["issues"] == [
        {"code": "future_sales", "product_id": f"SKU-{i:03d}", "count": 2}
        for i in range(1, 6)]
    # All observed days are in the future of this requested snapshot.
    assert all(i["code"] == "future_sales"
               for i in check_sales(db, as_of="2023-12-31")["issues"])


def test_future_rows_cannot_hide_stale_completed_sales(db):
    mutate(db, "DELETE FROM daily_sales WHERE product_id='SKU-005' AND sale_date='2024-03-10'")
    assert check_sales(db, as_of="2024-03-10")["issues"] == [
        {"code": "stale_product", "product_id": "SKU-005", "days_behind": 1}]
    # Replace the missing completed day with one in the future.
    mutate(db, "INSERT INTO daily_sales VALUES ('SKU-005','2024-03-11',1,0)")
    issues = check_sales(db, as_of="2024-03-10")["issues"]
    assert {"code": "future_sales", "product_id": "SKU-005", "count": 1} in issues
    assert {"code": "stale_product", "product_id": "SKU-005", "days_behind": 1} in issues
    assert all(i.get("product_id") == "SKU-005" for i in issues)


@pytest.mark.parametrize("value", ["", "2024-3-10", "20240310", "2024-02-30",
                                   "2024-03-10T00:00:00"])
def test_as_of_rejects_noncanonical_input(db, value):
    with pytest.raises(ValueError, match="canonical"):
        check_sales(db, as_of=value)
    for module, extra in [("src.quality", ["--db", str(db)]), ("src.forecast", [])]:
        result = subprocess.run([sys.executable, "-m", module, *extra, "--as-of", value],
                                capture_output=True, text=True)
        assert result.returncode == 2 and not result.stdout
        assert "canonical YYYY-MM-DD" in result.stderr


def test_as_of_unreadable_database_reports_reference(tmp_path):
    missing = tmp_path / "missing.db"
    report = check_sales(missing, as_of="2024-02-29")
    assert report["schema_version"] == 2 and report["as_of"] == "2024-02-29"
    assert report["issues"] == [{"code": "database_unreadable"}]
    assert not missing.exists()


@pytest.mark.parametrize(("reference", "reason"), [
    ("2024-03-11", "stale_product"), ("2024-03-09", "future_sales"),
])
def test_as_of_forecast_cli_blocks_and_preserves_prior_outputs(db, tmp_path, reference, reason):
    root = Path(__file__).resolve().parent.parent
    checkout = tmp_path / "isolated"
    shutil.copytree(root / "src", checkout / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    data = checkout / "data"
    data.mkdir()
    target = data / "inventory.db"
    shutil.copyfile(db, target)
    mutate(target, "INSERT INTO forecasts VALUES ('SKU-001','2024-04-01','baseline',123,100,150)")
    artifact = data / "mape_results.json"
    artifact.write_text('[{"previous_run": true}]')
    before = target.read_bytes(), artifact.read_bytes()
    args = ["--as-of", reference]
    preflight = subprocess.run([sys.executable, "-m", "src.quality", *args],
                               cwd=checkout, capture_output=True, text=True)
    result = subprocess.run([sys.executable, "-m", "src.forecast", *args],
                            cwd=checkout, capture_output=True, text=True)
    assert preflight.returncode == result.returncode == 2 and not result.stdout
    assert preflight.stdout == result.stderr
    report = json.loads(result.stderr)
    assert report["as_of"] == reference
    assert len(report["issues"]) == 5
    assert all(i["code"] == reason for i in report["issues"])
    assert (target.read_bytes(), artifact.read_bytes()) == before
