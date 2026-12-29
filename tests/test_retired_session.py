"""Calendar-only cutover for the research companion. No broker or network calls."""
from datetime import time, timedelta
import hashlib

import pytest

from src.session_research import inputs, risk
from tests.test_stale_exposure import archive, store, CAPTURE, DAY, NOW, PRIOR


def seal(local, when):
    folder = local / "friestrader"
    stamp = store(folder / "retirement-v1.json", dict(
        version=1, authorization="RETIRE_FRIES_PAPER", retired_at_utc=when,
        binding_id_sha256=hashlib.sha256(b"b").hexdigest(), positions=0, orders=0, intents=0))
    (folder / "retirement-v1.lock").write_bytes(stamp.encode())
    return stamp


def retired(tmp_path, cutoff=str(DAY), **updates):
    local, paths = archive(tmp_path, cutoff=cutoff)
    stamp = seal(local, f"{DAY}T01:10:00-05:00")
    state = dict(status="RETIRED_RESEARCH", endpoint="local://fries-retired", captured_at_utc=CAPTURE,
                 read_only=True, research_only=True, execution_eligible=False,
                 currency="USD", positions=[], activities=[], orders=[], cash=0, equity=0,
                 retirement_sha256=stamp, calendar_source="https://www.nyse.com/markets/hours-calendars",
                 clock_source="local_system_clock", clock={"timestamp": CAPTURE},
                 calendar=[dict(date=str(DAY + timedelta(days=i)), open="09:30",
                                close="13:00" if i == 2 else "16:00") for i in (-1, 0, 1, 2, 6, 7)])
    state.update(updates)
    path = paths["fries"].with_name("account-20261222T221500Z-research.json")
    receipt = paths["status"].with_name("receipt.json")
    record = inputs.read(receipt)
    record["state"] = "partial"   # An independent K-line failure must not hide verified holdings.
    record["steps"]["fries"]["files"] = {path.relative_to(tmp_path).as_posix(): store(path, state)}
    store(receipt, record)
    return local, path


def test_post_cutover_uses_only_bound_calendar_and_drops_no_active_books(tmp_path):
    local, path = retired(tmp_path)
    store(path.with_name("account-20261222T223001Z-research.json"), {"unbound": True})
    cal = inputs.schedule(local, NOW + timedelta(hours=10))
    assert cal[DAY + timedelta(days=2)] == (time(9, 30), time(13))
    assert DAY + timedelta(days=3) not in cal
    symbols, strikes, issues = risk.exposure(local, DAY)
    assert symbols == {"TLT", "SPY", "SSO", "BIL", "ABC", "XLE", "XLP"}
    assert strikes == {"TLT": {"paper-TLT270122P00079500": 79.5}} and not issues
    for delta in (timedelta(hours=-6), timedelta(days=5)):
        with pytest.raises(ValueError):
            inputs.schedule(local, NOW + delta)


def test_stale_books_still_quarantined_with_research_calendar(tmp_path):
    local, _ = retired(tmp_path, cutoff=PRIOR)
    symbols, _, issues = risk.exposure(local, DAY)
    assert "ABC" in symbols and "XLP" not in symbols and "XYZ" not in symbols
    assert len(issues) == 1 and PRIOR in issues[0]


@pytest.mark.parametrize("fault", [
    {"endpoint": "https://paper-api.alpaca.markets"}, {"status": "ACTIVE"},
    {"positions": [{"symbol": "XYZ", "qty": 1}]}, {"orders": [1]}, {"activities": [1]},
    {"account_id": "b"}, {"execution_eligible": True}, {"research_only": False}, {"read_only": False},
    {"cash": 2}, {"equity": False}, {"retirement_sha256": "0" * 64}, {"clock": {}},
    {"calendar_source": "untrusted"}, {"calendar": []}, {"captured_at_utc": f"{DAY}T19:00:00-05:00"},
])
def test_invalid_even_when_receipt_hash_matches(tmp_path, fault):
    local, _ = retired(tmp_path, **fault)
    with pytest.raises(ValueError):
        risk.exposure(local, DAY)
    with pytest.raises(ValueError):
        inputs.schedule(local, NOW)


@pytest.mark.parametrize("corrupt", ["hash", "lock", "missing", "cutoff", "identity", "ambiguous"])
def test_no_silent_fallback_to_old_calendar(tmp_path, corrupt):
    local, path = retired(tmp_path)
    lock = path.with_name("retirement-v1.lock")
    if corrupt == "hash":
        path.write_bytes(b"{}")
    elif corrupt == "lock":
        lock.write_bytes(b"x" * 64)
    elif corrupt == "missing":
        lock.unlink()
    elif corrupt == "cutoff":
        seal(local, f"{DAY}T18:00:00-05:00")
    elif corrupt == "identity":
        store(local / "stock-audit/account-binding.json",
              dict(old_account_id="a", new_friestrader_account_id="other"))
    else:
        receipt = local / "stock-windows" / str(DAY) / "audit_close/receipt.json"
        row = inputs.read(receipt)
        row["steps"]["fries"]["files"][".local/friestrader/account-20261222T221500Z.json"] = "a" * 64
        store(receipt, row)
    with pytest.raises(ValueError):
        inputs.schedule(local, NOW)
    with pytest.raises(ValueError):
        risk.exposure(local, DAY)


def test_only_historical_receipts_can_contain_real_secondary_exposure(tmp_path):
    local, _ = archive(tmp_path, cutoff=str(DAY))
    seal(local, f"{DAY}T18:00:00-05:00")
    assert "XYZ" in risk.exposure(local, DAY)[0]
    with pytest.raises(ValueError):
        inputs.schedule(local, NOW)
    seal(local, f"{DAY}T01:00:00-05:00")
    with pytest.raises(ValueError):
        risk.exposure(local, DAY)
