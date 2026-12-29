"""Research recovery must never reinterpret a rejected price or bypass the full panel."""
from datetime import date

import pytest

from src.session_research.recovery import recoverable_failure, verified_bar

DAY = date(2026, 12, 28)
OBS = dict(stage="sip_read", bar_date=str(DAY), missing_close=False, bad_high=False, bad_low=True)


def failed(**values):
    return dict(dict(type="ValueError", message="SIP HTTP 401", observations=OBS), **values)


def test_bounded_recovery_only():
    assert recoverable_failure(failed(), DAY)
    assert recoverable_failure({"type": "IncompleteClose"}, DAY)
    assert recoverable_failure({"type": "CacheError"}, DAY)
    for other in (failed(message="unconfirmed low"), failed(type="RuntimeError"), failed(observations=None)):
        assert not recoverable_failure(other, DAY)


@pytest.mark.parametrize("change", [
    {"stage": "sip_verify"}, {"bar_date": "2026-12-24"}, {"bad_low": False},
    {"bad_low": 1}, {"bad_high": True}, {"missing_close": True}, {"stage": None},
])
def test_cannot_relabel_a_different_fault(change):
    assert not recoverable_failure(failed(observations={**OBS, **change}), DAY)


def test_extreme_correction_still_requires_agreement():
    source = dict(open=32.89, high=33.84, low=32.895, close=33.69, volume=19133281,
                  split=0, dividend=0)
    sip = dict(open=32.89, high=33.84, low=32.88, close=33.69, volume=19120559)
    assert verified_bar(source, sip, source["close"]) == sip
    for change in ({"low": 32.80}, {"close": 33.71}, {"open": 32.91}, {"volume": 1234}):
        with pytest.raises(ValueError):
            verified_bar(source, {**sip, **change}, source["close"])
    for change in ({"dividend": 0.01}, {"split": 2}):
        with pytest.raises(ValueError):
            verified_bar({**source, **change}, sip, source["close"])
