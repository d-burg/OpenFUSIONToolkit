#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the first-slice retry of a time series (:data:`series.FIRST_SLICE_RETRY_RULE`:
``SeriesSettings.initial_fit.core_start="staged_on_failure"``), with the equilibrium solve and the fit mocked as in
``test_TokaMaker_kinetic_series_driver.py``.  The mocked fit answers as the library's option does
(:data:`fit.CORE_START_ON_FAILURE_RULE`: the direct fit, rerun staged only when it is not converged, the record
``core_start.on_failure``); the option itself is tested in ``test_TokaMaker_kinetic_core_start.py``.

* A converged direct fit: no rerun, the series runs, the record says so.
* A direct fit that is not converged and a converged rerun: the series starts from the rerun, recorded; the direct
  fit's own result in the library's record is kept next to the rerun's.
* Both not converged: the series is refused with a message naming the retry (status
  ``refused_initial_fit_not_converged``).
* Without the option nothing changes (the message and records of the default).
* Settings: the option with ``initial_fit_nonconverged="proceed_labeled"`` is refused; the staged start of a filter
  fit and the unconditional staged start of the first-slice fit stay refused.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_series_driver as SD
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SE

FREE = ("a_corr", "s_press", "a_eta")


def _series(monkeypatch, direct, rerun="converged", core_start="staged_on_failure", direct_record=None):
    """A two-slice series whose first-slice fit ends ``direct``; with core_start "staged_on_failure" a direct fit that
    is not converged is rerun (as the library does) and ends ``rerun``.  No filter fit."""
    lag = SD._lag()
    st0 = SD._steady(lag, SD.IP0)
    fm = SD.FakeFM(dict(pred=lag))
    seen = []

    def consistent(fm_, kin, src, params, cfg_, ip=None, start=None, z0=None, label="", initial_profiles=None,
                   state_fn=None):
        fm_.n_solves += 1
        return SD._result(lag, st0 if state_fn is None else state_fn(lag))

    def reconstruct(fm_, kin, src, cfg_, settings, params0=None, initial_profiles=None, label="", state_fn=None,
                    **kw):
        seen.append(settings.core_start)
        names = [f"a_corr_{k}" for k in range(3)] + ["a_eta"]
        p = dict(a_corr=(0.0, 0.0, 0.0), a_eta=0.05)
        status, rec = direct, {}
        if settings.core_start == "staged_on_failure":
            again = direct not in FIT.CONVERGED_STATUSES
            status = rerun if again else direct
            rec["core_start"] = dict(start="staged" if again else "staged_on_failure",
                                     on_failure=dict(rule=FIT.CORE_START_ON_FAILURE_RULE, rerun=again,
                                                     direct=(dict(status=direct, objective=1.0, n_solves=3)
                                                             if direct_record is None else direct_record)))
        center = dict(res=SD._result(lag, st0), snap=dict(key="pred"), probe_correction=np.zeros(0))
        return SimpleNamespace(status=status, theta=np.array([0.0, 0.0, 0.0, 0.05]), sigma=np.full(4, 0.01),
                               free=names, params=dict(p), chi2={},
                               record=dict(rec, center=center, specs={n: dict(prior=(0.0, 0.02)) for n in names},
                                           n_solves=5, wall_s=0.0, iterations=[], final_stopping_tests=None,
                                           stopping_summary=dict(status=status)))

    monkeypatch.setattr(SE._cm, "consistent_solve", consistent)
    monkeypatch.setattr(SE._fit, "reconstruct", reconstruct)
    SD._no_core_effect_record(monkeypatch)
    s = SE.SeriesSettings(initial="mse_fit", sawtooth="off", steady_state_check=False, filter=False,
                          initial_fit=FIT.FitSettings(free=FREE, core_start=core_start))
    out = SE.run_series(fm, SD._slices([0.0, 0.015], [SD.IP0, SD.IP0]), SD._cfg(core_relaxation="none"), s)
    return out, seen


def test_a_converged_direct_fit_is_not_rerun(monkeypatch):
    out, seen = _series(monkeypatch, "converged")
    assert out["status"] == "completed" and seen == ["staged_on_failure"]
    r = out["initial_fit_retry"]
    assert r["rerun"] is False and r["status"] == "converged" and r["rule"] == SE.FIRST_SLICE_RETRY_RULE
    assert out["slices"][0]["fit"]["retry"] == r


@pytest.mark.parametrize("rerun", ["converged", "converged_within_noise"])
def test_a_not_converged_direct_fit_is_rerun_and_the_series_starts_from_the_rerun(monkeypatch, rerun):
    out, _ = _series(monkeypatch, "stalled", rerun=rerun)
    assert out["status"] == "completed" and len(out["slices"]) == 2
    r = out["initial_fit_retry"]
    assert r["rerun"] is True and r["direct"]["status"] == "stalled" and r["status"] == rerun
    assert out["slices"][0]["fit"]["status"] == rerun


@pytest.mark.parametrize("rerun", ["stalled", "max_iter"])
def test_the_series_is_refused_when_the_rerun_does_not_converge_either(monkeypatch, rerun):
    out, _ = _series(monkeypatch, "stalled", rerun=rerun)
    assert out["status"] == "refused_initial_fit_not_converged" and len(out["slices"]) == 1
    assert "first-slice retry" in out["reason"] and "'stalled'" in out["reason"] and f"'{rerun}'" in out["reason"]
    assert out["initial_fit_retry"]["rerun"] is True


def test_without_the_option_the_first_slice_rule_is_unchanged(monkeypatch):
    out, seen = _series(monkeypatch, "stalled", core_start="cold")
    assert seen == ["cold"] and out["status"] == "refused_initial_fit_not_converged"
    assert "initial_fit_nonconverged='proceed_labeled'" in out["reason"] and "initial_fit_retry" not in out
    ok, _ = _series(monkeypatch, "converged", core_start="cold")
    assert "initial_fit_retry" not in ok and "retry" not in ok["slices"][0]["fit"]


def test_the_retry_settings():
    SE.SeriesSettings(initial_fit=FIT.FitSettings(free=FREE, core_start="staged_on_failure"))
    with pytest.raises(ValueError, match="cannot be combined with initial_fit_nonconverged='proceed_labeled'"):
        SE.SeriesSettings(initial_fit=FIT.FitSettings(free=FREE, core_start="staged_on_failure"),
                          initial_fit_nonconverged="proceed_labeled")
    with pytest.raises(NotImplementedError, match="initial_fit.core_start='staged' is refused"):
        SE.SeriesSettings(initial_fit=FIT.FitSettings(free=FREE, core_start="staged"))
    for cs in ("staged", "staged_on_failure"):
        with pytest.raises(NotImplementedError, match=f"filter_fit.core_start='{cs}' is refused"):
            SE.SeriesSettings(filter_fit=FIT.FitSettings(free=FREE, core_start=cs))


def test_the_series_keeps_the_direct_fits_own_result_next_to_the_rerun(monkeypatch):
    """The direct fit's own result in the library's record (free parameters, parameter vector, sigma, covariance,
    parameters, chi^2) is kept in the series record as the library gives it, next to the rerun's own entries."""
    direct = dict(status="stalled", objective=1.0, n_solves=3, free=["a_eta"], theta=[0.2], sigma=[0.1],
                  covariance=[[0.01]], params=dict(a_eta=0.2), chi2=dict(objective=1.0, data=0.9, prior=0.1))
    out, _ = _series(monkeypatch, "stalled", direct_record=direct)
    r = out["initial_fit_retry"]
    assert r["direct"] == direct and out["slices"][0]["fit"]["retry"]["direct"] == direct
    f = out["slices"][0]["fit"]
    assert f["status"] == "converged" and f["theta"] == [0.0, 0.0, 0.0, 0.05]
