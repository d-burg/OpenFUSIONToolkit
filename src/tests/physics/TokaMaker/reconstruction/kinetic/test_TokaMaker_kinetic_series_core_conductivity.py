#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the core conductivity correction ``a_eta`` (the correction term) in a time
series (:data:`series.CORE_CONDUCTIVITY_SERIES_RULE`), with the equilibrium solve and the fits mocked as in
``test_TokaMaker_kinetic_series_standing_corrections.py``.

* A series of identical slices from a first-slice fit with ``a_eta != 0`` (both signs) and corrections stands still on
  the single-slice state of those parameters (built here directly from the steady solver with the corrected
  conductivity), under the q floor and with no core treatment; the same series whose intervals use the plain
  conductivity drifts (discrimination).
* A filter fit that returns another ``a_eta`` gives the single-slice state of the new value, from which the series
  stands still; the next interval uses the new value.
* With ``a_eta`` absent the correction's code is never reached, and ``a_eta = 0`` gives the absent series bit for bit.
* Every slice records the correction term (the value its interval used, the fit's value, sigma and prior, the value
  carried on); a series without it records nothing of it.
* All four signs of Ip and of the toroidal field give the same states.

Bounds: ``FIXED_POINT_REL`` and ``MOVES_REL`` of ``test_TokaMaker_kinetic_series_standing_corrections.py`` (round-off,
and the discrimination level of the driver tests).
"""
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_series_driver as SD
import test_TokaMaker_kinetic_series_standing_corrections as ST
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import orientation as OR
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SE
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState

FIXED_POINT_REL = ST.FIXED_POINT_REL
MOVES_REL = ST.MOVES_REL
AMPS = ST.AMPS
ETA = 0.1                     # the size of a correction term in units of eta_star (prior sigma 0.5)
_gf = ST._gf


def _closure(lag, cfg, ip, a_eta, q_floor=True, amps=AMPS):
    """The single-slice state of ``current_model.assemble`` with corrections ``amps`` and the correction term
    ``a_eta`` (None: absent), made here from the steady solver with the corrected conductivity: under the floor the
    floored model steady state plus the corrections' plain steady response, else the plain steady state with the
    corrections among the sources.  Returns ``(state, floor acted)``."""
    rf = CurrentState.uniform_faces(cfg.n_cells)
    sig = lag["sigma"] if a_eta is None else CM.conductivity_correction(lag, cfg, a_eta)["sigma"]
    jni = lag["jbs"]
    stand = sum(a * g for a, g in zip(amps, CM.correction_shapes(lag, cfg, ip)))
    st_c = CM.build_solver(lag, jni + stand, ip, sigma=sig).steady_state(rf)
    if not q_floor:
        return CurrentState(rf, st_c.psi, st_c.psi_boundary, 0.0), None
    sol_m = CM.build_solver(lag, jni, ip, sigma=sig)
    st_m = sol_m.steady_state(rf)
    st_f, rec, _ = SAW.resistive_floor_steady(sol_m, rf, cfg.q_floor)
    st = CurrentState(rf, st_c.psi + (st_f.psi - st_m.psi), st_c.psi_boundary + (st_f.psi_boundary - st_m.psi_boundary),
                      0.0)
    return st, bool(rec["acted"])


def _series(monkeypatch, sawtooth, a_eta, refit=None, ip_sign=1.0, f0_sign=1.0, n=4, eta_free=True):
    """A series of ``n`` identical slices from a mocked first-slice fit with corrections ``AMPS`` and the correction
    term ``a_eta`` (None: absent from its parameters and free set), whose center is the single-slice state; a filter
    fit at every later slice that returns ``refit = (amps, ip_rel, a_eta)`` when given (its center evaluated as the fit
    evaluates it).  The assemblies carry their parameters (``params``), as the model's assembly does."""
    lag = SD._lag()
    q_floor = sawtooth == "q_floor"
    ip = ST.IP_LOW_Q if q_floor else SD.IP0
    cfg = SD._cfg(q_floor=1.0) if q_floor else SD._cfg(core_relaxation="none")
    st0, _ = _closure(lag, cfg, ip, a_eta, q_floor=q_floor)
    F0 = f0_sign * abs(SD.GEO.F0)
    fm = SD.FakeFM(dict(pred=lag), F0=F0)
    fm.orientation = OR.Orientation.from_values(ip_sign, F0, source="test stand-in")

    def result(st, params):
        r = SD._result(lag, st)
        r.assembly["params"] = CM.full_params(params)
        r.assembly["core"] = (st.meta or {}).get("core")
        return r

    def consistent(fm_, kin, src, params, cfg_, ip=None, start=None, z0=None, label="", initial_profiles=None,
                   state_fn=None):
        fm_.n_solves += 1
        return result(state_fn(lag), params)

    def reconstruct(fm_, kin, src, cfg_, settings, params0=None, initial_profiles=None, label="", state_fn=None,
                    **kw):
        names = [f"a_corr_{k}" for k in range(3)]
        if state_fn is None:                                   # the first-slice fit
            p, st_c = dict(a_corr=AMPS), st0
            if a_eta is not None:
                p["a_eta"] = a_eta
        else:                                                  # a filter fit (refit)
            p = dict(a_corr=refit[0], ip_rel=refit[1])
            names = names + ["ip_rel"]
            if refit[2] is not None:
                p["a_eta"] = refit[2]
            st_c = SE._fit._scaled_state_fn(state_fn, p, fm_.ip_measured)(lag)
        theta = list(p["a_corr"]) + ([p["ip_rel"]] if "ip_rel" in p else [])
        if "a_eta" in p and (state_fn is None or eta_free):
            names, theta = names + ["a_eta"], theta + [p["a_eta"]]
        center = dict(res=result(st_c, p), snap=dict(key="pred"), probe_correction=np.zeros(0))
        specs = {nm: dict(prior=(0.0, 0.5) if nm == "a_eta" else (0.0, 0.02)) for nm in names}
        return SimpleNamespace(status="converged", theta=np.array(theta), sigma=np.full(len(names), 0.01),
                               free=names, params=dict(p), chi2={},
                               record=dict(center=center, specs=specs, n_solves=5, wall_s=0.0, iterations=[],
                                           final_stopping_tests=None, stopping_summary=dict(status="converged")))

    monkeypatch.setattr(SE._cm, "consistent_solve", consistent)
    monkeypatch.setattr(SE._fit, "reconstruct", reconstruct)
    SD._no_core_effect_record(monkeypatch)
    s = SE.SeriesSettings(initial="mse_fit", sawtooth=sawtooth, steady_state_check=False, filter=refit is not None,
                          filter_fit=SE._fit.FitSettings(anchor_follow=False))
    slices = SD._slices(np.arange(n) * 0.015, np.full(n, ip_sign * ip), F0s=[F0] * n)
    out = SE.run_series(fm, slices, cfg, s)
    assert out["status"] == "completed", out.get("status")
    return out, st0, lag, cfg, ip


@pytest.mark.parametrize("sawtooth", ["q_floor", "off"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_identical_slices_stand_still_on_the_single_slice_state_with_the_correction_term(monkeypatch, sawtooth, sign):
    a_eta = sign * ETA
    out, st0, lag, cfg, ip = _series(monkeypatch, sawtooth, a_eta)
    span = np.ptp(_gf(st0))
    # the correction term changes the single-slice state (else the test would not see it)
    plain, _ = _closure(lag, cfg, ip, None, q_floor=sawtooth == "q_floor")
    assert np.max(np.abs(_gf(plain) - _gf(st0))) > MOVES_REL * span
    if sawtooth == "q_floor":
        assert _closure(lag, cfg, ip, a_eta)[1], "the floor must act on the single-slice state of this test"
        assert all(r["core"]["n_steps_floor_acted"] > 0 for r in out["slices"][1:])
    for rec in out["slices"][1:]:
        got = SD._state(rec["carried_state"])
        np.testing.assert_allclose(_gf(got), _gf(st0), rtol=0, atol=FIXED_POINT_REL * span)
        assert rec["core_conductivity_correction"]["a_eta_interval"] == a_eta
    # discrimination: the same series with the intervals and steady states on the plain conductivity drifts
    with monkeypatch.context() as m:
        m.setattr(SE, "_conductivity", lambda lag_, cfg_, params: lag_["sigma"])
        drift, _, _, _, _ = _series(m, sawtooth, a_eta)
    last = SD._state(drift["slices"][-1]["carried_state"])
    assert np.max(np.abs(_gf(last) - _gf(st0))) > MOVES_REL * span


@pytest.mark.parametrize("sawtooth", ["q_floor", "off"])
def test_a_refitted_correction_term_gives_its_single_slice_state_and_is_carried(monkeypatch, sawtooth):
    """A filter fit that returns another correction term (the corrections and Ip target unchanged) gives the
    single-slice state of the new value, the series stands still there, and the next interval uses the new value."""
    a_new = -0.5 * ETA
    out, st0, lag, cfg, ip = _series(monkeypatch, sawtooth, ETA, refit=(AMPS, 0.0, a_new))
    ref, _ = _closure(lag, cfg, ip, a_new, q_floor=sawtooth == "q_floor")
    span = np.ptp(_gf(ref))
    assert np.max(np.abs(_gf(ref) - _gf(st0))) > MOVES_REL * span
    for k, rec in enumerate(out["slices"][1:], start=1):
        np.testing.assert_allclose(_gf(SD._state(rec["carried_state"])), _gf(ref), rtol=0, atol=FIXED_POINT_REL * span)
        cc = rec["core_conductivity_correction"]
        assert cc["a_eta_interval"] == (ETA if k == 1 else a_new)
        assert cc["fitted"] and cc["absorbed"] and cc["fit_value"] == a_new and cc["a_eta_carried"] == a_new
        assert rec["filter"]["a_eta"] == a_new
    assert out["slices"][1]["filter"]["refit"]["model_change"] is True


def test_a_filter_fit_that_holds_the_correction_term_keeps_the_carried_value(monkeypatch):
    """A filter fit that does not free a_eta holds the carried value: the series stands still and every slice
    records the value as carried, not fitted."""
    out, st0, *_ = _series(monkeypatch, "q_floor", ETA, refit=(AMPS, 0.0, ETA), eta_free=False)
    span = np.ptp(_gf(st0))
    for rec in out["slices"][1:]:
        np.testing.assert_allclose(_gf(SD._state(rec["carried_state"])), _gf(st0), rtol=0, atol=FIXED_POINT_REL * span)
        cc = rec["core_conductivity_correction"]
        assert cc["fitted"] is False and cc["a_eta_interval"] == ETA and cc["a_eta_carried"] == ETA


@pytest.mark.parametrize("sawtooth", ["q_floor", "off"])
def test_without_the_correction_term_nothing_of_it_is_computed_and_zero_is_bitwise_absent(monkeypatch, sawtooth):
    def refuse(*a, **k):
        raise AssertionError("the correction term's conductivity was computed in a series without it")

    with monkeypatch.context() as m:
        m.setattr(SE._cm, "conductivity_correction", refuse)
        absent, *_ = _series(m, sawtooth, None, refit=(AMPS, 0.001, None))
    zero, *_ = _series(monkeypatch, sawtooth, 0.0, refit=(AMPS, 0.001, 0.0))
    for a, z in zip(absent["slices"], zero["slices"]):
        assert "core_conductivity_correction" not in a
        np.testing.assert_array_equal(np.asarray(a["carried_state"]["psi"]), np.asarray(z["carried_state"]["psi"]))
        assert a["carried_state"]["psi_boundary"] == z["carried_state"]["psi_boundary"]
    assert zero["slices"][1]["core_conductivity_correction"]["a_eta_interval"] == 0.0


def test_interval_solver_without_a_given_conductivity_uses_each_slices_own():
    lag0, lag1 = SD._lag(), SD._lag(sigma_scale=1.3)
    j = lag0["jbs"]
    a, ia = SE.interval_solver(lag0, lag1, j, j, 0.0, 0.01, SD.IP0, SD.IP0)
    b, ib = SE.interval_solver(lag0, lag1, j, j, 0.0, 0.01, SD.IP0, SD.IP0, sigma0=lag0["sigma"], sigma1=lag1["sigma"])
    st = SD._steady(lag0, SD.IP0)
    ea, eb = a.advance(st, 0.01, dt=1e-3), b.advance(st, 0.01, dt=1e-3)
    np.testing.assert_array_equal(ea.psi, eb.psi)
    assert ia["layer_A"] == ib["layer_A"]
    c, ic = SE.interval_solver(lag0, lag1, j, j, 0.0, 0.01, SD.IP0, SD.IP0,
                               sigma0=CM.conductivity_correction(lag0, SD._cfg(), ETA)["sigma"],
                               sigma1=CM.conductivity_correction(lag1, SD._cfg(), ETA)["sigma"])
    assert ic["layer_A"][0] != ia["layer_A"][0] and ic["layer_A"][1] != ia["layer_A"][1]


def test_the_first_slice_records_the_fitted_correction_term(monkeypatch):
    out, *_ = _series(monkeypatch, "q_floor", ETA, n=2)
    cc = out["slices"][0]["core_conductivity_correction"]
    assert cc["a_eta_interval"] is None and cc["fitted"] and cc["fit_value"] == ETA and cc["fit_sigma"] == 0.01
    assert cc["prior"] == (0.0, 0.5) and cc["a_eta_scored"] == ETA and cc["a_eta_carried"] == ETA
    assert cc["rule"] == SE.CORE_CONDUCTIVITY_SERIES_RULE
    assert out["slices"][0]["fit"]["a_eta"] == ETA


@pytest.mark.parametrize("ip_sign,f0_sign", [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)])
def test_the_correction_term_is_the_same_for_all_four_sign_combinations(monkeypatch, ip_sign, f0_sign):
    ref, *_ = _series(monkeypatch, "q_floor", -ETA, refit=(AMPS, 0.0, ETA), n=3)
    out, *_ = _series(monkeypatch, "q_floor", -ETA, refit=(AMPS, 0.0, ETA), ip_sign=ip_sign, f0_sign=f0_sign, n=3)
    for a, b in zip(ref["slices"][1:], out["slices"][1:]):
        assert a["core_conductivity_correction"] == b["core_conductivity_correction"]
        np.testing.assert_array_equal(np.asarray(a["carried_state"]["psi"]), np.asarray(b["carried_state"]["psi"]))
