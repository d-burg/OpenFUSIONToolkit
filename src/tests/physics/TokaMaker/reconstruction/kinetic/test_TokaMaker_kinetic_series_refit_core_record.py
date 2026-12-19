#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the core record of a filter fit's trial state in a time series
(:func:`series._refit_core_record`, :data:`series.REFIT_CORE_RECORD_RULE`).

Synthetic geometry and the mocked series of ``test_TokaMaker_kinetic_series_driver.py`` (no solver), as
``test_TokaMaker_kinetic_series_steady_response.py``.  Under the q floor (model-state floor and floor_state
"corrected"), every trial state that differs from the prediction's end carries a core record whose ``state_branch``,
``rho_floor_crossings``, ``q_min_model_end`` and ``q_axis_model_end`` are those of the trial state's own q (its model
part where it carries a standing part, the whole state on the corrected floor) on the trial's geometry, with the
prediction's values kept beside them; the entries the assembly reads (the floor's region, its state, ``q_floor``)
are the prediction's end record unchanged, so no fit result changes.  The test is not vacuous: on another geometry
the recomputed minimum q differs from the prediction's.  Without the q floor nothing is added.

Comparisons of recomputed values are exact (the same operations on the same arrays); the non-vacuous check asks for
a difference above ``1e-6`` in q.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_series_driver as SD
import test_TokaMaker_kinetic_series_standing_corrections as ST
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SE
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState

NEW_A = (0.006, 0.004, -0.009)
#: The entries the assembly reads from a supplied state's core record (current_model._supplied_floor_solver) and
#: the region entries kept from the prediction.
KEPT = ("core_relaxation", "q_floor", "floor_state", "rho_floor", "rho_floor_inner", "floor_branch", "acted",
        "n_cells_flattened")


def _series(monkeypatch, cfg, sawtooth, lag, trials):
    """Two identical slices on ``lag`` from a mocked first-slice fit with corrections ``ST.AMPS``; the filter fit at
    slice 1 evaluates the state at every ``(params, lag)`` of ``trials`` (as the fit does), then returns the first
    fit's parameters on the prediction's geometry.  Returns ``(out, states, prediction)``: the prediction's evolved end
    state (the last one the slice's prediction made)."""
    ip = ST.IP_LOW_Q
    rf = CurrentState.uniform_faces(cfg.n_cells)
    st0 = SE._cm.build_solver(lag, lag["jbs"] + SE._standing_source(lag, cfg, ip, ST.AMPS), ip).steady_state(rf)
    st0 = CurrentState(st0.rho_faces, st0.psi, st0.psi_boundary, 0.0)
    fm = SD.FakeFM(dict(pred=lag))
    states, preds = [], []

    def consistent(fm_, kin, src, params, cfg_, ip=None, start=None, z0=None, label="", initial_profiles=None,
                   state_fn=None):
        fm_.n_solves += 1
        st = state_fn(lag)
        preds.append(st)
        return SD._result(lag, st)

    def reconstruct(fm_, kin, src, cfg_, settings, params0=None, initial_profiles=None, label="", state_fn=None,
                    **kw):
        names = [f"a_corr_{k}" for k in range(3)]
        p = dict(a_corr=ST.AMPS)
        if state_fn is None:
            st_c = st0
        else:
            for tp, tl in trials:
                states.append(SE._fit._scaled_state_fn(state_fn, tp, fm_.ip_measured)(tl))
            st_c = SE._fit._scaled_state_fn(state_fn, p, fm_.ip_measured)(lag)
        center = dict(res=SD._result(lag, st_c), snap=dict(key="pred"), probe_correction=np.zeros(0))
        return SimpleNamespace(status="converged", theta=np.array(p["a_corr"]), sigma=np.full(3, 0.01), free=names,
                               params=dict(p), chi2={},
                               record=dict(center=center, specs={nm: dict(prior=(0.0, 0.02)) for nm in names},
                                           n_solves=5, wall_s=0.0, iterations=[], final_stopping_tests=None,
                                           stopping_summary=dict(status="converged")))

    monkeypatch.setattr(SE._cm, "consistent_solve", consistent)
    monkeypatch.setattr(SE._fit, "reconstruct", reconstruct)
    SD._no_core_effect_record(monkeypatch)
    s = SE.SeriesSettings(initial="mse_fit", sawtooth=sawtooth, steady_state_check=False, filter=True,
                          filter_fit=SE._fit.FitSettings(anchor_follow=False))
    out = SE.run_series(fm, SD._slices([0.0, 0.015], [ip, ip]), cfg, s)
    assert out["status"] == "completed", out.get("status")
    return out, states, preds[-1]


def _own_q(state, lag, corrected):
    """The trial state's own face q: its model part (the standing part removed) on the model-state floor, the whole
    state on the corrected floor, on the trial's geometry."""
    part = SE.standing_part(state)
    st = state
    if part is not None and not corrected:
        st = CurrentState(state.rho_faces, np.asarray(state.psi) - np.asarray(part[0]),
                          float(state.psi_boundary) - float(part[1]), state.time)
    return SAW.face_q(st, lag["geom"].phi_b)


@pytest.mark.parametrize("floor_state", ["model", "corrected"])
def test_refit_core_record_describes_the_trial_state(monkeypatch, floor_state):
    corrected = floor_state == "corrected"
    cfg = SD._cfg(q_floor=1.0, floor_state=floor_state)
    lag, other = SD._lag(), SD._lag(q0=1.25, sigma_scale=0.8)
    trials = [(dict(a_corr=ST.AMPS), other), (dict(a_corr=NEW_A), lag), (dict(a_corr=NEW_A, ip_rel=0.003), other)]
    out, states, pend = _series(monkeypatch, cfg, "q_floor", lag, trials)
    assert len(states) == len(trials)
    pred = pend.meta["core"]          # the prediction's end record
    assert "refit_record" not in pred
    seen_change = False
    for (p, g), got in zip(trials, states):
        core = got.meta["core"]
        rr = core["refit_record"]
        assert rr["computed"] is True and rr["rule"] == SE.REFIT_CORE_RECORD_RULE
        assert rr["recomputed"] == list(SE.REFIT_CORE_RECOMPUTED)
        q = _own_q(got, g, corrected)
        rf = np.asarray(got.rho_faces)
        assert core["q_min_model_end"] == float(np.nanmin(q))
        assert core["q_axis_model_end"] == float(q[0])
        assert core["rho_floor_crossings"] == SAW.floor_crossings(rf, q, 1.0)
        assert core["state_branch"] == SAW.floor_region(rf, q, 1.0)["branch"]
        # the prediction's values are kept beside them
        for k in SE.REFIT_CORE_RECOMPUTED:
            assert rr["prediction"][k] == pred[k], k
        # the entries the assembly reads, and the region, are the prediction's end record, unchanged
        for k in KEPT:
            assert core.get(k) == pred.get(k), k
        # the single-slice regions the change was formed from
        reg = rr["region_single_slice"]
        assert set(reg["trial"]) == set(SE.REFIT_REGION_KEYS) and set(reg["prediction"]) == set(SE.REFIT_REGION_KEYS)
        if g is other:
            seen_change |= abs(core["q_min_model_end"] - rr["prediction"]["q_min_model_end"]) > 1e-6
    assert seen_change         # not vacuous: another geometry gives another minimum q


def test_refit_core_record_keeps_the_assembly_inputs(monkeypatch):
    """The trial state's psi and the entries the assembly reads do not depend on the record: the same trial with the
    record helper replaced by the identity gives the same state, bit for bit."""
    cfg = SD._cfg(q_floor=1.0)
    lag, other = SD._lag(), SD._lag(q0=1.25, sigma_scale=0.8)
    trials = [(dict(a_corr=NEW_A, ip_rel=0.003), other)]
    _, states, _ = _series(monkeypatch, cfg, "q_floor", lag, trials)
    monkeypatch.setattr(SE, "_refit_core_record", lambda core, *a, **k: dict(core))
    _, plain, _ = _series(monkeypatch, cfg, "q_floor", lag, trials)
    a, b = states[0], plain[0]
    assert np.array_equal(a.psi, b.psi) and a.psi_boundary == b.psi_boundary
    for k in KEPT:
        assert a.meta["core"].get(k) == b.meta["core"].get(k), k
    assert "refit_record" in a.meta["core"] and "refit_record" not in b.meta["core"]


def test_no_refit_core_record_without_the_q_floor(monkeypatch):
    cfg = SD._cfg(core_relaxation="none")
    lag, other = SD._lag(), SD._lag(q0=1.25, sigma_scale=0.8)
    _, states, _ = _series(monkeypatch, cfg, "off", lag, [(dict(a_corr=NEW_A), other)])
    assert "refit_record" not in (states[0].meta.get("core") or {})
