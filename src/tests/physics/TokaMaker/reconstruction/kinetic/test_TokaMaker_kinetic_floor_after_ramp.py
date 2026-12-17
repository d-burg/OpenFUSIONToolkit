#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: the first center of a fit whose q floor is decided on the state with every source
(``floor_state="corrected"``) when the ramp-up term can be on (``fit.FLOOR_AFTER_RAMP_RULE``), on the mocked forward
model of ``test_TokaMaker_kinetic_ramp_auto`` (no OFT).

* The floor is never evaluated on a state without the ramp-up term when the term is on: every consistent solve whose
  settings evaluate the floor carries ``s_ramp``; the first center is solved once with the floor not evaluated
  (``core_relaxation`` "none" on the corrected-state path) and gives the inductive current.
* "auto" choosing "off" after that first center: the fit continues from the fit's own starting state exactly as the fit
  without the rule (same solves after the floor-free one, same numbers); only the floor-free solve is added.
* Nothing changes where the rule does not apply: the floor on the model state, no measured rate, a falling current, or
  the refits of the moving anchor (they hold the first fit's rate).
"""
import numpy as np
import pytest

import test_TokaMaker_kinetic_fit_unit as U
import test_TokaMaker_kinetic_ramp_auto as RA
from test_TokaMaker_kinetic_fit_unit import _scalar_spec  # noqa: F401  (autouse: the mocked scalar's specification)
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT

CORR = dict(floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered")


def _install(monkeypatch):
    """The mocked model of ``test_TokaMaker_kinetic_ramp_auto._install``; the log also gives the core treatment the
    settings of each consistent solve evaluate."""
    calls = RA._install(monkeypatch)
    inner = FIT._consistent
    log = []

    def consistent(fm_, kin, src, params, cfg, start, label, initial_profiles=None):
        log.append((label, params.get("s_ramp"), cfg.core_relaxation, getattr(cfg, "floor_state", "model")))
        return inner(fm_, kin, src, params, cfg, start, label, initial_profiles)

    monkeypatch.setattr(FIT, "_consistent", consistent)
    return calls, log


def _fit(monkeypatch, rule, s, cfg_kw, moves=False, measure="rate"):
    calls, log = _install(monkeypatch)
    kin, src = U._kin()
    cfg = CM.CurrentModelSettings(r0=1.0, **cfg_kw)
    meas = RA._meas(s) if measure == "rate" else measure
    if moves:
        fm = U.FakeFMAnchor([1.0, 0.5, 0.25, 0.6])
        st = FIT.FitSettings(free=U.SAW_FREE, ramp_rule=rule, ramp_measure=meas, **U.ANY_DECREASE)
    else:
        fm = U.FakeFM()
        st = U._fs(free=U.SAW_FREE, ramp_rule=rule, ramp_measure=meas)
    out = FIT.reconstruct(fm, kin, src, cfg, st, params0=dict(s_bs=0.5))
    return out, fm, log


@pytest.mark.parametrize("rule, s", [("held", 0.5), ("auto", 0.5), ("auto", 1.2)])
@pytest.mark.parametrize("moves", (False, True))
def test_floor_never_evaluated_without_the_term_when_it_is_on(monkeypatch, rule, s, moves):
    out, _, log = _fit(monkeypatch, rule, s, CORR, moves=moves)
    assert out.params["s_ramp"] == out.params["ramp_s_meas"] == s
    floored = [c for c in log if c[2] == "q_floor"]
    assert floored and all(c[1] is not None for c in floored)
    assert all(c[3] == "corrected" for c in floored)
    free = [c for c in log if c[2] == "none"]
    assert [c[0] for c in free] == ["fit:center0_floor_free"] and free[0][1] is None and free[0][3] == "model"
    assert log[0][0] == "fit:center0_floor_free" and log[1][0] == "fit:center0_ramp"
    if moves:
        return              # the returned record is a refit's (its rate held from the first fit)
    rp = out.record["ramp"]
    assert rp["first_center_floor"]["rule"] == FIT.FLOOR_AFTER_RAMP_RULE
    assert "term on" in rp["first_center_floor"]["then"]
    assert out.record["center0"]["floor"].startswith("not evaluated")


def test_held_rate_is_the_floor_free_centers(monkeypatch):
    """s_meas is formed from the inductive current of the floor-free first center (the mocked one is I_IND)."""
    out, _, _ = _fit(monkeypatch, "held", 0.7, CORR)
    assert out.record["ramp"]["i_ind_A"] == RA.I_IND and out.record["ramp"]["s_meas"] == 0.7


@pytest.mark.parametrize("s", (0.1, RA.THR))
def test_auto_off_after_the_floor_free_center_is_the_fit_without_the_rule(monkeypatch, s):
    """A rising rate at or below the threshold: the choice needs the inductive current, so the floor-free first center
    is solved; the choice is "off" and the fit then is, solve for solve, the fit of a falling current (no rule)."""
    ra = _fit(monkeypatch, "auto", s, CORR)
    rb = _fit(monkeypatch, "auto", -0.4, CORR)
    (oa, fa, la), (ob, fb, lb) = ra, rb
    assert la[0][0] == "fit:center0_floor_free" and la[0][2] == "none"
    assert la[1:] == lb                                   # every later consistent solve is the same, with the same rate
    assert oa.status == ob.status and oa.params == ob.params
    assert np.array_equal(oa.theta, ob.theta) and repr(oa.chi2) == repr(ob.chi2)
    assert np.array_equal(oa.covariance, ob.covariance, equal_nan=True)
    assert fa.n_solves == fb.n_solves + 3                 # the floor-free first center only (3 mocked solves)
    for key in ("iterations", "stopping_summary", "final_stopping_tests", "final_jacobian"):
        assert repr(oa.record.get(key)) == repr(ob.record.get(key)), key
    fl = oa.record["ramp"]["first_center_floor"]
    assert oa.record["ramp"]["choice"] == "off" and "term off" in fl["then"]
    assert oa.record["center0"]["floor_free_first"] is fl
    assert "first_center_floor" not in ob.record["ramp"]


@pytest.mark.parametrize("measure", (None, dict(unavailable="no trace"), "falling"))
def test_no_rule_without_a_rising_measured_rate(monkeypatch, measure):
    m = RA._meas(-0.3) if measure == "falling" else measure
    out, _, log = _fit(monkeypatch, "auto", 0.0, CORR, measure=m)
    assert all(c[2] == "q_floor" for c in log) and log[0][0] == "fit:center0"
    assert "first_center_floor" not in out.record["ramp"]


@pytest.mark.parametrize("rule, s", [("held", 0.5), ("auto", 0.5), ("auto", 0.1)])
def test_model_state_floor_is_untouched(monkeypatch, rule, s):
    out, _, log = _fit(monkeypatch, rule, s, {})
    assert all(c[2] == "q_floor" and c[3] == "model" for c in log)
    assert log[0][0] == "fit:center0"
    assert "first_center_floor" not in (out.record.get("ramp") or {})


def test_refits_of_the_moving_anchor_hold_the_first_fits_rate(monkeypatch):
    out, fm, log = _fit(monkeypatch, "auto", 0.5, CORR, moves=True)
    assert out.record["anchor_follow"]["n_moves_kept"] >= 1 and fm.moves >= 2
    assert [c[0] for c in log].count("fit:center0_floor_free") == 1


def test_without_floor_is_the_corrected_path_only():
    kin, src = U._kin()
    m = FIT.KineticProfileModel(kin, src, CM.CurrentModelSettings(r0=1.0, **CORR))
    assert m.floor_waits_for_ramp()
    free = m.without_floor()
    assert free.cfg.core_relaxation == "none" and not free.floor_waits_for_ramp()
    assert free.cfg.r0 == 1.0 and free.cfg.n_cells == m.cfg.n_cells
    plain = FIT.KineticProfileModel(kin, src, CM.CurrentModelSettings(r0=1.0))
    assert not plain.floor_waits_for_ramp()
    with pytest.raises(ValueError, match="corrected state only"):
        plain.without_floor()
