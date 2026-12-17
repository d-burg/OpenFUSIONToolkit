#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: the ramp-up choice on the starting geometry with the q floor decided on the corrected state
(``fit.RAMP_MEASURE_START_RULE``), on the mocked forward model of ``test_TokaMaker_kinetic_fit_unit`` (no OFT), and the
start rule of ``current_model.consistent_solve``.

* With ``floor_state="corrected"`` and a term that can be on, the inductive current of the choice and of s_meas comes
  from the first pass's assembly on the starting geometry (no solve), and the first center is built ONCE, with the term
  and the floor together: no ramp-free first center and no re-evaluation of it.
* "auto" choosing "off" on the starting geometry is the fit without the term, solve for solve.
* Nothing changes where the rule does not apply: the floor on the model state, no measured rate or a falling or flat
  one under "auto", the refits of the moving anchor (they hold the first fit's rate).
* consistent_solve calls the start rule once, on pass 0, before any solve, and assembles pass 0 again with the
  parameters it returns; it may change the ramp-up rate only.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_fit_unit as U
import test_TokaMaker_kinetic_ramp_auto as RA
from test_TokaMaker_kinetic_fit_unit import _scalar_spec  # noqa: F401  (autouse: the mocked scalar's specification)
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT

CORR = dict(floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered")
#: The mocked inductive current on the starting geometry (pass 0, before any solve) [A]; I_IND after a solve.
I_START = 0.5 * RA.I_IND


def _install(monkeypatch):
    """The mocked model of ``test_TokaMaker_kinetic_ramp_auto._install``, with the start rule: the starting geometry's
    assembly carries I_START, every solved state I_IND.  Log: (label, s_ramp of the solve, floor state, whether a start
    rule was given, s_ramp the start rule returned)."""
    RA._install(monkeypatch)
    inner = FIT._consistent
    log = []

    def consistent(fm_, kin, src, params, cfg, start, label, initial_profiles=None, start_rule=None):
        got = None
        if start_rule is not None:
            new = start_rule(RA._asm(ohmic=0.75 * I_START, correction=0.25 * I_START))
            if new is not None:
                params, got = new, new["s_ramp"]
        log.append((label, params.get("s_ramp"), getattr(cfg, "floor_state", "model"), start_rule is not None, got))
        return inner(fm_, kin, src, params, cfg, start, label, initial_profiles)

    monkeypatch.setattr(FIT, "_consistent", consistent)
    return log


def _fit(monkeypatch, rule, s, cfg_kw, moves=False, measure="rate"):
    log = _install(monkeypatch)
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


@pytest.mark.parametrize("rule, s", [("held", 0.5), ("auto", 0.5), ("auto", 0.2)])
@pytest.mark.parametrize("moves", (False, True))
def test_first_center_built_once_with_term_and_floor(monkeypatch, rule, s, moves):
    """The first center is one consistent solve, with the term from its first pass on; s_meas on I_START."""
    out, _, log = _fit(monkeypatch, rule, s, CORR, moves=moves)
    s_start = s * RA.I_IND / I_START
    assert log[0][0] == "fit:center0" and log[0][3] and log[0][4] == s_start
    assert "fit:center0_ramp" not in [c[0] for c in log]
    assert sum(c[3] for c in log) == 1                   # the start rule only at the first fit's first center
    assert all(c[1] == s_start for c in log)             # every solve carries the term
    assert out.params["s_ramp"] == out.params["ramp_s_meas"] == s_start
    if moves:
        return
    rp = out.record["ramp"]
    assert rp["measure_rule"] == FIT.RAMP_MEASURE_START_RULE and rp["source"] == "starting geometry (no solve)"
    assert rp["i_ind_A"] == I_START and rp["s_meas"] == s_start
    assert "center0_ramp" not in rp and rp["first_center_term"]["s_ramp"] == s_start
    if rule == "auto":
        assert rp["choice"] == "held" and rp["threshold"] == FIT.RAMP_AUTO_MIN_RATE


def test_auto_off_on_the_starting_geometry_is_the_fit_without_the_term(monkeypatch):
    """A rate at or below the threshold on I_START: the choice is "off" without any extra solve, and the fit is the fit
    of a falling current solve for solve (only the ramp block differs)."""
    s = 0.4 * FIT.RAMP_AUTO_MIN_RATE
    oa, fa, la = _fit(monkeypatch, "auto", s, CORR)
    ob, fb, lb = _fit(monkeypatch, "auto", -0.4, CORR)
    assert [c[:3] for c in la] == [c[:3] for c in lb] and la[0][4] is None
    assert oa.status == ob.status and oa.params == ob.params and fa.n_solves == fb.n_solves
    assert np.array_equal(oa.theta, ob.theta) and repr(oa.chi2) == repr(ob.chi2)
    for key in ("iterations", "stopping_summary", "final_stopping_tests", "final_jacobian"):
        assert repr(oa.record.get(key)) == repr(ob.record.get(key)), key
    rp = oa.record["ramp"]
    assert rp["choice"] == "off" and rp["i_ind_A"] == I_START and rp["s_meas"] == pytest.approx(s * RA.I_IND / I_START)
    assert rp["measure_rule"] == FIT.RAMP_MEASURE_START_RULE


@pytest.mark.parametrize("measure", (None, dict(unavailable="no trace"), "falling", "flat"))
def test_no_start_rule_without_a_rising_measured_rate(monkeypatch, measure):
    m = dict(falling=RA._meas(-0.3), flat=RA._meas(0.0)).get(measure, measure) if isinstance(measure, str) else measure
    out, _, log = _fit(monkeypatch, "auto", 0.0, CORR, measure=m)
    assert not any(c[3] for c in log) and log[0][0] == "fit:center0"
    assert out.record["ramp"]["measure_rule"] == FIT.RAMP_MEASURE_RULE


@pytest.mark.parametrize("rule, s", [("held", 0.5), ("auto", 0.5), ("auto", 0.1)])
def test_model_state_floor_is_untouched(monkeypatch, rule, s):
    """floor_state "model": the first center without the term, then re-evaluated with it (RAMP_MEASURE_RULE)."""
    out, _, log = _fit(monkeypatch, rule, s, {})
    assert not any(c[3] for c in log) and log[0][0] == "fit:center0" and log[0][1] is None
    if s > FIT.RAMP_AUTO_MIN_RATE:
        assert log[1][0] == "fit:center0_ramp" and out.record["ramp"]["i_ind_A"] == RA.I_IND
    assert out.record["ramp"]["measure_rule"] == FIT.RAMP_MEASURE_RULE


def test_held_without_a_measure_is_refused_before_any_solve(monkeypatch):
    log = _install(monkeypatch)
    kin, src = U._kin()
    fm = U.FakeFM()
    st = U._fs(free=U.SAW_FREE, ramp_rule="held", ramp_measure=None)
    with pytest.raises(ValueError, match="needs ramp_measure"):
        FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0, **CORR), st, params0=dict(s_bs=0.5))
    assert log == [] and fm.n_solves == 0


def test_held_with_no_positive_inductive_current_is_refused(monkeypatch):
    rs = FIT._RampAtStart("held", RA._meas(0.5), {}, lambda b: dict(b))
    with pytest.raises(ValueError, match="not positive"):
        rs(RA._asm(ohmic=-1.0, correction=0.0))


# ---------------------------------------------------------------- consistent_solve's start rule
def _cs_install(monkeypatch, events):
    def geometry(gs, kin, cfg, hold=None):
        events.append("geometry")
        return dict(wall_s=0.0)

    def assemble(lag, kin, src, params, cfg, ip):
        events.append(("assemble", CM.full_params(params).get("s_ramp")))
        x = np.linspace(0.0, 1.0, 3)
        return dict(wall_s=0.0, fractions={}, sawtooth={}, knots={}, jphi_cmp=np.ones(3), x=x, jphi=np.ones(3),
                    p=np.ones(3), currents_A=dict(ohmic=1.0, correction=0.0))

    monkeypatch.setattr(CM, "evaluate_geometry", geometry)
    monkeypatch.setattr(CM, "assemble", assemble)

    def solve(*a, **k):
        events.append("solve")
        return SimpleNamespace(converged=False, status="stop", record={"attempts": [{"its": 1}]}, wall_s=0.0)

    return SimpleNamespace(solve=solve, gs=None, ip_measured=1.0)


def test_consistent_solve_start_rule_before_any_solve(monkeypatch):
    events = []
    fm = _cs_install(monkeypatch, events)
    kin, src = U._kin()

    def rule(asm):
        events.append("rule")
        return dict(s_bs=0.5, s_ramp=0.7)

    res = CM.consistent_solve(fm, kin, src, dict(s_bs=0.5), CM.CurrentModelSettings(r0=1.0), ip=1.0,
                              start_rule=rule)
    assert events == ["geometry", ("assemble", None), "rule", ("assemble", 0.7), "solve"]
    assert res.record["passes"][0]["start_rule"]["applied"] is True


def test_consistent_solve_start_rule_none_keeps_the_pass(monkeypatch):
    events = []
    fm = _cs_install(monkeypatch, events)
    kin, src = U._kin()
    res = CM.consistent_solve(fm, kin, src, dict(s_bs=0.5), CM.CurrentModelSettings(r0=1.0), ip=1.0,
                              start_rule=lambda asm: None)
    assert events == ["geometry", ("assemble", None), "solve"]
    assert res.record["passes"][0]["start_rule"]["applied"] is False


def test_consistent_solve_start_rule_may_change_the_ramp_rate_only(monkeypatch):
    events = []
    fm = _cs_install(monkeypatch, events)
    kin, src = U._kin()
    with pytest.raises(ValueError, match="s_ramp only"):
        CM.consistent_solve(fm, kin, src, dict(s_bs=0.5), CM.CurrentModelSettings(r0=1.0), ip=1.0,
                            start_rule=lambda asm: dict(s_bs=0.6, s_ramp=0.7))
    assert "solve" not in events
