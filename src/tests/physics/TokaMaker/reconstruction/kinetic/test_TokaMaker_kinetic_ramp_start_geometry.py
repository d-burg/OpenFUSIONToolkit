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
* consistent_solve calls the start rule once, on pass 0, before any solve, with an assembly that does not apply the
  q floor and is not in the branch log, then assembles pass 0 under the settings with the parameters it keeps or
  returns; it may change the ramp-up rate only.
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
    """The first center is one consistent solve, with the term from its first pass on; s_meas on I_START.  The returned
    fit's ramp block states how s_meas was formed also when the returned fit is a kept move (it then also states what
    the move started from)."""
    out, _, log = _fit(monkeypatch, rule, s, CORR, moves=moves)
    s_start = s * RA.I_IND / I_START
    assert log[0][0] == "fit:center0" and log[0][3] and log[0][4] == s_start
    assert "fit:center0_ramp" not in [c[0] for c in log]
    assert sum(c[3] for c in log) == 1                   # the start rule only at the first fit's first center
    assert all(c[1] == s_start for c in log)             # every solve carries the term
    assert out.params["s_ramp"] == out.params["ramp_s_meas"] == s_start
    rp = out.record["ramp"]
    assert rp["measure_rule"] == FIT.RAMP_MEASURE_START_RULE and rp["source"] == "starting geometry (no solve)"
    assert rp["i_ind_A"] == I_START and rp["s_meas"] == s_start and rp["dip_dt_A_per_s"] == s * RA.I_IND
    assert "center0_ramp" not in rp and rp["first_center_term"]["s_ramp"] == s_start
    assert rp["final"]["s_ramp"] == s_start and "measure" in rp and "lagged" in rp
    if moves:
        assert out.record["anchor_follow"]["n_moves_kept"] > 0
        assert rp["carried"]["source"] == FIT.RAMP_HELD_SOURCE and rp["carried"]["s_meas"] == s_start
    else:
        assert "carried" not in rp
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


def _fr(ramp):
    return SimpleNamespace(record=dict(ramp=ramp))


@pytest.mark.parametrize("rule", ["held", "auto"])
def test_later_fit_ramp_block_is_the_first_fits_through_two_levels(rule):
    """A staged start: the second stage's first fit holds the rate (RAMP_HELD_SOURCE), its kept move too; the returned
    block is the base stage's first block (how s_meas was formed), with the returned fit's own final term."""
    first = dict(rule=rule, measure_rule=FIT.RAMP_MEASURE_START_RULE, source="starting geometry (no solve)",
                 dip_dt_A_per_s=1.0, i_ind_A=2.0, s_meas=0.5, measure=dict(dip_dt_A_per_s=1.0), lagged=dict(x=1),
                 first_center_term=dict(s_ramp=0.5), final=dict(s_ramp=0.5, tag="base"))
    if rule == "auto":
        first.update(choice="held", reason="r", threshold=FIT.RAMP_AUTO_MIN_RATE, auto_rule=FIT.RAMP_AUTO_RULE)
    held = dict(rule=rule, measure_rule=FIT.RAMP_MEASURE_RULE, source=FIT.RAMP_HELD_SOURCE, s_meas=0.5, i_ind_A=2.0)
    stage2_first = dict(held, final=dict(s_ramp=0.5, tag="s2first"))
    fr = _fr(dict(held, final=dict(s_ramp=0.5, tag="returned")))
    FIT._ramp_final_record(fr, stage2_first)                # the moves of the second stage
    FIT._ramp_final_record(fr, first)                       # the staged start
    rp = fr.record["ramp"]
    assert rp["measure_rule"] == FIT.RAMP_MEASURE_START_RULE and rp["first_center_term"] == dict(s_ramp=0.5)
    assert rp["final"]["tag"] == "returned" and rp["carried"]["source"] == FIT.RAMP_HELD_SOURCE
    assert {k: v for k, v in rp.items() if k not in ("final", "carried")} == \
        {k: v for k, v in first.items() if k != "final"}
    # the first fit returned itself: its block is unchanged
    fb = _fr(dict(first))
    FIT._ramp_final_record(fb, first)
    assert fb.record["ramp"] == first
    st = FIT.FitSettings(ramp_rule=rule, ramp_measure=dict(dip_dt_A_per_s=1.0))
    assert FIT._ramp_after_first_fit(st, fb) == (st, first)


# ---------------------------------------------------------------- consistent_solve's start rule
def _cs_install(monkeypatch, events):
    """Mocked geometry, assembly and solve.  Each assembly appends ("assemble", s_ramp, core treatment) to ``events``
    and enters the branch log as the floor would (its treatment's branch)."""
    def geometry(gs, kin, cfg, hold=None):
        events.append("geometry")
        return dict(wall_s=0.0)

    def assemble(lag, kin, src, params, cfg, ip):
        events.append(("assemble", CM.full_params(params).get("s_ramp"), cfg.core_relaxation))
        CM._log_assembly(dict(floor_branch="axis" if cfg.core_relaxation == "q_floor" else None))
        x = np.linspace(0.0, 1.0, 3)
        return dict(wall_s=0.0, fractions={}, sawtooth={}, knots={}, jphi_cmp=np.ones(3), x=x, jphi=np.ones(3),
                    p=np.ones(3), currents_A=dict(ohmic=1.0, correction=0.0))

    monkeypatch.setattr(CM, "evaluate_geometry", geometry)
    monkeypatch.setattr(CM, "assemble", assemble)

    def solve(*a, **k):
        events.append("solve")
        return SimpleNamespace(converged=False, status="stop", record={"attempts": [{"its": 1}]}, wall_s=0.0)

    return SimpleNamespace(solve=solve, gs=None, ip_measured=1.0)


CFG_CORR = dict(r0=1.0, **CORR)


def _cs(monkeypatch, rule, params=None, **cfg_kw):
    events = []
    fm = _cs_install(monkeypatch, events)
    kin, src = U._kin()
    log, token = CM.open_branch_log()
    try:
        res = CM.consistent_solve(fm, kin, src, dict(s_bs=0.5) if params is None else params,
                                  CM.CurrentModelSettings(**(cfg_kw or CFG_CORR)), ip=1.0, start_rule=rule)
    finally:
        CM.close_branch_log(token)
    return res, events, log


def test_consistent_solve_start_rule_before_any_solve(monkeypatch):
    """The start rule is given an assembly with the floor not applied and outside the branch log; pass 0 is then
    assembled once, under the settings, with the rule's parameters: one entry in the branch log, no ghost."""
    seen = []

    def rule(asm):
        seen.append(asm)
        return dict(s_bs=0.5, s_ramp=0.7)

    res, events, log = _cs(monkeypatch, rule)
    assert events == ["geometry", ("assemble", None, "none"), ("assemble", 0.7, "q_floor"), "solve"]
    assert len(seen) == 1 and log == [dict(branch="axis", q_floor=None, q_axis_plain=None)]
    st = res.record["passes"][0]["start_rule"]
    assert st["applied"] is True and st["first_assembly"] == CM.START_RULE_ASSEMBLY


def test_consistent_solve_start_rule_none_keeps_the_pass(monkeypatch):
    """A rule that returns None: pass 0 is the assembly of the given parameters under the settings (the floor
    applied), the same as without a rule; the rule's assembly is not in the branch log."""
    res, events, log = _cs(monkeypatch, lambda asm: None)
    assert events == ["geometry", ("assemble", None, "none"), ("assemble", None, "q_floor"), "solve"]
    assert len(log) == 1 and log[0]["branch"] == "axis"
    assert res.record["passes"][0]["start_rule"]["applied"] is False
    _, ev0, log0 = _cs(monkeypatch, None)
    assert ev0 == ["geometry", ("assemble", None, "q_floor"), "solve"] and log0 == log


def test_consistent_solve_start_rule_never_sees_a_floor_refusal(monkeypatch):
    """A floor that would refuse the ramp-free starting state cannot fail the solve before the rule runs: the rule's
    assembly does not apply the floor."""
    def rule(asm):
        return dict(s_bs=0.5, s_ramp=0.7)

    events = []
    fm = _cs_install(monkeypatch, events)
    plain = CM.assemble

    def refusing(lag, kin, src, params, cfg, ip):
        if cfg.core_relaxation == "q_floor" and CM.full_params(params).get("s_ramp") is None:
            raise ValueError("q at the domain edge is below the floor")
        return plain(lag, kin, src, params, cfg, ip)

    monkeypatch.setattr(CM, "assemble", refusing)
    kin, src = U._kin()
    res = CM.consistent_solve(fm, kin, src, dict(s_bs=0.5), CM.CurrentModelSettings(**CFG_CORR), ip=1.0,
                              start_rule=rule)
    assert res.status != "model_failure" and "solve" in events


def test_consistent_solve_start_rule_needs_the_fixed_core_radius():
    kin, src = U._kin()
    with pytest.raises(ValueError, match="core_radius 'fixed'"):
        CM.consistent_solve(SimpleNamespace(), kin, src, dict(s_bs=0.5),
                            CM.CurrentModelSettings(r0=1.0, core_radius="floor"), ip=1.0, start_rule=lambda a: None)


def test_start_rule_assembly_inductive_current_equals_the_floored_one():
    """On a state where the floor acts, the ohmic + correction current of the start rule's assembly (floor not applied)
    equals the floored assembly's to round-off (the floor moves current inside its region)."""
    import test_TokaMaker_kinetic_current_model_corrections as T
    lag, kin, src = T._fixture_inputs()
    ip = 2.2 * T.IP0
    for floor in (dict(floor_fraction=0.8, floor_fraction_mixing="tapered"), dict(floor_fraction=0.6), dict()):
        cfg = CM.CurrentModelSettings(r0=T.GEO.R0, floor_state="corrected", **floor)
        fl = CM.assemble(lag, kin, src, dict(a_corr=(0.03, -0.02, 0.01)), cfg, ip)
        st = CM._start_rule_assembly(lag, kin, src, dict(a_corr=(0.03, -0.02, 0.01)), cfg, ip)
        assert fl["core"]["acted"] and st["core"]["core_relaxation"] == "none"
        i_fl = fl["currents_A"]["ohmic"] + fl["currents_A"]["correction"]
        i_st = st["currents_A"]["ohmic"] + st["currents_A"]["correction"]
        assert i_st == pytest.approx(i_fl, rel=1e-12, abs=0.0)


def test_consistent_solve_start_rule_may_change_the_ramp_rate_only(monkeypatch):
    events = []
    fm = _cs_install(monkeypatch, events)
    kin, src = U._kin()
    with pytest.raises(ValueError, match="may add or change the ramp-up rate s_ramp"):
        CM.consistent_solve(fm, kin, src, dict(s_bs=0.5), CM.CurrentModelSettings(r0=1.0), ip=1.0,
                            start_rule=lambda asm: dict(s_bs=0.6, s_ramp=0.7))
    assert "solve" not in events


@pytest.mark.parametrize("returned", [dict(s_ramp=0.7, a_eta=0.4), dict(s_ramp=0.7, a_core=0.01),
                                      dict(s_ramp=0.7, not_a_parameter=1.0), dict(s_ramp=0.7, s_bs=0.6)])
def test_consistent_solve_start_rule_cannot_add_or_change_other_keys(monkeypatch, returned):
    """Any key other than the ramp-up rate and its record, added (also an optional parameter absent from the given
    parameters) or changed, is refused before any solve."""
    events = []
    fm = _cs_install(monkeypatch, events)
    kin, src = U._kin()
    with pytest.raises(ValueError, match="may add or change the ramp-up rate s_ramp"):
        CM.consistent_solve(fm, kin, src, dict(s_bs=0.5), CM.CurrentModelSettings(r0=1.0), ip=1.0,
                            start_rule=lambda asm: dict(dict(s_bs=0.5), **returned))
    assert "solve" not in events


def test_consistent_solve_start_rule_may_add_the_ramp_record_keys(monkeypatch):
    res, events, _ = _cs(monkeypatch, lambda asm: dict(s_bs=0.5, s_ramp=0.7, ramp_s_meas=0.7, ramp_i_ind_A=2.0))
    assert res.record["passes"][0]["start_rule"]["applied"] is True and "solve" in events
