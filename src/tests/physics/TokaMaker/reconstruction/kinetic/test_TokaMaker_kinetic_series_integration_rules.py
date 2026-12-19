#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the rules of a time series on the single-slice line (no solver; the
mocked fits and series of the fit-unit and series-driver tests).  Checked:

* the series default is a filter fit at every slice (``SeriesSettings.filter`` True);
* a series refuses an explicit "held" ramp-up rule in its first-slice fit and in its filter fit (the first slice's
  ramp release is not built);
* a fit with a supplied state refuses the "held" ramp-up rule; under the default "auto" rule the ramp-up rule is not
  applied (the fit is the "off" fit, with the same solves, parameters and settings record) and its record says so;
* the current model's supplied-state path refuses parameters that carry ``s_ramp``;
* a first-slice fit whose ramp-up rule chose "held" refuses the series; every later slice records that the rule is
  not applied;
* under "auto" with a measured rising current the first slice's choice is made on its assembled, unfitted state (the
  starting geometry, either floor state) and a "held" choice refuses the series there, before any solve, also where
  the solved first center would have chosen "off"; an "off" choice there gives the fit without the series' rule, bit
  for bit; the series records the same measure on the fitted state (a record only).
"""
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_current_model_corrections as CC
import test_TokaMaker_kinetic_fit_unit as FU
import test_TokaMaker_kinetic_ramp_auto as RA
import test_TokaMaker_kinetic_ramp_start_geometry as RSG
import test_TokaMaker_kinetic_series_driver as SD
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
from OpenFUSIONToolkit.TokaMaker.kinetic import orientation as OR
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SE

# the mocked single-slice fits of the fit-unit tests run under that module's scalar specification of s_bs
_scalar_spec = FU._scalar_spec


def test_series_default_is_a_filter_fit_at_every_slice():
    s = SE.SeriesSettings()
    assert s.filter is True and s.filter_times is None
    assert all(s.filter_at(t) for t in (0.0, 0.02, 1.0))
    assert s.as_dict()["ramp_rule_later_slices"] == SE.RAMP_LATER_SLICES == FIT.SUPPLIED_STATE_RAMP_NOTE


def test_series_refuses_an_explicit_held_ramp_rule():
    m = dict(dip_dt_A_per_s=1.0e6)
    with pytest.raises(NotImplementedError, match="first-slice ramp release"):
        SE.SeriesSettings(initial_fit=FIT.FitSettings(ramp_rule="held", ramp_measure=m))
    with pytest.raises(ValueError, match="never applies the ramp-up rule"):
        SE.SeriesSettings(filter_fit=FIT.FitSettings(ramp_rule="held", ramp_measure=m))
    # "auto" and "off" are accepted in both (the filter fit does not apply "auto": see the fit tests below)
    for rule in ("auto", "off"):
        s = SE.SeriesSettings(initial_fit=FIT.FitSettings(ramp_rule=rule), filter_fit=FIT.FitSettings(ramp_rule=rule))
        assert s.filter_fit.ramp_rule == rule


@pytest.mark.parametrize("kw, match", [(dict(ramp_rule="held", ramp_measure=dict(dip_dt_A_per_s=1.0e6)), "held")])
def test_fit_with_a_supplied_state_refuses(monkeypatch, kw, match):
    fm = FU.FakeFMAnchor([1.0, 0.5])
    FU._install_anchor(monkeypatch, fm)
    kin, src = FU._kin()
    cfg = CM.CurrentModelSettings(r0=1.0)
    with pytest.raises(ValueError, match=f"supplied state.*{match}"):
        FIT.reconstruct(fm, kin, src, cfg, FIT.FitSettings(**kw), params0=dict(s_bs=0.5),
                        state_fn=lambda lag, params=None: None)
    assert fm.n_solves == 0


def _supplied_state_fit(monkeypatch, rule):
    fm = FU.FakeFMAnchor([1.0, 0.5, 0.7])
    FU._install_anchor(monkeypatch, fm)
    inner = FIT._consistent

    def with_state(fm_, kin, src, params, cfg, start, label, initial_profiles=None, start_geometry=None,
                   state_fn=None):
        return inner(fm_, kin, src, params, cfg, start, label, initial_profiles=initial_profiles)

    monkeypatch.setattr(FIT, "_consistent", with_state)
    kin, src = FU._kin()
    cfg = CM.CurrentModelSettings(r0=1.0)
    st = FIT.FitSettings(free=FU.SAW_FREE, anchor_follow=True, ramp_rule=rule,
                         ramp_measure=dict(dip_dt_A_per_s=1.0e9), **FU.ANY_DECREASE)
    return FIT.reconstruct(fm, kin, src, cfg, st, params0=dict(s_bs=0.5), state_fn=lambda lag, params=None: None), fm


def test_auto_ramp_rule_is_not_applied_with_a_supplied_state(monkeypatch):
    """Under "auto" a fit with a supplied state is the "off" fit (even with a measured rate far above the threshold):
    the same solves, parameters and settings record; its ramp block states that the rule is not applied."""
    a, fa = _supplied_state_fit(monkeypatch, "auto")
    b, fb = _supplied_state_fit(monkeypatch, "off")
    assert a.status == b.status and a.params == b.params and np.array_equal(a.theta, b.theta)
    assert "s_ramp" not in a.params and fa.n_solves == fb.n_solves
    assert a.record["settings"] == b.record["settings"]
    assert a.record["ramp"] == dict(rule="auto", choice="off", reason=FIT.SUPPLIED_STATE_RAMP_NOTE)
    assert "ramp" not in b.record


def test_supplied_state_path_refuses_s_ramp():
    lag, kin, src = CC._fixture_inputs()
    cfg = CM.CurrentModelSettings(r0=CC.GEO.R0, core_relaxation="none")
    ref = CM.assemble(lag, kin, src, {}, cfg, CC.IP0)
    st = CC._copy_state(ref["state"], {})
    for p, match in ((dict(s_ramp=0.0), "s_ramp"), (dict(s_ramp=0.5), "s_ramp")):
        with pytest.raises(ValueError, match=match):
            CM.assemble(lag, kin, src, p, cfg, CC.IP0, state=st)


def _ramp_first_slice(monkeypatch, ramp, params_extra):
    lag = SD._lag()
    fm = SD.FakeFM(dict(pred=lag))
    st0 = SD._steady(lag, SD.IP0)
    SD._install(monkeypatch, fm, st0, lambda f: f.lags["pred"])

    def reconstruct(fm_, kin, src, cfg, settings, params0=None, initial_profiles=None, label="", **kw):
        names = [f"a_corr_{k}" for k in range(3)]
        center = dict(res=SD._result(lag, st0), snap=dict(key="pred"), probe_correction=np.zeros(0))
        rec = dict(center=center, specs={n: dict(prior=(0.0, 1.0)) for n in names}, n_solves=5, wall_s=0.0,
                   iterations=[], final_stopping_tests=None, stopping_summary=dict(status="converged"))
        if ramp is not None:
            rec["ramp"] = ramp
        return SimpleNamespace(status="converged", theta=np.zeros(3), sigma=np.full(3, 0.1), free=names,
                               params=dict(a_corr=(0.0, 0.0, 0.0), **params_extra), chi2={}, record=rec)

    monkeypatch.setattr(SE._fit, "reconstruct", reconstruct)
    s = SE.SeriesSettings(initial="mse_fit", sawtooth="off", filter=False)
    return SE.run_series(fm, SD._slices(np.arange(3) * 0.02, np.full(3, SD.IP0)), SD._cfg(core_relaxation="none"), s)


@pytest.mark.parametrize("ramp, extra", [(dict(rule="auto", choice="held", s_meas=1.2), dict(s_ramp=1.2)),
                                         (dict(rule="held", s_meas=1.2), dict(s_ramp=1.2)),
                                         (None, dict(s_ramp=1.2))])
def test_first_slice_with_a_held_ramp_term_refuses_the_series(monkeypatch, ramp, extra):
    with pytest.raises(NotImplementedError, match="first-slice ramp release"):
        _ramp_first_slice(monkeypatch, ramp, extra)


def test_first_slice_ramp_off_runs_and_later_slices_record_the_rule_not_applied(monkeypatch):
    ramp = dict(rule="auto", choice="off", reason="rate at or below the threshold", s_meas=0.01)
    out = _ramp_first_slice(monkeypatch, ramp, {})
    assert out["status"] == "completed"
    assert out["slices"][0]["fit"]["ramp"] == ramp
    assert all(r["ramp_rule"] == SE.RAMP_LATER_SLICES for r in out["slices"][1:])
    assert "ramp_rule" not in out["slices"][0]


def _counted_first_slice(monkeypatch, seen):
    """The series' first-slice fit mocked (as above); ``seen`` receives the settings of every fit call."""
    lag = SD._lag()
    fm = SD.FakeFM(dict(pred=lag))
    st0 = SD._steady(lag, SD.IP0)
    SD._install(monkeypatch, fm, st0, lambda f: f.lags["pred"])

    def reconstruct(fm_, kin, src, cfg, settings, params0=None, initial_profiles=None, label="", **kw):
        seen.append(settings)
        names = [f"a_corr_{k}" for k in range(3)]
        center = dict(res=SD._result(lag, st0), snap=dict(key="pred"), probe_correction=np.zeros(0))
        rec = dict(center=center, specs={n: dict(prior=(0.0, 1.0)) for n in names}, n_solves=5, wall_s=0.0,
                   iterations=[], final_stopping_tests=None, stopping_summary=dict(status="converged"))
        return SimpleNamespace(status="converged", theta=np.zeros(3), sigma=np.full(3, 0.1), free=names,
                               params=dict(a_corr=(0.0, 0.0, 0.0)), chi2={}, record=rec)

    monkeypatch.setattr(SE._fit, "reconstruct", reconstruct)
    return fm


@pytest.mark.parametrize("what", ["initial_fit", "filter_fit"])
@pytest.mark.parametrize("kw, err, match", [
    (dict(ramp_rule="held", ramp_measure=dict(dip_dt_A_per_s=1.0e6)), (ValueError, NotImplementedError), "held")])
def test_series_refuses_settings_changed_after_construction_before_any_fit(monkeypatch, what, kw, err, match):
    """The series' refusals are checked again when the series starts: a settings object changed after it was built
    is refused before the first-slice fit (no fit call, no solve)."""
    seen = []
    fm = _counted_first_slice(monkeypatch, seen)
    s = SE.SeriesSettings(initial="mse_fit", sawtooth="off", filter=False)
    setattr(s, what, FIT.FitSettings(**kw))
    with pytest.raises(err, match=match):
        SE.run_series(fm, SD._slices(np.arange(3) * 0.02, np.full(3, SD.IP0)), SD._cfg(core_relaxation="none"), s)
    assert seen == [] and fm.n_solves == 0


def test_series_refuses_crash_times_set_after_construction_before_any_fit(monkeypatch):
    seen = []
    fm = _counted_first_slice(monkeypatch, seen)
    s = SE.SeriesSettings(initial="mse_fit", sawtooth="off", filter=False)
    s.sawtooth, s.crash_times = "crash_times", (0.01,)
    with pytest.raises(NotImplementedError, match="crash times"):
        SE.run_series(fm, SD._slices(np.arange(3) * 0.02, np.full(3, SD.IP0)), SD._cfg(core_relaxation="none"), s)
    assert seen == []


@pytest.mark.parametrize("p0, match", [(dict(s_bs=0.5, s_ramp=0.4), "s_ramp")])
def test_fit_with_a_supplied_state_refuses_s_ramp_in_params0_at_entry(monkeypatch, p0, match):
    """Starting parameters that carry s_ramp are refused at the entry of a fit with a supplied state (a
    raised refusal before any solve, not a failed fit)."""
    fm = FU.FakeFMAnchor([1.0, 0.5])
    FU._install_anchor(monkeypatch, fm)
    kin, src = FU._kin()
    cfg = CM.CurrentModelSettings(r0=1.0)
    st = FIT.FitSettings(free=FU.SAW_FREE, anchor_follow=False, **FU.ANY_DECREASE)
    with pytest.raises(ValueError, match=f"supplied state.*{match}"):
        FIT.reconstruct(fm, kin, src, cfg, st, params0=p0, state_fn=lambda lag, params=None: None)
    assert fm.n_solves == 0


def _stating_settings(monkeypatch, real):
    """``real`` (a mocked fit) whose record states the settings it was called with, as the fit's own record does,
    marked with the fit's label."""
    def reconstruct(fm_, kin, src, cfg, settings, **kw):
        r = real(fm_, kin, src, cfg, settings, **kw)
        r.record["settings"] = dict(settings.as_dict(), mark=kw.get("label"))
        return r
    monkeypatch.setattr(SE._fit, "reconstruct", reconstruct)


def _unmarked(d):
    return {k: v for k, v in d.items() if k != "mark"}


def test_series_slice_records_state_the_settings_each_fit_used(monkeypatch):
    """Each fitted slice's series record states the settings of the fit made at that slice, as that fit's own record
    states them: the first-slice fit's (series_settings.initial_fit) in ``fit["settings"]``, a filter fit's
    (series_settings.filter_fit) in ``filter["settings"]``."""
    seen = []
    fm = _counted_first_slice(monkeypatch, seen)
    _stating_settings(monkeypatch, SE._fit.reconstruct)
    first = FIT.FitSettings(anchor_follow=False, max_iter=7)
    s = SE.SeriesSettings(initial="mse_fit", sawtooth="off", filter=False, initial_fit=first)
    out = SE.run_series(fm, SD._slices(np.arange(3) * 0.02, np.full(3, SD.IP0)), SD._cfg(core_relaxation="none"), s)
    f0 = out["slices"][0]["fit"]["settings"]
    assert f0["mark"].endswith(":mse_fit") and _unmarked(f0) == first.as_dict()
    assert _unmarked(f0) != FIT.FitSettings().as_dict()
    assert all(r["filter"] is None for r in out["slices"][1:])
    # filter fits
    lags = dict(pred=SD._lag(), center=SD._lag(sigma_scale=1.3), col0=SD._lag(sigma_scale=0.7),
                col1=SD._lag(sigma_scale=1.6), trial=SD._lag(sigma_scale=0.5))
    fm = SD.FakeFM(lags)
    SD._install(monkeypatch, fm, SD._steady(lags["pred"], SD.IP0), lambda f: f.lags[f.key])
    _stating_settings(monkeypatch, SD._fake_reconstruct("converged", lags))
    st = SE.SeriesSettings(initial="relaxed", sawtooth="off", filter=True,
                           filter_fit=FIT.FitSettings(anchor_follow=False, max_iter=5))
    out = SE.run_series(fm, SD._slices([0.0, 0.02, 0.04], [SD.IP0, 1.01 * SD.IP0, 1.02 * SD.IP0]), SD._cfg(core_relaxation="none"), st)
    assert out["slices"][0]["fit"] is None
    for r in out["slices"][1:]:
        f = r["filter"]["settings"]
        assert f["mark"].endswith(":filter") and _unmarked(f) == st.filter_fit.as_dict()


def test_first_slice_held_refusal_carries_the_series_record_up_to_the_refusal(monkeypatch):
    """The refusal of a first slice whose ramp-up rule chose "held" (raised as before, after the first-slice fit)
    carries the series record up to it: status, the refusal text, and the first-slice fit's own record."""
    ramp = dict(rule="auto", choice="held", s_meas=1.2)
    with pytest.raises(NotImplementedError, match="first-slice ramp release") as e:
        _ramp_first_slice(monkeypatch, ramp, dict(s_ramp=1.2))
    rec = e.value.series_record
    assert rec["status"] == SE.REFUSED_FIRST_SLICE_RAMP_HELD and rec["reason"] == str(e.value)
    assert len(rec["slices"]) == 1
    s0 = rec["slices"][0]
    assert s0["status"] == SE.REFUSED_FIRST_SLICE_RAMP_HELD and s0["reason"] == str(e.value)
    assert s0["fit"]["status"] == "converged" and s0["fit"]["ramp"] == ramp and s0["fit"]["n_solves"] == 5
    assert s0["fit"]["free"] == [f"a_corr_{k}" for k in range(3)] and s0["fit"]["params"]["s_ramp"] == 1.2


# ============================================================== the first slice's "auto" choice before its fit
#: The floor states of the start-choice tests: the default model-state floor and the corrected-state candidate.
FLOOR_STATES = dict(model={}, corrected=RSG.CORR)


def _ramp_series(monkeypatch, floor, rate):
    """A two-slice series whose first slice runs the mocked single-slice fit of the ramp tests
    (``test_TokaMaker_kinetic_ramp_start_geometry._install``: on the starting geometry the inductive current is
    ``RSG.I_START``, half that of every solved state, so s_meas there is twice the solved one) under ramp_rule "auto"
    with a measured rising current of ``rate`` times the solved state's s_meas."""
    log = RSG._install(monkeypatch)
    kin, src = FU._kin()
    cfg = CM.CurrentModelSettings(r0=1.0, **FLOOR_STATES[floor])
    fm = FU.FakeFM()
    fm.case_id = "toy"
    fm.solver_record = lambda: {}
    fm.orientation = OR.Orientation.from_values(1.0, 3.0, source="test")
    fm.F0 = 3.0
    fm.reconfigure = lambda *a, **k: None
    slices = SD._slices([0.0, 0.02], [SD.IP0, SD.IP0])
    slices[0].kinetics, slices[0].sources, slices[0].measurements = kin, src, fm.ms
    s = SE.SeriesSettings(initial="mse_fit", steady_state_check=False,
                          initial_fit=FIT.FitSettings(free=("a_corr", "s_press"), anchor_follow=False,
                                                      ramp_rule="auto", ramp_measure=RA._meas(rate)))
    return fm, slices, cfg, s, log


@pytest.mark.parametrize("floor", list(FLOOR_STATES))
@pytest.mark.parametrize("rate", [0.8, 0.2])
def test_first_slice_auto_held_on_the_unfitted_state_refuses_before_any_solve(monkeypatch, floor, rate):
    """s_meas on the assembled, unfitted state (the starting geometry) above the threshold refuses the series before
    any solve of the first-slice fit, under either floor state; at rate 0.2 the solved first center would give 0.2,
    below the threshold ("off"), while the unfitted state gives 0.4: the unfitted state decides.  The series record up
    to the refusal carries the choice."""
    fm, slices, cfg, s, log = _ramp_series(monkeypatch, floor, rate)
    with pytest.raises(NotImplementedError, match="first-slice ramp release") as e:
        SE.run_series(fm, slices, cfg, s)
    assert fm.n_solves == 0 and log == []
    rec = e.value.series_record
    assert rec["status"] == SE.REFUSED_FIRST_SLICE_RAMP_HELD and rec["n_solves"] == 0
    s0 = rec["slices"][0]
    assert s0["status"] == SE.REFUSED_FIRST_SLICE_RAMP_HELD and s0["n_solves"] == 0 and s0["fit_status"] is None
    at = rec["first_slice_ramp"]["at_start"]
    assert at["choice"] == "held" and at["source"] == "starting geometry (no solve)"
    assert at["s_meas"] == pytest.approx(rate * RA.I_IND / RSG.I_START, rel=1e-12)
    assert rec["first_slice_ramp"]["after_fit"] is None


def test_first_slice_auto_off_on_the_unfitted_state_is_the_fit_without_the_rule(monkeypatch):
    """Model-state floor, rate 0.1 (s_meas 0.2 on the unfitted state, "off"): under the series' rule the first center's
    start-rule assembly makes the choice (no solve) and the fit is, bit for bit, the fit that decides on the solved
    first center (also "off"); its ramp block says where the choice was made."""
    log = RSG._install(monkeypatch)
    kin, src = FU._kin()
    cfg = CM.CurrentModelSettings(r0=1.0)
    st = FU._fs(free=FU.SAW_FREE, ramp_rule="auto", ramp_measure=RA._meas(0.1))
    fm0 = FU.FakeFM()
    plain = FIT.reconstruct(fm0, kin, src, cfg, st, params0=dict(s_bs=0.5))
    n_plain = len(log)
    assert not any(row[3] for row in log)

    def refuse(rec):
        raise AssertionError(f"refused: {rec}")

    fm1 = FU.FakeFM()
    with FIT.series_first_slice_ramp(refuse):
        out = FIT.reconstruct(fm1, kin, src, cfg, st, params0=dict(s_bs=0.5))
    rows = log[n_plain:]
    assert rows[0][0] == "fit:center0" and rows[0][3] is True and rows[0][4] is None
    assert [r[:3] for r in rows] == [r[:3] for r in log[:n_plain]]
    np.testing.assert_array_equal(out.theta, plain.theta)
    assert out.params == plain.params and out.status == plain.status and fm1.n_solves == fm0.n_solves
    r = out.record["ramp"]
    assert r["choice"] == "off" and r["source"] == "starting geometry (no solve)"
    assert r["measure_rule"] == FIT.SERIES_FIRST_SLICE_RAMP_RULE
    assert r["s_meas"] == pytest.approx(0.1 * RA.I_IND / RSG.I_START, rel=1e-12)
    assert plain.record["ramp"]["choice"] == "off" and plain.record["ramp"]["s_meas"] == pytest.approx(0.1)


def test_first_slice_ramp_record_states_the_measure_on_the_fitted_state():
    """The series' record of the first slice's choice: the fit's own (on the unfitted state) and the same measure on
    the fitted state (the returned center's assembly), a record only, with whether they classify differently."""
    ramp = dict(rule="auto", choice="off", s_meas=0.2, reason="rate at or below the threshold", source=
                "starting geometry (no solve)", dip_dt_A_per_s=0.4 * RA.I_IND, i_ind_A=2.0 * RA.I_IND)
    fr = SimpleNamespace(record=dict(ramp=ramp, center=dict(res=SimpleNamespace(assembly=RA._asm()))))
    rec = SE._first_slice_ramp_record(FIT.FitSettings(ramp_measure=RA._meas(0.4)), fr)
    assert rec["rule"] == SE.RAMP_FIRST_SLICE_START_RULE
    assert rec["at_start"]["choice"] == "off" and rec["at_start"]["made_on"] == "starting geometry (no solve)"
    assert rec["after_fit"]["choice"] == "held" and rec["after_fit"]["s_meas"] == pytest.approx(0.4, rel=1e-12)
    assert rec["classification_differs"] is True
