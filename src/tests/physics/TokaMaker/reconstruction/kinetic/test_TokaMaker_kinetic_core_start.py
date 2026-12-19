#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""The staged start of a fit with the core term free (``FitSettings.core_start``, ``fit.CORE_START_RULE``): the
setting and its refusals, the core-mode option, the two stages on the mocked linear forward model of
``test_TokaMaker_kinetic_fit_unit``, and the moving anchor target continued from the base stage (scripted fits)."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

import test_TokaMaker_kinetic_fit_unit as U
from test_TokaMaker_kinetic_fit_unit import _scalar_spec  # noqa: F401  (autouse: the mocked scalar's specification)
from test_TokaMaker_kinetic_anchor_follow_after import ScriptFM
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT

FREE_CORE = ("a_corr", "s_press", "a_core")


def test_core_start_setting_values_and_refusals():
    assert FIT.FitSettings().core_start == "cold" and "core_start" not in FIT.FitSettings().as_dict()
    st = FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided", core_start="staged")
    assert st.as_dict()["core_start"] == "staged"
    assert "core_start" not in FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided").as_dict()
    with pytest.raises(ValueError, match="core_start"):
        FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided", core_start="warm")
    with pytest.raises(ValueError, match="needs a_core"):
        FIT.FitSettings(core_start="staged")


def test_core_mode_start_option():
    # not part of a variant: the resolved options (and the record) carry no "start" unless it is given
    assert "start" not in FIT.core_mode_options("clean")
    fs, _ = FIT.core_mode_settings(variant="clean")
    assert fs.core_start == "cold"
    fs, ms = FIT.core_mode_settings(variant="clean", start="staged", mixing="tapered")
    assert fs.core_start == "staged" and "a_core" in fs.free and ms.floor_mixing == "tapered"
    assert FIT.core_mode_options("clean", start="staged")["start"] == "staged"
    with pytest.raises(ValueError, match="start"):
        FIT.core_mode_options("clean", start="warm")
    fs, _ = FIT.core_mode_settings()                        # core_mode=True: unchanged
    assert fs.core_start == "cold"


def _fit(monkeypatch, start):
    kin, src = U._kin()
    fm = U.FakeFM()
    U._install(monkeypatch, fm)
    st = U._fs(free=U.SAW_FREE + ("a_core",), core_bounds="two_sided", core_start=start)
    return FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0), st, params0=dict(s_bs=0.5)), fm


def test_staged_fit_records_both_stages_and_ends_where_the_cold_fit_does(monkeypatch):
    cold, _ = _fit(monkeypatch, "cold")
    staged, fm = _fit(monkeypatch, "staged")
    assert "core_start" not in cold.record
    cs = staged.record["core_start"]
    assert cs["start"] == "staged" and cs["rule"] == FIT.CORE_START_RULE and cs["from_base_center"] is True
    assert "a_core" not in cs["base"]["free"] and "a_core" in staged.free
    assert cs["base"]["status"] in FIT.CONVERGED_STATUSES and cs["final"]["status"] == staged.status
    assert cs["base"]["n_solves"] + cs["final"]["n_solves"] == cs["n_solves_total"] == fm.n_solves
    assert cs["final"]["objective"] <= cs["base"]["objective"] + 1e-12
    assert cs["carried"] is None                          # no moving anchor target in these settings
    assert staged.record["settings"]["core_start"] == "staged"
    # the data do not see a_core in the mocked model: both starts end at the same point
    for n in staged.free:
        i, j = list(staged.free).index(n), list(cold.free).index(n)
        assert staged.theta[i] == pytest.approx(cold.theta[j], rel=1e-6, abs=1e-9)


def _script(monkeypatch, script):
    calls = []

    def one_fit(fm, kin, src, cfg, settings=None, params0=None, start=None, initial_profiles=None, label="fit",
                speed=None, start_box_out=None, defer_box=None, record_settings=None, jacobian_box=None):
        status, c = script[len(calls)]
        calls.append(dict(label=label, free=tuple(settings.free), target=fm.target, start=start,
                          params0=None if params0 is None else dict(params0)))
        fm.n_solves += 10
        res = SimpleNamespace(status=status, chi2=dict(data=float(c), objective=float(c)), params={},
                              free=tuple(settings.free), record=dict(label=label, center=dict(snap=dict(n=len(calls)))))
        if defer_box is not None and status in FIT.CONVERGED_STATUSES:
            defer_box["complete"] = lambda: res
        return res

    monkeypatch.setattr(FIT, "_reconstruct_checked", one_fit)
    monkeypatch.setattr(FIT, "_fit_summary", lambda fm, fr: {})
    monkeypatch.setattr(FIT, "_move_diagnostics", lambda *a: {})
    return calls


def test_moves_continue_from_the_base_stage_under_one_cap(monkeypatch):
    # base stage: first fit and two kept moves; core stage: its first fit at the base stage's target, then one move
    # (the cap of 3 counts the base stage's two kept moves)
    script = [("converged", 50.0), ("converged", 45.0), ("converged", 44.0), ("converged", 47.0),
              ("converged", 43.0), ("converged", 42.0)]
    calls = _script(monkeypatch, script)
    fm = ScriptFM()
    fm.snapshot = lambda: dict(target=fm.target, after_restore=True)
    st = FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided", core_start="staged",
                         anchor_keep_rule="any_decrease", anchor_follow_max_steps=3)
    fr = FIT._reconstruct_entry(fm, None, None, None, st, {}, None, None, "t", None)
    base_calls, core_calls = calls[:4], calls[4:]
    assert all("a_core" not in c["free"] for c in base_calls) and all("a_core" in c["free"] for c in core_calls)
    assert [c["label"] for c in calls] == ["t:base", "t:base:anchor1", "t:base:anchor2", "t:base:anchor3", "t",
                                           "t:anchor1"]
    assert core_calls[0]["target"] == 2 and core_calls[0]["start"]["after_restore"] is True
    af = fr.record["anchor_follow"]
    assert af["carried"]["moves_kept"] == 2 and af["n_moves_kept"] == 1 and "the cap of 3" in af["stop"]
    cs = fr.record["core_start"]
    assert cs["base"]["moves_kept"] == 2 and cs["base"]["objective"] == 44.0 and cs["final"]["objective"] == 42.0
    assert cs["n_solves_total"] == 60 and cs["base"]["n_solves"] == 40


def test_carried_dof_are_charged_in_the_returned_fit():
    fr = SimpleNamespace(chi2=dict(dof=100.0, data=50.0), record={})
    steps = [dict(step=0), dict(step=1, kept=True, k_eff=2.0), dict(step=2, kept=False, k_eff=5.0)]
    sig = {}
    FIT._anchor_dof_and_note(fr, steps, sig, 1.5)
    assert fr.chi2["dof_anchor_boundary"] == 3.5 and fr.chi2["dof"] == 96.5 and sig["dof_charged"] == 3.5
    fr = SimpleNamespace(chi2=dict(dof=100.0, data=50.0), record={})
    FIT._anchor_dof_and_note(fr, steps, {})                  # the default: as before
    assert fr.chi2["dof"] == 98.0


def test_significance_state_is_carried(monkeypatch):
    calls = _script(monkeypatch, [("converged", 50.0)])
    monkeypatch.setattr(FIT, "_target_record", lambda fm: {})
    monkeypatch.setattr(FIT, "_boundary_brief", lambda fr: None)
    fm = ScriptFM()
    st = FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided", anchor_follow_max_steps=2)
    base = replace(st, anchor_follow=False, anchor_follow_defer_final_jacobian=False)
    carry = dict(moves_kept=2, t_iso=3.0, r=0.25, dof_charged=1.25)
    fr = FIT._follow_anchor(fm, None, None, None, base, st, {}, None, None, "t", None, carry=carry)
    sg = fr.record["anchor_follow"]["significance"]
    assert sg["t_iso"] == 3.0 and sg["r"] == 0.25 and sg["dof_charged"] == 1.25 and len(calls) == 1
    assert fr.record["anchor_follow"]["n_moves_kept"] == 0 and "the cap of 2" in fr.record["anchor_follow"]["stop"]


def test_staged_start_stages_a_eta(monkeypatch):
    # the same rule with the core conductivity correction as the staged term: the base stage holds a_eta, the second
    # stage frees it; the record names the staged term (a_core-staged records are unchanged)
    st = FIT.FitSettings(free=("a_corr", "s_press", "a_eta"), core_start="staged")
    assert st.as_dict()["core_start"] == "staged"
    calls = _script(monkeypatch, [("converged", 50.0), ("converged", 40.0)])
    fm = ScriptFM()
    fm.snapshot = lambda: dict(target=fm.target, after_restore=True)
    fr = FIT._reconstruct_entry(fm, None, None, None, replace(st, anchor_follow=False), {}, None, None, "t", None)
    assert [c["label"] for c in calls] == ["t:base", "t"]
    assert "a_eta" not in calls[0]["free"] and "a_eta" in calls[1]["free"]
    assert calls[0]["free"] == ("a_corr", "s_press")
    cs = fr.record["core_start"]
    assert cs["staged_term"] == ["a_eta"] and cs["rule"] == FIT.core_start_rule("a_eta")
    assert cs["base"]["objective"] == 50.0 and cs["final"]["objective"] == 40.0


def test_staged_record_with_a_core_has_no_staged_term_key(monkeypatch):
    _script(monkeypatch, [("converged", 50.0), ("converged", 40.0)])
    fm = ScriptFM()
    fm.snapshot = lambda: dict(target=fm.target, after_restore=True)
    st = FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided", core_start="staged", anchor_follow=False)
    fr = FIT._reconstruct_entry(fm, None, None, None, st, {}, None, None, "t", None)
    assert "staged_term" not in fr.record["core_start"]


@pytest.mark.parametrize("term, free", [("a_eta", ("a_corr", "s_press", "a_eta")), ("a_core", FREE_CORE)])
def test_staged_term_absent_in_the_base_stage_and_freed_from_0(monkeypatch, term, free):
    """A caller's start value of the staged term is not used: the base stage runs without the term, the second stage
    starts it at 0; the recorded rule names the staged term."""
    calls = _script(monkeypatch, [("converged", 50.0), ("converged", 40.0)])
    fm = ScriptFM()
    fm.snapshot = lambda: dict(target=fm.target, after_restore=True)
    st = FIT.FitSettings(free=free, core_bounds="two_sided", core_start="staged", anchor_follow=False)
    fr = FIT._reconstruct_entry(fm, None, None, None, st, {term: 0.3, "s_bs": 0.5}, None, None, "t", None)
    assert calls[0]["params0"] == {"s_bs": 0.5}
    assert calls[1]["params0"][term] == 0.0
    rule = fr.record["core_start"]["rule"]
    assert rule == FIT.core_start_rule(term) and f"{term} free from 0" in rule
    assert ("a_core" in rule) == (term == "a_core")
    assert FIT.core_start_rule("a_core") == FIT.CORE_START_RULE


# ---------------------------------------------------------------- core_start "staged_on_failure" (the retry)
def _fit_on(monkeypatch, start, **kw):
    """One fit on a fresh mocked linear forward model; returns (result, forward model, consistent-solve count)."""
    kin, src = U._kin()
    fm = U.FakeFM()
    calls = U._install(monkeypatch, fm)
    st = U._fs(free=U.SAW_FREE + ("a_core",), core_bounds="two_sided", core_start=start, **kw)
    out = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0), st, params0=dict(s_bs=0.5))
    return out, fm, calls["consistent"]


def _same_fit(a, b):
    assert a.status == b.status and a.params == b.params and a.free == b.free
    assert a.theta.tolist() == b.theta.tolist() and repr(a.sigma) == repr(b.sigma) and repr(a.chi2) == repr(b.chi2)
    for key in ("iterations", "stopping_summary", "final_stopping_tests", "final_jacobian", "n_solves"):
        assert repr(a.record.get(key)) == repr(b.record.get(key)), key


def test_staged_on_failure_setting():
    st = FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided", core_start="staged_on_failure")
    assert st.as_dict()["core_start"] == "staged_on_failure" and FIT.FitSettings().core_start == "cold"
    with pytest.raises(ValueError, match="needs a_core or a_eta"):
        FIT.FitSettings(core_start="staged_on_failure")


def test_staged_on_failure_converged_direct_fit_is_the_cold_fit(monkeypatch):
    """A converged direct fit is returned: the cold fit, number for number, and no second fit is made."""
    cold, fm_c, n_c = _fit_on(monkeypatch, "cold")
    on, fm_o, n_o = _fit_on(monkeypatch, "staged_on_failure")
    assert cold.status in FIT.CONVERGED_STATUSES
    _same_fit(on, cold)
    assert n_o == n_c and fm_o.n_solves == fm_c.n_solves
    assert "core_start" not in cold.record
    cs = on.record["core_start"]
    assert cs["start"] == "staged_on_failure" and cs["on_failure"]["rerun"] is False
    d = cs["on_failure"]["direct"]
    assert d["status"] == cold.status and d["objective"] == cold.chi2["objective"] and d["n_solves"] == fm_c.n_solves
    assert on.record["settings"]["core_start"] == "staged_on_failure"


def test_staged_on_failure_not_converged_returns_the_staged_fit(monkeypatch):
    """A direct fit that does not converge (here: max_iter) is followed by the staged start, from the same start; the
    returned fit is the staged fit called directly, number for number, whatever its status; the record states the
    direct fit."""
    cold, fm_c, _ = _fit_on(monkeypatch, "cold", max_iter=1)
    assert cold.status not in FIT.CONVERGED_STATUSES
    staged, fm_s, n_s = _fit_on(monkeypatch, "staged", max_iter=1)
    on, fm_o, n_o = _fit_on(monkeypatch, "staged_on_failure", max_iter=1)
    _same_fit(on, staged)
    assert fm_o.n_solves == fm_c.n_solves + fm_s.n_solves
    cs, cs_s = on.record["core_start"], staged.record["core_start"]
    assert {k: v for k, v in cs.items() if k not in ("on_failure", "wall_s_total", "base", "final")} == \
        {k: v for k, v in cs_s.items() if k not in ("wall_s_total", "base", "final")}
    for k in ("base", "final"):
        assert {a: b for a, b in cs[k].items() if a != "wall_s"} == {a: b for a, b in cs_s[k].items() if a != "wall_s"}
    of = cs["on_failure"]
    assert of["rerun"] is True and of["rule"] == FIT.CORE_START_ON_FAILURE_RULE
    assert of["direct"]["status"] == cold.status and of["direct"]["objective"] == cold.chi2["objective"]
    assert of["direct"]["n_solves"] == fm_c.n_solves and of["n_solves_total"] == fm_o.n_solves


#: The entries of the direct fit's record before its own result was added (status, objective, terms, solves).
DIRECT_BASE_KEYS = {"status", "objective", "data", "prior", "n_solves", "wall_s", "moves_kept"}


@pytest.mark.parametrize("max_iter", [None, 1])
def test_staged_on_failure_records_the_direct_fits_own_result(monkeypatch, max_iter):
    """The direct fit's free parameters, parameter vector, sigma, covariance (the single-slice layout), parameters and
    chi^2 terms are recorded next to the returned fit's, whether or not it was rerun; they are the cold fit's own, and
    the returned fit and the other entries of the record are unchanged."""
    kw = {} if max_iter is None else dict(max_iter=max_iter)
    cold, _, _ = _fit_on(monkeypatch, "cold", **kw)
    on, _, _ = _fit_on(monkeypatch, "staged_on_failure", **kw)
    d = on.record["core_start"]["on_failure"]["direct"]
    assert d["free"] == list(cold.free) and d["theta"] == cold.theta.tolist()
    assert repr(d["sigma"]) == repr(cold.sigma.tolist()) and repr(d["covariance"]) == repr(cold.covariance.tolist())
    assert repr(d["params"]) == repr(cold.params) and repr(d["chi2"]) == repr(cold.chi2)
    assert set(d) == DIRECT_BASE_KEYS | {"free", "theta", "sigma", "covariance", "params", "chi2", "q_axis_uncertainty"}
    assert repr(d["q_axis_uncertainty"]) == repr(cold.record.get("q_axis_uncertainty"))
    assert d["status"] == cold.status and d["objective"] == cold.chi2["objective"]
    assert d["data"] == cold.chi2.get("data") and d["prior"] == cold.chi2.get("prior")
    if max_iter is None:
        _same_fit(on, cold)
    else:
        staged, _, _ = _fit_on(monkeypatch, "staged", **kw)
        _same_fit(on, staged)
    # deep copies: no part of the direct fit's record is the returned fit's own object (without a rerun the returned
    # fit is the direct fit), so a later change of the result leaves the record as it was
    seen = repr(d)
    for k in ("params", "chi2"):
        for v in d[k].values():
            if isinstance(v, (dict, list)):
                assert all(v is not w for w in getattr(on, k).values())
    if d["q_axis_uncertainty"] is not None:
        assert d["q_axis_uncertainty"] is not on.record.get("q_axis_uncertainty")
    for v in on.chi2.values():
        if isinstance(v, dict):
            v["changed"] = True
        elif isinstance(v, list):
            v.append("changed")
    assert repr(d) == seen
