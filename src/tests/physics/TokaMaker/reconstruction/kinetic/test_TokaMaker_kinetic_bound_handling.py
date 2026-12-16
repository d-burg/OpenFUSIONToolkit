#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""``FitSettings.bound_handling`` (module docstring of ``kinetic.fit``, "Bound handling"): the gradient-sign pinned
set, the projected LM step, the stopping tests with both verdicts, the final step, the shrunk column retry and the
bounds record, on numpy problems and on the mocked linear forward model of ``test_TokaMaker_kinetic_fit_unit``."""
import numpy as np
import pytest

import test_TokaMaker_kinetic_fit_unit as U
from test_TokaMaker_kinetic_fit_unit import _scalar_spec  # noqa: F401  (autouse: the mocked scalar's specification)
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT


def test_setting_values_and_default_record():
    assert FIT.FitSettings().bound_handling == "none"
    assert "bound_handling" not in FIT.FitSettings().as_dict()
    assert FIT.FitSettings(bound_handling="active_set").as_dict()["bound_handling"] == "active_set"
    with pytest.raises(ValueError):
        FIT.FitSettings(bound_handling="clip")


def test_pinned_set_by_the_gradient_sign_with_exact_comparisons():
    lo, hi = np.array([0.0, 0.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0, 1.0])
    th = np.array([0.0, 0.0, 1.0, 0.5])
    g = np.array([0.3, -0.3, -0.2, 5.0])
    assert FIT.kkt_pinned(th, g, lo, hi).tolist() == [True, False, True, False]
    # g == 0 on a bound is not pinned (zero multiplier); a value just inside a bound is not on it
    assert not FIT.kkt_pinned(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0]))[0]
    assert not FIT.kkt_pinned(np.array([1e-300]), np.array([1.0]), np.array([0.0]), np.array([1.0]))[0]


def test_lm_step_without_a_held_component_is_the_default_step_bit_for_bit():
    rng = np.random.default_rng(3)
    for _ in range(200):
        M = rng.normal(size=(6, 3))
        A = M.T @ M
        g = rng.normal(size=3)
        cap = np.abs(rng.normal(size=3)) + 0.01
        for lam in (0.0, 1e-2, 1.0):
            d0, c0 = FIT.lm_step(A, g, lam, cap)
            d1, c1 = FIT.lm_step(A, g, lam, cap, np.zeros(3, bool))
            d2, c2, held, byg = FIT.active_set_step(A, g, lam, cap, np.zeros(3), -np.ones(3) * 10, np.ones(3) * 10)
            assert np.array_equal(d0, d1) and np.array_equal(d0, d2) and c0 == c1 == c2
            assert not held.any() and not byg.any()


def test_held_component_is_zero_and_the_rest_solved_on_the_free_rows():
    A = np.array([[2.0, 0.5], [0.5, 1.0]])
    g = np.array([1.0, -0.4])
    d, capped = FIT.lm_step(A, g, 0.0, np.array([10.0, 10.0]), np.array([True, False]))
    assert d[0] == 0.0 and d[1] == pytest.approx(0.4) and not capped


def test_inward_gradient_with_outward_coupled_component_is_held():
    """Audit open item: parameter 0 on its lower bound, gradient inward, but the coupled Newton step points out."""
    A = np.array([[1.0, 0.9], [0.9, 1.0]])
    g = np.array([-0.1, -1.0])
    lo, hi = np.array([0.0, -5.0]), np.array([5.0, 5.0])
    th = np.array([0.0, 0.0])
    d_full = -np.linalg.solve(A, g)
    assert d_full[0] < 0.0                                  # the unprojected step would leave the box
    d, capped, held, byg = FIT.active_set_step(A, g, 0.0, np.array([10.0, 10.0]), th, lo, hi)
    assert not byg[0] and held[0]                           # not pinned by the gradient, held by the coupling
    assert d[0] == 0.0 and d[1] == pytest.approx(1.0)


def test_stopping_tests_record_both_verdicts_and_can_differ():
    """The audit's example: the full test holds (a), the free-set test does not; and the reverse."""
    st = FIT.FitSettings()
    A = np.array([[1.0, 0.99], [0.99, 1.0]])
    g = np.array([0.5, 0.495])
    full = FIT.stopping_tests(A, g, st, 0.0, [])
    assert full["converged"] and full["test"] == "a" and "verdicts" not in full
    pin = np.array([True, False])
    r = FIT.stopping_tests(A, g, st, 0.0, [], pinned=pin, decide="free_set")
    assert not r["converged"]
    assert r["verdicts"]["full"]["converged"] and r["verdicts"]["full"]["test"] == "a"
    assert not r["verdicts"]["free_set"]["converged"] and r["verdicts"]["decided_by"] == "free_set"
    assert r["verdicts"]["pinned"] == [0]
    assert r["gn_step_sigma"][0] == 0.0 and r["newton_decrement"] == pytest.approx(0.495 ** 2)
    rf = FIT.stopping_tests(A, g, st, 0.0, [], pinned=pin, decide="full")
    assert rf["converged"] and rf["test"] == "a" and not rf["verdicts"]["free_set"]["converged"]
    # every parameter pinned: test (a) on the free set holds; the full test does not
    A2, g2 = np.eye(2), np.array([3.0, 2.0])
    r2 = FIT.stopping_tests(A2, g2, st, 0.0, [], pinned=np.array([True, True]), decide="free_set")
    assert r2["converged"] and r2["test"] == "a" and not r2["verdicts"]["full"]["converged"]
    # nothing pinned: both verdicts equal the default test
    r3 = FIT.stopping_tests(A, g, st, 0.0, [], pinned=np.zeros(2, bool), decide="free_set")
    assert r3["converged"] == full["converged"] and r3["gn_step_sigma"] == full["gn_step_sigma"]


def _bounded(lo_shift):
    th, _ = U._expected(FIT.PARAMETERS["s_bs"]["prior"][1])
    lo = th[0] + lo_shift
    return lo, (lo, float(FIT.PARAMETERS["s_bs"]["bounds"][1]))


def test_fit_pinned_at_a_bound_converges_on_the_free_set_with_records(monkeypatch):
    """The MAP point lies below the lower bound of s_bs: with active_set the fit converges with s_bs pinned there,
    both verdicts recorded, the pinned sigma NaN and the parameter not counted."""
    lo, bnd = _bounded(0.5)
    kin, src = U._kin()
    fm = U.FakeFM()
    U._install(monkeypatch, fm)
    out = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0),
                          U._fs(free=U.SAW_FREE, bounds=dict(s_bs=bnd), bound_handling="active_set"),
                          params0=dict(s_bs=lo + 0.3))
    assert out.status in FIT.CONVERGED_STATUSES, out.status
    assert out.theta[0] == lo
    b = out.record["bounds"]
    assert b["parameters"]["s_bs"]["at_bound"] == "lower" and b["pinned"] == ["s_bs"]
    assert np.isnan(out.sigma[0]) and np.all(np.isfinite(out.sigma[1:]))
    assert np.all(np.isnan(out.covariance[0])) and b["n_params_pinned"] == 1
    assert out.chi2["n_params"] == len(out.free) - 1
    v = out.record["stopping_summary"]["verdicts"]
    assert v["decided_by"] == "free_set" and v["free_set"]["converged"] and not v["full"]["converged"]


def test_default_fit_at_a_bound_keeps_its_decision_and_records_the_free_set_verdict(monkeypatch):
    lo, bnd = _bounded(0.5)
    kin, src = U._kin()
    fm = U.FakeFM()
    U._install(monkeypatch, fm)
    out = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0), U._fs(free=U.SAW_FREE, bounds=dict(s_bs=bnd)),
                          params0=dict(s_bs=lo + 0.3))
    assert out.theta[0] == lo
    assert out.status not in FIT.CONVERGED_STATUSES       # the default tests do not hold at the bound
    st = [e["stopping_tests"] for e in out.record["iterations"] if e.get("stopping_tests")]
    assert st and all(s["verdicts"]["decided_by"] == "full" for s in st if "verdicts" in s)
    assert any("verdicts" in s for s in st)
    b = out.record["bounds"]
    assert b["handling"] == "none" and b["parameters"]["s_bs"]["at_bound"] == "lower"
    assert np.isfinite(out.sigma[0]) and "n_params_pinned" not in out.chi2


def test_interior_fit_is_the_default_fit(monkeypatch):
    kin, src = U._kin()
    res = []
    for bh in ("none", "active_set"):
        fm = U.FakeFM()
        U._install(monkeypatch, fm)
        res.append(FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0),
                                   U._fs(free=U.SAW_FREE, bound_handling=bh), params0=dict(s_bs=0.5)))
    assert res[0].status == res[1].status
    assert np.array_equal(res[0].theta, res[1].theta) and np.array_equal(res[0].sigma, res[1].sigma)
    assert res[0].record["n_solves"] == res[1].record["n_solves"]
    assert "bounds" not in res[0].record


def test_shrunk_column_retry_records_each_step(monkeypatch):
    """The first column solve of s_bs on its upper bound fails (the opposite step leaves the bounds is impossible
    here, so the bound is set one step above the start): the 0.5 step is tried and kept, recorded with its own step."""
    kin, src = U._kin()
    st0 = FIT.PARAMETERS["s_bs"]["step0"]
    start = 0.5
    fm = U.FakeFM()
    U._install(monkeypatch, fm)
    real = FIT._consistent
    seen = []

    def consistent(fm_, kin_, src_, params, cfg, start_, label, initial_profiles=None, **kw):
        seen.append(label)
        if label.endswith(":col0") and len([s for s in seen if s.endswith(":col0")]) == 1:
            fm_.n_solves += 1
            return CM.ConsistentResult(False, "solve_failed", 1, None, None, U.SimpleNamespace(stats={}),
                                       {"passes": [], "reason": "injected"}, 0.01)
        return real(fm_, kin_, src_, params, cfg, start_, label, initial_profiles)

    monkeypatch.setattr(FIT, "_consistent", consistent)
    lo = start - 0.5 * st0          # the backward step leaves the bounds; the forward one is inside
    out = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0),
                          U._fs(free=U.SAW_FREE, bounds=dict(s_bs=(lo, 50.0)), bound_handling="active_set",
                                jacobian_steps="consistent", max_iter=1),
                          params0=dict(s_bs=start))
    col = out.record["iterations"][0]["jacobian"]["columns"][0]
    a = col["attempts"]
    assert a[0]["retried_shrunk"] and a[0]["h"] == pytest.approx(st0) and a[0]["status"] == "solve_failed"
    assert a[1]["h"] == pytest.approx(0.5 * st0) and a[1]["shrunk"]
    assert col["final_h"] == pytest.approx(0.5 * st0)
    # the default fit has no such retry: the column fails
    fm = U.FakeFM()
    U._install(monkeypatch, fm)
    seen.clear()
    monkeypatch.setattr(FIT, "_consistent", consistent)
    out = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0),
                          U._fs(free=U.SAW_FREE, bounds=dict(s_bs=(lo, 50.0)), jacobian_steps="consistent",
                                max_iter=1),
                          params0=dict(s_bs=start))
    assert out.status == "jacobian_failed"
