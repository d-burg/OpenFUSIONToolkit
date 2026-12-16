#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the OPTIONAL gate of the q floor on the corrected state
(``CurrentModelSettings.floor_gate`` "model" (default) / "corrected"; ``current_model`` module docstring and ``fit``
"Floor gate").

Assembly level (synthetic geometry of ``test_TokaMaker_kinetic_q_floor_continuous.py``): "model" is the default bit for
bit; "corrected" leaves an open gate bit for bit and, where the unfloored corrected state has q >= q_floor, gives the
steady state of all sources at the plain resistivity (the state of ``core_relaxation="none"``, bit for bit); a held
branch overrides the assembly's own decision.  Fit level (the mocked linear model of
``test_TokaMaker_kinetic_fit_unit.py``): the branch is held between centers (every change in call order is at a re-solve
of a center), the change is recorded, a failed re-solve keeps the branch, and "model" opens no hold.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_fit_unit as U
from test_TokaMaker_kinetic_fit_unit import _scalar_spec  # noqa: F401  (autouse: the mocked scalar's specification)
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
from test_TokaMaker_kinetic_q_floor_continuous import GEO, IP_MET, LR

#: On the fixture at IP_MET the plain model state has q0 ~0.8 (the floor acts); a_corr_0 = -0.05 lifts the unfloored
#: corrected state's q_min to ~1.15 (gate closes); +0.05 lowers it (gate stays open).
CLOSES = dict(a_corr=(-0.05, 0.0, 0.0))
STAYS_OPEN = dict(a_corr=(0.05, 0.0, 0.0))
KEYS = ("jphi", "jphi_cmp", "jdotb", "p")


def _asm(params, **kw):
    lag, kin, src = LR._fixture_inputs()
    return CM.assemble(lag, kin, src, params, CM.CurrentModelSettings(r0=GEO.R0, **kw), IP_MET)


def _same(a, b):
    for k in KEYS:
        assert np.array_equal(a[k], b[k]), k
    assert np.array_equal(a["q_model"]["q"], b["q_model"]["q"])
    assert a["currents_A"] == b["currents_A"]


def test_settings():
    assert CM.CurrentModelSettings().floor_gate == "model"
    assert "floor_gate" not in CM.CurrentModelSettings().as_dict()
    assert CM.CurrentModelSettings(floor_gate="corrected").as_dict()["floor_gate"] == "corrected"
    with pytest.raises(ValueError):
        CM.CurrentModelSettings(floor_gate="lagged")
    with pytest.raises(ValueError):
        CM.CurrentModelSettings(floor_gate="corrected", core_relaxation="none")
    assert CM.FLOOR_GATES == ("model", "corrected") and CM.current_gate_hold() is None
    with pytest.raises(ValueError):
        CM.open_gate_hold("half")


@pytest.mark.parametrize("params", [{}, CLOSES, STAYS_OPEN])
def test_model_gate_is_the_default_bit_for_bit(params):
    a, b = _asm(params), _asm(params, floor_gate="model")
    _same(a, b)
    assert "floor_gate" not in b["core"]
    h, tok = CM.open_gate_hold("closed")          # a hold is never read under "model"
    try:
        _same(a, _asm(params, floor_gate="model"))
    finally:
        CM.close_gate_hold(tok)


@pytest.mark.parametrize("params", [{}, STAYS_OPEN])
def test_open_gate_is_the_model_rule_bit_for_bit(params):
    a, b = _asm(params), _asm(params, floor_gate="corrected")
    _same(a, b)
    g = b["core"]["floor_gate"]
    assert g["decided_here"] == g["used"] == "open" and g["held"] is None and not g["closed_the_floor"]
    assert g["model_rule_acted"] and b["core"]["acted"]
    assert g["q_min_unfloored_corrected"] < b["core"]["q_floor"]


@pytest.mark.parametrize("mixing", ["none", "tapered"])
def test_closed_gate_is_the_unfloored_corrected_state(mixing):
    b = _asm(CLOSES, floor_gate="corrected", floor_mixing=mixing)
    plain = _asm(CLOSES, core_relaxation="none")
    _same(b, plain)
    core = b["core"]
    g = core["floor_gate"]
    assert g["decided_here"] == g["used"] == "closed" and g["closed_the_floor"] and g["model_rule_acted"]
    assert not core["acted"] and core["rho_floor"] is None and "corrected_state" not in core
    assert g["model_rule_floor"]["rho_floor"] is not None and g["model_rule_floor"]["floor_branch"] == "axis"
    assert g["q_min_unfloored_corrected"] >= core["q_floor"]
    assert core["q_min_model"] == pytest.approx(g["q_min_unfloored_corrected"], rel=1e-12)
    assert "floor_mixing" not in b["currents_A"]
    # the default (gate "model") floors the same parameters: a different state
    assert not np.array_equal(_asm(CLOSES)["jphi"], b["jphi"])


def test_a_held_branch_overrides_the_assemblys_own_decision():
    h, tok = CM.open_gate_hold("open")
    try:
        b = _asm(CLOSES, floor_gate="corrected")
        _same(_asm(CLOSES), b)
        g = b["core"]["floor_gate"]
        assert g["held"] == g["used"] == "open" and g["decided_here"] == "closed" and not g["closed_the_floor"]
        h["branch"] = "closed"
        b = _asm({}, floor_gate="corrected")
        _same(_asm({}, core_relaxation="none"), b)
        g = b["core"]["floor_gate"]
        assert g["held"] == g["used"] == "closed" and g["decided_here"] == "open" and g["closed_the_floor"]
    finally:
        CM.close_gate_hold(tok)
    assert CM.current_gate_hold() is None


def test_branch_log_carries_the_gate():
    log, tok = CM.open_branch_log()
    try:
        _asm(CLOSES, floor_gate="corrected")
        _asm(STAYS_OPEN, floor_gate="corrected")
        _asm(CLOSES)
    finally:
        CM.close_branch_log(tok)
    assert [e.get("gate_used") for e in log] == ["closed", "open", None]
    r = CM.branch_flip_record(log)
    assert r["gate_assemblies_per_branch"] == {"closed": 1, "open": 1} and r["gate_n_changes_in_call_order"] == 1
    assert "gate_assemblies_per_branch" not in CM.branch_flip_record(log[2:])


# ------------------------------------------------------------------ fit level (mocked linear model)
THR = 1.2                       # the mocked unfloored corrected q_min is 1 + (s_bs - THR): the gate closes at THR
D_CLOSED = np.array([0.01, 0.02, -0.01, 0.015])     # data-row change under the closed branch (another objective)


def _install_gate(monkeypatch, fm, fail_resolve=False):
    calls = []

    def consistent(fm_, kin, src, params, cfg, start, label, initial_profiles=None):
        fm_.n_solves += 3
        h = CM.current_gate_hold()
        br = None if h is None else h["branch"]
        ok = not (fail_resolve and ":gate_resolve" in label)
        calls.append((label, br))
        if ok:
            fm_.theta_state = params["s_bs"]
            fm_.branch = br
        core = dict(floor_gate=dict(used=br, q_min_unfloored_corrected=1.0 + params["s_bs"] - THR))
        solve = SimpleNamespace(stats={"q_0": 1.0}, status="converged" if ok else "failed",
                                record={"policy": {"verification": {"verdict": "PASS"}}})
        return CM.ConsistentResult(ok, "consistent" if ok else "solve_failed", 3,
                                   {"fractions": {}, "core": core} if ok else None, {"lag": True}, solve,
                                   {"passes": [], "reason": None if ok else "injected"}, 0.01)

    def residual_vector(fm_, ms, groups, settings, roles):
        r = U.A[:, 0] * (fm_.theta_state - U.TRUE) + U.B + (D_CLOSED if fm_.branch == "closed" else 0.0)
        return r, [("flux_loop", s) for s in "abcd"], SimpleNamespace(model={}, excluded={}, notes=[])

    U._install(monkeypatch, fm)
    monkeypatch.setattr(FIT, "_consistent", consistent)
    monkeypatch.setattr(FIT, "residual_vector", residual_vector)
    return calls


def _fit(monkeypatch, gate, **kw):
    fm = U.FakeFM()
    fm.branch = None
    calls = _install_gate(monkeypatch, fm, **kw)
    kin, src = U._kin()
    out = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0, floor_gate=gate), U._fs(free=U.SAW_FREE),
                          params0=dict(s_bs=0.5))
    return out, calls


def test_fit_holds_the_branch_between_centers_and_resolves_a_changed_center(monkeypatch):
    out, calls = _fit(monkeypatch, "corrected")
    assert out.status in FIT.CONVERGED_STATUSES, out.status
    g = out.record["floor_gate"]
    assert g["start_branch"] == "open" and g["final_branch"] == "closed" and g["n_branch_changes"] == 1
    ch = [c for c in g["centers"] if c["changed"]]
    assert len(ch) == 1 and ch[0]["held"] == "open" and ch[0]["decided"] == "closed"
    assert ch[0]["q_min_unfloored_corrected"] >= 1.0 and ch[0]["chi2_objective_after"] != ch[0]["chi2_objective"]
    # held: in call order the branch changes only at the re-solve of a center, never inside a Jacobian or a trial
    brs = [b for _, b in calls]
    assert None not in brs
    changes = [i for i in range(1, len(calls)) if brs[i] != brs[i - 1]]
    assert len(changes) == 1 and ":gate_resolve" in calls[changes[0]][0]
    assert sum(":gate_resolve" in lab for lab, _ in calls) == 1
    # the fit's MAP point is the one of the closed branch's objective (its linear model with the offset D_CLOSED)
    assert out.theta[0] > THR


def test_failed_resolve_keeps_the_branch_and_the_center(monkeypatch):
    out, calls = _fit(monkeypatch, "corrected", fail_resolve=True)
    g = out.record["floor_gate"]
    assert g["n_branch_changes"] == 0 and g["n_resolve_failed"] >= 1 and g["final_branch"] == "open"
    assert {b for lab, b in calls if ":gate_resolve" not in lab} == {"open"}
    assert all(c.get("resolve_failed") for c in g["centers"] if c["decided"] != c["held"])


def test_model_gate_opens_no_hold_and_fits_as_the_default(monkeypatch):
    out_m, calls_m = _fit(monkeypatch, "model")
    assert {b for _, b in calls_m} == {None} and "floor_gate" not in out_m.record
    fm = U.FakeFM()
    fm.branch = None
    calls = _install_gate(monkeypatch, fm)
    kin, src = U._kin()
    out_d = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0), U._fs(free=U.SAW_FREE),
                            params0=dict(s_bs=0.5))
    np.testing.assert_array_equal(out_m.theta, out_d.theta)
    np.testing.assert_array_equal(out_m.covariance, out_d.covariance)
    np.testing.assert_equal(out_m.chi2, out_d.chi2)
    assert out_m.status == out_d.status and out_m.record["n_solves"] == out_d.record["n_solves"]
    assert [lab for lab, _ in calls] == [lab for lab, _ in calls_m]
