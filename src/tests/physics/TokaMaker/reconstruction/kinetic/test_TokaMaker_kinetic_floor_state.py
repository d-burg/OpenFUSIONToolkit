#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the OPTIONAL state the q floor acts on
(``CurrentModelSettings.floor_state``: ``"model"`` by default, ``"corrected"``).

The analytic separatrix-like geometry of ``test_TokaMaker_kinetic_current_model_corrections`` (no solver).  Checked:
the default and an explicit ``"model"`` are the same to the bit and leave the settings record unchanged; at zero
correction amplitudes ``"corrected"`` is the default state to the bit; with corrections the floor's branch and region
are decided on the steady state with every source and the solved state is that state floored (no superposed
response); nothing acts where that state's q is at or above the floor on axis (the state is then the plain corrected
steady state to the bit); with ``floor_fraction`` < 1 the region's edge is the q = floor radius of the solved state;
the state is continuous across the act / no-act boundary in a correction amplitude where q is monotone, and jumps
where the corrected state is reversed shear (the documented limitation); the fit's record of that boundary; with
complete mixing the corrections' current is mixed too and the enclosed non-inductive current is conserved; the ramp-up
term; refusals.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_current_model_corrections as T
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW

IP_LOW_Q = 2.2 * T.IP0        # the floor acts on this fixture (as in the corrections tests)
AMPS = (0.03, -0.02, 0.01)    # corrections of every dipole
Q_LAND = 1e-9                 # q at the region's edge: the edge is bisected to 1e-14 in rho


def _cfg(**kw):
    return CM.CurrentModelSettings(r0=T.GEO.R0, **kw)


def _asm(params, ip=IP_LOW_Q, **kw):
    lag, kin, src = T._fixture_inputs()
    return CM.assemble(lag, kin, src, params, _cfg(**kw), ip)


def _same(a, b):
    assert np.array_equal(a["state"].psi, b["state"].psi) and a["state"].psi_boundary == b["state"].psi_boundary
    assert np.array_equal(a["jphi"], b["jphi"]) and np.array_equal(a["q_model"]["q"], b["q_model"]["q"])


def test_default_and_explicit_model_are_the_same_to_the_bit():
    for params in ({}, dict(a_corr=AMPS)):
        a = _asm(params)
        b = _asm(params, floor_state="model")
        _same(a, b)
        assert a["core"] == b["core"] and "floor_state" not in b["core"]
    assert "floor_state" not in CM.CurrentModelSettings().as_dict()
    assert CM.CurrentModelSettings(floor_state="corrected").as_dict()["floor_state"] == "corrected"


@pytest.mark.parametrize("kw", [dict(), dict(floor_mixing="complete"), dict(floor_fraction=0.6)])
def test_zero_corrections_corrected_is_the_model_state_to_the_bit(kw):
    a = _asm({}, **kw)
    b = _asm({}, floor_state="corrected", **kw)
    _same(a, b)
    assert a["core"]["acted"] and b["core"]["acted"] and a["core"]["rho_floor"] == b["core"]["rho_floor"]
    assert b["core"]["floor_state"] == "corrected"


@pytest.mark.parametrize("kw", [dict(), dict(floor_mixing="complete"), dict(floor_fraction=0.6)])
def test_region_is_decided_on_the_corrected_state(kw):
    p = dict(a_corr=AMPS)
    plain = _asm(p, core_relaxation="none")
    b = _asm(p, floor_state="corrected", **kw)
    q_plain = np.asarray(plain["q_model"]["q"], float)
    # the branch decision uses the corrected, unfloored state's q
    assert b["core"]["q_axis_before"] == pytest.approx(float(q_plain[0]), rel=1e-12, abs=0)
    assert b["core"]["acted"]
    # the solved state is the floor's own state of the corrected solver (no superposed response)
    lag, kin, src = T._fixture_inputs()
    cfg = _cfg(floor_state="corrected", **kw)
    st, rec, _ = SAW.resistive_floor_steady(_corrected_solver(lag, p, cfg), CM.CurrentState.uniform_faces(cfg.n_cells),
                                            1.0, mixing=cfg.floor_mixing, fraction=cfg.floor_fraction)
    assert np.array_equal(st.psi, b["state"].psi) and rec["rho_floor"] == b["core"]["rho_floor_domain"]
    # and it differs from the default (model-state) assembly
    a = _asm(p, **kw)
    assert not np.array_equal(a["state"].psi, b["state"].psi)


def _corrected_solver(lag, p, cfg):
    shapes = CM.correction_shapes(lag, cfg, IP_LOW_Q)
    jni = lag["jbs"] + sum(a * g for a, g in zip(p["a_corr"], shapes))
    return CM.build_solver(lag, jni, IP_LOW_Q)


def _a0_for_axis_q_above_floor():
    """A core-dipole amplitude whose corrected, unfloored state has q >= 1 on axis (found on the fixture)."""
    for a0 in np.arange(-0.02, -0.40, -0.02):
        plain = _asm(dict(a_corr=(float(a0), 0.0, 0.0)), core_relaxation="none")
        q = np.asarray(plain["q_model"]["q"], float)
        if q[0] > 1.05 and np.min(q) >= 1.0:
            return float(a0)
    raise AssertionError("no amplitude found")


def test_nothing_acts_where_the_corrected_state_is_above_the_floor_on_axis():
    a0 = _a0_for_axis_q_above_floor()
    p = dict(a_corr=(a0, 0.0, 0.0))
    plain = _asm(p, core_relaxation="none")
    for kw in (dict(), dict(floor_mixing="complete"), dict(floor_fraction=0.6)):
        b = _asm(p, floor_state="corrected", **kw)
        assert not b["core"]["acted"] and b["core"]["floor_branch"] == "none"
        assert np.array_equal(b["state"].psi, plain["state"].psi)
        a = _asm(p, **kw)          # the default floor still acts (decided on the model state)
        assert a["core"]["acted"]


@pytest.mark.parametrize("f", (0.4, 0.6, 0.8))
def test_region_edge_is_the_q_floor_radius_of_the_solved_state(f):
    for amps in ((0.0, 0.0, 0.0), AMPS, (-0.02, 0.01, 0.0)):
        b = _asm(dict(a_corr=amps), floor_state="corrected", floor_fraction=f)
        c = b["core"]
        assert c["acted"]
        rho, q = np.asarray(b["q_diffusion"]["rho"], float), np.asarray(b["q_diffusion"]["q"], float)
        assert abs(float(np.interp(c["rho_floor_domain"], rho, q)) - 1.0) <= Q_LAND
        assert q[0] < 1.0
        ups = [x["rho"] for x in SAW.floor_crossings(rho, q, 1.0) if x["direction"] == "up"]
        assert abs(ups[-1] - c["rho_floor_domain"]) <= 1e-9


N_MONO = 32                   # cells: on this grid the fixture's q is monotone at the boundary below (finer grids
                              # resolve a near-axis dip of the fixture's current of about 1e-4 in q)
IP_MONO = 1.5 * T.IP0         # with this current the boundary is reached by raising the core dipole


def _bisect(ev, act, off):
    """The act / no-act boundary of ``ev`` (a parameter -> assembly) between ``act`` (acts) and ``off`` (does not)."""
    assert ev(act)["core"]["acted"] and not ev(off)["core"]["acted"]
    for _ in range(60):
        mid = 0.5 * (act + off)
        if ev(mid)["core"]["acted"]:
            act = mid
        else:
            off = mid
    return act, off


def _across(ev, act, off, steps=(1e-4, 1e-6, 1e-8)):
    """Both sides of the boundary at the given distances: (assembly acting, assembly not acting, relative psi jump)."""
    s = np.sign(act - off)
    out = []
    for d in steps:
        ba, bo = ev(act + s * d), ev(off - s * d)
        out.append((ba, bo, float(np.max(np.abs(ba["state"].psi - bo["state"].psi)) / np.ptp(bo["state"].psi))))
    return out


@pytest.mark.parametrize("kw", [dict(), dict(floor_mixing="complete"), dict(floor_fraction=0.6)])
def test_state_is_continuous_across_the_act_boundary_where_q_is_monotone(kw):
    # raising the core dipole lowers the corrected unfloored state's axis q through the floor with q monotone there:
    # the floor acts above the boundary amplitude, not below
    def ev(a0):
        return _asm(dict(a_corr=(a0, -0.02, 0.01)), ip=IP_MONO, floor_state="corrected", n_cells=N_MONO, **kw)
    act, off = _bisect(ev, 0.06, 0.0)
    plain = _asm(dict(a_corr=(off, -0.02, 0.01)), ip=IP_MONO, core_relaxation="none", n_cells=N_MONO)
    assert np.all(np.diff(np.asarray(plain["q_diffusion"]["q"], float)) > 0)       # the monotone case
    sides = _across(ev, act, off)
    radii = [float(ba["core"]["rho_floor_domain"]) for ba, _, _ in sides]
    jumps = [j for _, _, j in sides]
    for ba, bo, _ in sides:
        assert ba["core"]["acted"] and not bo["core"]["acted"] and bo["core"]["floor_branch"] == "none"
    # the region shrinks to the axis and the state's change vanishes with the step (no jump)
    assert radii[0] > radii[1] > radii[2] and radii[2] < 0.01
    assert jumps[0] > jumps[1] > jumps[2] and jumps[2] < 1e-7


def test_reversed_shear_corrected_state_is_left_alone_and_the_state_jumps():
    # the documented limitation: lowering the core dipole makes the corrected state reversed shear; where its axis q
    # reaches the floor an off-axis q is still below it, the floor switches off (branch "off_axis") and the state jumps
    def ev(a0):
        return _asm(dict(a_corr=(a0, 0.0, 0.0)), floor_state="corrected")
    act, off = _bisect(ev, 0.0, _a0_for_axis_q_above_floor())
    sides = _across(ev, act, off)
    for ba, bo, _ in sides:
        assert ba["core"]["acted"] and ba["core"]["floor_branch"] == "axis"
        assert not bo["core"]["acted"] and bo["core"]["floor_branch"] == "off_axis"
        assert np.min(np.asarray(bo["q_diffusion"]["q"], float)) < 1.0 <= float(bo["q_diffusion"]["q"][0])
    radii = [float(ba["core"]["rho_floor_domain"]) for ba, _, _ in sides]
    jumps = [j for _, _, j in sides]
    # the region does not shrink to the axis and the jump does not vanish with the step
    assert min(radii) > 0.1 and max(radii) - min(radii) < 0.01
    assert min(jumps) > 1e-3 and min(jumps) > 0.5 * max(jumps)


def test_record_of_the_act_boundary():
    def c(acted, state="corrected"):
        return dict(res=SimpleNamespace(assembly=dict(core=dict(acted=acted, floor_state=state))))
    box = dict(n=0, n_changed=0)
    FIT._note_accept(box, c(True), c(True))
    FIT._note_accept(box, c(True), c(False))
    FIT._note_accept(box, c(True, "x"), c(False, "x"))         # the default floor state: not counted
    assert box == dict(n=2, n_changed=1)
    jac = []
    log = [dict(branch="axis", acted=True), dict(branch="none", acted=False), dict(branch="axis", acted=True)]
    FIT._note_jacobian(jac, log, 0, c(True), "j")
    assert jac[0]["n_act_changed"] == 1 and jac[0]["mixed"]
    FIT._note_jacobian(jac, [dict(branch="axis")], 0, c(True, "model"), "k")
    assert "n_act_changed" not in jac[1]
    r = CM.floor_corrected_record(dict(acted=True, floor_branch="axis", rho_floor=0.3, rho_floor_domain=0.31), jac,
                                  box)
    assert (r["n_jacobians"], r["n_jacobians_act_changed"], r["n_jacobian_assemblies_act_changed"]) == (1, 1, 1)
    assert (r["acted"], r["rho_1"], r["n_accepted"], r["n_accepted_act_changed"]) == (True, 0.3, 2, 1)


def test_complete_mixing_mixes_the_corrections_and_conserves_the_enclosed_current():
    p = dict(a_corr=AMPS)
    b = _asm(p, floor_state="corrected", floor_mixing="complete")
    c = b["core"]
    pr = b["profiles_rho"]
    rho_dom = np.asarray(pr["rho"], float) / (c["rho_floor"] / c["rho_floor_domain"])
    jni = np.asarray(pr["jdotb"], float) - np.asarray(pr["jdotb_ohmic"], float)
    inside = rho_dom < c["rho_floor_domain"] - 0.02
    assert np.sum(inside) >= 5
    # bootstrap + corrections mixed together: the non-inductive current is one value inside the region
    np.testing.assert_allclose(jni[inside], jni[0], rtol=1e-10, atol=0)
    assert np.any(np.abs(np.asarray(pr["jdotb_correction"], float)[inside] - pr["jdotb_correction"][0]) > 0)
    # the mixing conserves the non-inductive current: its part of the current fractions is zero
    assert abs(b["currents_A"]["floor_mixing"]) <= 1e-9 * b["ip"]


def test_ramp_term_is_made_from_the_plain_model_state_and_floored_with_the_rest():
    b = _asm(dict(a_corr=AMPS, s_ramp=0.3), floor_state="corrected", floor_fraction=0.6)
    assert b["core"]["acted"] and "corrected" in b["ramp"]["frame"]
    assert b["core"]["floor_state"] == "corrected"
    a = _asm(dict(a_corr=AMPS, s_ramp=0.0), floor_state="corrected", floor_fraction=0.6)
    assert not np.array_equal(a["state"].psi, b["state"].psi)


def test_settings_refusals():
    with pytest.raises(ValueError, match="floor_state must be one of"):
        _cfg(floor_state="final")
    with pytest.raises(ValueError, match="core_relaxation 'q_floor'"):
        _cfg(floor_state="corrected", core_relaxation="none")
    with pytest.raises(ValueError, match="core_radius 'fixed' only"):
        _cfg(floor_state="corrected", core_radius="floor")
    cfg = _cfg(floor_state="corrected", floor_fraction=0.6)
    assert dataclasses.replace(cfg, floor_state="model").as_dict() == _cfg(floor_fraction=0.6).as_dict()
