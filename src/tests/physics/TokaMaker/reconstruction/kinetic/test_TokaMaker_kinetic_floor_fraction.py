#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the OPTIONAL partial flattening of the q floor (``sawtooth`` eq. F4;
``CurrentModelSettings.floor_fraction``, default 1).

Synthetic geometry of ``test_TokaMaker_kinetic_q_floor_continuous.py`` (no solver).  Checked: the fraction 1 is the
existing floor bit for bit (direct call and assembly); the cells' conductivity is the blend of eq. F4 (cut cell with
the weight ``f w``); the state is continuous in the fraction and in the region's edge; the enclosed non-inductive
current is conserved and nothing outside the region changes; the region's edge is the q = floor radius of the
resulting state to round-off; nothing acts where q >= floor on axis; refusals and settings.
"""
import numpy as np
import pytest

from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState
from test_TokaMaker_kinetic_q_floor_continuous import GEO, IP_LOW_Q, IP_MET, LR, _fq, _reversed_shear, _solver

FRACTIONS = (0.2, 0.5, 0.8)
RTOL = 1e-12          # sums of a few hundred terms of mixed sign: round-off
CUT_RTOL = 1e-14      # a cell's blended conductivity through the diffusion's 1/(1/sigma) round trip
Q_LAND = 1e-9         # q at the region's edge: the edge is bisected to 1e-14 in rho


def _rf():
    return CurrentState.uniform_faces(100)


def test_fraction_one_is_the_existing_floor_bit_for_bit():
    rf = _rf()
    for ip in (IP_MET, IP_LOW_Q):
        sol = _solver(ip)
        for kw in (dict(), dict(mixing="complete")):
            a = SAW.resistive_floor_steady(sol, rf, 1.0, **kw)
            b = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=1.0, **kw)
            assert np.array_equal(a[0].psi, b[0].psi) and a[0].psi_boundary == b[0].psi_boundary
            assert a[1] == b[1] and "floor_fraction" not in b[1]
    lag, kin, src = LR._fixture_inputs()
    a = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0), IP_MET)
    lag, kin, src = LR._fixture_inputs()
    b = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0, floor_fraction=1.0), IP_MET)
    assert np.array_equal(a["jphi"], b["jphi"]) and np.array_equal(a["state"].psi, b["state"].psi)
    assert a["core"]["rho_floor"] == b["core"]["rho_floor"] and "floor_fraction" not in b["core"]
    assert "floor_fraction" not in CM.CurrentModelSettings().as_dict()
    assert CM.CurrentModelSettings(floor_fraction=0.5).as_dict()["floor_fraction"] == 0.5


@pytest.mark.parametrize("f", FRACTIONS)
def test_cells_take_the_blended_conductivity(f):
    sol = _solver(IP_LOW_Q)
    rf = _rf()
    k = 30
    r = rf[k] + 0.3 * (rf[k + 1] - rf[k])            # cuts cell k, 30 % inside
    sig = SAW.ResistiveFloor(sol, 1.0, rho_inv=r, rho_faces=rf, fraction=f).with_solver().coefficients(0.0, rf).sigma_c
    sig0 = sol.coefficients(0.0, rf).sigma_c
    s_r = float(sol.sigma_fn(0.0, np.array([r]))[0])
    np.testing.assert_allclose(sig[:k], (1.0 - f) * sig0[:k] + f * s_r, rtol=CUT_RTOL, atol=0)
    w = (r - rf[k]) / (rf[k + 1] - rf[k])
    np.testing.assert_allclose(sig[k], f * w * s_r + (1.0 - f * w) * sig0[k], rtol=CUT_RTOL, atol=0)
    np.testing.assert_allclose(sig[k + 1:], sig0[k + 1:], rtol=CUT_RTOL, atol=0)


def test_state_is_continuous_in_the_fraction_and_in_the_edge():
    sol = _solver(IP_LOW_Q)
    rf = _rf()
    k, d = 30, 1e-9

    def psi(r, f):
        return SAW.ResistiveFloor(sol, 1.0, rho_inv=r, rho_faces=rf, fraction=f).with_solver().steady_state(rf).psi

    for f in FRACTIONS:
        lo, hi = psi(rf[k] - d, f), psi(rf[k] + d, f)
        assert np.max(np.abs(hi - lo)) <= 1e-6 * np.ptp(lo)
        lo, hi = psi(0.31234, f - d), psi(0.31234, f + d)
        assert np.max(np.abs(hi - lo)) <= 1e-6 * np.ptp(lo)
    # toward 1 the weights become the complete mixing's with the floor of eq. F1 (fixed region)
    full = SAW.ResistiveFloor(sol, 1.0, rho_inv=0.31234, rho_faces=rf, mixing="complete").with_solver().steady_state(rf)
    assert np.max(np.abs(psi(0.31234, 1.0 - d) - full.psi)) <= 1e-6 * np.ptp(full.psi)
    # the fixed-point edge and the state move continuously with the fraction
    for f in FRACTIONS:
        a = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=f)
        b = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=f + 1e-7)
        assert abs(a[1]["rho_floor"] - b[1]["rho_floor"]) < 1e-4
        assert np.max(np.abs(a[0].psi - b[0].psi)) <= 1e-4 * np.ptp(a[0].psi)


@pytest.mark.parametrize("f", FRACTIONS)
def test_enclosed_noninductive_current_is_conserved_and_nothing_outside_changes(f):
    lag = GEO._lag()
    rho = lag["phys"]["rho"]
    sol = CM.build_solver(lag, lag["jbs"] + 6.0e5 * np.exp(-((rho - 0.3) / 0.1) ** 2), IP_MET)
    rf = _rf()
    r = 0.31234
    s2 = SAW.ResistiveFloor(sol, 1.0, rho_inv=r, rho_faces=rf, fraction=f).with_solver()
    st = s2.steady_state(rf)
    ca, cb = s2.coefficients(0.0, rf, st), sol.coefficients(0.0, rf, st)
    k = int(np.ceil(r * 100))
    assert np.array_equal(ca.jni_c[k:], cb.jni_c[k:]) and not np.array_equal(ca.jni_c[:k], cb.jni_c[:k])
    np.testing.assert_allclose(np.sum(ca.s_c), np.sum(cb.s_c), rtol=RTOL)
    np.testing.assert_allclose(np.cumsum(ca.s_c)[k - 1:], np.cumsum(cb.s_c)[k - 1:], rtol=RTOL)
    # inside: (1 - f) j + f jbar exactly for the whole cells
    W = cb.s_c / cb.jni_c
    w = SAW._overlap_weights(rf, 0.0, r)
    jbar = np.sum(w * W * cb.jni_c) / np.sum(w * W)
    np.testing.assert_allclose(ca.jni_c[:k - 1], (1.0 - f) * cb.jni_c[:k - 1] + f * jbar, rtol=RTOL)


@pytest.mark.parametrize("ip", (IP_MET, IP_LOW_Q))
@pytest.mark.parametrize("f", FRACTIONS)
def test_region_edge_is_the_q_floor_radius_of_the_resulting_state(ip, f):
    sol = _solver(ip)
    rf = _rf()
    st, rec, s2 = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=f)
    assert rec["acted"] and rec["floor_branch"] == "axis" and rec["floor_fraction"] == f
    r = rec["rho_floor"]
    q = _fq(s2, st)
    assert abs(rec["q_at_rho_floor"] - 1.0) <= Q_LAND and abs(rec["fixed_point"]["g_upper"]) <= 1e-12
    assert np.all(q[rf < r] < 1.0) and np.all(q[rf > r] >= 1.0)
    assert rec["q_axis_floored_uncorrected"] == q[0] < 1.0
    assert rec["n_steady_states"] > 2 and st.meta["q_floor"]["fraction"] == f
    # less flattening: lower axis q
    if f < 0.8:
        _, rec2, _ = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.8)
        assert rec2["q_axis_floored_uncorrected"] > rec["q_axis_floored_uncorrected"]


@pytest.mark.parametrize("f", FRACTIONS)
def test_nothing_acts_where_q_is_at_or_above_the_floor_on_axis(f):
    rf = _rf()
    sol = _solver(GEO.IP)                       # q >= 1 everywhere
    a = SAW.resistive_floor_steady(sol, rf, 1.0)
    b = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=f)
    assert not b[1]["acted"] and b[1]["floor_branch"] == "none" and b[2] is sol
    assert np.array_equal(a[0].psi, b[0].psi)
    sol = _reversed_shear()                     # q0 above the floor, an off-axis minimum below it
    a = SAW.resistive_floor_steady(sol, rf, 1.0)
    b = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=f)
    assert not b[1]["acted"] and b[1]["floor_branch"] == "off_axis" and b[2] is sol
    assert np.array_equal(a[0].psi, b[0].psi)


def test_assembled_state_with_a_fraction():
    lag, kin, src = LR._fixture_inputs()
    ge = lag["phys"]["psi_n"]
    lag["jbs"] = lag["jbs"] + 2.0e5 * np.exp(-((ge - 0.08) / 0.05) ** 2)     # a core source for the mixing to act on
    a = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0, floor_fraction=0.5), IP_MET)
    c = a["core"]
    assert c["acted"] and c["floor_fraction"] == 0.5 and abs(c["q_at_rho_floor"] - 1.0) <= Q_LAND
    assert c["q_axis_floored_uncorrected"] < 1.0
    # the mixing's change is in the record and carries no net current
    m = a["profiles_rho"]["jdotb_floor_mixing"]
    assert np.any(m != 0.0) and abs(a["currents_A"]["floor_mixing"]) <= 1e-9 * a["ip"]


def test_refusals():
    rf = _rf()
    sol = _solver(IP_MET)
    for bad in (0.0, -0.1, 1.5, float("nan"), True, "0.5"):
        with pytest.raises(ValueError):
            SAW.resistive_floor_steady(sol, rf, 1.0, fraction=bad)
        with pytest.raises(ValueError):
            CM.CurrentModelSettings(floor_fraction=bad)
    with pytest.raises(ValueError, match="tapered"):
        SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5, mixing="tapered")
    with pytest.raises(ValueError, match="sharp"):
        SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5, edge="smooth")
    with pytest.raises(ValueError, match="continuous"):
        SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5, rule="grid")
    with pytest.raises(ValueError):
        SAW.ResistiveFloor(sol, 1.0, rho_inv=0.3, rho_faces=rf, rho_inner=0.1, fraction=0.5)
    with pytest.raises(ValueError, match="tapered"):
        CM.CurrentModelSettings(floor_fraction=0.5, floor_mixing="tapered")
    with pytest.raises(ValueError, match="sharp"):
        CM.CurrentModelSettings(floor_fraction=0.5, floor_edge="smooth")
    with pytest.raises(ValueError, match="core_relaxation"):
        CM.CurrentModelSettings(floor_fraction=0.5, core_relaxation="none")
    # "complete" with a fraction is the same as "none": the fraction carries its own mixing
    a = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5)
    b = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5, mixing="complete")
    assert np.array_equal(a[0].psi, b[0].psi)
