#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the OPTIONAL tapered mixing of the partial flattening of the q floor
(``sawtooth`` eq. F4 with ``fraction_mixing="tapered"``; ``CurrentModelSettings.floor_fraction`` < 1 with
``floor_fraction_mixing="tapered"``; default "complete").

Synthetic geometry of ``test_TokaMaker_kinetic_q_floor_continuous.py`` (no solver).  Checked: the mixing is the tapered
mixing of eq. F2 scaled by the fraction, and its weights at the fraction 1 are today's tapered mixing bit for bit;
the default "complete" is the partial flattening as before, bit for bit; the enclosed
non-inductive current at the region's edge is conserved and nothing outside the region changes; the mixed current is
continuous at the region's edge (its change there vanishes with the cell width, where the complete mixing steps);
the state is continuous in the edge; the region's edge is the q = floor radius of the resulting state; settings.
"""
import numpy as np
import pytest

from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState
from test_TokaMaker_kinetic_q_floor_continuous import GEO, IP_LOW_Q, IP_MET, LR, _fq, _solver

FRACTIONS = (0.2, 0.5, 0.8)
RTOL = 1e-12          # sums of a few hundred terms of mixed sign: round-off
Q_LAND = 1e-9         # q at the region's edge: the edge is bisected to 1e-14 in rho
R_EDGE = 0.31234


def _rf(n=100):
    return CurrentState.uniform_faces(n)


def _floor(sol, rf, f, fraction_mixing="tapered", r=R_EDGE):
    return SAW.ResistiveFloor(sol, 1.0, rho_inv=r, rho_faces=rf, fraction=f, fraction_mixing=fraction_mixing)


def _source_solver():
    lag = GEO._lag()
    rho = lag["phys"]["rho"]
    return CM.build_solver(lag, lag["jbs"] + 6.0e5 * np.exp(-((rho - 0.3) / 0.1) ** 2), IP_MET)


@pytest.mark.parametrize("f", FRACTIONS + (1.0,))
def test_mixing_is_the_tapered_mixing_scaled_by_the_fraction(f):
    rf = _rf()
    rc = 0.5 * (rf[1:] + rf[:-1])
    W = rc * (1.0 + 0.3 * rc ** 2) * np.diff(rf)
    j = 2.0e5 * np.exp(-((rc - 0.25) / 0.1) ** 2) + 5.0e4 * rc ** 2
    u = SAW._tapered_weights(rf, R_EDGE)
    w = SAW._fraction_mixing_weights(rf, R_EDGE, f, "tapered")
    np.testing.assert_allclose(w, f * u, rtol=0, atol=0)
    if f < 1.0:
        assert np.array_equal(_floor(None, rf, f).mixing_weights(rf), w)
    tap = SAW.mix_in_region(j, W, u)                       # the tapered mixing of eq. F2 (f = 1)
    out = SAW.mix_in_region(j, W, w)
    np.testing.assert_allclose(out, j + f * (tap - j), rtol=RTOL, atol=RTOL * np.max(np.abs(j)))
    out_cells = rf[:-1] >= R_EDGE
    assert np.array_equal(out[out_cells], j[out_cells])
    np.testing.assert_allclose(np.sum(W * out), np.sum(W * j), rtol=RTOL)
    if f == 1.0:
        assert np.array_equal(w, u) and np.array_equal(out, tap)


def test_default_fraction_mixing_is_the_partial_flattening_as_before_bit_for_bit():
    rf = _rf()
    for ip in (IP_MET, IP_LOW_Q):
        sol = _solver(ip)
        a = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5)
        b = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5, fraction_mixing="complete")
        assert np.array_equal(a[0].psi, b[0].psi) and a[0].psi_boundary == b[0].psi_boundary
        assert a[1] == b[1] and "floor_fraction_mixing" not in b[1]
    lag, kin, src = LR._fixture_inputs()
    a = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0, floor_fraction=0.5), IP_MET)
    lag, kin, src = LR._fixture_inputs()
    b = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0, floor_fraction=0.5,
                                                               floor_fraction_mixing="complete"), IP_MET)
    assert np.array_equal(a["jphi"], b["jphi"]) and np.array_equal(a["state"].psi, b["state"].psi)
    assert "floor_fraction_mixing" not in CM.CurrentModelSettings().as_dict()


@pytest.mark.parametrize("f", FRACTIONS)
def test_enclosed_noninductive_current_is_conserved_and_nothing_outside_changes(f):
    sol = _source_solver()
    rf = _rf()
    s2 = _floor(sol, rf, f).with_solver()
    st = s2.steady_state(rf)
    ca, cb = s2.coefficients(0.0, rf, st), sol.coefficients(0.0, rf, st)
    k = int(np.ceil(R_EDGE * 100))
    assert np.array_equal(ca.jni_c[k:], cb.jni_c[k:]) and not np.array_equal(ca.jni_c[:k], cb.jni_c[:k])
    np.testing.assert_allclose(np.sum(ca.s_c), np.sum(cb.s_c), rtol=RTOL)
    np.testing.assert_allclose(np.cumsum(ca.s_c)[k - 1:], np.cumsum(cb.s_c)[k - 1:], rtol=RTOL)
    # inside: j + f u (jbar - j), u the tapered cell weight, jbar its weighted mean
    W = cb.s_c / cb.jni_c
    u = SAW._tapered_weights(rf, R_EDGE)
    jbar = np.sum(u * W * cb.jni_c) / np.sum(u * W)
    np.testing.assert_allclose(ca.jni_c, cb.jni_c + f * u * (jbar - cb.jni_c), rtol=RTOL,
                               atol=RTOL * np.max(np.abs(cb.jni_c)))


@pytest.mark.parametrize("f", FRACTIONS)
def test_mixed_current_is_continuous_at_the_edge(f):
    sol = _source_solver()

    def edge_change(n, fm):
        """max |change of <J_NI.B>| over the cells within two cell widths of the edge, over |jbar - j(edge)|."""
        rf = _rf(n)
        s2 = _floor(sol, rf, f, fraction_mixing=fm).with_solver()
        st = s2.steady_state(rf)
        ca, cb = s2.coefficients(0.0, rf, st), sol.coefficients(0.0, rf, st)
        rc = 0.5 * (rf[1:] + rf[:-1])
        W = cb.s_c / cb.jni_c
        w = SAW._overlap_weights(rf, 0.0, R_EDGE)
        jbar = np.sum(w * W * cb.jni_c) / np.sum(w * W)
        near = np.abs(rc - R_EDGE) <= 2.0 * (rf[1] - rf[0])
        return np.max(np.abs(ca.jni_c - cb.jni_c)[near]) / abs(jbar - np.interp(R_EDGE, rc, cb.jni_c))

    t100, t400 = edge_change(100, "tapered"), edge_change(400, "tapered")
    c100, c400 = edge_change(100, "complete"), edge_change(400, "complete")
    # the tapered change next to the edge falls with the square of the cell width (weight and slope 0 at the edge) ...
    assert t400 < t100 / 8.0 and t400 < 1e-2 * f
    # ... while the complete mixing keeps a step of about f (jbar - j(edge)) however fine the grid
    assert c400 > 0.5 * f and c100 > 0.5 * f


@pytest.mark.parametrize("f", FRACTIONS)
def test_state_is_continuous_in_the_edge(f):
    sol = _solver(IP_LOW_Q)
    rf = _rf()
    k, d = 30, 1e-9

    def psi(r):
        return _floor(sol, rf, f, r=r).with_solver().steady_state(rf).psi

    lo, hi = psi(rf[k] - d), psi(rf[k] + d)
    assert np.max(np.abs(hi - lo)) <= 1e-6 * np.ptp(lo)


@pytest.mark.parametrize("ip", (IP_MET, IP_LOW_Q))
@pytest.mark.parametrize("f", FRACTIONS)
def test_region_edge_is_the_q_floor_radius_of_the_resulting_state(ip, f):
    sol = _solver(ip)
    rf = _rf()
    st, rec, s2 = SAW.resistive_floor_steady(sol, rf, 1.0, fraction=f, fraction_mixing="tapered")
    assert rec["acted"] and rec["floor_branch"] == "axis" and rec["floor_fraction"] == f
    assert rec["floor_fraction_mixing"] == "tapered" and s2.noninductive_modifier is not None
    r = rec["rho_floor"]
    q = _fq(s2, st)
    assert abs(rec["q_at_rho_floor"] - 1.0) <= Q_LAND
    assert np.all(q[rf < r] < 1.0) and np.all(q[rf > r] >= 1.0)


def test_assembled_state_with_the_tapered_fraction_mixing():
    lag, kin, src = LR._fixture_inputs()
    ge = lag["phys"]["psi_n"]
    lag["jbs"] = lag["jbs"] + 2.0e5 * np.exp(-((ge - 0.08) / 0.05) ** 2)     # a core source for the mixing to act on
    ms = CM.CurrentModelSettings(r0=GEO.R0, floor_fraction=0.5, floor_fraction_mixing="tapered")
    a = CM.assemble(lag, kin, src, {}, ms, IP_MET)
    c = a["core"]
    assert c["acted"] and c["floor_fraction"] == 0.5 and c["floor_fraction_mixing"] == "tapered"
    assert abs(c["q_at_rho_floor"] - 1.0) <= Q_LAND
    m = a["profiles_rho"]["jdotb_floor_mixing"]
    assert np.any(m != 0.0) and abs(a["currents_A"]["floor_mixing"]) <= 1e-9 * a["ip"]


def test_settings():
    d = CM.CurrentModelSettings(floor_fraction=0.5, floor_fraction_mixing="tapered").as_dict()
    assert d["floor_fraction"] == 0.5 and d["floor_fraction_mixing"] == "tapered"
    for kw in (dict(floor_fraction_mixing="tapered"),                                  # needs f < 1
               dict(floor_fraction=0.5, floor_fraction_mixing="tapered", floor_mixing="complete"),
               dict(floor_fraction=0.5, floor_fraction_mixing="tapered", floor_edge="smooth"),
               dict(floor_fraction=0.5, floor_fraction_mixing="half")):
        with pytest.raises(ValueError):
            CM.CurrentModelSettings(**kw)
    rf = _rf()
    sol = _solver(IP_MET)
    with pytest.raises(ValueError, match="fraction"):
        SAW.resistive_floor_steady(sol, rf, 1.0, fraction_mixing="tapered")
    with pytest.raises(ValueError, match="sharp"):
        SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5, fraction_mixing="tapered", edge="smooth")
    with pytest.raises(ValueError):
        SAW.resistive_floor_steady(sol, rf, 1.0, fraction=0.5, fraction_mixing="half")
    with pytest.raises(ValueError):
        SAW.ResistiveFloor(None, 1.0, rho_inv=0.3, rho_faces=rf, rho_inner=0.1, fraction=0.5,
                           fraction_mixing="tapered")
