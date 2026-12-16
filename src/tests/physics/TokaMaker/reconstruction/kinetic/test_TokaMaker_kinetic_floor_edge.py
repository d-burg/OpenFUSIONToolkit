#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the OPTIONAL smooth edge of the q floor's conductivity cap (``sawtooth`` eq.
F3; ``CurrentModelSettings.floor_edge`` "sharp" (default) / "smooth").

Synthetic geometry of ``test_TokaMaker_kinetic_q_floor_continuous.py`` (no solver).  Checked: the width rule; the cell
weights are the exact cell averages of the window, 1 inside the region, 0 beyond the band, the overlap weights at zero
width (the sharp cap) and continuous as the width goes to zero; pointwise the capped conductivity is C^1, monotone and
never above the cap; the modifier is the cut-cell formula with these weights and the default is unchanged; the region
search meets the floor (at a smaller radius than the sharp cap) and records q at the radius and the minimum in the
band; the off-axis and no-floor branches are unchanged; the kink of <J.B> at the radius is reduced; the modifier works
at another time; the assembly setting.
"""
import numpy as np
import pytest

from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState
from test_TokaMaker_kinetic_q_floor_continuous import GEO, IP_MET, LR, Q_LAND, _fq, _reversed_shear, _solver

RF = CurrentState.uniform_faces(100)


def _quad(f, a, b, n=20001):
    x = np.linspace(a, b, n)
    y = f(x)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))) / (b - a)


def test_width_rule_and_constant():
    assert SAW.FLOOR_EDGE_WIDTH == 0.25 and SAW.FLOOR_EDGES == ("sharp", "smooth")
    assert SAW.edge_width(0.4, 1.0) == pytest.approx(0.1)
    assert SAW.edge_width(0.9, 1.0) == pytest.approx(0.1)            # clipped to the domain's last face
    assert SAW.edge_width(0.95, 1.0) == pytest.approx(0.05)
    assert SAW.edge_width(0.0, 1.0) == 0.0


@pytest.mark.parametrize("r_out", [0.1234, 0.3, 0.47])
def test_weights_are_the_exact_cell_averages_of_the_window(r_out):
    d = SAW.edge_width(r_out, RF[-1])
    w = SAW._smooth_edge_weights(RF, r_out, d)
    for i in range(70):
        assert w[i] == pytest.approx(_quad(lambda x: SAW.edge_window(x, r_out, d), RF[i], RF[i + 1]), abs=1e-8)
    assert np.all(w[RF[1:] <= r_out] == 1.0) and np.all(w[RF[:-1] >= r_out + d] == 0.0)
    assert np.all(np.diff(w) <= 0.0)
    # zero width: the overlap weights of the sharp cap, bit for bit; and continuous as the width goes to zero
    assert np.array_equal(SAW._smooth_edge_weights(RF, r_out, 0.0), SAW._overlap_weights(RF, 0.0, r_out))
    for eps in (1e-6, 1e-9):
        assert np.max(np.abs(SAW._smooth_edge_weights(RF, r_out, eps) - SAW._overlap_weights(RF, 0.0, r_out))) \
            < 0.5 * eps / (RF[1] - RF[0]) + 1e-12


def test_capped_conductivity_is_c1_monotone_and_never_above_the_cap():
    sol = _solver(IP_MET)
    r_out = 0.3
    d = SAW.edge_width(r_out, 1.0)
    s_r = float(sol.sigma_fn(0.0, np.array([r_out]))[0])
    x = np.linspace(0.0, 0.8, 16 * 10 ** 4 + 1)
    sig = np.asarray(sol.sigma_fn(0.0, x), float)
    assert np.all(np.diff(sig) <= 0.0)                       # the fixture's conductivity falls outward
    W = SAW.edge_window(x, r_out, d)
    cap = W * s_r + (1.0 - W) * sig
    sharp = np.where(x <= r_out, s_r, sig)
    assert np.all(cap <= s_r * (1 + 1e-15))                                            # never above the cap
    out = x >= r_out
    assert np.all(cap[out] >= sig[out] * (1 - 1e-15))       # outside rho_inv: between the plain value and the cap
    assert np.all(np.diff(cap) <= 1e-12 * s_r)                                         # monotone
    assert np.all(cap[x <= r_out] == s_r) and np.array_equal(cap[x >= r_out + d], sig[x >= r_out + d])
    # C^1: the one-sided slopes agree at both band ends (to the finite-difference error), where the sharp cap's slope
    # jumps by sigma'(rho_inv)
    h = x[1] - x[0]
    der = np.diff(cap) / h
    der_sharp = np.diff(sharp) / h
    for r in (r_out, r_out + d):
        i = int(np.searchsorted(x, r))
        assert abs(der[i + 2] - der[i - 3]) < 1e-3 * abs(np.min(np.diff(sig) / h))
    i = int(np.searchsorted(x, r_out))
    assert abs(der_sharp[i + 2] - der_sharp[i - 3]) > 0.1 * abs(np.min(np.diff(sig) / h))


def test_modifier_is_the_cut_cell_formula_and_the_default_is_unchanged():
    sol = _solver(IP_MET)
    rc = 0.5 * (RF[1:] + RF[:-1])
    eta = 1.0 / np.asarray(sol.sigma_fn(0.0, rc), float)
    r_out = 0.3123
    a = SAW.ResistiveFloor(sol, 1.0, rho_inv=r_out, rho_faces=RF)(0.0, rc, eta, None)
    b = SAW.ResistiveFloor(sol, 1.0, rho_inv=r_out, rho_faces=RF, edge="sharp")(0.0, rc, eta, None)
    assert np.array_equal(a, b)
    f = SAW.ResistiveFloor(sol, 1.0, rho_inv=r_out, rho_faces=RF, edge="smooth")
    c = f(0.0, rc, eta, None)
    w = SAW._smooth_edge_weights(RF, r_out, SAW.edge_width(r_out, 1.0))
    s_r = float(sol.sigma_fn(0.0, np.array([r_out]))[0])
    np.testing.assert_allclose(1.0 / c, w * s_r + (1.0 - w) / eta, rtol=1e-14)
    assert np.array_equal(c[w == 0.0], eta[w == 0.0]) and np.any((w > 0.0) & (w < 1.0) & (rc > r_out + 0.02))
    with pytest.raises(ValueError):
        SAW.ResistiveFloor(sol, 1.0, rho_inv=0.3, rho_faces=RF, rho_inner=0.1, edge="smooth")
    with pytest.raises(ValueError):
        SAW.ResistiveFloor(sol, 1.0, rho_inv=0.3, rho_faces=RF, edge="soft")
    # another time: the same rule with that time's conductivity (the time-dependent use of the modifier)
    s2 = f.with_solver()
    st = s2.steady_state(RF, t=0.25)
    assert np.all(np.isfinite(st.psi))


def test_region_search_meets_the_floor_and_records_q_at_the_radius():
    sol = _solver(IP_MET)
    st_s, rec_s, sol_s = SAW.resistive_floor_steady(sol, RF, 1.0, edge="smooth")
    st_h, rec_h, _ = SAW.resistive_floor_steady(sol, RF, 1.0)
    assert "floor_edge" not in rec_h and "q_at_rho_floor" not in rec_h
    assert rec_s["acted"] and rec_s["floor_edge"] == "smooth" and rec_s["q_floor_met_floored_uncorrected"]
    q = _fq(sol_s, st_s)
    assert np.min(q) >= 1.0 and np.min(q) - 1.0 < Q_LAND
    assert rec_s["rho_floor"] < rec_h["rho_floor"]
    assert rec_s["edge_width"] == pytest.approx(0.25 * rec_s["rho_floor"])
    assert rec_s["rho_band_outer_domain"] == pytest.approx(rec_s["rho_floor"] + rec_s["edge_width"])
    assert rec_s["q_min_in_band"] == pytest.approx(rec_s["q_min_floored_uncorrected"]) and rec_s["q_at_rho_floor"] >= 1.0
    assert 0.0 <= rec_s["rho_q_min_in_band_domain"] <= rec_s["rho_band_outer_domain"]
    assert st_s.meta["q_floor"]["edge"] == "smooth" and "edge" not in st_h.meta["q_floor"]
    assert rec_s["n_cells_cut"] > rec_h["n_cells_cut"]


def test_off_axis_and_none_branches_are_unchanged():
    sol = _reversed_shear()
    a = SAW.resistive_floor_steady(sol, RF, 1.0)
    b = SAW.resistive_floor_steady(sol, RF, 1.0, edge="smooth")
    assert a[1]["floor_branch"] == "off_axis" and not b[1]["acted"]
    assert np.array_equal(a[0].psi, b[0].psi) and b[2] is sol
    sol = _solver(0.5 * GEO.IP)
    a = SAW.resistive_floor_steady(sol, RF, 1.0)
    b = SAW.resistive_floor_steady(sol, RF, 1.0, edge="smooth")
    assert a[1]["floor_branch"] == "none" and not b[1]["acted"] and np.array_equal(a[0].psi, b[0].psi)


def test_the_kink_of_the_current_at_the_radius_is_reduced():
    sol = _solver(IP_MET)
    out = {}
    for e in ("sharp", "smooth"):
        st, rec, s2 = SAW.resistive_floor_steady(sol, RF, 1.0, edge=e)
        p = s2.profiles(st)
        j = np.asarray(p["jdotb"], float)
        r = rec["rho_floor"]
        k = int(np.searchsorted(0.5 * (RF[1:] + RF[:-1]), r))
        out[e] = float(np.max(np.abs(np.diff(j, 2)[max(k - 4, 0):k + 4])))
    assert out["smooth"] < 0.5 * out["sharp"]


def test_assembly_setting():
    assert CM.CurrentModelSettings().floor_edge == "sharp" and "floor_edge" not in CM.CurrentModelSettings().as_dict()
    assert CM.CurrentModelSettings(floor_edge="smooth").as_dict()["floor_edge"] == "smooth"
    with pytest.raises(ValueError):
        CM.CurrentModelSettings(floor_edge="soft")
    with pytest.raises(ValueError):
        CM.CurrentModelSettings(floor_edge="smooth", core_relaxation="none")
    lag, kin, src = LR._fixture_inputs()
    a = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0), IP_MET)
    b = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0, floor_edge="sharp"), IP_MET)
    assert np.array_equal(a["jphi"], b["jphi"]) and "floor_edge" not in a["core"]
    for mixing in ("none", "tapered"):
        c = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0, floor_edge="smooth",
                                                                   floor_mixing=mixing), IP_MET)
        assert c["core"]["floor_edge"] == "smooth" and c["core"]["acted"] and c["core"]["q_floor_met_floored_uncorrected"]
        assert c["core"]["q_min_model"] >= 1.0 - Q_LAND and not np.array_equal(a["jphi"], c["jphi"])
        if mixing == "tapered":
            # the mixing stays zero outside rho_inv (the smooth band is not mixed)
            mix = c["profiles_rho"]["jdotb_floor_mixing"]
            rho = c["profiles_rho"]["rho"]
            assert np.all(mix[rho > c["core"]["rho_floor"] + (rho[1] - rho[0])] == 0.0)
