#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the OPTIONAL mixing of the non-inductive current in the q floor's region
(``sawtooth`` eq. F2; ``CurrentModelSettings.floor_mixing`` "none" (default) / "tapered" / "complete").

Synthetic geometry of ``test_TokaMaker_kinetic_q_floor_continuous.py`` (no solver).  Checked: eq. F2 on cell values
with both weights (cells outside the region bit for bit, ``sum(W j)`` conserved, the tapered weight equal to its
quadrature); at a FIXED region nothing outside the region changes against the resistivity flattening alone and the
enclosed non-inductive current is conserved; continuity in the edge; the default floor has no mixing; the assembled
record's mixing entry is exactly the solver's change, carries no net current and never touches the outer layer; the
corrected-state record; the settings and the core-mode convenience.
"""
import numpy as np
import pytest

from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState
from test_TokaMaker_kinetic_q_floor_continuous import GEO, IP_MET, LR, _fq

RTOL = 1e-12          # sums of a few hundred terms of mixed sign: round-off
MIXINGS = ("tapered", "complete")


def _source(rho):
    return 2.0e5 * np.exp(-((rho - 0.35) / 0.12) ** 2) + 5.0e4 * rho ** 2


def _weights(kind, rf, r_out):
    return SAW.ResistiveFloor(None, 1.0, rho_inv=r_out, rho_faces=rf, mixing=kind).mixing_weights(rf)


def test_tapered_weight_is_the_cell_average_of_its_shape():
    rf = CurrentState.uniform_faces(100)
    for r_out in (0.1234, 0.3, 0.5):
        w = _weights("tapered", rf, r_out)
        for i in range(30):
            x = np.linspace(rf[i], rf[i + 1], 20001)
            u = np.where(x < r_out, (1.0 - (x / r_out) ** 2) ** 2, 0.0)
            assert w[i] == pytest.approx(np.trapezoid(u, x) / (rf[i + 1] - rf[i]) if hasattr(np, "trapezoid")
                                         else np.trapz(u, x) / (rf[i + 1] - rf[i]), abs=1e-7)
        # zero outside the region; the axis cell's average is 1 - (2/3)(h/r)^2 + (1/5)(h/r)^4 (h its width)
        h = rf[1] - rf[0]
        assert np.all(w[rf[:-1] >= r_out] == 0.0)
        assert w[0] == pytest.approx(1.0 - (2.0 / 3.0) * (h / r_out) ** 2 + 0.2 * (h / r_out) ** 4, rel=1e-13)
    with pytest.raises(ValueError):
        SAW.ResistiveFloor(None, 1.0, rho_inv=0.3, rho_faces=rf, rho_inner=0.1, mixing="tapered")
    with pytest.raises(ValueError):
        SAW.ResistiveFloor(None, 1.0, rho_inv=0.3, rho_faces=rf, mixing="half")


@pytest.mark.parametrize("kind", MIXINGS)
def test_mix_in_region_keeps_outside_cells_and_conserves_the_weighted_sum(kind):
    rf = CurrentState.uniform_faces(100)
    rc = 0.5 * (rf[1:] + rf[:-1])
    W = rc * (1.0 + 0.3 * rc ** 2) * np.diff(rf)
    j = _source(rc)
    for r_out in (0.1234, 0.3, 0.5):
        w = _weights(kind, rf, r_out)
        out = SAW.mix_in_region(j, W, w)
        outside = w == 0.0
        assert np.array_equal(out[outside], j[outside])
        np.testing.assert_allclose(np.sum(W * out), np.sum(W * j), rtol=RTOL)
        jbar = np.sum(w * W * j) / np.sum(w * W)
        np.testing.assert_allclose(out, (1 - w) * j + w * jbar, rtol=RTOL)
        k = int(np.max(np.flatnonzero(w > 0.0))) + 1
        np.testing.assert_allclose(np.cumsum(W * out)[k - 1:], np.cumsum(W * j)[k - 1:], rtol=RTOL)
    assert np.array_equal(SAW.mix_in_region(j, W, np.zeros_like(j)), j)


@pytest.mark.parametrize("kind", MIXINGS)
def test_fixed_region_changes_nothing_outside_it(kind):
    lag = GEO._lag()
    rho = lag["phys"]["rho"]
    jni = lag["jbs"] + 6.0e5 * np.exp(-((rho - 0.3) / 0.1) ** 2)
    sol = CM.build_solver(lag, jni, IP_MET)
    rf = CurrentState.uniform_faces(100)
    for r_out in (0.31234, 0.45):
        full = SAW.ResistiveFloor(sol, 1.0, rho_inv=r_out, rho_faces=rf, mixing=kind).with_solver()
        eta_only = SAW.ResistiveFloor(sol, 1.0, rho_inv=r_out, rho_faces=rf).with_solver()
        assert getattr(eta_only, "noninductive_modifier", None) is None
        sa, sb = full.steady_state(rf), eta_only.steady_state(rf)
        pa, pb = full.profiles(sa), eta_only.profiles(sb)
        k = int(np.ceil(r_out * 100))
        np.testing.assert_allclose(pa["I_enclosed"][k:], pb["I_enclosed"][k:], rtol=RTOL)
        np.testing.assert_allclose(pa["q"][k:], pb["q"][k:], rtol=RTOL)
        np.testing.assert_allclose(sa.meta["v_loop"], sb.meta["v_loop"], rtol=RTOL)
        ca, cb = full.coefficients(0.0, rf, sa), eta_only.coefficients(0.0, rf, sb)
        assert np.array_equal(ca.jni_c[k:], cb.jni_c[k:])
        np.testing.assert_allclose(np.sum(ca.s_c), np.sum(cb.s_c), rtol=RTOL)
        assert not np.array_equal(ca.jni_c[:k], cb.jni_c[:k])


@pytest.mark.parametrize("kind", MIXINGS)
def test_mixing_is_continuous_when_the_edge_crosses_a_face(kind):
    sol = CM.build_solver(GEO._lag(), GEO._lag()["jbs"], IP_MET)
    rf = CurrentState.uniform_faces(100)
    eps = 1e-9
    qs = []
    for r in (0.3 - eps, 0.3, 0.3 + eps):
        s = SAW.ResistiveFloor(sol, 1.0, rho_inv=r, rho_faces=rf, mixing=kind).with_solver()
        qs.append(_fq(s, s.steady_state(rf)))
    assert np.max(np.abs(qs[0] - qs[1])) < 1e-6 and np.max(np.abs(qs[2] - qs[1])) < 1e-6


def test_default_floor_has_no_mixing_and_the_option_is_recorded():
    sol = CM.build_solver(GEO._lag(), GEO._lag()["jbs"], IP_MET)
    rf = CurrentState.uniform_faces(100)
    st, rec, s2 = SAW.resistive_floor_steady(sol, rf, 1.0)
    assert getattr(s2, "noninductive_modifier", None) is None and "floor_mixing" not in rec
    for kind in MIXINGS:
        st, rec, s2 = SAW.resistive_floor_steady(sol, rf, 1.0, mixing=kind)
        assert rec["acted"] and rec["floor_mixing"] == kind and s2.noninductive_modifier is not None
    with pytest.raises(ValueError):
        SAW.resistive_floor_steady(sol, rf, 1.0, mixing="half")


def test_settings_and_core_mode():
    assert CM.CurrentModelSettings().floor_mixing == "none"
    assert "floor_mixing" not in CM.CurrentModelSettings().as_dict()
    assert CM.CurrentModelSettings(floor_mixing="tapered").as_dict()["floor_mixing"] == "tapered"
    with pytest.raises(ValueError):
        CM.CurrentModelSettings(floor_mixing="tapered", core_relaxation="none")
    with pytest.raises(ValueError):
        CM.CurrentModelSettings(floor_mixing="half")
    fs, ms = FIT.core_mode_settings()
    assert fs.bound_handling == "active_set" and fs.free == ("a_corr", "s_press", "a_core")
    assert ms.floor_mixing == "tapered"
    fs2, _ = FIT.core_mode_settings(fs, ms)
    assert fs2.free == fs.free
    assert FIT.FitSettings().bound_handling == "none" and CM.CurrentModelSettings().floor_mixing == "none"


@pytest.mark.parametrize("kind", MIXINGS)
def test_assembled_record_mixing_is_the_solvers_change(kind):
    lag, kin, src = LR._fixture_inputs()
    src.jdotb_at = lambda ge, **kw: 4.0e5 * np.exp(-((np.asarray(ge, float) - 0.06) / 0.04) ** 2)
    base = CM.assemble(lag, kin, src, {}, CM.CurrentModelSettings(r0=GEO.R0), IP_MET)
    assert "floor_mixing" not in base["currents_A"]
    out = CM.assemble(lag, kin, src, dict(a_corr=(0.01, 0.0, 0.0)), CM.CurrentModelSettings(r0=GEO.R0,
                                                                                            floor_mixing=kind), IP_MET)
    assert out["core"]["acted"] and out["core"]["floor_mixing"] == kind
    assert abs(out["currents_A"]["floor_mixing"]) <= 1e-9 * out["ip"]
    mix = out["profiles_rho"]["jdotb_floor_mixing"]
    rfl = out["core"]["rho_floor"]
    rho = out["profiles_rho"]["rho"]
    h = rho[1] - rho[0]
    assert np.all(mix[rho > rfl + h] == 0.0) and np.any(mix[rho < rfl] != 0.0)
    cs = out["core"]["corrected_state"]
    assert cs["floor_mixing"] == kind and cs["q_min"] == out["core"]["q_min_model"]
    assert cs["q_min_above_floor_while_acting"] == (cs["q_min"] > out["core"]["q_floor"])
