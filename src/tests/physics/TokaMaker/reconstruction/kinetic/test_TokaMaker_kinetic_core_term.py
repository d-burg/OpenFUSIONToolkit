#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""The OPTIONAL core term ``a_core`` (``current_model.core_term_shape``): zero net current on the solver's quadrature,
the solver's source exact and affine in the amplitude, the records, and the fit settings that admit it (on the
analytic geometry of ``test_TokaMaker_kinetic_current_model_corrections``)."""
import numpy as np
import pytest

import test_TokaMaker_kinetic_current_model_corrections as T
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState


def test_constants_and_settings():
    assert CM.CORE_TERM_RHO_C == 0.30
    spec = FIT.PARAMETERS["a_core"]
    assert spec["prior"] == (0.0, 0.010) and spec["bounds"] == (0.0, 0.20) and spec["step0"] == 0.004
    st = FIT.FitSettings(free=("a_corr", "s_press", "a_core"), bound_handling="active_set")
    assert FIT._step_cap("a_core", st) == FIT.CORE_TERM_MAX_STEP == 0.04
    assert "a_core" not in FIT.FitSettings().free and "a_core" not in FIT.FitSettings().max_step
    with pytest.raises(ValueError, match="active_set"):
        FIT.FitSettings(free=("a_corr", "s_press", "a_core"))
    assert "a_core" in FIT._expand(st.free)


def test_zero_net_current_and_lobe_inside_rho_c():
    lag, kin, src = T._fixture_inputs()
    cfg = CM.CurrentModelSettings(r0=T.GEO.R0)
    rho_c, rho_l, w_dom, layer = T._quadrature_weights(lag, cfg)
    co = CM.core_term_coefficients(lag, cfg, T.IP0)
    g_c = CM.core_term_values(rho_c, co)
    g_l = CM.core_term_values(rho_l, co)
    net = layer.fpol_lcfs * (np.sum(w_dom * g_c) + layer.integral(layer.source_density(g_l)))
    lobe = layer.fpol_lcfs * (np.sum(w_dom * co[0] * CM._core_lobe(rho_c, CM.CORE_TERM_RHO_C))
                              + layer.integral(layer.source_density(co[0] * CM._core_lobe(rho_l, CM.CORE_TERM_RHO_C))))
    assert lobe == pytest.approx(T.IP0, rel=1e-12)
    assert abs(net) < 1e-9 * T.IP0
    r = np.linspace(0.0, 1.0, 1001)
    v = CM.core_term_values(r, co)
    assert v[0] > 0.0 and np.all(v[r >= CM.CORE_TERM_RHO_C] <= 0.0)


def _solver_source(monkeypatch, lag, cfg, a):
    """The domain cells' and the outer layer's <J_NI.B> of the solver built as ``assemble`` builds it."""
    seen = {}
    real = CM.OuterLayer.from_profiles

    def capture(geo, sig, jni):
        seen["layer"] = np.array(jni[1], dtype=float)
        return real(geo, sig, jni)

    monkeypatch.setattr(CM.OuterLayer, "from_profiles", staticmethod(capture))
    jni_ge = lag["jbs"]
    ci = CM.core_term_inputs(lag, cfg, T.IP0, a)
    sol = CM.build_solver(lag, jni_ge, T.IP0, extra_jni=ci["fn"], extra_layer=ci["layer"])
    rf = CurrentState.uniform_faces(cfg.n_cells)
    rc = 0.5 * (rf[1:] + rf[:-1])
    return np.asarray(sol.jni_fn(0.0, rc), dtype=float), seen["layer"]


def test_solver_source_is_affine_in_the_amplitude(monkeypatch):
    lag, kin, src = T._fixture_inputs()
    cfg = CM.CurrentModelSettings(r0=T.GEO.R0)
    a = 0.013
    d0, l0 = _solver_source(monkeypatch, lag, cfg, 0.0)
    d1, l1 = _solver_source(monkeypatch, lag, cfg, a)
    d2, l2 = _solver_source(monkeypatch, lag, cfg, 2.0 * a)
    scale = np.max(np.abs(d1 - d0))
    assert scale > 0.0
    assert np.max(np.abs(d2 - 2.0 * d1 + d0)) <= 1e-12 * scale
    assert np.max(np.abs(l2 - 2.0 * l1 + l0)) <= 1e-12 * max(scale, 1.0)
    # and it is the exact term: the difference to the amplitude 0 is a times the shape at the cells
    rf = CurrentState.uniform_faces(cfg.n_cells)
    rc = 0.5 * (rf[1:] + rf[:-1]) * lag["rho_map"].rho_edge
    np.testing.assert_allclose(d1 - d0, a * CM.core_term_values(rc, CM.core_term_coefficients(lag, cfg, T.IP0)),
                               rtol=1e-12, atol=1e-12 * scale)


def test_assembly_records_and_effect():
    lag, kin, src = T._fixture_inputs()
    cfg = CM.CurrentModelSettings(r0=T.GEO.R0)
    base = CM.assemble(lag, kin, src, {}, cfg, T.IP0)
    zero = CM.assemble(lag, kin, src, dict(a_core=0.0), cfg, T.IP0)
    np.testing.assert_array_equal(base["jphi"], zero["jphi"])          # the term at 0 changes nothing
    assert zero["currents_A"]["core_term"] == 0.0 and "core_term" not in base["currents_A"]
    asm = CM.assemble(lag, kin, src, dict(a_core=0.02), cfg, T.IP0)
    assert abs(asm["currents_A"]["core_term"]) < 1e-8 * T.IP0             # zero net current, exact on the cells
    assert asm["core_term"]["a_core"] == 0.02 and asm["core_term"]["rho_c"] == CM.CORE_TERM_RHO_C
    assert asm["profiles_rho"]["jdotb"][0] > base["profiles_rho"]["jdotb"][0]
    assert any(c.get("core_term") for c in asm["corrections"])
    assert CM.zero_corrections(dict(a_core=0.02, a_corr=(0.01, 0.0, 0.0)))["a_core"] == 0.0
    eff = CM.steady_correction_effect(lag, asm, kin, src, cfg, [0.02] * 3, 0.010)
    assert eff["computed"] and "core_term" in eff["basis"]
    core = [c for c in eff["corrections"] if c.get("core_term")]
    assert core and core[0]["ratio_to_prior_sigma"] == pytest.approx(2.0)
    assert any("core term" in f for f in eff["flags"])
    assert eff["current_inside_core_A"]["corrected"] > eff["current_inside_core_A"]["uncorrected"]
