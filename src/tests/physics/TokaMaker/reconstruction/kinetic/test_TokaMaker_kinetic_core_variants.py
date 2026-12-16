#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""Options of the OPTIONAL core term ``a_core``: the two-sided amplitude (``FitSettings.core_bounds``), the lobe
radius tied to the q floor's inversion radius (``CurrentModelSettings.core_radius``) and the named core-mode variants
(``fit.core_mode_settings``), on the analytic geometry of ``test_TokaMaker_kinetic_q_floor_continuous`` and the
mocked linear forward model of ``test_TokaMaker_kinetic_fit_unit``."""
import numpy as np
import pytest

import test_TokaMaker_kinetic_fit_unit as U
from test_TokaMaker_kinetic_fit_unit import _scalar_spec  # noqa: F401  (autouse: the mocked scalar's specification)
from test_TokaMaker_kinetic_q_floor_continuous import GEO, IP_MET, LR
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT

FREE_CORE = ("a_corr", "s_press", "a_core")


# ------------------------------------------------------------------ two-sided amplitude
def test_core_bounds_setting_values_and_refusals():
    assert FIT.FitSettings().core_bounds == "positive" and "core_bounds" not in FIT.FitSettings().as_dict()
    st = FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided")       # bound_handling "none" is allowed
    assert st.bound_handling == "none" and st.as_dict()["core_bounds"] == "two_sided"
    with pytest.raises(ValueError, match="core_bounds"):
        FIT.FitSettings(core_bounds="negative")
    with pytest.raises(ValueError, match="active_set"):
        FIT.FitSettings(free=FREE_CORE)                                  # "positive" still needs the active set
    with pytest.raises(ValueError, match="no bounds"):
        FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided", bounds=dict(a_core=(-0.1, 0.1)))
    FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided", bound_handling="active_set")   # a test toggle


def test_two_sided_spec_prior_rows_and_problem_bounds():
    st = FIT.FitSettings(free=FREE_CORE, core_bounds="two_sided")
    sp = FIT._spec("a_core", st)
    assert sp["bounds"] == (-np.inf, np.inf) and sp["prior"] == FIT.CORE_TERM_PRIOR == (0.0, 0.010)
    assert sp["step0"] == FIT.CORE_TERM_STEP0 == 0.004 and FIT._step_cap("a_core", st) == FIT.CORE_TERM_MAX_STEP
    assert FIT._spec("a_core", FIT.FitSettings())["bounds"] == FIT.CORE_TERM_BOUNDS == (0.0, 0.20)
    # the Gaussian prior acts on either sign: (a - 0) / 0.010, Jacobian 1 / 0.010
    rows, lab = FIT._prior_rows(np.array([-0.025]), ["a_core"], st)
    assert rows.tolist() == [-2.5] and lab == [("prior", "a_core")]
    assert FIT._prior_jac(["a_core"], st).tolist() == [[1.0 / 0.010]]
    # never on a bound, never pinned: the default stopping tests and covariance apply
    lo, hi = np.array([sp["bounds"][0]]), np.array([sp["bounds"][1]])
    for th in (-0.2, 0.0, 0.2):
        assert not FIT.kkt_pinned(np.array([th]), np.array([3.0]), lo, hi)[0]
        assert not FIT.kkt_pinned(np.array([th]), np.array([-3.0]), lo, hi)[0]
    assert np.clip(np.array([-0.7]), lo, hi)[0] == -0.7


def test_two_sided_fit_uses_the_default_covariance(monkeypatch):
    """a_core free and two-sided in the mocked model (the data do not see it): the fit runs with bound_handling
    "none", a_core stays at its prior mean with the prior's sigma (Laplace covariance of the default definition), no
    bounds record, and the core-term record states no bounds; s_bs is fitted as without it."""
    kin, src = U._kin()
    res = {}
    for free in (U.SAW_FREE, U.SAW_FREE + ("a_core",)):
        fm = U.FakeFM()
        U._install(monkeypatch, fm)
        res[len(free)] = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0),
                                         U._fs(free=free, core_bounds="two_sided"), params0=dict(s_bs=0.5))
    out, ref = res[len(U.SAW_FREE) + 1], res[len(U.SAW_FREE)]
    j = list(out.free).index("a_core")
    assert out.theta[j] == 0.0
    assert out.sigma[j] == pytest.approx(0.010, rel=1e-9)
    assert "bounds" not in out.record
    ct = out.record["core_term"]
    assert ct["bounds"] is None and ct["core_bounds"] == "two_sided" and ct["at_bound"] is None
    assert out.theta[0] == pytest.approx(ref.theta[0], rel=1e-9, abs=1e-12)


# ------------------------------------------------------------------ the lobe radius
def test_core_radius_setting_values_and_refusals():
    assert CM.CurrentModelSettings().core_radius == "fixed" and "core_radius" not in CM.CurrentModelSettings().as_dict()
    assert CM.CurrentModelSettings(core_radius="floor").as_dict()["core_radius"] == "floor"
    with pytest.raises(ValueError, match="core_radius"):
        CM.CurrentModelSettings(core_radius="wide")
    with pytest.raises(ValueError, match="q_floor"):
        CM.CurrentModelSettings(core_radius="floor", core_relaxation="none")


def _asm(params, **kw):
    lag, kin, src = LR._fixture_inputs()
    return CM.assemble(lag, kin, src, params, CM.CurrentModelSettings(r0=GEO.R0, **kw), IP_MET)


def test_floor_radius_is_the_inversion_radius_of_the_same_assembly():
    asm = _asm(dict(a_core=0.02), core_radius="floor")
    core, ct = asm["core"], asm["core_term"]
    assert core["acted"] and core["rho_floor"] > 0.0
    assert ct["rho_c"] == pytest.approx(core["rho_floor"], rel=1e-14)          # both in rho_tor,norm
    assert ct["core_radius"] == "floor" and ct["core_radius_rule"] == CM.CORE_RADIUS_RULE
    assert abs(asm["currents_A"]["core_term"]) < 1e-8 * IP_MET                  # zero net current
    term = [c for c in asm["corrections"] if c.get("core_term")]
    assert term and term[0]["rho_c"] == ct["rho_c"]
    # the floor is decided without the core term: the same radius at any amplitude, and the term affine in it
    asm2 = _asm(dict(a_core=0.04), core_radius="floor")
    assert asm2["core"]["rho_floor"] == core["rho_floor"] and asm2["core_term"]["rho_c"] == ct["rho_c"]
    np.testing.assert_allclose(asm2["profiles_rho"]["jdotb_core_term"], 2.0 * asm["profiles_rho"]["jdotb_core_term"],
                               rtol=1e-12, atol=1e-9 * np.max(np.abs(asm["profiles_rho"]["jdotb_core_term"])))
    # the fixed radius is the hand-set one
    fx = _asm(dict(a_core=0.02))
    assert fx["core_term"]["rho_c"] == CM.CORE_TERM_RHO_C and "core_radius" not in fx["core_term"]
    assert fx["core"]["rho_floor"] == core["rho_floor"]


def test_floor_radius_without_an_acting_floor_leaves_the_term_absent():
    lag, kin, src = LR._fixture_inputs()
    cfg = CM.CurrentModelSettings(r0=GEO.R0, core_radius="floor", q_floor=0.05)
    base = CM.assemble(lag, kin, src, dict(a_core=0.0), cfg, IP_MET)
    asm = CM.assemble(lag, kin, src, dict(a_core=0.02), cfg, IP_MET)
    assert not asm["core"]["acted"]
    assert asm["core_term"]["rho_c"] is None and "absent_reason" in asm["core_term"]
    assert asm["currents_A"]["core_term"] == 0.0
    np.testing.assert_array_equal(asm["jphi"], base["jphi"])


def test_negative_amplitude_hollows_the_core_with_zero_net_current():
    pos, neg, zero = _asm(dict(a_core=0.02)), _asm(dict(a_core=-0.02)), _asm(dict(a_core=0.0))
    assert abs(neg["currents_A"]["core_term"]) < 1e-8 * IP_MET
    np.testing.assert_allclose(neg["profiles_rho"]["jdotb_core_term"], -pos["profiles_rho"]["jdotb_core_term"],
                               rtol=0, atol=1e-12 * np.max(np.abs(pos["profiles_rho"]["jdotb_core_term"])))
    assert neg["profiles_rho"]["jdotb"][0] < zero["profiles_rho"]["jdotb"][0] < pos["profiles_rho"]["jdotb"][0]
    assert neg["q_model"]["q"][0] > zero["q_model"]["q"][0] > pos["q_model"]["q"][0]


# ------------------------------------------------------------------ the named variants
def test_core_mode_without_a_variant_is_unchanged():
    fs, ms = FIT.core_mode_settings()
    assert fs.bound_handling == "active_set" and fs.free == FREE_CORE and fs.core_bounds == "positive"
    assert ms.floor_mixing == "tapered" and ms.floor_edge == "sharp" and ms.core_radius == "fixed"
    fl, ml = FIT.core_mode_settings(variant="legacy")
    assert fl.as_dict() == fs.as_dict() and ml.as_dict() == ms.as_dict()


def test_clean_variant_and_overrides():
    fs, ms = FIT.core_mode_settings(variant="clean")
    assert fs.bound_handling == "none" and fs.core_bounds == "two_sided" and "a_core" in fs.free
    assert ms.floor_mixing == "none" and ms.floor_edge == "sharp" and ms.core_radius == "fixed"
    fs, ms = FIT.core_mode_settings(variant="clean", radius="floor", mixing="tapered", edge="smooth")
    assert ms.core_radius == "floor" and ms.floor_mixing == "tapered" and ms.floor_edge == "smooth"
    assert fs.bound_handling == "none" and fs.core_bounds == "two_sided"
    fs, _ = FIT.core_mode_settings(variant="clean", bound_handling="active_set")
    assert fs.bound_handling == "active_set" and fs.core_bounds == "two_sided"
    fs, ms = FIT.core_mode_settings(variant="legacy", bounds="two_sided", mixing="complete")
    assert fs.core_bounds == "two_sided" and fs.bound_handling == "active_set" and ms.floor_mixing == "complete"
    assert FIT.core_mode_options("clean") == FIT.CORE_MODE_VARIANTS["clean"]
    assert FIT.FitSettings().bound_handling == "none" and CM.CurrentModelSettings().core_radius == "fixed"


@pytest.mark.parametrize("variant, opts, match", [
    ("tidy", {}, "variant"),
    ("clean", dict(width=0.3), "unknown"),
    ("clean", dict(radius="wide"), "radius"),
    ("clean", dict(bounds="positive"), "active_set"),
    ("legacy", dict(bound_handling="none"), "active_set"),
])
def test_variant_refusals(variant, opts, match):
    with pytest.raises(ValueError, match=match):
        FIT.core_mode_settings(variant=variant, **opts)


def test_radius_floor_refused_without_the_floor():
    with pytest.raises(ValueError, match="q_floor"):
        FIT.core_mode_settings(model_settings=CM.CurrentModelSettings(core_relaxation="none"), variant="clean",
                               radius="floor")
