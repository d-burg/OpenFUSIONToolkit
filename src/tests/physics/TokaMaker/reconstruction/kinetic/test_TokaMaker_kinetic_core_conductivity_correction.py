#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, optional core conductivity correction (one amplitude ``a_eta``).

Checked on the analytic separatrix-like fixture of ``test_TokaMaker_kinetic_current_model_corrections``:
  1. Defaults and explicit ``a_eta=0`` are bitwise identical to the unmodified assembly, and no
     ``conductivity_correction`` record is written unless ``a_eta`` is in use.
  2. ``mean_parallel_conductivity`` returns a positive ``sigma_bar`` and ``eta_star = 1 / sigma_bar``, and
     ``conductivity_correction`` equals ``1 / (d + sqrt(eta_neo^2 + d^2))`` (``d = a_eta * eta_star``) for amplitudes of
     both signs while keeping the radial ordering of ``sigma_neo(rho)``.
  3. A positive ``a_eta`` raises core q above 1 so that ``floor_state="corrected"`` stops acting, and the monotone
     act / no-act boundary is crossed continuously (the region shrinks to 0, the state jump vanishes with the step).
  4. Where the non-inductive current leaves the unfloored corrected state reversed-shear at the crossing,
     ``floor_state="corrected"`` shows its documented ``"axis" -> "off_axis"`` branch transition.
  5. Refusals: a non-finite or non-numeric ``a_eta``, and ``a_eta`` with ``a_core`` both free.
"""
import numpy as np
import pytest

import test_TokaMaker_kinetic_current_model_corrections as T
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT

IP_LOW_Q = 2.2 * T.IP0
AMPS = (0.03, -0.02, 0.01)


def _cfg(**kw):
    return CM.CurrentModelSettings(r0=T.GEO.R0, **kw)


def _asm(params, ip=IP_LOW_Q, **kw):
    lag, kin, src = T._fixture_inputs()
    return CM.assemble(lag, kin, src, params, _cfg(**kw), ip)


def test_defaults_and_zero_a_eta_are_bitwise_identical():
    a = _asm(dict(a_corr=AMPS))
    assert "conductivity_correction" not in a
    assert "a_eta" not in CM.full_params({})

    c = _asm(dict(a_corr=AMPS, a_eta=0.0))
    assert np.array_equal(a["state"].psi, c["state"].psi)
    assert np.array_equal(a["jphi"], c["jphi"])
    assert c["conductivity_correction"]["a_eta"] == 0.0
    assert c["conductivity_correction"]["eta_ratio_eff_to_neo_axis"] == 1.0


@pytest.mark.parametrize("a_eta", [-2.0, -0.5, 0.0, 0.5, 1.5, 3.0])
def test_series_formula_equivalence_and_monotonicity(a_eta):
    lag, _, _ = T._fixture_inputs()
    cfg = _cfg()
    sig_neo = np.asarray(lag["sigma"], float)
    assert np.all(np.diff(sig_neo) < 0.0)
    mc = CM.mean_parallel_conductivity(lag, cfg)
    assert mc["eta_star"] == pytest.approx(1.0 / mc["sigma_bar"], rel=1e-14)
    out = CM.conductivity_correction(lag, cfg, a_eta)
    sig_eff = out["sigma"]
    assert np.all(np.isfinite(sig_eff)) and np.all(sig_eff > 0.0)
    # the radial ordering of sigma_neo is kept for every amplitude
    assert np.all(np.diff(sig_eff) < 0.0)
    # the same function as 1 / (d + sqrt(eta_neo^2 + d^2))
    d = a_eta * mc["eta_star"]
    eta_neo = 1.0 / sig_neo
    sig_ref = 1.0 / (d + np.sqrt(eta_neo ** 2 + d ** 2))
    assert np.allclose(sig_eff, sig_ref, rtol=1e-13, atol=0.0)


def test_correction_lifts_q_above_one_under_corrected_floor():
    kw = dict(floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered", n_cells=32)
    base = _asm({}, ip=1.8 * T.IP0, **kw)
    assert base["core"]["acted"]

    lifted = _asm(dict(a_eta=3.0), ip=1.8 * T.IP0, **kw)
    assert not lifted["core"]["acted"]
    assert lifted["q_model"]["q"][0] > 1.0

    neg = _asm(dict(a_eta=-2.0), ip=1.8 * T.IP0, **kw)
    assert np.all(np.isfinite(neg["jphi"]))
    assert neg["conductivity_correction"]["sigma_axis_eff"] > neg["conductivity_correction"]["sigma_axis_neo"]


def test_correction_monotone_act_boundary_continuity():
    kw = dict(floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered", n_cells=32)
    ip_use = 1.5 * T.IP0
    amps_mono = (0.05, -0.02, 0.01)
    lo, hi = 0.0, 2.0
    assert _asm(dict(a_corr=amps_mono, a_eta=lo), ip=ip_use, **kw)["core"]["acted"]
    assert not _asm(dict(a_corr=amps_mono, a_eta=hi), ip=ip_use, **kw)["core"]["acted"]
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if _asm(dict(a_corr=amps_mono, a_eta=mid), ip=ip_use, **kw)["core"]["acted"]:
            lo = mid
        else:
            hi = mid
    plain = _asm(dict(a_corr=amps_mono, a_eta=hi), ip=ip_use, core_relaxation="none", n_cells=32)
    assert np.all(np.diff(np.asarray(plain["q_diffusion"]["q"], float)) > 0)
    a_star = 0.5 * (lo + hi)
    radii, jumps = [], []
    for d in (1e-4, 1e-6, 1e-8):
        s_act = _asm(dict(a_corr=amps_mono, a_eta=a_star - d), ip=ip_use, **kw)
        s_off = _asm(dict(a_corr=amps_mono, a_eta=a_star + d), ip=ip_use, **kw)
        assert s_act["core"]["acted"] and not s_off["core"]["acted"] and s_off["core"]["floor_branch"] == "none"
        radii.append(float(s_act["core"]["rho_floor_domain"]))
        rel = float(np.max(np.abs(s_act["state"].psi - s_off["state"].psi)) / np.ptp(s_off["state"].psi))
        jumps.append(rel)
    assert radii[0] > radii[1] > radii[2] and radii[2] < 0.01
    assert jumps[0] > jumps[1] > jumps[2] and jumps[2] < 1e-7


def test_correction_reversed_shear_off_axis_branch_record():
    kw = dict(floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered", n_cells=32)
    ip_use = 1.8 * T.IP0
    lo, hi = 0.0, 3.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if _asm(dict(a_eta=mid), ip=ip_use, **kw)["core"]["acted"]:
            lo = mid
        else:
            hi = mid
    s_act = _asm(dict(a_eta=lo), ip=ip_use, **kw)
    s_off = _asm(dict(a_eta=hi), ip=ip_use, **kw)
    assert s_act["core"]["acted"] and s_act["core"]["floor_branch"] == "axis"
    assert not s_off["core"]["acted"] and s_off["core"]["floor_branch"] == "off_axis"


def test_refusals_and_problem_setup():
    with pytest.raises(ValueError, match="a_eta and a_core"):
        FIT.FitSettings(free=("a_corr", "a_core", "a_eta"), core_bounds="two_sided")
    fs = FIT.FitSettings(free=("a_corr", "s_press", "a_eta"))
    assert FIT._expand(fs.free) == ["a_corr_0", "a_corr_1", "a_corr_2", "s_press", "a_eta"]
    assert FIT._spec("a_eta", fs)["prior"] == (0.0, 0.50)
    assert FIT._spec("a_eta", fs)["step0"] == 0.004
    assert FIT._step_cap("a_eta", fs) == 0.50
    lag, _, _ = T._fixture_inputs()
    with pytest.raises(CM.ModelFailure, match="a_eta"):
        CM.conductivity_correction(lag, _cfg(), np.nan)
    with pytest.raises(CM.ModelFailure, match="a_eta"):
        CM.conductivity_correction(lag, _cfg(), True)


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), "0.5", b"0.5"])
def test_non_numeric_amplitude_refused_through_the_assembly(bad):
    """The type check holds on the assembly path too (the parameters are converted before the correction sees them):
    a bool, a string or bytes is refused, not read as a number."""
    with pytest.raises(CM.ModelFailure, match="must be a finite number"):
        CM.full_params(dict(a_eta=bad))
    with pytest.raises(CM.ModelFailure, match="must be a finite number"):
        _asm(dict(a_eta=bad), floor_state="corrected")
    assert CM.full_params(dict(a_eta=np.float64(0.25)))["a_eta"] == 0.25
    assert CM.full_params(dict(a_eta=None))["a_eta"] == 0.0
