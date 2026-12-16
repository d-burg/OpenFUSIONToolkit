#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the OPTIONAL per-amplitude prior sigma of the current corrections
(``FitSettings.correction_prior_sigma``; None by default).

Checked: the default leaves every amplitude's prior the family's and the settings record unchanged; a given sigma
replaces that amplitude's sigma only (mean, bounds and the other amplitudes unchanged), on top of a family override;
the prior rows and their Jacobian use it; refusals.
"""
import numpy as np
import pytest

from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT


def test_default_is_the_family_prior_and_the_record_is_unchanged():
    st = FIT.FitSettings()
    assert st.correction_prior_sigma is None and "correction_prior_sigma" not in st.as_dict()
    for k in range(3):
        assert FIT._spec(f"a_corr_{k}", st)["prior"] == tuple(FIT.PARAMETERS["a_corr"]["prior"])
    assert FIT.correction_prior_sigmas(st) == [FIT.PARAMETERS["a_corr"]["prior"][1]] * 3


def test_one_amplitude_takes_its_own_sigma():
    mu, sig = FIT.PARAMETERS["a_corr"]["prior"]
    st = FIT.FitSettings(correction_prior_sigma=(4.0 * sig, None, None))
    assert st.as_dict()["correction_prior_sigma"] == (4.0 * sig, None, None)
    assert FIT._spec("a_corr_0", st)["prior"] == (mu, 4.0 * sig)
    assert FIT._spec("a_corr_0", st)["bounds"] == FIT._spec("a_corr_0", FIT.FitSettings())["bounds"]
    for k in (1, 2):
        assert FIT._spec(f"a_corr_{k}", st)["prior"] == (mu, sig)
    assert FIT.correction_prior_sigmas(st) == [4.0 * sig, sig, sig]
    # on top of a family override: the amplitude's own sigma, the family's mean
    st2 = FIT.FitSettings(priors={"a_corr": (0.01, 0.05)}, correction_prior_sigma=(None, 0.03, None))
    assert [FIT._spec(f"a_corr_{k}", st2)["prior"] for k in range(3)] == [(0.01, 0.05), (0.01, 0.03), (0.01, 0.05)]
    # the prior rows and their Jacobian
    names = ["a_corr_0", "a_corr_1", "s_press"]
    th = np.array([0.04, -0.02, 1.1])
    rows, lab = FIT._prior_rows(th, names, st)
    sp = FIT._spec("s_press", st)["prior"]
    np.testing.assert_allclose(rows, [(0.04 - mu) / (4.0 * sig), (-0.02 - mu) / sig, (1.1 - sp[0]) / sp[1]],
                               rtol=1e-15)
    np.testing.assert_allclose(np.diag(FIT._prior_jac(names, st)), [1.0 / (4.0 * sig), 1.0 / sig, 1.0 / sp[1]],
                               rtol=1e-15)


def test_refusals():
    for bad in ((0.04, None), (0.04, None, None, None), (0.0, None, None), (-0.01, None, None),
                (float("nan"), None, None), (True, None, None), ("0.04", None, None)):
        with pytest.raises(ValueError, match="correction_prior_sigma"):
            FIT.FitSettings(correction_prior_sigma=bad)
