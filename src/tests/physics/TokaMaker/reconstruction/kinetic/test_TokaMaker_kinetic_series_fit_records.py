#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, record-only entries of a time series, with the equilibrium solve and the
fits mocked as in ``test_TokaMaker_kinetic_series_corrected_floor.py`` (a first-slice fit with corrections and the
correction term, a filter fit at every later slice).

* Covariance: the first-slice fit and every filter fit, absorbed or not, record the fit's own covariance under the
  single-slice record's key ``covariance`` (a square nested list in the order of ``free``); the series record is
  otherwise unchanged.
"""
import numpy as np
import pytest

import test_TokaMaker_kinetic_series_corrected_floor as CF
import test_TokaMaker_kinetic_series_driver as SD
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SE

#: A filter fit that ends without converging (the slice keeps its evolved, unfitted state).
NOT_ABSORBED = "stalled_no_significant_descent"


def _covariance(n, scale):
    """A symmetric positive-definite matrix of size ``n`` with distinct entries."""
    a = np.arange(1.0, n * n + 1.0).reshape(n, n) * 1e-4
    return scale * (a @ a.T + np.eye(n) * 1e-3)


class _Patch:
    """The test's monkeypatch, with the fit installed by ``CF._series`` wrapped: the fit returns a covariance (when
    ``covariance``) and the filter fits end ``filter_status``."""

    def __init__(self, mp, filter_status="converged", covariance=True):
        self.mp, self.status, self.cov = mp, filter_status, covariance

    def setattr(self, target, name, value):
        if name == "reconstruct":
            inner = value

            def value(fm_, kin, src, cfg_, settings, state_fn=None, **kw):
                fr = inner(fm_, kin, src, cfg_, settings, state_fn=state_fn, **kw)
                if state_fn is not None:
                    fr.status = self.status
                    fr.record["stopping_summary"] = dict(status=self.status)
                if self.cov:
                    fr.covariance = _covariance(len(fr.free), 1.0 if state_fn is None else 2.0)
                return fr
        self.mp.setattr(target, name, value)


def _series(monkeypatch, filter_status="converged", covariance=True, **kw):
    cfg = CF._cfg()
    return CF._series(_Patch(monkeypatch, filter_status, covariance), cfg, SD.IP0, CF.ETA,
                      refit=(CF.AMPS, 0.0, CF.ETA), n=3, **kw)[0]


def _without(x, keys):
    """``x`` with the entries ``keys`` (at any depth) and the timings removed."""
    if isinstance(x, dict):
        return {k: _without(v, keys) for k, v in x.items() if k not in keys and "wall" not in k}
    if isinstance(x, list):
        return [_without(v, keys) for v in x]
    return x


# ============================================================== covariance
@pytest.mark.parametrize("status", ["converged", NOT_ABSORBED])
def test_every_fit_records_its_covariance_in_the_single_slice_layout(monkeypatch, status):
    out = _series(monkeypatch, status)
    f0 = out["slices"][0]["fit"]
    np.testing.assert_array_equal(np.asarray(f0["covariance"]), _covariance(len(f0["free"]), 1.0))
    for rec in out["slices"][1:]:
        f = rec["filter"]
        assert f["absorbed"] is (status == "converged")
        cov = np.asarray(f["covariance"])
        assert cov.shape == (len(f["free"]), len(f["free"]))
        np.testing.assert_array_equal(cov, _covariance(len(f["free"]), 2.0))
    # nothing else in the record changes
    ref = _series(monkeypatch, status, covariance=False)
    assert all(r["filter"]["covariance"] is None for r in ref["slices"][1:])
    assert repr(_without(out, {"covariance"})) == repr(_without(ref, {"covariance"}))
