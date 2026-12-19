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
* Per-step axis q: every interval records, per diffusion step, the axis q of the plain steady state the floor's region
  rule saw (in step order with the per-step act and edge) and the one at the end time; their smallest distance from
  the floor is the one already recorded; the series record is otherwise unchanged.
* A filter fit that is not absorbed names its fitted values and chi^2 terms as not carried (``filter["not_carried"]``);
  an absorbed one does not; the series record is otherwise unchanged.
* Axis-q record: the first-slice fit's and every filter fit's ``q_axis_uncertainty`` are in their series records,
  and every slice states that of the fit made at it (or that there is none); the series record is otherwise
  unchanged.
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


# ============================================================== per-step axis q the floor's region rule saw
NEW_STEP_KEYS = ("q_axis_model_steady_steps", "q_axis_model_steady_end")


def test_every_step_records_the_steady_axis_q_the_region_rule_saw(monkeypatch):
    """The interval of the switch test (the floor acts on the first steps and not on the last)."""
    cfg = CF._cfg()
    out, _, _ = CF._series(monkeypatch, cfg, CF.ST.IP_LOW_Q, CF.ETA, n=2, ips=[CF.ST.IP_LOW_Q, SD.IP0])
    c = out["slices"][1]["core"]
    qs, q_end = c["q_axis_model_steady_steps"], c["q_axis_model_steady_end"]
    assert len(qs) == len(c["floor_acted_steps"]) == len(c["rho_floor_steps"]) == c["n_steps"] > 1
    assert all(isinstance(q, float) and np.isfinite(q) for q in qs + [q_end])
    assert c["floor_acted_steps"][0] and not c["floor_acted_steps"][-1]
    assert min(abs(q - cfg.q_floor) for q in qs + [q_end]) == c["q_axis_model_steady_min_abs_dev_floor"]
    # nothing else in the record changes: the record of the per-step floor without the new entries
    base = SE._step_switch_record
    monkeypatch.setattr(SE, "_step_switch_record",
                        lambda regions: {k: v for k, v in base(regions).items() if k not in NEW_STEP_KEYS})
    ref, _, _ = CF._series(monkeypatch, cfg, CF.ST.IP_LOW_Q, CF.ETA, n=2, ips=[CF.ST.IP_LOW_Q, SD.IP0])
    assert not any(k in ref["slices"][1]["core"] for k in NEW_STEP_KEYS)
    assert repr(_without(out, set(NEW_STEP_KEYS))) == repr(_without(ref, set()))


# ============================================================== a filter fit that is not absorbed
def test_a_filter_fit_that_is_not_absorbed_names_its_values_as_not_carried(monkeypatch):
    out = _series(monkeypatch, NOT_ABSORBED)
    for rec in out["slices"][1:]:
        f = rec["filter"]
        assert f["absorbed"] is False and f["not_carried"]["rule"] == SE.FILTER_NOT_CARRIED_RULE
        assert f["not_carried"]["entries"] == ["free", "theta", "sigma", "covariance", "a_corr", "a_eta",
                                               "correction_size", "chi2", "flux_offset", "ip_fit",
                                               "q_axis_uncertainty"]
        # what the rule says: the standing corrections and the correction term stay the first-slice fit's
        assert rec["standing_correction_source"] == list(CF.AMPS)
        assert rec["core_conductivity_correction"]["a_eta_carried"] == CF.ETA
    assert all("not_carried" not in r["filter"] for r in _series(monkeypatch, "converged")["slices"][1:])
    # nothing else in the record changes: the filter record without the new entry
    base = SE._filter_absorb

    def absorb(*a, **k):
        filt, res = base(*a, **k)
        filt.pop("not_carried", None)
        return filt, res

    monkeypatch.setattr(SE, "_filter_absorb", absorb)
    ref = _series(monkeypatch, NOT_ABSORBED)
    assert repr(_without(out, {"not_carried"})) == repr(_without(ref, set()))


# ============================================================== the axis-q record of every fit
#: A stand-in for the fit's axis-q record (the fit itself is mocked here); its values mark the fit it came from.
def _qa(fr, state_fn):
    return dict(computed=True, q0=0.9 if state_fn is None else 1.1, q0_sigma=0.05, free=list(fr.free))


class _PatchQ(_Patch):
    """:class:`_Patch` whose fits also carry an axis-q record (``with_q``)."""

    def __init__(self, mp, filter_status="converged", with_q=True):
        super().__init__(mp, filter_status, True)
        self.with_q = with_q

    def setattr(self, target, name, value):
        if name == "reconstruct" and self.with_q:
            inner = value

            def value(fm_, kin, src, cfg_, settings, state_fn=None, **kw):
                fr = inner(fm_, kin, src, cfg_, settings, state_fn=state_fn, **kw)
                fr.record["q_axis_uncertainty"] = _qa(fr, state_fn)
                return fr
        super().setattr(target, name, value)


def _series_q(monkeypatch, status="converged", with_q=True, **kw):
    return CF._series(_PatchQ(monkeypatch, status, with_q), CF._cfg(), SD.IP0, CF.ETA,
                      refit=(CF.AMPS, 0.0, CF.ETA), n=3, **kw)[0]


NEW_Q_KEYS = {"q_axis_uncertainty"}


@pytest.mark.parametrize("status", ["converged", NOT_ABSORBED])
def test_every_fit_and_slice_records_the_axis_q_record(monkeypatch, status):
    """The first-slice fit's and every filter fit's axis-q record are in their series records; each slice states the
    record of the fit made at it (``fit_role``).  A filter fit that is not absorbed keeps its own record in the filter
    block, with the note that it is not the slice's scored equilibrium, named among the entries not carried; the slice
    states none (``computed`` False, the reason).  The series record is otherwise unchanged."""
    out = _series_q(monkeypatch, status)
    s0 = out["slices"][0]
    assert s0["fit"]["q_axis_uncertainty"]["q0"] == 0.9
    assert s0["q_axis_uncertainty"] == dict(s0["fit"]["q_axis_uncertainty"], fit_role="first-slice fit")
    for rec in out["slices"][1:]:
        f = rec["filter"]
        assert f["q_axis_uncertainty"]["q0"] == 1.1 and f["q_axis_uncertainty"]["free"] == f["free"]
        absorbed = status == "converged"
        assert ("note" in f["q_axis_uncertainty"]) is (not absorbed)
        assert rec["q_axis_uncertainty"]["fit_role"] == ("filter fit (absorbed)" if absorbed else
                                                         "filter fit (not absorbed)")
        if not absorbed:
            assert f["q_axis_uncertainty"]["note"] == SE.Q_AXIS_UNCERTAINTY_NOT_ABSORBED
            assert "q_axis_uncertainty" in f["not_carried"]["entries"]
            assert rec["q_axis_uncertainty"] == dict(computed=False, reason=SE.Q_AXIS_UNCERTAINTY_FILTER_NOT_ABSORBED,
                                                     fit_role="filter fit (not absorbed)")
            continue
        assert {k: v for k, v in rec["q_axis_uncertainty"].items() if k != "fit_role"} == f["q_axis_uncertainty"]
    # a fit whose record holds none says so
    ref = _series_q(monkeypatch, status, with_q=False)
    assert ref["slices"][0]["fit"]["q_axis_uncertainty"]["computed"] is False
    # nothing else in the record changes
    assert repr(_without(out, NEW_Q_KEYS)) == repr(_without(ref, NEW_Q_KEYS))


def test_a_slice_without_a_fit_says_there_is_no_axis_q_record():
    assert SE._slice_q_axis_uncertainty(None, None) == dict(computed=False, reason=SE.Q_AXIS_UNCERTAINTY_NO_FIT)
    assert SE._slice_q_axis_uncertainty(None, {"q_axis_uncertainty": None}) == dict(
        computed=False, reason=SE.Q_AXIS_UNCERTAINTY_NO_FIT)
