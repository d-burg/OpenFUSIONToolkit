#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""The axis-q record of the final Jacobian (``fit.q_axis_uncertainty_record``, ``record["q_axis_uncertainty"]``) on a
mocked forward model (no OFT).

The forward model is linear in two parameters, ``s_bs`` (with a prior) and ``ip_rel`` (no prior row; the Ip row is its
datum): data rows ``r = A (s_bs - TRUE) + B + C x`` with ``x = ip_rel / SIG_IP`` on four flux loops and four MSE
chords, and the Ip row ``x - Z_IP``.  Each solved state's axis q and traced q minimum are linear in the parameters
(:data:`G_Q0`, :data:`G_QMIN`): the closed-form axis q of a state copy is replaced by that function of the copy's
parameters (``fit._state_axis_q``), the traced q of the consistent solve's own result carries the q minimum.  So the
forward differences of the final Jacobian give the exact derivatives (to round-off), and the record can be checked
against known values.

Checked:
(a) per column of the final Jacobian: the column state's |q0| and q_min, d|q0|/dtheta and dq_min/dtheta equal to
    :data:`G_Q0` and :data:`G_QMIN`; the column's rows by fit group: their norms and their products with the center's
    residuals equal those of the returned Jacobian's rows, with MSE split into the inner chords (|R - R_axis| below
    the first edge of the series' MSE radial classes) and the rest by the axis radius of the center's state;
(b) the record steers nothing and solves nothing: with the axis-q capture replaced by one that captures nothing, the
    consistent solves (labels, parameters, starting states, in order), the snapshots and restores of the forward
    model, the returned status, parameters, sigmas, covariance, chi^2 and number of solves are the same, and the record
    is the same apart from its ``q_axis_uncertainty`` entry;
(c) a fit with no final Jacobian (no free parameter) states so (``computed`` False and the reason);
(d) the uncertainty: q0_sigma = sqrt(g^T C g) with the returned covariance, the prior-only sigma over the parameters
    with a prior row (the one without is named and its part of the posterior variance stated, consistent with the
    shares), no ratio of the two, the variance shares (summing to 1), each parameter's marginal variance and the
    dominant parameter (the largest positive share); the same for q_min; parameters without a derivative or with a
    non-finite covariance row are left out and named; a parameter on a bound without the active-set handling is
    named.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SER
from OpenFUSIONToolkit.TokaMaker.kinetic.interfaces import ConstraintGroup, MeasurementSet

FL = ["a", "b", "c", "d"]
MSE = ["m1", "m2", "m3", "m4"]
#: chord radii [m] and the axis radius of every state: |R - R_axis| = 0.05, 0.10 (inner), 0.30, 0.50 (the rest)
MSE_R = np.array([1.75, 1.80, 2.00, 2.20])
R_AXIS = 1.70
A = np.array([2.0, -1.0, 0.5, 3.0, 0.7, -0.4, 1.1, 0.2])
B = np.array([0.3, -0.2, 0.1, 0.05, -0.1, 0.2, 0.0, 0.15])
C_IP = np.array([0.4, -0.3, 0.2, 0.6, 0.1, -0.2, 0.3, 0.05])
TRUE = 2.0
SIG_IP = 0.01
Z_IP = 1.7
#: |q0| and q_min of a state: Q0 + G . (s_bs, ip_rel)
Q0, G_Q0 = 0.95, np.array([0.04, -1.5])
QMIN, G_QMIN = 0.90, np.array([0.03, -1.2])
SPEC = dict(prior=(1.5, 1.0), bounds=(0.0, 10.0), step0=0.1, unit="1", note="the mocked model's parameter")


class FakeFM:
    def __init__(self):
        self.state = None
        self.n_solves = 0
        self.probe_correction = np.zeros(0)
        self.gs = None
        self.log = []
        self.ms = MeasurementSet("toy", 0.0, 0.0, {
            "flux_loop": ConstraintGroup("flux_loop", FL, np.zeros(4), np.ones(4), np.ones(4, bool)),
            "mse": ConstraintGroup("mse", MSE, np.zeros(4), np.ones(4), np.ones(4, bool),
                                   geometry={"r": MSE_R, "z": np.zeros(4)}, meta={"er_corrected": True}),
            "ip": ConstraintGroup("ip", ["ip"], np.array([1.0]), np.array([SIG_IP]), np.array([True]))})
        self.rows_record = {"coils": {"per_coil": {}}}

    def snapshot(self):
        self.log.append(("snapshot", self.state))
        return dict(state=self.state)

    def restore(self, snap):
        self.log.append(("restore", snap["state"]))
        self.state = snap["state"]

    def settings_record(self):
        return {"settings": {"mock": True}, "n_solves": self.n_solves}

    def boundary_distance(self):
        return {"rms_m": 0.0}


def _q_of(state, g, q):
    return None if state is None else float(q + g @ np.asarray(state, float))


def _install(monkeypatch, fm, capture=True):
    """The linear mock; ``capture=False`` replaces the axis-q capture by one that captures nothing."""
    monkeypatch.setitem(FIT.PARAMETERS, "s_bs", dict(SPEC))

    def consistent(fm_, kin, src, params, cfg, start, label, initial_profiles=None):
        fm_.n_solves += 3
        th = (params["s_bs"], CM.full_params(params)["ip_rel"])
        fm_.log.append(("solve", label, th, None if start is None else start["state"]))
        fm_.state = th
        solve = SimpleNamespace(stats={"q_0": 1.0}, status="converged",
                                record={"policy": {"verification": {"verdict": "PASS"}}})
        lag = {"phys": {"q": np.array([_q_of(th, G_QMIN, QMIN) + 0.2, _q_of(th, G_QMIN, QMIN),
                                       _q_of(th, G_QMIN, QMIN) + 1.5])}}
        return CM.ConsistentResult(True, "consistent", 3, {"fractions": {}}, lag, solve,
                                   {"passes": [], "reason": None}, 0.01)

    def residual_vector(fm_, ms, groups, settings, roles):
        th, ip = fm_.state
        x = ip / SIG_IP
        r = A * (th - TRUE) + B + C_IP * x
        idx = [("flux_loop", s) for s in FL] + [("mse", s) for s in MSE]
        return (np.concatenate((r, [x - Z_IP])), idx + [("ip", "ip")],
                SimpleNamespace(model={}, excluded={}, notes=[]))

    def state_axis_q(fm_, snap):
        return dict(q0=_q_of(snap["state"], G_Q0, Q0), R0=R_AXIS, Z0=0.0)

    monkeypatch.setattr(FIT, "_consistent", consistent)
    monkeypatch.setattr(FIT, "residual_vector", residual_vector)
    monkeypatch.setattr(FIT, "score", lambda *a, **k: SimpleNamespace(model={}, excluded={}, notes=[]))
    monkeypatch.setattr(FIT, "chi2_under_sigma_convention", lambda tab: {"total": (0.0, 0, 0.0)})
    monkeypatch.setattr(FIT, "constraints_table", lambda *a, **k: {})
    monkeypatch.setattr(FIT, "_state_axis_q", state_axis_q)
    if not capture:
        monkeypatch.setattr(FIT, "_column_axis_q", lambda *a, **k: {})


def _fit(fm, free=("s_bs",)):
    kin, src = SimpleNamespace(source="toy"), SimpleNamespace(source="toy", convention={})
    cfg = CM.CurrentModelSettings(r0=1.0)
    st = FIT.FitSettings(anchor_follow=False, free=free, fit_groups=("flux_loop", "mse", "ip"))
    return FIT.reconstruct(fm, kin, src, cfg, st, params0=dict(s_bs=0.5))


def test_columns_give_the_axis_q_derivatives_and_the_rows_by_group(monkeypatch):
    fm = FakeFM()
    _install(monkeypatch, fm)
    out = _fit(fm)
    assert out.status in FIT.CONVERGED_STATUSES and out.free == ["s_bs", "ip_rel"]
    q = out.record["q_axis_uncertainty"]
    assert q["computed"] is True and q["free"] == ["s_bs", "ip_rel"] and q["rule"] == FIT.Q_AXIS_COLUMNS_RULE
    th = out.theta
    assert q["q0"] == pytest.approx(Q0 + G_Q0 @ th, rel=1e-12)
    assert q["q_min"] == pytest.approx(QMIN + G_QMIN @ th, rel=1e-12)
    assert q["dq0_dtheta"] == pytest.approx(list(G_Q0), rel=1e-6)
    assert q["dq_min_dtheta"] == pytest.approx(list(G_QMIN), rel=1e-6)
    assert q["r_axis_m"] == R_AXIS and q["mse_inner_edge_m"] == SER.MSE_RADIAL_CLASSES_M[0]
    assert q["groups"] == ["flux_loop", "mse_inner", "mse_rest", "ip", "mse"]
    # the returned Jacobian's columns (the linear model's): rows by group against the record
    Jx = np.concatenate((A, [0.0]))
    Jip = np.concatenate((C_IP, [1.0])) / SIG_IP
    center = out.record["center"]
    r = np.asarray(center["r_data"])
    rows = dict(flux_loop=slice(0, 4), mse_inner=slice(4, 6), mse_rest=slice(6, 8), ip=slice(8, 9), mse=slice(4, 8))
    for col, Jc, name in zip(q["columns"], (Jx, Jip), ("s_bs", "ip_rel")):
        assert col["name"] == name and col["captured"] is True and col["step"] > 0
        th_c = th.copy()
        th_c[out.free.index(name)] += col["step"]
        assert col["q0"] == pytest.approx(Q0 + G_Q0 @ th_c, rel=1e-12)
        assert col["q_min"] == pytest.approx(QMIN + G_QMIN @ th_c, rel=1e-12)
        assert set(col["norm_by_group"]) == set(rows) and set(col["gradient_by_group"]) == set(rows)
        for g, sl in rows.items():
            assert col["norm_by_group"][g] == pytest.approx(np.linalg.norm(Jc[sl]), rel=1e-6), (name, g)
            assert col["gradient_by_group"][g] == pytest.approx(Jc[sl] @ r[sl], rel=1e-6, abs=1e-9), (name, g)
        assert col["norm"] == pytest.approx(np.linalg.norm(Jc), rel=1e-6)


def _strip(o):
    """``o`` without wall-clock entries, the fit's center and the new record (for a comparison of the rest)."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items()
                if "wall" not in str(k) and k not in ("center", "q_axis_uncertainty")}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    return o


def test_the_record_steers_nothing_and_solves_nothing(monkeypatch):
    fa = FakeFM()
    _install(monkeypatch, fa)
    a = _fit(fa)
    fb = FakeFM()
    _install(monkeypatch, fb, capture=False)
    b = _fit(fb)
    assert fa.log == fb.log
    assert a.status == b.status and a.free == b.free
    for k in ("theta", "sigma", "covariance"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert repr(a.chi2) == repr(b.chi2)
    assert a.record["n_solves"] == b.record["n_solves"] == fa.n_solves == fb.n_solves
    assert repr(_strip(a.record)) == repr(_strip(b.record))
    # without captured values the record has no derivatives
    assert b.record["q_axis_uncertainty"]["dq0_dtheta"] == [None, None]
    assert a.record["q_axis_uncertainty"]["dq0_dtheta"] == pytest.approx(list(G_Q0), rel=1e-6)


def test_a_fit_without_a_final_jacobian_says_so(monkeypatch):
    fm = FakeFM()
    _install(monkeypatch, fm)
    kin, src = SimpleNamespace(source="toy"), SimpleNamespace(source="toy", convention={})
    st = FIT.FitSettings(anchor_follow=False, free=(), ip_target="measured", fit_groups=("flux_loop", "mse", "ip"))
    out = FIT.reconstruct(fm, kin, src, CM.CurrentModelSettings(r0=1.0), st, params0=dict(s_bs=0.5))
    assert out.status == "no_free_parameters"
    q = out.record["q_axis_uncertainty"]
    assert q["computed"] is False and "no final Jacobian" in q["reason"]


def test_sigma_from_the_posterior_and_from_the_priors(monkeypatch):
    """q0_sigma = sqrt(g^T C g) with the returned covariance; the prior-only sigma over the parameters with a prior row
    (``ip_rel`` has none: left out and named, its posterior part stated); the variance shares sum to 1."""
    fm = FakeFM()
    _install(monkeypatch, fm)
    out = _fit(fm)
    q = out.record["q_axis_uncertainty"]
    C = np.asarray(out.covariance)
    for pre, g in (("q0", G_Q0), ("q_min", G_QMIN)):
        gg = np.asarray(q["dq0_dtheta" if pre == "q0" else "dq_min_dtheta"], float)
        assert gg == pytest.approx(g, rel=1e-6)
        var = gg @ C @ gg
        assert q[f"{pre}_sigma"] == pytest.approx(np.sqrt(var), rel=1e-12)
        assert q[f"{pre}_sigma_prior"] == pytest.approx(abs(gg[0]) * SPEC["prior"][1], rel=1e-12)
        assert f"{pre}_sigma_ratio" not in q
        sh = q[f"{pre}_variance_share"]
        assert set(sh) == {"s_bs", "ip_rel"} and sum(sh.values()) == pytest.approx(1.0, rel=1e-12)
        assert sh["s_bs"] == pytest.approx(gg[0] * (C @ gg)[0] / var, rel=1e-12)
        assert q[f"{pre}_dominant_parameter"] == max((k for k in sh if sh[k] > 0), key=lambda k: sh[k])
        d = q[f"{pre}_sigma_detail"]
        assert d["prior_excluded"] == ["ip_rel"] and d["left_out"] == {}
        assert d["variance_no_prior_part"] == pytest.approx(sh["ip_rel"] * var, rel=1e-12)
        assert d["variance_marginal"] == pytest.approx(dict(s_bs=gg[0] ** 2 * C[0, 0], ip_rel=gg[1] ** 2 * C[1, 1]),
                                                       rel=1e-12)
    assert "on_bound_unhandled" not in q
    assert q["prior_sigma"] == [SPEC["prior"][1], None]
    assert q["sigma_rule"] == FIT.Q_AXIS_SIGMA_RULE
    assert "WITHIN THE CHOSEN MODEL" in FIT.Q_AXIS_SIGMA_RULE and "does not include" in FIT.Q_AXIS_SIGMA_RULE


def test_linear_sigma_leaves_out_and_names_what_it_cannot_use():
    names = ["a", "b", "c"]
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, np.nan]])
    out = FIT._linear_sigma(names, [2.0, None, 1.0], cov, [0.5, 1.0, 1.0])
    assert out["sigma"] == pytest.approx(2.0 * 0.2, rel=1e-12) and out["sigma_prior"] == pytest.approx(1.0, rel=1e-12)
    assert set(out["left_out"]) == {"b", "c"} and out["variance_share"] == {"a": 1.0}
    none = FIT._linear_sigma(names, [None, None, None], cov, [0.5, 1.0, 1.0])
    assert none["sigma"] is None and none["reason"]


def test_linear_sigma_under_anticorrelation_names_a_positive_contributor_and_consistent_parts():
    """Anticorrelated parameters: the signed shares leave [0, 1] (one negative: its covariance with the others reduces
    the variance).  The dominant parameter is the largest positive share, never the negative one; each parameter's
    marginal variance g_j^2 C_jj is stated beside its share; the part of the parameters without a prior row is the sum
    of their shares times the variance (cross terms included), so it is never larger than what the shares give."""
    names = ["a", "b", "c"]
    C = np.array([[2.0, 1.9, -1.5], [1.9, 2.0, -1.5], [-1.5, -1.5, 1.2]])
    g = [0.7, 0.7, 1.0]
    assert np.all(np.linalg.eigvalsh(C) > 0)
    out = FIT._linear_sigma(names, g, C, [1.0, 1.0, None])
    gv = np.asarray(g)
    var = gv @ C @ gv
    sh = out["variance_share"]
    assert out["variance"] == pytest.approx(var, rel=1e-12) and sum(sh.values()) == pytest.approx(1.0, rel=1e-12)
    assert sh["c"] < 0 < sh["a"] and sh["a"] > 1.0 and abs(sh["c"]) > abs(sh["a"])
    assert out["dominant_parameter"] in ("a", "b") and sh[out["dominant_parameter"]] == max(sh.values())
    assert out["variance_marginal"] == pytest.approx(dict(a=0.98, b=0.98, c=1.2), rel=1e-12)
    assert out["prior_excluded"] == ["c"] and out["variance_no_prior_part"] == pytest.approx(sh["c"] * var, rel=1e-12)
    assert "sigma_ratio" not in out
    # no positive share (zero derivatives): no dominant parameter
    assert FIT._linear_sigma(names, [0.0, 0.0, 0.0], C, [1.0, 1.0, None])["dominant_parameter"] is None


def test_a_parameter_on_a_bound_without_the_active_set_handling_is_named(monkeypatch):
    """Under ``bound_handling="none"`` a parameter on its bound keeps its unconstrained covariance in q0_sigma: the
    record names it (``on_bound_unhandled``); under ``"active_set"`` (its row pinned and left out) and off the bounds it
    names none."""
    fm = FakeFM()
    _install(monkeypatch, fm)
    names = ["s_bs", "ip_rel"]
    J = np.eye(2)
    center = dict(theta=np.zeros(2))
    q = FIT.q_axis_uncertainty_record(names, J, None, None, None, None)
    assert q["computed"] is False and "on_bound_unhandled" not in q
    rec = _fit(fm).record["q_axis_uncertainty"]
    assert "on_bound_unhandled" not in rec
    called = {}
    base = FIT.q_axis_uncertainty_record

    def spy(*a, **k):
        called.update(bound_handling=k.get("bound_handling"), on_bound=list(k.get("on_bound")))
        return base(*a, **k)

    monkeypatch.setattr(FIT, "q_axis_uncertainty_record", spy)
    _fit(fm)
    assert called["bound_handling"] == "none" and called["on_bound"] == []
    out = base(names, J, center, {0: dict(step=0.1, q0=1.1, q_min=1.0), 1: dict(step=0.1, q0=1.0, q_min=1.0)},
               dict(q0=1.0, q_min=1.0), None, cov=np.eye(2), prior_sigma=[0.5, None], bound_handling="none",
               on_bound=["s_bs"])
    assert out["on_bound_unhandled"] == ["s_bs"]
    out = base(names, J, center, {0: dict(step=0.1, q0=1.1, q_min=1.0), 1: dict(step=0.1, q0=1.0, q_min=1.0)},
               dict(q0=1.0, q_min=1.0), None, cov=np.eye(2), prior_sigma=[0.5, None], bound_handling="active_set",
               on_bound=["s_bs"])
    assert "on_bound_unhandled" not in out
