#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the steady-state check of a time series (``series.steady_state_check``,
a record that steers nothing): the slice's unfitted model steady state (corrections zero, the series' first-slice
core treatment) scored on the MSE chords by radius next to the slice's own result, the solver restored afterwards.
Mocked consistent solve and scorer (no solver).  Ported with the original expected values; the original's
single-slice parts are not here (single-slice fits of this package make no steady-state check), nor its refusal of
the periodic sawtooth mode (not in this build) and its ``log_strength`` parameter.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_anchor_geometry as AG
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SE
from OpenFUSIONToolkit.TokaMaker.kinetic.interfaces import ConstraintGroup, MeasurementSet


class FakeFM:
    """State = a label; a solve sets it to the solve's label and changes the probe correction."""

    def __init__(self, mse=True):
        self.state = "fit-final"
        self.n_solves = 0
        self.probe_correction = np.array([1.0, 2.0])
        groups = {"flux_loop": ConstraintGroup("flux_loop", ["a"], np.zeros(1), np.ones(1), np.ones(1, bool))}
        if mse:
            groups["mse"] = ConstraintGroup("mse", ["m0", "m1"], np.zeros(2), np.ones(2), np.ones(2, bool))
        self.ms = MeasurementSet("toy", 0.0, 0.0, groups)

    def snapshot(self):
        return dict(state=self.state)

    def restore(self, snap):
        self.state = snap["state"]


def _install(monkeypatch, ok=True, raises=False, n=4):
    seen = []

    def consistent(fm, kin, src, params, cfg, label="", **kw):
        seen.append(dict(params=dict(params), core=cfg.core_relaxation, label=label, state_before=fm.state, kw=kw))
        if raises:
            raise RuntimeError("injected")
        fm.n_solves += n
        fm.state = label
        fm.probe_correction = np.array([9.0, 9.0])
        solve = SimpleNamespace(stats={"l_i": 0.8, "q_0": 1.1})
        return CM.ConsistentResult(ok, "consistent" if ok else "max_passes", 3, {} if ok else None, {}, solve, {},
                                   0.0)

    monkeypatch.setattr(SE._cm, "consistent_solve", consistent)
    monkeypatch.setattr(SE, "mse_by_radius", lambda fm, ms: dict(state=fm.state))
    return seen


def test_series_check_is_on_by_default():
    assert SE.SeriesSettings().steady_state_check is True


def test_check_zeroes_corrections_scores_both_states_and_restores(monkeypatch):
    seen = _install(monkeypatch)
    fm = FakeFM()
    cfg = CM.CurrentModelSettings(r0=1.0)
    p = dict(CM.DEFAULT_PARAMS, a_corr=(0.01, -0.02, 0.03), s_bs=1.3)
    rec = SE.steady_state_check(fm, None, None, cfg, p, fm.ms, "x:steady_check")
    assert rec["computed"] is True and rec["status"] == "consistent"
    assert rec["own"] == dict(state="fit-final") and rec["steady_state"] == dict(state="x:steady_check")
    assert rec["l_i"] == 0.8 and rec["q_0"] == 1.1 and rec["n_solves"] == 4 and fm.n_solves == 4
    assert seen[0]["params"]["a_corr"] == (0.0, 0.0, 0.0) and seen[0]["params"]["s_bs"] == 1.3
    assert seen[0]["core"] == "q_floor"
    assert seen[0]["state_before"] == "fit-final" and "start" not in seen[0]["kw"]
    assert fm.state == "fit-final" and np.array_equal(fm.probe_correction, [1.0, 2.0])
    assert "nothing reads it" in rec["note"]


@pytest.mark.parametrize("mode", ["not_converged", "raises"])
def test_check_restores_after_a_failed_or_raising_solve(monkeypatch, mode):
    _install(monkeypatch, ok=False, raises=(mode == "raises"))
    fm = FakeFM()
    rec = SE.steady_state_check(fm, None, None, CM.CurrentModelSettings(r0=1.0), dict(CM.DEFAULT_PARAMS), fm.ms, "x")
    assert fm.state == "fit-final" and np.array_equal(fm.probe_correction, [1.0, 2.0])
    if mode == "raises":
        assert rec["computed"] is False and "RuntimeError: injected" in rec["reason"]
    else:
        assert rec["computed"] is True and rec["status"] == "max_passes" and rec["steady_state"] is None


def test_no_mse_group_makes_no_solve(monkeypatch):
    seen = _install(monkeypatch)
    fm = FakeFM(mse=False)
    rec = SE.steady_state_check(fm, None, None, CM.CurrentModelSettings(r0=1.0), dict(CM.DEFAULT_PARAMS), fm.ms, "x")
    assert rec == dict(computed=False, reason="no MSE group at this slice") and not seen and fm.n_solves == 0


def test_series_wrapper_uses_the_first_slice_core(monkeypatch):
    seen = _install(monkeypatch)
    fm = FakeFM()
    sl = SimpleNamespace(measurements=fm.ms, kinetics=None, sources=None, label="s3")
    cfg = CM.CurrentModelSettings(r0=1.0, core_relaxation="none")
    rec = SE._steady_state_check(fm, sl, cfg, SE.SeriesSettings())
    assert rec["computed"] is True and seen[0]["core"] == SE.FIRST_SLICE_CORE["q_floor"]
    assert seen[0]["label"] == "s3:steady_check" and fm.state == "fit-final"
    rec = SE._steady_state_check(fm, sl, CM.CurrentModelSettings(r0=1.0), SE.SeriesSettings(sawtooth="off"))
    assert rec["computed"] is True and seen[1]["core"] == SE.FIRST_SLICE_CORE["off"] == "none"


def test_series_wrapper_uses_the_floor_variant_of_the_intervals(monkeypatch):
    """The check's steady state is made with the q floor variant of the series' intervals (the same current-model
    settings): on the corrected state with fraction 0.8 and tapered mixing it is assembled with those settings and the
    record says so; the default floor records nothing of it."""
    seen = []

    def consistent(fm, kin, src, params, cfg, label="", **kw):
        seen.append(cfg)
        fm.n_solves += 1
        return CM.ConsistentResult(True, "consistent", 1, {}, {}, SimpleNamespace(stats={}), {}, 0.0)

    monkeypatch.setattr(SE._cm, "consistent_solve", consistent)
    monkeypatch.setattr(SE, "mse_by_radius", lambda fm, ms: dict(state=fm.state))
    fm = FakeFM()
    sl = SimpleNamespace(measurements=fm.ms, kinetics=None, sources=None, label="s1")
    cfg = CM.CurrentModelSettings(r0=1.0, floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered")
    rec = SE._steady_state_check(fm, sl, cfg, SE.SeriesSettings())
    c = seen[0]
    assert (c.core_relaxation, c.floor_state, c.floor_fraction, c.floor_fraction_mixing) == ("q_floor", "corrected",
                                                                                             0.8, "tapered")
    assert SE.floor_options(c) == SE.floor_options(cfg)
    assert rec["floor_variant"]["floor_state"] == "corrected" and rec["floor_variant"]["floor_fraction"] == 0.8
    plain = SE._steady_state_check(fm, sl, CM.CurrentModelSettings(r0=1.0), SE.SeriesSettings())
    assert "floor_variant" not in plain


# ============================================================== unfitted parameters, reference boundary, on every slice
class _MovedTargetFM(FakeFM):
    """:class:`FakeFM` with an anchor target moved off the slice's reference boundary (by a fit)."""

    def __init__(self):
        super().__init__()
        self.reference_boundary = np.zeros((8, 2))
        self.target = self.reference_boundary + 0.01

    def anchor_target(self):
        return self.target.copy()

    def set_anchor_target(self, b):
        self.target = np.array(b, float)


def test_series_check_solves_the_unfitted_state_on_the_reference_boundary_and_puts_everything_back(monkeypatch):
    """The series' check evaluates the unfitted parameters (no corrections, no core conductivity correction, pressure
    factor 1, no Ip offset) with the slice's reference boundary as the anchor target; the moved target, the solver's
    state and its probe correction are put back afterwards, also after a raising solve.  The record states the
    parameters evaluated in full, the core record of the check's own assembly (whether its floor acted) and |q_0|
    (the solver's q_0 carries the sign of B_T)."""
    seen = []
    core = dict(core_relaxation="q_floor", acted=True, rho_floor=0.3)

    def consistent(fm_, kin, src, params, cfg, label="", **kw):
        seen.append(dict(params=dict(params), target=fm_.anchor_target()))
        fm_.state, fm_.probe_correction = label, np.array([9.0, 9.0])
        fm_.n_solves += 2
        return CM.ConsistentResult(True, "consistent", 3, dict(core=core), {},
                                   SimpleNamespace(stats={"l_i": 0.8, "q_0": -1.1}), {}, 0.0)

    monkeypatch.setattr(SE._cm, "consistent_solve", consistent)
    monkeypatch.setattr(SE, "mse_by_radius", lambda fm, ms: dict(state=fm.state))
    fm = _MovedTargetFM()
    moved = fm.anchor_target()
    sl = SimpleNamespace(measurements=fm.ms, kinetics=None, sources=None, label="s2")
    rec = SE._steady_state_check(fm, sl, CM.CurrentModelSettings(r0=1.0), SE.SeriesSettings())
    assert seen[0]["params"] == dict(a_corr=(0.0,) * CM.N_CORRECTIONS)
    assert np.array_equal(seen[0]["target"], fm.reference_boundary)
    assert np.array_equal(fm.anchor_target(), moved) and fm.state == "fit-final"
    assert np.array_equal(fm.probe_correction, [1.0, 2.0])
    assert rec["parameters"] == CM.full_params({}) and "a_eta" not in rec["parameters"]
    assert rec["core"] == core and rec["q_0"] == -1.1 and rec["q_0_abs"] == 1.1
    assert rec["anchor_target"]["moved_target_put_back"] is True
    # a raising solve: everything is put back as well
    monkeypatch.setattr(SE._cm, "consistent_solve", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected")))
    rec = SE._steady_state_check(fm, sl, CM.CurrentModelSettings(r0=1.0), SE.SeriesSettings())
    assert rec["computed"] is False and "injected" in rec["reason"]
    assert np.array_equal(fm.anchor_target(), moved) and fm.state == "fit-final"



def test_series_check_scores_the_clean_reference_anchor_when_a_fit_dropped_rows(monkeypatch):
    """Rows near the X-point that a fit removed (``anchor_xpoint_points="drop"``) are suspended for the check's solve
    (every row of the reference boundary at the weight of all rows) and put back afterwards, also after a raising
    solve; the record says so.  A forward model with every row records nothing of it."""
    monkeypatch.setattr(AG.FW._diag, "psi_n_at", lambda eq, pts: (AG.psi_n(pts), None))
    ref = AG.separatrix(n=84, scale=0.99)
    zone = np.hypot(*(ref - [AG.R0, -0.99]).T) <= 0.05
    fm = AG.model(ref, weight=3.0)
    fake = FakeFM()
    fm.state, fm.n_solves, fm.probe_correction, fm.ms = fake.state, 0, fake.probe_correction, fake.ms
    fm.snapshot = lambda: dict(state=fm.state)
    fm.restore = lambda snap: setattr(fm, "state", snap["state"])
    seen = []

    def consistent(fm_, kin, src, params, cfg, label="", **kw):
        seen.append(dict(drop=getattr(fm_, "_anchor_drop", None), weight=fm_._iso["weight"], points=fm_._iso["points"].copy()))
        fm_.state = label
        fm_.n_solves += 1
        return CM.ConsistentResult(True, "consistent", 1, {}, {}, SimpleNamespace(stats={"q_0": 1.1}), {}, 0.0)

    monkeypatch.setattr(SE._cm, "consistent_solve", consistent)
    monkeypatch.setattr(SE, "mse_by_radius", lambda fm_, ms: dict(state=fm_.state))
    sl = SimpleNamespace(measurements=fm.ms, kinetics=None, sources=None, label="s2")
    rec = SE._steady_state_check(fm, sl, CM.CurrentModelSettings(r0=1.0), SE.SeriesSettings())
    assert "dropped_rows_put_back" not in rec["anchor_target"]
    fm.set_anchor_target(ref + 1.0e-3)
    fm.set_anchor_drop(zone)
    dropped = dict(weight=fm._iso["weight"], points=fm._iso["points"].copy())
    rec = SE._steady_state_check(fm, sl, CM.CurrentModelSettings(r0=1.0), SE.SeriesSettings())
    assert seen[-1]["drop"] is None and seen[-1]["weight"] == 3.0
    assert np.array_equal(seen[-1]["points"], ref[::4]) and seen[0]["weight"] == 3.0
    assert rec["anchor_target"]["dropped_rows_put_back"] is True and rec["anchor_target"]["moved_target_put_back"]
    assert np.array_equal(fm._anchor_drop, zone) and fm._iso["weight"] == dropped["weight"]
    assert np.array_equal(fm._iso["points"], dropped["points"]) and fm.state == "fit-final"
    monkeypatch.setattr(SE._cm, "consistent_solve", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected")))
    rec = SE._steady_state_check(fm, sl, CM.CurrentModelSettings(r0=1.0), SE.SeriesSettings())
    assert rec["computed"] is False and np.array_equal(fm._anchor_drop, zone)
    assert fm._iso["weight"] == dropped["weight"] and np.array_equal(fm._iso["points"], dropped["points"])


def test_series_check_takes_the_unfitted_parameters_on_every_slice(monkeypatch):
    """In a series whose first-slice fit and filter fits carry corrections and a core conductivity correction, the
    check of every slice (the first and the later ones) is handed the unfitted parameters, never the prediction's;
    with the check on, every other entry of the series record is that of the check off."""
    import test_TokaMaker_kinetic_series_corrected_floor as CF
    handed = []
    ms = FakeFM().ms
    real = SE._steady_state_check

    def with_mse(fm_, sl, cfg, s, *more):           # the mocked slices have no measurements: give them MSE chords
        return real(fm_, SimpleNamespace(measurements=ms, kinetics=sl.kinetics, sources=sl.sources, label=sl.label),
                    cfg, s, *more)

    def spy(fm_, kin, src, cfg, params, ms_, label):
        handed.append(dict(label=label, params=dict(params)))
        return dict(computed=True, spy=label)

    monkeypatch.setattr(SE, "_steady_state_check", with_mse)
    monkeypatch.setattr(SE, "steady_state_check", spy)
    cfg = CF._cfg()
    on = CF._series(monkeypatch, cfg, CF.SD.IP0, CF.ETA, refit=(CF.AMPS, 0.0, CF.ETA), n=3, check=True)[0]
    assert [h["label"] for h in handed] == ["s0:steady_check", "s1:steady_check", "s2:steady_check"]
    assert all(h["params"] == {} for h in handed), handed
    assert all(r["steady_state_check"]["computed"] for r in on["slices"])
    off = CF._series(monkeypatch, cfg, CF.SD.IP0, CF.ETA, refit=(CF.AMPS, 0.0, CF.ETA), n=3)[0]

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if "wall" not in k and k not in ("steady_state_check", "settings")}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    assert repr(strip(on)) == repr(strip(off))
