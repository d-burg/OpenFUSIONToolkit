#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the q floor on the corrected state in a time series
(:data:`series.CORRECTED_FLOOR_SERIES_RULE`) and the per-step region of :class:`sawtooth.ResistiveFloor` with the
floor's options, with the equilibrium solve and the fits mocked as in
``test_TokaMaker_kinetic_series_core_conductivity.py``.

* The per-step region with the floor's options (fraction 0.8, tapered mixing) is the single-slice region of the step's
  sources; a step with it is a step with that region fixed (bitwise); the floored steady state is a fixed point of a
  step (1e-9 of the span).
* A filter trial's single-slice state on the corrected floor is :func:`current_model.assemble` without a supplied
  state, bit for bit.
* A series of identical slices from a first-slice fit with corrections and the correction term ``a_eta`` stands still
  on the single-slice state of the corrected floor (fraction 0.8, tapered mixing), where the floor acts and where it
  does not; the same series split into model and standing parts (the model-state rule) drifts where the floor acts.
* A refitted correction term gives its single-slice state on the corrected floor, from which the series stands still.
* The floor switches off between steps when the sources change (Ip falls over an interval): each step's act and region
  edge and the number of switches are recorded; Ip is the interval's Ip condition on every step and the current does
  not jump at the switch (the change over the switching step is no larger than over the other steps and falls with
  the step).
* All four signs of Ip and of the toroidal field give the same states and records.
* Reversed shear (q0 above the floor, an off-axis q below it) is not flattened under the corrected floor's options.

Bounds: ``FIXED_POINT_REL`` and ``MOVES_REL`` of ``test_TokaMaker_kinetic_series_standing_corrections.py`` (round-off,
and the discrimination level of the driver tests); ``IP_REL`` round-off of the Ip condition; ``STEP_RATIO`` below.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_q_floor_continuous as QC
import test_TokaMaker_kinetic_series_driver as SD
import test_TokaMaker_kinetic_series_refusals as RF
import test_TokaMaker_kinetic_series_standing_corrections as ST
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import orientation as OR
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SE
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState

FIXED_POINT_REL = ST.FIXED_POINT_REL
MOVES_REL = ST.MOVES_REL
AMPS = ST.AMPS
ETA = 0.1                     # the size of a correction term in units of eta_star (prior sigma 0.5)
IP_REL = 1e-12                # Ip at every step against the interval's Ip condition (round-off of the edge flux)
#: The change of <J.B> over the switching step with a quarter of the step, against the step: a diffusion step's change
#: falls with the step (about a quarter at first order); a jump of the state at the switch would not fall.
STEP_RATIO = 0.5
#: The candidate floor: on the corrected state, fraction 0.8, tapered mixing.
CANDIDATE = dict(floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered")
OPTS = dict(fraction=0.8, fraction_mixing="tapered")
_gf = ST._gf


def _cfg(**kw):
    return SD._cfg(q_floor=1.0, **dict(CANDIDATE, **kw))


def _closure(lag, cfg, ip, a_eta, amps=AMPS):
    """The single-slice state of ``current_model.assemble`` on the corrected floor, made here from the steady solver:
    the floored steady state (with the floor's options) of every source (the corrections ``amps`` among them) with the
    conductivity of the correction term ``a_eta`` (None: absent).  Returns ``(state, floor acted)``."""
    rf = CurrentState.uniform_faces(cfg.n_cells)
    sig = lag["sigma"] if a_eta is None else CM.conductivity_correction(lag, cfg, a_eta)["sigma"]
    stand = sum(a * g for a, g in zip(amps, CM.correction_shapes(lag, cfg, ip)))
    sol = CM.build_solver(lag, lag["jbs"] + stand, ip, sigma=sig)
    st, rec, _ = SAW.resistive_floor_steady(sol, rf, cfg.q_floor, mixing=cfg.floor_mixing, **CM._floor_edge_kw(cfg))
    return CurrentState(rf, st.psi, st.psi_boundary, 0.0), bool(rec["acted"])


def _series(monkeypatch, cfg, ip, a_eta, refit=None, ip_sign=1.0, f0_sign=1.0, n=4, ips=None, check=False):
    """A series of ``n`` slices (Ip ``ip`` each, or ``ips``) from a mocked first-slice fit with corrections ``AMPS`` and
    the correction term ``a_eta`` whose center is the single-slice state on the corrected floor; a filter fit at every
    later slice that returns ``refit = (amps, ip_rel, a_eta)`` when given (its center evaluated as the fit evaluates
    it).  The assemblies carry their parameters and the core record of their state, as the model's assembly does."""
    lag = SD._lag()
    st0, _ = _closure(lag, cfg, ip, a_eta)
    F0 = f0_sign * abs(SD.GEO.F0)
    fm = SD.FakeFM(dict(pred=lag), F0=F0)
    fm.orientation = OR.Orientation.from_values(ip_sign, F0, source="test stand-in")

    def result(st, params):
        r = SD._result(lag, st)
        r.assembly["params"] = CM.full_params(params)
        r.assembly["core"] = (st.meta or {}).get("core")
        return r

    def consistent(fm_, kin, src, params, cfg_, ip=None, start=None, z0=None, label="", initial_profiles=None,
                   state_fn=None):
        fm_.n_solves += 1
        return result(state_fn(lag), params)

    def reconstruct(fm_, kin, src, cfg_, settings, params0=None, initial_profiles=None, label="", state_fn=None,
                    **kw):
        names = [f"a_corr_{k}" for k in range(3)]
        if state_fn is None:                                   # the first-slice fit
            p, st_c = dict(a_corr=AMPS, a_eta=a_eta), st0
        else:                                                  # a filter fit (refit)
            p = dict(a_corr=refit[0], ip_rel=refit[1], a_eta=refit[2])
            names = names + ["ip_rel"]
            st_c = SE._fit._scaled_state_fn(state_fn, p, fm_.ip_measured)(lag)
        theta = list(p["a_corr"]) + ([p["ip_rel"]] if "ip_rel" in p else []) + [p["a_eta"]]
        names = names + ["a_eta"]
        center = dict(res=result(st_c, p), snap=dict(key="pred"), probe_correction=np.zeros(0))
        specs = {nm: dict(prior=(0.0, 0.5) if nm == "a_eta" else (0.0, 0.02)) for nm in names}
        return SimpleNamespace(status="converged", theta=np.array(theta), sigma=np.full(len(names), 0.01),
                               free=names, params=dict(p), chi2={},
                               record=dict(center=center, specs=specs, n_solves=5, wall_s=0.0, iterations=[],
                                           final_stopping_tests=None, stopping_summary=dict(status="converged")))

    monkeypatch.setattr(SE._cm, "consistent_solve", consistent)
    monkeypatch.setattr(SE._fit, "reconstruct", reconstruct)
    SD._no_core_effect_record(monkeypatch)
    s = SE.SeriesSettings(initial="mse_fit", steady_state_check=check, filter=refit is not None,
                          filter_fit=SE._fit.FitSettings(anchor_follow=False))
    ips = np.full(n, ip) if ips is None else np.asarray(ips, float)
    slices = SD._slices(np.arange(n) * 0.015, ip_sign * ips, F0s=[F0] * n)
    out = SE.run_series(fm, slices, cfg, s)
    assert out["status"] == "completed", out.get("status")
    return out, st0, lag


# ============================================================== the per-step region with the floor's options
def test_per_step_region_with_the_options_is_the_single_slice_region_and_a_fixed_point():
    sol = QC._solver(QC.IP_MET)
    rf = CurrentState.uniform_faces(100)
    st_ss, rec, _ = SAW.resistive_floor_steady(sol, rf, 1.0, **OPTS)
    assert rec["floor_branch"] == "axis" and rec["acted"] and rec["floor_fraction"] == 0.8
    st0 = sol.steady_state(rf)
    for s_ in (st0, st_ss):
        mod = SAW.ResistiveFloor(sol, 1.0, **OPTS)
        info = mod.region_info(s_)
        assert info["branch"] == "axis" and info["rho_inner"] == 0.0 and info["rho_inv"] == rec["rho_floor"]
        fixed = SAW.ResistiveFloor(sol, 1.0, rho_inv=rec["rho_floor"], rho_faces=rf, **OPTS).with_solver()
        step = mod.with_solver()
        assert step.noninductive_modifier is not None              # the mixing acts on the step's region
        np.testing.assert_array_equal(step.step(s_, 1e-3).psi, fixed.step(s_, 1e-3).psi)
    st1 = SAW.ResistiveFloor(sol, 1.0, **OPTS).with_solver().step(st_ss, 1e-3)
    np.testing.assert_allclose(st1.psi - st1.psi_boundary, st_ss.psi - st_ss.psi_boundary, rtol=0,
                               atol=FIXED_POINT_REL * np.ptp(st_ss.psi))


def test_per_step_floor_with_the_options_leaves_reversed_shear_alone():
    """Reversed shear (q0 above the floor, an off-axis q below it): the corrected floor's options do not flatten it --
    the region is decided by the axis q of the steady state of the step's sources (branch "off_axis", no region) and a
    step is the plain step."""
    sol = QC._reversed_shear()
    rf = CurrentState.uniform_faces(100)
    st0 = sol.steady_state(rf)
    q = QC._fq(sol, st0)
    assert q[0] >= 1.0 > q.min()
    mod = SAW.ResistiveFloor(sol, 1.0, **OPTS)
    info = mod.region_info(st0)
    assert info["branch"] == "off_axis" and info["k"] == 0 and info["rho_inv"] is None
    ref = sol.step(st0, 1e-3).psi
    np.testing.assert_allclose(mod.with_solver().step(st0, 1e-3).psi, ref, rtol=0, atol=1e-12 * np.ptp(ref))
    s = SE.SeriesSettings()
    end, core = SE.advance_q_floor(sol, st0, 3e-3, s, 1e-3, 1.0, options=dict(mixing="none", **OPTS), corrected=True)
    assert core["n_steps_floor_acted"] == 0 and core["n_floor_switches"] == 0 and core["rho_floor_range_steps"] is None
    assert core["floor_state"] == "corrected" and core["floor_fraction"] == 0.8


# ============================================================== the trial single-slice state
@pytest.mark.parametrize("ip", [ST.IP_LOW_Q, SD.IP0], ids=["floor_acts", "floor_off"])
@pytest.mark.parametrize("a_eta", [None, ETA])
def test_trial_single_slice_state_is_the_assembly_without_a_supplied_state(ip, a_eta):
    lag, kin, src, _ = RF._assemble_inputs()
    cfg = _cfg()
    params = dict(a_corr=AMPS) if a_eta is None else dict(a_corr=AMPS, a_eta=a_eta)
    asm = CM.assemble(lag, kin, src, params, cfg, ip)
    sl = SimpleNamespace(kinetics=kin, sources=src)
    s = SE.SeriesSettings()
    rf = CurrentState.uniform_faces(cfg.n_cells)
    psi, pb, part = SE._single_slice_state(lag, sl, cfg, s, params, ip, rf)
    assert part is None
    np.testing.assert_array_equal(psi, asm["state"].psi)
    assert pb == asm["state"].psi_boundary
    assert asm["core"]["floor_state"] == "corrected" and asm["core"]["acted"] == (ip == ST.IP_LOW_Q)


# ============================================================== series of identical slices
@pytest.mark.parametrize("ip", [ST.IP_LOW_Q, SD.IP0], ids=["floor_acts", "floor_off"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_identical_slices_stand_still_on_the_corrected_floor_state(monkeypatch, ip, sign):
    a_eta = sign * ETA
    cfg = _cfg()
    out, st0, lag = _series(monkeypatch, cfg, ip, a_eta)
    span = np.ptp(_gf(st0))
    acts = _closure(lag, cfg, ip, a_eta)[1]
    assert acts == (ip == ST.IP_LOW_Q)
    assert out["floor_variant"]["floor_state"] == "corrected" and out["floor_variant"]["floor_fraction"] == 0.8
    assert out["floor_variant"]["rule"] == SE.CORRECTED_FLOOR_SERIES_RULE
    for rec in out["slices"][1:]:
        np.testing.assert_allclose(_gf(SD._state(rec["carried_state"])), _gf(st0), rtol=0,
                                   atol=FIXED_POINT_REL * span)
        c = rec["core"]
        assert c["floor_state"] == "corrected" and c["floor_fraction"] == 0.8 and c["floor_fraction_mixing"] == "tapered"
        assert c["standing_corrections"] == SE.CORRECTED_FLOOR_SERIES_RULE
        assert c["n_steps_floor_acted"] == (c["n_steps"] if acts else 0) and c["n_floor_switches"] == 0
        assert len(c["rho_floor_steps"]) == c["n_steps"] == len(c["floor_acted_steps"])
        assert (c["rho_floor_range_steps"] is not None) == acts
        assert rec["core_conductivity_correction"]["a_eta_interval"] == a_eta
    if not acts:
        return
    # discrimination: the same series under the model-state rule (split into model and standing parts) drifts
    with monkeypatch.context() as m:
        m.setattr(SE, "on_corrected", lambda s_, cfg_: False)
        drift, _, _ = _series(m, cfg, ip, a_eta)
    last = SD._state(drift["slices"][-1]["carried_state"])
    assert np.max(np.abs(_gf(last) - _gf(st0))) > MOVES_REL * span


def test_a_refitted_correction_term_gives_its_corrected_floor_state(monkeypatch):
    cfg = _cfg()
    a_new = -0.5 * ETA
    out, st0, lag = _series(monkeypatch, cfg, ST.IP_LOW_Q, ETA, refit=(AMPS, 0.0, a_new))
    ref, acts = _closure(lag, cfg, ST.IP_LOW_Q, a_new)
    span = np.ptp(_gf(ref))
    assert acts and np.max(np.abs(_gf(ref) - _gf(st0))) > MOVES_REL * span
    for k, rec in enumerate(out["slices"][1:], start=1):
        np.testing.assert_allclose(_gf(SD._state(rec["carried_state"])), _gf(ref), rtol=0, atol=FIXED_POINT_REL * span)
        assert rec["core_conductivity_correction"]["a_eta_interval"] == (ETA if k == 1 else a_new)
        assert rec["filter"]["absorbed"] and rec["filter"]["a_eta"] == a_new
    assert out["slices"][1]["filter"]["refit"]["model_change"] is True


# ============================================================== on / off between steps
def test_the_floor_switches_off_between_steps_and_the_switch_is_recorded(monkeypatch):
    """Ip falls from a value where the corrected state's floor acts to one where it does not over one interval: the
    floor acts on the first steps and not on the last; each step's act and edge and the switch are recorded."""
    cfg = _cfg()
    out, st0, lag = _series(monkeypatch, cfg, ST.IP_LOW_Q, ETA, n=2, ips=[ST.IP_LOW_Q, SD.IP0])
    c = out["slices"][1]["core"]
    acted = c["floor_acted_steps"]
    assert acted[0] and not acted[-1] and c["n_floor_switches"] >= 1
    assert c["n_floor_switches"] == sum(1 for a, b in zip(acted[:-1], acted[1:]) if a != b)
    assert c["n_steps_floor_acted"] == sum(acted)
    assert all((e is None) == (not a) for a, e in zip(acted, c["rho_floor_steps"]))
    on = [e for e in c["rho_floor_steps"] if e is not None]
    assert c["rho_floor_range_steps"] == [min(on), max(on)]


def _switch_steps(dt):
    """The interval of the switch test advanced with the per-step floor (the candidate's options) in steps of ``dt``:
    the per-step act, the states and the solver."""
    lag = SD._lag()
    cfg = _cfg()
    sig = CM.conductivity_correction(lag, cfg, ETA)["sigma"]
    stand0 = SE._standing_source(lag, cfg, ST.IP_LOW_Q, AMPS)
    stand1 = SE._standing_source(lag, cfg, SD.IP0, AMPS)
    sol, _ = SE.interval_solver(lag, lag, lag["jbs"] + stand0, lag["jbs"] + stand1, 0.0, 0.015, ST.IP_LOW_Q, SD.IP0,
                                sigma0=sig, sigma1=sig)
    st0, _ = _closure(lag, cfg, ST.IP_LOW_Q, ETA)
    mod = SAW.ResistiveFloor(sol, cfg.q_floor, **OPTS)
    states, regions = [st0], [mod.region_info(st0)]

    def hook(st, t, solver):
        states.append(st)
        regions.append(mod.region_info(st))
        return st

    mod.with_solver().advance(st0, 0.015, dt=dt, post_step=hook)
    return [r["k"] > 0 for r in regions[:-1]], states, sol


def test_the_current_stays_continuous_across_a_switch():
    """The same switch on the interval solver itself, step by step: Ip is the Ip condition on every step; the change of
    <J.B> over the switching step is no larger than the largest change over the other steps of the interval, and it
    falls with the step as a diffusion step does (a jump of the state would not)."""
    d_sw = []
    for dt in (1e-3, 2.5e-4):
        acted, states, sol = _switch_steps(dt)
        k = next(i for i in range(1, len(acted)) if acted[i] != acted[i - 1])     # the first switch (step k)
        prof = [sol.profiles(s_) for s_ in states]
        for s_, p in zip(states[1:], prof[1:]):
            ipc = float(sol.boundary(s_.time))
            assert abs(float(p["ip"]) - ipc) <= IP_REL * ipc
        d = [float(np.max(np.abs(prof[i + 1]["jdotb"] - prof[i]["jdotb"]))) for i in range(len(prof) - 1)]
        assert d[k] <= max(d[:k] + d[k + 1:])
        d_sw.append(d[k])
    assert d_sw[1] < STEP_RATIO * d_sw[0]



# ============================================================== a supplied floored state
SUPPLIED_FLOOR_CASES = dict(model=(dict(), 1.0), model_mixing=(dict(floor_mixing="complete"), 1.0),
                            corrected=(CANDIDATE, 1.0), smooth_edge_last_cell=(dict(floor_edge="smooth"), 2.25))


@pytest.mark.parametrize("case", list(SUPPLIED_FLOOR_CASES))
def test_a_supplied_floored_state_is_assembled_as_the_single_slice_floored_state(monkeypatch, case):
    """A supplied state (a later slice of a series) whose core record says the q floor acted is assembled as the single
    slice assembles the same floored state: the current, q, conductivity, loop voltage, current parts and fractions
    (the floor's mixing included) are those of the single-slice assembly (1e-12, round-off), also where the floor's
    smooth band reaches the last cell (the last cell's cut-off flux and the outer layer's loop voltage with the floored
    resistivity).  Where the region does not reach the last cell, the assembled current and q are those without the
    floor's resistivity, bit for bit.  Nothing records a difference between the two routes (there is none)."""
    kw, ip_f = SUPPLIED_FLOOR_CASES[case]
    lag, kin, src, _ = RF._assemble_inputs()
    cfg = SD._cfg(q_floor=1.0, **kw)
    params = dict(a_corr=AMPS, a_eta=ETA)
    asm0 = CM.assemble(lag, kin, src, params, cfg, ST.IP_LOW_Q * ip_f)
    core0 = asm0["core"]
    assert core0["acted"] is True and core0["rho_floor"] is not None
    st0 = asm0["state"]
    state = CurrentState(st0.rho_faces, st0.psi.copy(), st0.psi_boundary, 0.02,
                         dict(st0.meta, standing_correction_source=list(AMPS),
                              core=dict(core0, floor_state=cfg.floor_state)))
    asm1 = CM.assemble(lag, kin, src, params, cfg, ST.IP_LOW_Q * ip_f, state=state)
    with monkeypatch.context() as m:
        m.setattr(CM, "_supplied_floor_solver", lambda *a, **k: None)          # the assembly without the floor
        plain = CM.assemble(lag, kin, src, params, cfg, ST.IP_LOW_Q * ip_f, state=state)
    for key in ("jphi", "jdotb", "jphi_cmp"):
        np.testing.assert_allclose(asm1[key], asm0[key], rtol=1e-12, atol=1e-12 * np.max(np.abs(asm0[key])))
    np.testing.assert_allclose(asm1["q_model"]["q"], asm0["q_model"]["q"], rtol=1e-12)
    for key in ("conductivity", "v_loop", "jdotb"):
        np.testing.assert_allclose(asm1["profiles_rho"][key], asm0["profiles_rho"][key], rtol=1e-12,
                                   atol=1e-12 * np.max(np.abs(asm0["profiles_rho"][key])))
    assert asm1["v_loop"] == pytest.approx(asm0["v_loop"], rel=1e-12)
    assert asm1["outer_layer_current_A"] == pytest.approx(asm0["outer_layer_current_A"], rel=1e-12)
    assert set(asm1["fractions"]) == set(asm0["fractions"])
    for key, v in asm0["fractions"].items():
        assert asm1["fractions"][key] == pytest.approx(v, rel=1e-12, abs=1e-12)
    assert ("floor_mixing" in asm0["fractions"]) is (case in ("model_mixing", "corrected"))
    assert "floor_mixing" not in plain["fractions"]
    assert "q floor acted" in asm1["correction_form"] and "q floor" not in plain["correction_form"]
    assert not np.allclose(plain["profiles_rho"]["conductivity"], asm0["profiles_rho"]["conductivity"], rtol=1e-6)
    assert not any(k.startswith("supplied_floor") for k in asm1)
    if case == "smooth_edge_last_cell":
        # the floor's band reaches the last cell: the floored resistivity there changes the solve
        assert asm1["v_loop"] != plain["v_loop"]
        assert not np.array_equal(asm1["jphi"], plain["jphi"])
        return
    for key in ("jphi", "p", "jdotb", "jdotb_ni", "kappa", "jphi_cmp", "li3_diffusion", "outer_layer_current_A"):
        np.testing.assert_array_equal(asm1[key], plain[key])
    np.testing.assert_array_equal(asm1["q_model"]["q"], plain["q_model"]["q"])
    assert asm1["core"] == plain["core"]


# ============================================================== signs
@pytest.mark.parametrize("ip_sign,f0_sign", [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)])
def test_the_corrected_floor_is_the_same_for_all_four_sign_combinations(monkeypatch, ip_sign, f0_sign):
    cfg = _cfg()
    ref, *_ = _series(monkeypatch, cfg, ST.IP_LOW_Q, -ETA, refit=(AMPS, 0.0, ETA), n=3)
    out, *_ = _series(monkeypatch, cfg, ST.IP_LOW_Q, -ETA, refit=(AMPS, 0.0, ETA), ip_sign=ip_sign, f0_sign=f0_sign,
                      n=3)
    for a, b in zip(ref["slices"][1:], out["slices"][1:]):
        np.testing.assert_array_equal(np.asarray(a["carried_state"]["psi"]), np.asarray(b["carried_state"]["psi"]))
        for key in ("floor_acted_steps", "rho_floor_steps", "n_floor_switches", "n_steps_floor_acted", "rho_floor"):
            assert a["core"][key] == b["core"][key]
