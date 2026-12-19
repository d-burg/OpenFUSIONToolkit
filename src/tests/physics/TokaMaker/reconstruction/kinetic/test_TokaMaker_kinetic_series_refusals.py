"""Unit tests: what series mode refuses because it does not carry it yet.

The single-slice options of the core model that a series does not carry -- the core term ``a_core`` with its
``core_radius``, and the staged start of the core term (``core_start``) -- are refused loudly, before any solve, and
every lower-level path that combines one of them with a supplied state (the time-dependent path) refuses the
combination instead of applying it in part.  The core conductivity correction ``a_eta``
(``test_TokaMaker_kinetic_series_core_conductivity.py``) and the q floor's options (``floor_state``,
``floor_fraction``, ``floor_fraction_mixing``, ``floor_mixing``, ``floor_edge``; ``floor_during_ramp`` inert;
``test_TokaMaker_kinetic_series_corrected_floor.py``) are carried: they are accepted here where they were refused, and
the floor's options are refused only in a series without the q floor.
No test here runs a solve.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

import test_TokaMaker_kinetic_series_driver as SD
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
from OpenFUSIONToolkit.TokaMaker.kinetic import sawtooth as SAW
from OpenFUSIONToolkit.TokaMaker.kinetic import series as SE
from OpenFUSIONToolkit.TokaMaker.kinetic.diffusion import CurrentState

NOT_CARRIED = "series mode does not carry"

#: One valid non-default value of every current-model setting a series does not carry (each a valid settings object).
MODEL_OPTIONS = [dict(core_radius="floor")]
MODEL_IDS = ["core_radius"]
#: One valid non-default value of every q floor option a series carries (each a valid settings object).
FLOOR_OPTIONS = [dict(floor_state="corrected"),
                 dict(floor_fraction=0.8),
                 dict(floor_fraction=0.8, floor_fraction_mixing="tapered"),
                 dict(floor_mixing="complete"),
                 dict(floor_mixing="tapered"),
                 dict(floor_edge="smooth"),
                 dict(floor_state="corrected", floor_during_ramp="off"),
                 dict(floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered")]
FLOOR_IDS = ["floor_state", "floor_fraction", "floor_fraction_mixing", "floor_mixing_complete", "floor_mixing_tapered",
             "floor_edge", "floor_during_ramp", "corrected_tapered"]


def _fit_with(name, **kw):
    """Fit settings with ``name`` free (a_core free needs bound_handling 'active_set' under its default bounds)."""
    if name == "a_core":
        kw.setdefault("bound_handling", "active_set")
    return FIT.FitSettings(free=("a_corr", "s_press", name), **kw)


def _no_solve(*a, **k):
    raise AssertionError("a refused series must not reach any solve")


def _series_inputs(monkeypatch):
    """A stand-in forward model and two slices; every solve or fit entry point fails the test if reached."""
    monkeypatch.setattr(SE._cm, "consistent_solve", _no_solve)
    monkeypatch.setattr(SE._fit, "reconstruct", _no_solve)
    lag = SD._lag()
    fm = SD.FakeFM({"pred": lag})
    return fm, SD._slices([0.0, 0.02], [SD.IP0, SD.IP0])


def test_the_table_of_refused_settings_holds_the_settings_defaults():
    """The table of refused model settings names existing settings with their defaults, so a default series is never
    refused by it."""
    cfg = SD._cfg()
    for name, default in CM.SUPPLIED_STATE_MODEL_DEFAULTS:
        assert getattr(cfg, name) == default
    assert CM.supplied_state_settings_refused(cfg) == []
    assert CM.supplied_state_refusal(CM.full_params({}), cfg) is None


# ============================================================== series driver
@pytest.mark.parametrize("which,core_start", [("initial_fit", "staged"), ("filter_fit", "staged"),
                                               ("filter_fit", "staged_on_failure")])
def test_series_refuses_a_staged_core_start(which, core_start):
    """Refused: every staged start of a filter fit, and the unconditional staged start of the first-slice fit (its
    "staged_on_failure" is the first-slice retry, test_TokaMaker_kinetic_series_first_slice_retry.py)."""
    fs = _fit_with("a_eta", core_start=core_start)
    with pytest.raises(NotImplementedError, match=f"{which}.core_start='{core_start}' is refused.*{NOT_CARRIED}"):
        SE.SeriesSettings(**{which: fs})


@pytest.mark.parametrize("which", ["initial_fit", "filter_fit"])
def test_series_refuses_a_core_in_a_free_set(which):
    fs = _fit_with("a_core")
    with pytest.raises(NotImplementedError, match=f"{which}.free names a_core .*refused: {NOT_CARRIED}"):
        SE.SeriesSettings(**{which: fs})


MULTIPLIERS = ("s_cd", "s_pfast", "s_temp", "s_bs")


@pytest.mark.parametrize("name", MULTIPLIERS)
@pytest.mark.parametrize("which", ["initial_fit", "filter_fit"])
def test_series_refuses_a_free_multiplier(which, name):
    """A series refuses each of s_cd, s_pfast, s_temp and s_bs as a free parameter of either fit, with one message
    that names it and says it is available in single-slice fits."""
    assert SE.SERIES_REFUSED_MULTIPLIERS == MULTIPLIERS
    with pytest.raises(ValueError, match=f"{which}.free names {name}: refused, .*available in single-slice fits"):
        SE.SeriesSettings(**{which: _fit_with(name)})


def test_series_refusal_of_the_multipliers_names_every_one_in_one_message():
    fs = FIT.FitSettings(free=("a_corr", "s_press", "s_bs", "s_cd"))
    with pytest.raises(ValueError) as exc:
        SE.SeriesSettings(initial_fit=fs, filter_fit=FIT.FitSettings(free=("a_corr", "s_pfast", "s_temp")))
    msg = str(exc.value)
    for part in ("initial_fit.free names s_cd", "initial_fit.free names s_bs", "filter_fit.free names s_pfast",
                 "filter_fit.free names s_temp", "available in single-slice fits"):
        assert part in msg, part
    assert msg.count(": refused,") == 1


@pytest.mark.parametrize("which", ["initial_fit", "filter_fit"])
def test_series_refuses_a_multiplier_freed_after_the_settings_were_built(monkeypatch, which):
    """run_series refuses a multiplier freed on the settings object after it was built, before any solve."""
    fm, slices = _series_inputs(monkeypatch)
    s = SE.SeriesSettings()
    object.__setattr__(s, which, dataclasses.replace(getattr(s, which), free=("a_corr", "s_press", "s_pfast")))
    with pytest.raises(ValueError, match=f"{which}.free names s_pfast: refused"):
        SE.run_series(fm, slices, SD._cfg(), settings=s)
    assert fm.n_solves == 0


@pytest.mark.parametrize("filt", [True, False])
def test_series_refuses_a_filter_fit_of_none(monkeypatch, filt):
    """filter_fit None is refused cleanly (ValueError, not an AttributeError), when the settings are built and when a
    series starts with it set after they were built, before any solve, with the filter on or off (as the d3d series
    front end refuses it); initial_fit None is resolved to the single-slice defaults."""
    with pytest.raises(ValueError, match="filter_fit is None"):
        SE.SeriesSettings(filter=filt, filter_fit=None)
    fm, slices = _series_inputs(monkeypatch)
    s = SE.SeriesSettings(filter=filt)
    object.__setattr__(s, "filter_fit", None)
    with pytest.raises(ValueError, match="filter_fit is None"):
        SE.check_series_settings(s)
    with pytest.raises(ValueError, match="filter_fit is None"):
        SE.run_series(fm, slices, SD._cfg(), settings=s)
    assert fm.n_solves == 0
    s = SE.SeriesSettings(filter=filt)
    object.__setattr__(s, "initial_fit", None)
    SE.check_series_settings(s)


def test_single_slice_fit_settings_still_take_the_multipliers():
    """The refusal is the series': the single-slice fit settings take every multiplier free."""
    fs = FIT.FitSettings(free=("a_corr", "s_press") + MULTIPLIERS)
    assert set(MULTIPLIERS) <= set(fs.free)


@pytest.mark.parametrize("which", ["initial_fit", "filter_fit"])
def test_series_takes_the_core_conductivity_correction_in_a_free_set(which):
    s = SE.SeriesSettings(**{which: _fit_with("a_eta")})
    assert "a_eta" in getattr(s, which).free


@pytest.mark.parametrize("which", ["initial_fit", "filter_fit"])
def test_series_refuses_fit_settings_changed_after_the_settings_were_built(monkeypatch, which):
    """run_series checks the settings again at its start: a free set changed on the object after it was built is
    refused before any solve."""
    fm, slices = _series_inputs(monkeypatch)
    s = SE.SeriesSettings()
    object.__setattr__(s, which, dataclasses.replace(getattr(s, which), free=("a_corr", "s_press", "a_core"),
                                                     bound_handling="active_set"))
    with pytest.raises(NotImplementedError, match=f"{which}.free names a_core"):
        SE.run_series(fm, slices, SD._cfg(), settings=s)
    assert fm.n_solves == 0


@pytest.mark.parametrize("sawtooth", ["q_floor", "off"])
@pytest.mark.parametrize("opts", MODEL_OPTIONS, ids=MODEL_IDS)
def test_series_refuses_the_single_slice_model_options_before_any_solve(monkeypatch, opts, sawtooth):
    """core_radius 'floor' (an option of the core term) refuses the series before any solve, with the series' own
    message, under sawtooth 'off' too."""
    fm, slices = _series_inputs(monkeypatch)
    cfg = SD._cfg(**opts)
    with pytest.raises(NotImplementedError, match=f"are refused in a series: {NOT_CARRIED}"):
        SE.run_series(fm, slices, cfg, settings=SE.SeriesSettings(sawtooth=sawtooth))
    assert fm.n_solves == 0
    with pytest.raises(NotImplementedError, match=next(iter(opts))):
        SE.check_series_model_settings(cfg)


@pytest.mark.parametrize("opts", FLOOR_OPTIONS, ids=FLOOR_IDS)
def test_series_takes_the_floor_options_and_refuses_them_without_the_q_floor(monkeypatch, opts):
    """The q floor's options pass the series' check under the q floor (the series carries them); under sawtooth 'off'
    (no q floor) they are refused before any solve with the series' own message, not the model settings' own
    consistency check on the first slice's core setting."""
    cfg = SD._cfg(**opts)
    SE.check_series_model_settings(cfg)
    SE.check_series_model_settings(cfg, SE.SeriesSettings())
    fm, slices = _series_inputs(monkeypatch)
    with pytest.raises(ValueError, match=f"{next(iter(opts))}=.*options of the q floor.*sawtooth='off'"):
        SE.run_series(fm, slices, cfg, settings=SE.SeriesSettings(sawtooth="off"))
    assert fm.n_solves == 0


def test_series_default_model_settings_pass_the_check():
    SE.check_series_model_settings(SD._cfg())


# ============================================================== the core treatment is the series' own
@pytest.mark.parametrize("sawtooth, core", [("q_floor", "none"), ("off", "q_floor")])
def test_series_refuses_a_core_treatment_other_than_its_own_before_any_solve(monkeypatch, sawtooth, core):
    """A series sets its core treatment from SeriesSettings.sawtooth and its model settings state that same
    treatment: any other core_relaxation is refused before any solve, the setting's default included (core_relaxation
    'q_floor', the default, in a series with sawtooth 'off': the record would show 'q_floor' beside the series'
    'none'), with a message naming SeriesSettings.sawtooth and the value to pass.  The series' own value passes."""
    fm, slices = _series_inputs(monkeypatch)
    cfg = SD._cfg(core_relaxation=core)
    own = SE.FIRST_SLICE_CORE[sawtooth]
    assert own != core
    with pytest.raises(ValueError, match=rf"core_relaxation='{core}' is refused in a series with "
                                         rf"SeriesSettings\.sawtooth='{sawtooth}': pass core_relaxation='{own}'"):
        SE.run_series(fm, slices, cfg, settings=SE.SeriesSettings(sawtooth=sawtooth))
    assert fm.n_solves == 0
    with pytest.raises(ValueError, match=r"SeriesSettings\.sawtooth"):
        SE.check_series_model_settings(cfg, SE.SeriesSettings(sawtooth=sawtooth))
    SE.check_series_model_settings(SD._cfg(core_relaxation=own), SE.SeriesSettings(sawtooth=sawtooth))
    assert CM.CurrentModelSettings().core_relaxation == SE.FIRST_SLICE_CORE["q_floor"]


def test_series_without_the_q_floor_refuses_a_q_floor_value_before_any_solve(monkeypatch):
    """A floor value other than the default is an option of the q floor: carried under the q floor, refused before
    any solve in a series without it (it passed and did nothing)."""
    cfg = SD._cfg(q_floor=1.05)
    SE.check_series_model_settings(cfg, SE.SeriesSettings())
    fm, slices = _series_inputs(monkeypatch)
    with pytest.raises(ValueError, match=r"q_floor=1\.05 are options of the q floor: refused in a series with "
                                         r"sawtooth='off'"):
        SE.run_series(fm, slices, SD._cfg(q_floor=1.05, core_relaxation="none"),
                      settings=SE.SeriesSettings(sawtooth="off"))
    assert fm.n_solves == 0
    SE.check_series_model_settings(SD._cfg(q_floor=SAW.DEFAULT_Q_FLOOR, core_relaxation="none"),
                                   SE.SeriesSettings(sawtooth="off"))


# ============================================================== fit with a supplied state (a filter fit)
def test_fit_with_a_supplied_state_refuses_what_a_series_does_not_carry():
    """The filter fit's settings check (a fit with a supplied state) refuses a staged core start, a_core in the
    starting parameters or the free set, and the single-slice model options; each item says series mode does not
    carry it yet.  a_eta in the starting parameters or the free set passes (it is carried)."""
    chk = FIT._check_supplied_state_settings
    chk(FIT.FitSettings(), {}, SD._cfg())          # the defaults pass
    for cs in ("staged", "staged_on_failure"):
        with pytest.raises(ValueError, match=f"core_start other than 'cold'.*{NOT_CARRIED}.*core_start='{cs}'"):
            chk(_fit_with("a_eta", core_start=cs), {}, SD._cfg())
    with pytest.raises(ValueError, match=f"starting parameters a_core .*{NOT_CARRIED}"):
        chk(FIT.FitSettings(), {"a_core": 0.0}, SD._cfg())
    with pytest.raises(ValueError, match=f"free parameters a_core .*{NOT_CARRIED}"):
        chk(_fit_with("a_core"), {}, SD._cfg())
    chk(_fit_with("a_eta"), {"a_eta": 0.2}, SD._cfg())          # the core conductivity correction is carried
    for opts in MODEL_OPTIONS:
        with pytest.raises(ValueError, match=f"current-model settings {next(iter(opts))}=.*{NOT_CARRIED}"):
            chk(FIT.FitSettings(), {}, SD._cfg(**opts))
    for opts in FLOOR_OPTIONS:                                    # the q floor's options are carried
        chk(_fit_with("a_eta"), {"a_eta": 0.2}, SD._cfg(**opts))


def test_reconstruct_with_a_supplied_state_refuses_a_staged_core_start_before_any_solve():
    """Through the fit's entry: a staged core start together with a supplied state is refused before the forward model
    is used (the stand-in raises on any use)."""
    class Untouchable:
        def __getattr__(self, name):
            raise AssertionError(f"the forward model was used ({name}) before the refusal")

    st = FIT.FitSettings(free=("a_corr", "s_press", "a_eta"), core_start="staged_on_failure", anchor_follow=False)
    with pytest.raises(ValueError, match="core_start='staged_on_failure'"):
        FIT._reconstruct_entry(Untouchable(), None, None, SD._cfg(), st, {}, None, None, "t", None,
                               state_fn=lambda lag: None)


def test_staged_carry_and_a_supplied_state_are_refused_together():
    with pytest.raises(ValueError, match="carry .* and state_fn .* cannot be combined"):
        FIT._follow_anchor(None, None, None, SD._cfg(), None, FIT.FitSettings(), {}, None, None, "t", None,
                           carry=dict(r=0.0, dof_charged=0.0, moves_kept=0), state_fn=lambda lag: None)


# ============================================================== current model and q floor
def test_start_rule_and_a_supplied_state_are_refused_together():
    """consistent_solve: the ramp-up choice on the starting geometry (start_rule) and a supplied state (state_fn)
    cannot be combined; refused before any solve (no forward model is given)."""
    with pytest.raises(ValueError, match="start_rule .* and state_fn .* cannot be combined"):
        CM.consistent_solve(None, None, None, {}, SD._cfg(), start_rule=lambda asm: None,
                            state_fn=lambda lag: None)


def _assemble_inputs():
    lag = SD._lag()
    lag["phys"]["r_avg"] = np.full_like(lag["phys"]["psi_n"], SD.GEO.R0)
    lag["phys"]["inv_r"] = np.full_like(lag["phys"]["psi_n"], 1.0 / SD.GEO.R0)
    lag["dpsi"] = SD.GEO.DPSI
    cfg = SD._cfg()
    st = SD._steady(lag, SD.IP0, n=cfg.n_cells)
    kin = SimpleNamespace(thermal_pressure_at=lambda psi_n, rho=None: 1.0e4 * (1.0 - np.asarray(psi_n, float)))
    src = SimpleNamespace(jdotb_at=lambda ge, **kw: np.zeros_like(np.asarray(ge, float)),
                          p_fast_at=lambda x, rho=None: np.zeros_like(np.asarray(x, float)))
    return lag, kin, src, CurrentState(st.rho_faces, st.psi.copy(), st.psi_boundary, 0.02)


def test_assemble_with_a_supplied_state_refuses_a_core():
    """A supplied state never applies a_core: present in the parameters (0 included), the assembly is refused."""
    lag, kin, src, carried = _assemble_inputs()
    CM.assemble(lag, kin, src, {}, SD._cfg(), SD.IP0, state=carried)          # without it: the series path
    for v in (0.0, 0.1):
        with pytest.raises(ValueError, match=f"supplied state \\(time series\\) refuses a_core .*{NOT_CARRIED}"):
            CM.assemble(lag, kin, src, {"a_core": v}, SD._cfg(), SD.IP0, state=carried)


def test_assemble_with_a_supplied_state_takes_the_core_conductivity_correction():
    """A supplied state is assembled with the conductivity of the parameters' a_eta (the series advances it with the
    same conductivity): a_eta = 0 is the assembly without it, bit for bit; another value changes the loop voltage and
    is recorded."""
    lag, kin, src, carried = _assemble_inputs()
    base = CM.assemble(lag, kin, src, {}, SD._cfg(), SD.IP0, state=carried)
    zero = CM.assemble(lag, kin, src, {"a_eta": 0.0}, SD._cfg(), SD.IP0, state=carried)
    np.testing.assert_array_equal(base["jphi"], zero["jphi"])
    assert base["v_loop"] == zero["v_loop"] and "conductivity_correction" not in base
    corr = CM.assemble(lag, kin, src, {"a_eta": 0.2}, SD._cfg(), SD.IP0, state=carried)
    assert corr["conductivity_correction"]["a_eta"] == 0.2 and corr["v_loop"] != base["v_loop"]


@pytest.mark.parametrize("opts", MODEL_OPTIONS, ids=MODEL_IDS)
def test_assemble_with_a_supplied_state_refuses_the_core_term_options(opts):
    lag, kin, src, carried = _assemble_inputs()
    msg = f"supplied state \\(time series\\) refuses {next(iter(opts))}=.*{NOT_CARRIED}"
    with pytest.raises(ValueError, match=msg):
        CM.assemble(lag, kin, src, {}, SD._cfg(**opts), SD.IP0, state=carried)


@pytest.mark.parametrize("opts", FLOOR_OPTIONS, ids=FLOOR_IDS)
def test_assemble_with_a_supplied_state_takes_the_floor_options(opts):
    """A supplied state is assembled under any of the q floor's options (the state carries the floor: the series
    applied it); the jphi of the assembly is that of the default settings, bit for bit (the options act on the state,
    which is given)."""
    lag, kin, src, carried = _assemble_inputs()
    base = CM.assemble(lag, kin, src, {}, SD._cfg(), SD.IP0, state=carried)
    got = CM.assemble(lag, kin, src, {}, SD._cfg(**opts), SD.IP0, state=carried)
    np.testing.assert_array_equal(base["jphi"], got["jphi"])


@pytest.mark.parametrize("kw", [dict(mixing="complete"), dict(mixing="tapered"), dict(edge="smooth"),
                                dict(fraction=0.8), dict(fraction=0.8, fraction_mixing="tapered")],
                         ids=["mixing_complete", "mixing_tapered", "edge", "fraction", "fraction_mixing"])
def test_floor_region_per_step_takes_the_floor_options(kw):
    """ResistiveFloor: mixing, edge, fraction and fraction_mixing apply to a fixed region and to the region decided per
    step (rho_inv=None, the series' floor) alike; the per-step region passes them to its region search."""
    per_step = SAW.ResistiveFloor(None, 1.0, rho_inv=None, **kw)
    assert per_step.rho_inv is None and per_step._steady_kw() == kw
    faces = np.linspace(0.0, 1.0, 11)
    rf = SAW.ResistiveFloor(None, 1.0, 0.3, faces, **kw)
    assert rf.rho_inv == 0.3
    plain = SAW.ResistiveFloor(None, 1.0)
    assert plain.rho_inv is None and plain.mixing == "none" and plain.fraction == 1.0 and plain._steady_kw() == {}
