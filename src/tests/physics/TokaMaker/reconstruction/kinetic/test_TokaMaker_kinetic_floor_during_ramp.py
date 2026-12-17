#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: kinetic helper package, the OPTIONAL mode rule of the corrected-state q floor during a current ramp
(``CurrentModelSettings.floor_during_ramp``: ``"apply"`` by default, ``"off"``; ``current_model.FLOOR_DURING_RAMP_RULE``).

Assemblies on the analytic geometry of ``test_TokaMaker_kinetic_current_model_corrections`` (no solver) and fits on the
mocked forward model of ``test_TokaMaker_kinetic_ramp_start_geometry`` (no OFT).  Checked: the default is "apply" and
an explicit "apply" is the default to the bit with the settings record unchanged; "off" without the ramp-up term is
"apply" to the bit; "off" with the term (any rate, 0 included) is the floor disabled (``core_relaxation="none"``) to
the bit while "apply" floors the same state; the core record says why the floor was not applied; the fit record says
whether the floor was off because the fit's ramp-up choice is on ("held", "auto" resolved to "held", the refits of the
moves) and not otherwise ("auto" resolved to "off": the fit of "apply", solve for solve); refusals.
"""
import dataclasses

import numpy as np
import pytest

import test_TokaMaker_kinetic_current_model_corrections as T
import test_TokaMaker_kinetic_ramp_auto as RA
import test_TokaMaker_kinetic_ramp_start_geometry as RS
from test_TokaMaker_kinetic_fit_unit import _scalar_spec  # noqa: F401  (autouse: the mocked scalar's specification)
from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT

IP_LOW_Q = 2.2 * T.IP0        # the floor acts on this fixture (as in the floor-state tests)
AMPS = (0.03, -0.02, 0.01)
FLOORS = [dict(floor_fraction=0.8, floor_fraction_mixing="tapered"), dict(floor_fraction=0.6), dict()]
SKIP = ("core", "sawtooth", "ramp", "wall_s")      # records (text and the floor's own record), compared apart


def _cfg(**kw):
    return CM.CurrentModelSettings(r0=T.GEO.R0, **kw)


def _asm(params, **kw):
    lag, kin, src = T._fixture_inputs()
    return CM.assemble(lag, kin, src, params, _cfg(**kw), IP_LOW_Q)


def _equal(a, b, path="asm"):
    """Every number and array of two assemblies equal to the bit (records in SKIP left out)."""
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            if k not in SKIP:
                _equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _equal(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True), path
    elif isinstance(a, (float, int, np.floating, np.integer)) and not isinstance(a, bool):
        assert (a == b) or (np.isnan(a) and np.isnan(b)), path
    elif hasattr(a, "psi"):
        assert np.array_equal(a.psi, b.psi) and a.psi_boundary == b.psi_boundary, path


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize("params", [dict(a_corr=AMPS), dict(a_corr=AMPS, s_ramp=0.3)])
def test_default_is_apply_to_the_bit(floor, params):
    a = _asm(params, floor_state="corrected", **floor)
    b = _asm(params, floor_state="corrected", floor_during_ramp="apply", **floor)
    _equal(a, b)
    assert a["core"] == b["core"] and a["core"]["acted"] and "floor_during_ramp" not in a["core"]
    assert CM.CurrentModelSettings().floor_during_ramp == "apply"
    assert _cfg(floor_state="corrected", **floor).as_dict() == \
        _cfg(floor_state="corrected", floor_during_ramp="apply", **floor).as_dict()
    assert "floor_during_ramp" not in _cfg(floor_state="corrected", **floor).as_dict()
    assert _cfg(floor_state="corrected", floor_during_ramp="off", **floor).as_dict()["floor_during_ramp"] == "off"


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize("amps", [AMPS, (0.0, 0.0, 0.0)])
def test_off_without_the_ramp_term_is_apply_to_the_bit(floor, amps):
    a = _asm(dict(a_corr=amps), floor_state="corrected", **floor)
    b = _asm(dict(a_corr=amps), floor_state="corrected", floor_during_ramp="off", **floor)
    _equal(a, b)
    assert a["core"] == b["core"] and b["core"]["acted"]


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize("s", [0.3, 0.0, 0.1])     # rates at which "apply" acts on this fixture
def test_off_with_the_ramp_term_is_the_floor_disabled_to_the_bit(floor, s):
    p = dict(a_corr=AMPS, s_ramp=s)
    on = _asm(p, floor_state="corrected", **floor)
    off = _asm(p, floor_state="corrected", floor_during_ramp="off", **floor)
    none = _asm(p, core_relaxation="none")
    _equal(off, none)
    _equal(off["ramp"], none["ramp"], "ramp")               # the term itself: from the same plain model state
    # "apply" floors the same state (the floor acts on this fixture), "off" does not
    assert on["core"]["acted"] and not np.array_equal(on["state"].psi, off["state"].psi)
    c = off["core"]
    assert (c["floor_during_ramp"], c["floor_applied"], c["acted"], c["floor_branch"]) == ("off", False, False, None)
    assert c["floor_rule"] == CM.FLOOR_DURING_RAMP_RULE and c["branch_if_applied"] == "axis"
    assert c["q_axis_before"] < 1.0 and c["q_axis_before"] == pytest.approx(on["core"]["q_axis_before"], rel=1e-12)
    assert float(np.asarray(off["q_model"]["q"], float)[0]) < 1.0          # q below the floor is allowed and shown
    assert "not applied" in off["sawtooth"]["mode"]


@pytest.mark.parametrize("s", [0.3, 0.0])
def test_off_with_the_ramp_term_never_raises_where_the_floor_disabled_assembly_does_not(s):
    """A state the floor would refuse (q below the floor at the domain edge): "off" with the term is still the floor
    disabled to the bit, and its record states the refusal instead of raising it."""
    p = dict(a_corr=AMPS, s_ramp=s)
    qf = 50.0                                                     # above the edge q of this fixture
    none = _asm(p, core_relaxation="none", q_floor=qf)
    assert float(np.asarray(none["q_model"]["q"], float)[-1]) < qf
    with pytest.raises(ValueError, match="domain edge is below the floor"):
        _asm(p, floor_state="corrected", q_floor=qf)              # "apply" refuses this state, as before
    off = _asm(p, floor_state="corrected", floor_during_ramp="off", q_floor=qf)
    _equal(off, none)
    c = off["core"]
    assert c["branch_if_applied"] == "refused" and "domain edge is below the floor" in c["refused_if_applied"]
    assert (c["floor_applied"], c["acted"], c["floor_branch"]) == (False, False, None)


def test_refusals():
    with pytest.raises(ValueError, match="floor_during_ramp must be one of"):
        _cfg(floor_state="corrected", floor_during_ramp="lagged")
    with pytest.raises(ValueError, match="needs floor_state 'corrected'"):
        _cfg(floor_during_ramp="off")
    with pytest.raises(ValueError, match="needs floor_state 'corrected'"):
        _cfg(floor_state="model", floor_during_ramp="off")
    cfg = _cfg(floor_state="corrected", floor_fraction=0.6, floor_during_ramp="off")
    assert dataclasses.replace(cfg, floor_during_ramp="apply").as_dict() == \
        _cfg(floor_state="corrected", floor_fraction=0.6).as_dict()


# ---------------------------------------------------------------- the fit's record (mocked forward model)
OFF = dict(RS.CORR, floor_during_ramp="off")


@pytest.mark.parametrize("rule, s", [("held", 0.5), ("auto", 0.5)])
@pytest.mark.parametrize("moves", (False, True))
def test_fit_record_floor_off_when_the_ramp_choice_is_on(monkeypatch, rule, s, moves):
    out, _, log = RS._fit(monkeypatch, rule, s, OFF, moves=moves)
    s_start = s * RA.I_IND / RS.I_START
    assert log[0][3] and log[0][4] == s_start and all(c[1] == s_start for c in log)
    r = out.record["floor_during_ramp"]
    assert (r["setting"], r["ramp_term_on"], r["floor_applied"], r["floor_off_because_ramp_term_on"]) == \
        ("off", True, False, True)
    assert r["rule"] == CM.FLOOR_DURING_RAMP_RULE


def test_fit_with_auto_off_is_the_apply_fit_solve_for_solve(monkeypatch):
    s = 0.4 * FIT.RAMP_AUTO_MIN_RATE
    oa, fa, la = RS._fit(monkeypatch, "auto", s, RS.CORR)
    ob, fb, lb = RS._fit(monkeypatch, "auto", s, OFF)
    assert [c[:2] for c in la] == [c[:2] for c in lb] and lb[0][4] is None
    assert oa.status == ob.status and oa.params == ob.params and fa.n_solves == fb.n_solves
    assert np.array_equal(oa.theta, ob.theta) and repr(oa.chi2) == repr(ob.chi2)
    assert repr(oa.record["ramp"]) == repr(ob.record["ramp"]) and ob.record["ramp"]["choice"] == "off"
    r = ob.record["floor_during_ramp"]
    assert (r["ramp_term_on"], r["floor_applied"], r["floor_off_because_ramp_term_on"]) == (False, True, False)
    assert "floor_during_ramp" not in oa.record
