#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""The front end's ``core_mode`` and ``core_options`` (``fit_kinetic_slice``): False and True as before, the named
variants with their overrides, and the refusals; the record's headline q (``reported_q_record``) and the q = 1
surfaces of a state (``kinetic.export.q_one_crossings``)."""
import pytest

from OpenFUSIONToolkit.machines.d3d import kinetic_fit as KF
from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT


def test_false_and_true_are_unchanged():
    assert KF._core_mode_arg(False, None, "sharp") is False
    assert KF._core_mode_arg(True, None, "sharp") is True
    assert KF._core_mode_arg(True, None, "smooth") is True


def test_named_variants_resolve_their_options():
    v, opts, o = KF._core_mode_arg("clean", dict(radius="floor"), "sharp")
    assert v == "clean" and opts == dict(radius="floor")
    assert o == dict(FIT.CORE_MODE_VARIANTS["clean"], radius="floor")
    v, opts, o = KF._core_mode_arg("legacy", None, "smooth")
    assert o == FIT.CORE_MODE_VARIANTS["legacy"] and opts == {}
    assert KF._core_mode_arg("clean", dict(edge="smooth"), "smooth")[2]["edge"] == "smooth"


@pytest.mark.parametrize("mode, opts, edge, match", [
    (False, dict(radius="floor"), "sharp", "variant name"),
    (True, dict(radius="floor"), "sharp", "variant name"),
    (1, None, "sharp", "variant name"),
    ("tidy", None, "sharp", "variant"),
    ("clean", dict(edge="sharp"), "smooth", "contradicts"),
    ("clean", dict(bounds="positive"), "sharp", "active_set"),
])
def test_refusals(mode, opts, edge, match):
    with pytest.raises(ValueError, match=match):
        KF._core_mode_arg(mode, opts, edge)


# ------------------------------------------------------------------ one q in the record
def test_q_one_crossings():
    from OpenFUSIONToolkit.TokaMaker.kinetic.export import q_one_crossings
    x = [0.0, 0.1, 0.2, 0.3, 0.4]
    assert q_one_crossings(x, [0.8, 0.9, 1.1, 1.3, 2.0]) == pytest.approx([0.15])
    assert q_one_crossings(x, [1.05, 0.95, 0.9, 1.05, 2.0]) == pytest.approx([0.05, 0.2 + 0.1 * 0.1 / 0.15])
    assert q_one_crossings(x, [1.2, 1.3, 1.5, 2.0, 3.0]) == []
    assert q_one_crossings(x, [0.9, float("nan"), 1.1, 1.3, 2.0]) == []        # never across a failed trace
    assert q_one_crossings(x, [-0.8, -0.9, -1.1, -1.3, -2.0]) == pytest.approx([0.15])   # |q|


def test_reported_q_from_the_export_state_else_the_fit_mesh_state():
    exp = dict(q0=0.8, q_min=0.78, q_min_psi_n=0.02, q_95=4.1, q_one_psi_n=[0.12])
    rec = dict(export=dict(rescore=dict(states=dict(export=exp, fit_mesh=dict(q0=1.2)))),
               q_axis=dict(q0=1.2), q_profile=dict(psi_n=[0.0, 0.5, 1.0], q=[1.2, 1.5, 4.0]),
               fit_record=dict(q=dict(q_95=4.0)))
    r = KF.reported_q_record(rec, True)
    assert r["source"] == "export" and r["q0"] == 0.8 and r["q_min"] == 0.78 and r["q_95"] == 4.1
    assert r["q_one_surface"] is True and r["q_one_psi_n_outer"] == 0.12
    f = KF.reported_q_record(rec, False)
    assert f["source"] == "fit_mesh" and f["q0"] == 1.2 and f["q_min"] == 1.2 and f["q_95"] == 4.0
    assert f["q_one_surface"] is False and f["q_one_psi_n"] == [] and f["q_one_psi_n_outer"] is None
    assert "no exported equilibrium" in f["equilibrium"]
    g = KF.reported_q_record(dict(rec, export={}), True)
    assert g["source"] == "fit_mesh" and "not recorded" in g["equilibrium"]
    n = KF.reported_q_record({}, False)
    assert n["q0"] is None and n["q_min"] is None and n["q_one_surface"] is None
