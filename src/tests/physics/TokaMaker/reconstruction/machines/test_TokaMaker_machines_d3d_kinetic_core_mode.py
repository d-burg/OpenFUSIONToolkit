#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""The front end's ``core_mode`` and ``core_options`` (``fit_kinetic_slice``): False and True as before, the named
variants with their overrides, and the refusals."""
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
