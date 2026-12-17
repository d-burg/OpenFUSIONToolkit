#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
"""TokaMaker tests: the four Ip / B_T sign combinations of ``test_TokaMaker_kinetic_orientation_fit_ramp_held`` (the
ramp-up term held at the measured d|Ip|/dt, the same positive rate in every class since it is the rate of |Ip|) with
the q floor decided on the corrected state and left off while the term is on
(``CurrentModelSettings.floor_state = "corrected"``, ``floor_during_ramp = "off"``): the ramp-up choice and s_meas are
then made on the starting geometry (``fit.RAMP_MEASURE_START_RULE``).  The same checks (a)-(c) of the orientation
module are made on these fits (the invariant quantities bit for bit across the four classes, the lab outputs' signs,
the g-file conventions); in every class the rate is the measured one, positive, formed by the start-geometry rule, and
the floor is off because the term is on."""
import dataclasses
import json
import sys

import pytest

import kinetic_fit_testing as B
import test_TokaMaker_kinetic_orientation_fit_ramp_held as RH
from test_TokaMaker_kinetic_orientation_fit import (SIGNS, test_gfile_read_back_in_the_facility_convention,  # noqa: F401
                                                     test_invariant_quantities_identical,
                                                     test_lab_outputs_carry_the_discharge_signs)

pytestmark = pytest.mark.slow

FLOOR = dict(floor_state="corrected", floor_fraction=0.8, floor_fraction_mixing="tapered", floor_during_ramp="off")


def child(out, sip, sbt):
    from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
    from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT

    @dataclasses.dataclass
    class _Corrected(CM.CurrentModelSettings):
        floor_state: str = FLOOR["floor_state"]
        floor_fraction: float = FLOOR["floor_fraction"]
        floor_fraction_mixing: str = FLOOR["floor_fraction_mixing"]
        floor_during_ramp: str = FLOOR["floor_during_ramp"]

    CM.CurrentModelSettings = _Corrected          # this child interpreter only
    seen = []
    entry = FIT._reconstruct_entry

    def recorded(*a, **k):
        fr = entry(*a, **k)
        r = fr.record if isinstance(getattr(fr, "record", None), dict) else {}
        seen.append(dict(measure_rule=(r.get("ramp") or {}).get("measure_rule"),
                         floor_during_ramp=r.get("floor_during_ramp"),
                         model_settings={k_: (r.get("model_settings") or {}).get(k_) for k_ in FLOOR}))
        return fr

    FIT._reconstruct_entry = recorded             # this child interpreter only
    RH.child(out, sip, sbt)
    with open(out) as fh:
        rec = json.load(fh)
    rec["path"] = seen
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = {}
    for sip, sbt in SIGNS:
        d = tmp_path_factory.mktemp(f"kinetic_orientation_ramp_start_{int(sip):+d}_{int(sbt):+d}")
        try:
            out[(sip, sbt)] = B.run_child(__file__, d, args=(sip, sbt), timeout=7200)
        except RuntimeError as exc:
            pytest.fail(str(exc))
    return out


def test_ramp_rate_is_the_measured_one_on_the_start_geometry_path(results):
    from OpenFUSIONToolkit.TokaMaker.kinetic import current_model as CM
    from OpenFUSIONToolkit.TokaMaker.kinetic import fit as FIT
    for signs, r in results.items():
        p = {k: float.fromhex(v) if isinstance(v, str) else v for k, v in r["fit"]["params"].items()}
        assert p["ramp_s_meas"] > 0.0 and p["ramp_i_ind_A"] > 0.0, (signs, p)
        assert p["ramp_s_meas"] == RH.DIP_DT / p["ramp_i_ind_A"] and p["s_ramp"] == p["ramp_s_meas"]
        assert len(r["path"]) == 1, signs
        path = r["path"][0]
        assert path["model_settings"] == FLOOR, signs
        assert path["measure_rule"] == FIT.RAMP_MEASURE_START_RULE, signs
        fdr = path["floor_during_ramp"]
        assert fdr["ramp_term_on"] is True and fdr["floor_applied"] is False, signs
        assert fdr["rule"] == CM.FLOOR_DURING_RAMP_RULE


if __name__ == "__main__":
    child(*sys.argv[1:])
