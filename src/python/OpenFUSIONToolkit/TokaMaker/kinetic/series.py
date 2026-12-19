#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
r'''! Time-dependent current evolution through a series of reconstructed time slices

The ohmic current is not assumed relaxed: the poloidal-flux state of :mod:`.diffusion` (psi on the domain's
rho_tor,norm cells) is carried from slice to slice and advanced with

.. code-block:: text

    a dpsi/dt|_rho = d/drho (k psi') - S + a w psi'           (diffusion module, eqs. 6-7)

with, on each interval ``[t_{k-1}, t_k]``,

* geometry ``a, k, V', <1/R^2>, F, Phi_b`` interpolated linearly in time between the equilibria of
  slices ``k-1`` and ``k`` (:class:`.diffusion.GeometrySchedule`; ``w = rho dPhi_b/dt / (2 Phi_b)`` from the change
  of the domain's toroidal flux);
* conductivity (from the kinetic profiles AT EACH SLICE, on that slice's geometry), bootstrap and driven current
  (provider) at both ends, linear in time;
* the plasma current ``Ip(t)`` linear between the slices' values (which values: "Plasma current in a series"
  below), applied at the last closed surface through the lumped outer layer (its conductance, source and ``|F|`` at
  the last closed surface linear in time between the two slices' values, so that ``Ip/F`` at both ends of an
  interval is the slice's own);
* the vacuum field: every slice is solved with its own ``F0 = R0 B0`` (:attr:`SliceData.F0`, the measured value at
  that time; when it is not given the previous slice's value is kept and the slice record says so), so ``F`` at the
  last closed surface differs between the two ends of an interval (recorded as ``fpol_lcfs_used`` and
  ``fpol_lcfs_change``);
* the core treatment.  Default ``sawtooth="q_floor"``: the TIME-AVERAGED state, with the resistive q floor
  (:class:`.sawtooth.ResistiveFloor` with its region decided per step; ``q_floor`` is
  :attr:`.current_model.CurrentModelSettings.q_floor`, default 1): on every diffusion step the resistivity inside
  the SINGLE-SLICE flattening region of the step's model sources at the time of the step (the region a single-slice
  fit would use for those sources, :func:`.sawtooth.resistive_floor_steady`: from the axis to the smallest edge whose
  steady state has q >= floor, where the steady q is below the floor on axis; none where it is below the floor off
  axis only or nowhere) is set to its value at the region's edge (cut cells overlap-weighted), so the core current
  relaxes toward the single-slice floored state of the same sources; the current stays continuous and Ip is the
  interval's Ip condition.  q is NOT held at the floor: in a transient it can sit below or above it; a series that
  stands still in time ends on the single-slice state.  The region does not depend on the evolving state (which is
  read only for the refusal and the record); it is recomputed every step from that step's sources, so it switches on
  or off between steps only where the steady state of the sources changes branch (every step's region and the
  switches are recorded: ``floor_acted_steps``, ``rho_floor_steps``, ``n_floor_switches``).  The floor's options of
  :class:`.current_model.CurrentModelSettings` (``floor_mixing``, ``floor_edge``, ``floor_fraction``,
  ``floor_fraction_mixing``) apply on every step and in every steady state, as in a single-slice fit; with
  ``floor_state = "corrected"`` the floor acts on the corrected state (:data:`CORRECTED_FLOOR_SERIES_RULE`, below).
  A state whose q at
  the domain edge is below the floor is refused.  No sawtooth detection, crash time or amplitude is used.  The region
  is decided once per step, at the step's start time.  The first slice starts from the same treatment as a
  single-slice fit (``core_relaxation="q_floor"``, its steady-state form).
  The standing current corrections (below) are treated as in the single-slice closure on every interval: the carried
  state is split into the model part and the standing correction part (the first slice's state minus its floored
  model state, carried in ``meta["standing_correction_part"]``, changed by each absorbed refit by the plain steady
  response of the change of the amplitudes); the floor acts on the model part only, and the standing part is
  advanced with the plain resistivity under the standing source (the advance of the whole state with the model and
  standing sources minus the plain advance of the model part with the model sources).  A single-slice closure state
  is then a fixed point of the interval operator of a series of identical slices: its floored model state is the
  floored operator's fixed point, its standing part (the plain steady response of the standing source)
  is the plain operator's.  With ``floor_state = "corrected"`` there is no split: on every step the region is decided
  on the steady state of the step's FULL sources (model, standing corrections, the conductivity of the carried
  correction term ``a_eta``) and applied to the whole carried state; the first slice's state carries no standing part
  and a filter trial's single-slice state is the floored state of every source (:func:`.current_model.assemble`
  without a supplied state).  A single-slice state on the corrected floor is then the fixed point of the interval
  operator of identical slices.  ``floor_during_ramp`` is inert in a series (:data:`FLOOR_DURING_RAMP_SERIES_NOTE`);
  the q floor's options are refused under ``sawtooth="off"``.  The model settings of a series state its own core
  treatment (``core_relaxation`` = :data:`FIRST_SLICE_CORE` of ``sawtooth``: "none" under ``sawtooth="off"``); any
  other value, the setting's default included, is refused before any solve.
  Every slice records its core treatment (``core``: ``core_relaxation``,
  ``q_floor``, whether the floor acted during the interval, the flattening radius at its end, every crossing of the
  floor by the model end state's q, inner and outer, and the minimum of the scored q; the floor's effect over the
  interval against the same interval advanced without it), ``core_vs_floor``
  (:func:`.current_model.core_vs_floor_record`) and ``floor_effect`` (:func:`.current_model.floor_effect_record`),
  both records only.
  ``sawtooth="off"`` (explicit option): no core treatment at all (q may fall below 1; every slice whose evolved q
  falls below 1 carries ``q_below_one`` of kind ``no_record`` and a warning).  ``sawtooth="crash_times"`` (measured
  sawtooth crash times, opt-in) is NOT built in this module yet: a series that asks for it, or that is given crash
  times or a crash table, is refused (:data:`CRASH_TIMES_REFUSAL`).  Every evolved slice is self-consistent: the
  state it scores is the state it carries forward, the end state of its interval at the slice time (with the fit's
  refitted corrections on a filtered slice; recorded per slice in ``scored_vs_carried_state``).

Plasma current in a series (:data:`IP_CONVENTION`, recorded in the result and per slice).  A fit treats
the Ip target as a parameter (``ip_rel``, :mod:`.fit`).  The relative offset ``d = (Ip_fitted -
Ip_measured)/Ip_measured`` of the latest fitted Ip is carried forward as a slowly varying nuisance: each
interval is driven from the carried state's current to the next slice's measured Ip times ``(1 + d)``, a
prediction slice is solved to that target, and only an ABSORBED filter fit changes ``d`` (the carried state then
holds the single-slice steady response of the change of its Ip target, as every trial of that fit did; it is never
rescaled again for the same offset).  A constant true offset
of Ip therefore gives the evolution with the offset current all along, and the first interval after a
first-slice fit has no spurious loop-voltage step.  Every slice record carries the interval's Ip end values
(``interval.ip_start_A``, ``ip_end_A``, ``ip_offset_used``) and the carried ``ip_carried_A`` /
``ip_offset_carried``.

Pressure factor in a series (:data:`PRESSURE_FACTOR_SERIES_RULE`).  By default every fit of a series -- the
first-slice fit and each filter fit -- uses the single-slice default free set (:class:`.fit.FitSettings`), so the
pressure factor ``s_press`` is fitted on every fitted slice under the single-slice prior, on its own: no prior links
it to another slice's value.  A filter fit starts from the value of the most recent fitted slice (a start point
only, the prior's center and width are the single-slice ones); the first-slice fit from the single-slice start
value.  A slice
with no fit -- a prediction slice, and the evolved prediction a filter fit starts from -- uses the value of the most
recent fitted slice (the first-slice fit or an absorbed filter fit that freed ``s_press``; a filter fit that does not
free it holds that value fixed); before the first fitted slice there is none and the model default (factor 1, not
stated to the solver) is used.  Every slice record says which it used (``pressure_factor_source``: ``fitted``,
``carried`` with the slice it came from, ``default`` or ``held``).  The pressure factor may thus change over a
discharge, and the series record carries it per slice with its uncertainty (``pressure_factor_fit`` in every slice
record, ``pressure_factor_trace`` in the series result).  EXPLICIT OPTION ``pressure_factor_hold=True`` (:data:`PRESSURE_FACTOR_HOLD_RULE`): where the
first-slice fit frees ``s_press``, its value is HELD for the whole series -- every prediction slice and every filter
fit's starting point take it (the steady-state check does not: it is unfitted), as the bootstrap multiplier
``s_bs`` of the first-slice fit is held; a filter fit that frees ``s_press`` refits it at its slice under the same
prior, starting from the held value, and an absorbed value applies to that slice only (not carried).  Every slice
record carries the assembly's ``pressure_factor`` record and ``pressure_factor_carry`` (the held value and its
source, and whether the slice's own fit set the value); the series result carries ``pressure_factor_series``.

Splitting and its order.  Within an interval the end-of-step equilibrium (slice ``k``) is not known
in advance: each pass of the slice's pass-consistency loop (:func:`.current_model.consistent_solve`
with ``state_fn``) re-advances the diffusion from the CARRIED state at ``t_{k-1}`` over the whole
interval with the geometry, conductivity, sources and outer layer of the current pass's slice-``k``
equilibrium at ``t_k`` (and slice ``k-1``'s at ``t_{k-1}``), assembles ``<j_phi>`` from the advanced
state on the slice-``k`` geometry and solves the anchored equilibrium; the loop ends when the
profiles, the state scalars and the q check are consistent (the module's criteria).  This is an
implicit (Picard) coupling of the diffusion and the equilibrium within each step: the coefficients
seen by the TR-BDF2 stages are linear interpolants between consistent end states, so the coupled
step is second order in ``Delta t`` in the converged limit.  The state carried to the next interval is the state
the slice scored: after the loop the interval is re-advanced on the equilibrium of the accepted pass (the loop's last
state-function call is made on the equilibrium of the following solve, which is not the scored one).

Initial state (first slice):

* ``"mse_fit"``: the first slice's current is fitted to magnetics and E_r-corrected MSE by
  :func:`.fit.reconstruct` with the current-correction dipoles on top of the model shape (the first slice's core
  treatment: the q-floor state by default); the fitted state (whose ohmic part then carries the corrections, i.e. is
  NOT relaxed) starts the evolution, and the corrections are not applied again;
* ``"magnetics_fit"``: the same first-slice fit with MSE out of its fit groups (magnetics, coil currents and
  plasma current only), for a discharge with no usable MSE; the same acceptance standard and labels apply;
* ``"relaxed"``: the model state of the first slice under its core treatment (the q-floor state by default);
* ``"from_profile"``: a supplied current profile ``<J.B>(rho_tor,norm)`` (e.g. from a prior
  equilibrium; controlled tests), held as a profile through the first slice's pass loop, the state
  being the one with that current on the converged geometry.  By default the profile is used as
  given (its integral sets the current inside the domain edge, and the outer layer carries the rest
  of Ip, which can be negative when the profile was made on other surfaces);
  ``initial_profile_domain_fraction = f`` scales it on every pass so that the current inside the
  domain edge is ``f Ip`` (the scale factor is recorded in the state's ``meta`` and in every slice record as
  ``initial_profile_scale``).  ``f`` lies in (0, 1] by default; a fraction slightly above 1 (a
  reference whose edge current is slightly negative) is accepted only with an explicit
  ``initial_profile_domain_fraction_tolerance``, and the excess ``f - 1`` is recorded;
* ``"auto"``: ``"mse_fit"`` when the first slice has an MSE group declared E_r-corrected; else
  ``"magnetics_fit"`` when it has a flux-loop or a poloidal-field-probe group; else ``"relaxed"`` (the
  choice is recorded as ``initial_auto_choice``).

A first-slice fit must end ``"converged"`` or ``"converged_within_noise"`` to start a series
(:data:`ACCEPTED_FIT_STATUSES`; a within-noise fit carries its label into the first slice's record, ``fit.status``
and ``start_label``): any other status refuses the series with the reason
(``status="refused_initial_fit_not_converged"``), unless ``initial_fit_nonconverged="proceed_labeled"``
was set, in which case the series starts from that fit's center and the start is labeled in the result
(``initial_fit_nonconverged_start``) and in the first slice's fit record (``start_label``).
First-slice retry (:data:`FIRST_SLICE_RETRY_RULE`, an option; default off): with
``initial_fit.core_start="staged_on_failure"`` (:data:`.fit.CORE_START_ON_FAILURE_RULE`; it needs the correction term
``a_eta`` free) a first-slice fit that does not converge is rerun once with the staged start, and the series is
refused if the rerun does not converge either; recorded as ``initial_fit_retry``.  It is refused together with
``initial_fit_nonconverged="proceed_labeled"``.  Filter fits keep their own rule (a fit that is not converged is not
absorbed); a staged start of a filter fit, and ``core_start="staged"`` of the first-slice fit, are refused.

Fit interaction: (i) default -- the initial state is fitted once; later slices are evolved and
SCORED with no fitting (a prediction test); (ii) ``filter=True`` -- at every later slice the standing current
corrections are REFITTED on the evolved state with the single-slice prior (below); with ``filter_times`` given, only
at the slices whose time lies within ``filter_time_tol`` of one of those times (every other slice is evolved and
scored without fitting, and its record says ``filter: None``).  A filter fit with status ``"converged"`` or
``"converged_within_noise"`` is absorbed (the label is kept in the slice's ``filter.status``); any other fit status
leaves the slice at its evolved, unfitted equilibrium and state, which are scored and carried; the record says
``absorbed: False`` with the fit's status.

The current corrections in the evolution (:data:`FILTER_CORRECTION_RULE`).  The corrections are a STANDING
non-inductive source ``sum_k S_k g_k`` (amplitudes ``S_k`` fractions of Ip, the zero-net dipoles of
:func:`.current_model.correction_shapes`, the same shapes as in a single-slice fit, on each end's geometry) of every
interval.  Under the q floor their response is advanced as in the single-slice closure: the carried state is split
into the model part (the state minus its standing correction part) and the standing correction part
(``meta["standing_correction_part"]``); the floor acts on the model part only, and the standing part is advanced with
the plain resistivity under the standing source (section "Core treatment" above).  A series of identical slices
therefore stands still on the first slice's state.  The standing amplitudes are those of the most recent fit: the
first slice's fit, then every absorbed filter fit (no source of a fit acts over its own interval only).

A filter fit refits the standing amplitudes with the single-slice model (the first fit's model).  Its parameters are
the TOTAL standing amplitudes ``a_k`` under the single-slice prior N(0, 0.02 Ip) on each dipole's moved current, the
start the amplitudes standing so far.  The prediction (the evolved state of the interval, advanced with the
standing amplitudes so far under the prediction's parameters, and its consistent equilibrium) is the reference of
the fit.  Every trial state is the prediction's evolved state, on the prediction's own accepted equilibrium, plus
the single-slice state (the state a single-slice fit makes: the core-treated steady state of the model sources plus
the plain steady response of the correction source, :func:`.current_model.assemble`) of the trial's parameters on
the trial's own geometry minus the single-slice state of the prediction's parameters on the prediction's geometry.
Under the q floor the change of the plain correction response joins the standing part, the rest the model part.
A trial's departure from the prediction -- its parameters and the change of the geometry they bring -- therefore
acts on the state exactly as in a single-slice fit (the same columns, the model part re-relaxed to the trial's
geometry), not through an advance over the interval and not by a uniform rescale; the evolution over the interval
enters through the prediction only.  The amplitudes, the plasma-current target ``ip_rel`` and the multipliers
``s_bs`` / ``s_cd`` act through the sources (the multipliers at their held values: a series refuses ``s_cd``,
``s_pfast``, ``s_temp`` and ``s_bs`` as free parameters, :data:`SERIES_MULTIPLIER_REFUSAL`), ``s_press`` on the pressure and through the geometry (the kinetic
sources do not follow it, as in a single-slice fit).  On identical data the refit has the first fit's stationary
point.  Each trial costs the single-slice state on its geometry (the floored steady state and two plain steady
states under the q floor, one steady state otherwise) and no advance over the interval; the prediction's
single-slice state is computed once per fit.  The state a fit's center scored and the state carried on from the
slice are the same state (re-made on the accepted center's equilibrium with the center's parameters); an absorbed
fit's amplitudes become the standing source of every later interval.  A prediction slice and a non-absorbed fit keep
the standing amplitudes.  A trial state's core record describes the trial state's own q, not the prediction's end
(:data:`REFIT_CORE_RECORD_RULE`; a record only).

The first slice's corrections (``SeriesSettings.first_slice_corrections``, :data:`FIRST_SLICE_CORRECTION_RULES`).
Default ``"standing_source"``: the first slice's fitted amplitudes are the first standing source.
``"start_state_only"`` (NOT the default; kept only so that the engine cross-check and the ported engine tests run at
their original values): the first slice's corrections are in its state only and are no source of any later
interval, so their current relaxes resistively over the series; it is refused together with ``filter=True`` (a filter
fit refits standing corrections, which this rule does not have).  Each slice records the standing amplitudes its
interval used (``interval.standing_correction_source``) and the amplitudes standing after it
(``standing_correction_source``); its current split books the standing source as ``correction``, not as ohmic.
Every slice records what its corrections did to the core (``correction_core_effect``: the first slice's fit record;
an absorbed filter fit's slice with its standing corrections removed in the single-slice form; none on a prediction
slice).

Records of the current corrections (records only, nothing reads them): each fit's corrections in units of their
prior sigma (``correction_size``: per function and root-sum-square); every slice's change of the standing amplitudes
since the first slice per function (``standing_correction_change``: in units of the filter fit's prior sigma, with a
plain flag where a magnitude exceeds :data:`STANDING_CHANGE_REPORT_LEVEL` -- a REPORTING level for the reader, not an
acceptance criterion).
Steady-state input check (``steady_state_check``, ON by default, a RECORD that steers nothing; it costs a pass loop
per checked slice): the slice's unfitted model steady state (the single-slice core treatment, the unfitted parameters
on every slice -- no corrections, no core conductivity correction, pressure factor 1, no Ip offset --, the slice's own
inputs and its reference boundary as the anchor target) scored on the MSE chords by radius (:data:`MSE_RADIAL_CLASSES_M`, :func:`steady_state_check`) next
to the slice's own result; the solver is restored afterwards and the series continues from the slice's own result.
It is made at the first slice, at every ``steady_state_check_every``-th slice after it and at the last slice
(:data:`STEADY_STATE_CHECK_CADENCE_RULE`); a consistent slice where it is not made records that it was skipped
(:func:`steady_state_check_skipped`), never a value of another slice.
Slice solve counts exclude the check's solves, which its record states; the series total includes them.

The core conductivity correction in a series (:data:`CORE_CONDUCTIVITY_SERIES_RULE`, recorded per slice as
``core_conductivity_correction`` where the correction term is in use).  Where a fit of the series frees ``a_eta``
(:func:`.current_model.conductivity_correction`), it is refitted at every fitted slice -- the first-slice fit and each
filter fit -- under the single-slice prior, starting from the carried value, with no link between slices.  The value of
the most recent fitted slice (the first-slice fit or an absorbed filter fit) is carried in the prediction's parameters
and sets the conductivity at BOTH ends of the next interval (each end on its own geometry), of every steady state the
series makes (the first slice's standing part, a filter trial's single-slice states), not of the unfitted
steady-state check; a
filter trial's departure of ``a_eta`` from the carried value acts through the single-slice states, as every other
parameter.  A series of identical slices therefore stands still on the single-slice state with ``a_eta``.  Where no
fit frees it and no starting parameter carries it, nothing of it is in the series (the plain conductivity of each
slice).

The vessel/eddy-current contribution through the previous slice's flux is not modeled.

Numerical defaults (documented; each a setting): the carried state lives on ``n_cells`` uniform rho_tor,norm cells
(:class:`.current_model.CurrentModelSettings`); the diffusion is advanced with TR-BDF2 in steps of at most
``dt_max = 1 ms``; the diffusion and the equilibrium are coupled by Picard iteration within each step.

@authors Daniel Burgess
@date December 2026
@ingroup doxy_oft_python
'''

import contextlib
import copy
import dataclasses
import functools
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import current_model as _cm
from . import fit as _fit
from . import orientation as _ori
from . import sawtooth as _saw
from . import solver_rows as _rows
from .diffusion import CurrentDiffusion, CurrentState, GeometrySchedule, IpBoundary, OuterLayer
from .score import chi2_report, flux_offset_record, score

__all__ = ["SliceData", "SeriesSettings", "run_series", "INITIAL_MODES", "SAWTOOTH_MODES", "check_zeff_series",
           "steady_state_check"]

INITIAL_MODES = ("auto", "mse_fit", "magnetics_fit", "relaxed", "from_profile")
#: The initial modes that start a series from a first-slice fit (``"magnetics_fit"``: MSE out of the fit groups).
FIT_START_MODES = ("mse_fit", "magnetics_fit")
#: The measurement groups whose presence lets ``initial="auto"`` choose ``"magnetics_fit"`` without usable MSE.
MAGNETIC_GROUPS = ("flux_loop", "bpol_probe")
#: Core treatments of a series (module docstring): ``"q_floor"`` (default) and the explicit option ``"off"``;
#: ``"crash_times"`` is recognized and refused (:data:`CRASH_TIMES_REFUSAL`).
SAWTOOTH_MODES = ("q_floor", "crash_times", "off")
#: The first slice's ``CurrentModelSettings.core_relaxation`` under each series mode.
FIRST_SLICE_CORE = dict(q_floor="q_floor", crash_times="none", off="none")
#: Why a core treatment of the model settings other than the series' own is refused (check_series_model_settings):
#: the model settings of a series state the series' core treatment, default or not, so the record shows one.
CORE_RELAXATION_SERIES_REFUSAL = (
    "a series sets its core treatment from SeriesSettings.sawtooth (FIRST_SLICE_CORE) on every slice and steady "
    "state, and its model settings state that same treatment; choose it with SeriesSettings.sawtooth (sawtooth 'off' "
    "for no core treatment) and pass the series' own core_relaxation in the model settings")
#: The ramp-up rule in a series (:attr:`.fit.FitSettings.ramp_rule`): the first slice follows the single-slice rule,
#: with "auto" decided on its assembled, unfitted state (:data:`RAMP_FIRST_SLICE_START_RULE`); a
#: later slice never applies it (the series evolves the current itself), so the filter fit runs with "off".
RAMP_LATER_SLICES = _fit.SUPPLIED_STATE_RAMP_NOTE
#: Why a first slice whose ramp-up rule chooses "held" is refused in this build.
RAMP_FIRST_SLICE_REFUSAL = ("a first slice with the ramp-up term 'held' is not built in this module yet: its ramp current "
                            "must be released into the carried state (the first-slice ramp release, a later stage of "
                            "the series); start the series in flat top, or fit the slice on its own")
#: When a first slice under the "auto" ramp-up rule is refused (:func:`.fit.series_first_slice_ramp`), and what the
#: series records of the choice (``first_slice_ramp``).
RAMP_FIRST_SLICE_START_RULE = (
    "first slice, ramp_rule 'auto': the choice is made on the assembled, unfitted state (the starting geometry's "
    "start-rule assembly of the fit's first center, no solve; fit.SERIES_FIRST_SLICE_RAMP_RULE) and a 'held' choice "
    "refuses the series there, before any solve of the fit; at_start is that choice, after_fit the same measure on the "
    "fitted state (the returned center's assembly; a record only, it decides nothing)")
#: Status of the series record of that refusal (the NotImplementedError carries the record as ``series_record``).
REFUSED_FIRST_SLICE_RAMP_HELD = "refused_first_slice_ramp_held"
#: Why measured sawtooth crash times are refused in this build (the crash operator, its schedule and the
#: measured-crash start of the first slice are a later stage of the port).
CRASH_TIMES_REFUSAL = ("measured sawtooth crash times (sawtooth='crash_times', crash_times, crash_table) are not built "
                       "in this module yet: the crash operator, the crash schedule and the measured-crash start of the "
                       "first slice are the next stage of the time-series port (sawtooth crash machinery); use "
                       "sawtooth='q_floor' (default) or 'off'")
#: Why the single-slice options of the core model that a series does not carry (the core term a_core and its
#: core_radius, the staged start of a filter fit) are refused in a series in this build: the carried state, the
#: intervals and the filter fits do not carry them, so a series would use them at the first slice only.  The core
#: conductivity correction a_eta (:data:`CORE_CONDUCTIVITY_SERIES_RULE`) and the q floor's options
#: (:data:`CORRECTED_FLOOR_SERIES_RULE`) are carried.
SERIES_NOT_CARRIED = "series mode does not carry it yet"
#: The source and profile multipliers a series refuses as free parameters (of the first-slice fit and of the filter
#: fits): a slice's data do not constrain them (their posterior is their prior), so a series would carry nothing
#: from fitting them; they stay opt-in parameters of a single-slice fit.
SERIES_REFUSED_MULTIPLIERS = ("s_cd", "s_pfast", "s_temp", "s_bs")
SERIES_MULTIPLIER_REFUSAL = ("a time series refuses the multipliers s_cd, s_pfast, s_temp and s_bs as free "
                             "parameters (a slice's data do not constrain them; their fitted value is their prior); "
                             "they are available in single-slice fits")
#: The q floor's options of :class:`.current_model.CurrentModelSettings` with their defaults (the default floor).
FLOOR_OPTION_DEFAULTS = (("floor_state", "model"), ("floor_fraction", 1.0), ("floor_fraction_mixing", "complete"),
                         ("floor_mixing", "none"), ("floor_edge", "sharp"))
#: The same options as arguments of :class:`.sawtooth.ResistiveFloor` with their defaults.
FLOOR_KW_DEFAULTS = (("mixing", "none"), ("edge", "sharp"), ("fraction", 1.0), ("fraction_mixing", "complete"))
#: The q floor on the corrected state in a series (``floor_state = "corrected"``; module docstring; recorded with every
#: interval it applies to).
CORRECTED_FLOOR_SERIES_RULE = (
    "floor_state 'corrected': on every diffusion step the floor's region is decided on the steady state of the step's "
    "full sources (model, standing corrections, and the conductivity of the carried correction term), with the "
    "floor's fraction and mixing, and applied to the whole carried state (no model / correction split); the region is "
    "recomputed every step and may switch on and off between steps (recorded)")
#: floor_during_ramp in a series (recorded when it is "off").
FLOOR_DURING_RAMP_SERIES_NOTE = (
    "inert in a series: a series is flat-top only (a first slice taking the ramp-up term is refused) and later slices "
    "never apply the ramp-up term, so the floor never meets it; 'off' and 'apply' give the same series")
#: The core conductivity correction ``a_eta`` in a series (module docstring; recorded with every slice that uses it).
CORE_CONDUCTIVITY_SERIES_RULE = (
    "refitted at every fitted slice where the fit frees it (the first-slice fit and each filter fit), under the "
    "single-slice prior, starting from the carried value, with no link between slices; the value of the most recent "
    "fitted slice is carried in the prediction's parameters and sets the conductivity at both ends of the next "
    "interval and of every steady state the series makes")
#: The first-slice retry (module docstring): ``SeriesSettings.initial_fit.core_start="staged_on_failure"``.
FIRST_SLICE_RETRY_RULE = (
    "with initial_fit.core_start 'staged_on_failure' a first-slice fit that is not converged is rerun once with the "
    "staged start (fit.CORE_START_ON_FAILURE_RULE); the series starts from the rerun if it is converged and is refused "
    "otherwise; filter fits keep the series' own rule")
#: What a series does when its first-slice fit (:data:`FIT_START_MODES`) did not end ``"converged"``.
INITIAL_FIT_POLICIES = ("refuse", "proceed_labeled")
#: The plasma-current convention of a series (module docstring, "Plasma current in a series"; recorded).
IP_CONVENTION = ("Ip(t) driving each interval: linear from the carried state's current to the next slice's measured "
                 "Ip x (1 + d), d = the relative offset (fitted - measured)/measured of the last fitted Ip, carried "
                 "forward (0 before any Ip fit); a prediction slice is solved to that same target; an absorbed filter "
                 "fit sets d to its own value and rescales the carried state once by (1 + d_new)/(1 + d_old)")
#: The pressure factor ``s_press`` in a series by default (module docstring, "Pressure factor in a series"; recorded).
PRESSURE_FACTOR_SERIES_RULE = (
    "fitted on every fitted slice on its own: the first-slice fit and each filter fit use the single-slice default "
    "free set and prior (s_press free unless a fit's settings name another free set); the first-slice fit starts from "
    "the single-slice start value, a filter fit from the value of the most recent fitted slice (a start point only: no "
    "prior links it to another slice); a slice with no fit (and the prediction that a filter fit starts from) uses the "
    "value of the most recent fitted slice, the model default (1, not stated to the solver) before the first one")
#: The pressure factor under the explicit option ``SeriesSettings.pressure_factor_hold=True`` (recorded).
PRESSURE_FACTOR_HOLD_RULE = (
    "held from the first-slice fit: where initial_fit frees s_press, its fitted value is used by every later "
    "prediction slice, as the starting value of every filter fit and wherever the parameter is fixed; otherwise the "
    "held value is the model default (1, not stated to the solver); where filter_fit frees s_press, each filter fit "
    "refits it under its prior starting from the held value, and an absorbed value applies to that slice only (not "
    "carried)")
#: Fit statuses a filter absorbs and a series may start from (each carries its label into the records).
ACCEPTED_FIT_STATUSES = ("converged", "converged_within_noise")
#: The re-test's reference fit under ``anchor_follow_defer_final_jacobian`` (``filter["anchor_retest"]
#: ["final_jacobian_reference"]``).
RETEST_DEFERRAL_RULE = ("the re-test's reference fit (the slice's own reference boundary) makes its final Jacobian "
                        "only when it can be the slice's answer: when the carried fit is absorbed with a lower fitted "
                        "chi^2 than the reference fit's center, the reference fit is not completed (its solve count "
                        "then leaves its final Jacobian out, and its status and chi^2 are those of its center: a final "
                        "Jacobian that would have failed is not seen; the carried fit is the answer either way); "
                        "otherwise it is completed after the carried fit, at its "
                        "own center and anchor target, and the comparison is made as without the option")
#: The re-test when neither of its two filter fits is absorbed (``filter["anchor_retest"]["neither_rule"]``).
RETEST_NEITHER_RULE = ("neither filter fit of the re-test is absorbed: the slice is the evolved, unfitted prediction "
                       "and nothing carried changes -- the solver's state, probe correction, carried state and the "
                       "carried anchor target are those before the slice's fits, and the moves kept along the carried "
                       "chain stay counted")
#: How a filter fit treats the current corrections (recorded in every series result).
FILTER_CORRECTION_RULE = ("a filter fit refits the standing current corrections with the single-slice model and "
                          "prior: its amplitudes are the total standing amplitudes (prior N(0, 0.02 Ip) on each "
                          "dipole's moved current); each trial state is the prediction's evolved state on the "
                          "prediction's equilibrium plus the single-slice state of the trial's parameters on the "
                          "trial's geometry minus the single-slice state of the prediction's parameters on the "
                          "prediction's geometry (the single-slice columns, geometry response included); an absorbed "
                          "fit's amplitudes are the standing source of every later interval (no in-window source)")
#: The core record of a filter fit's trial state (:func:`_refit_core_record`; recorded with it as
#: ``refit_record.rule``).
REFIT_CORE_RECORD_RULE = (
    "a filter fit's trial state is the prediction's end state plus the change of the single-slice state, so the "
    "entries of the core record that describe the end state's own q are recomputed on the trial state (its model "
    "part under the model-state floor, the whole state under floor_state 'corrected'): state_branch, "
    "rho_floor_crossings, q_min_model_end and q_axis_model_end, on the trial's geometry; the prediction's values are "
    "kept in refit_record.prediction.  The floor's region (rho_floor, rho_floor_inner, floor_branch, acted, "
    "n_cells_flattened) stays the prediction's end region: it is the region with whose resistivity the state's "
    "profiles are made (current_model._supplied_floor_solver), so it is not changed here; the single-slice floor "
    "regions of the trial's and of the prediction's parameters, whose difference the trial state adds, are recorded "
    "in refit_record.region_single_slice.  The step, switch and floor-effect entries describe the prediction's "
    "advance over the interval.  The radii inside refit_record are on the diffusion domain's rho.  A record only: "
    "nothing reads it, no solve is made for it")
#: The core-record entries :func:`_refit_core_record` recomputes on a trial state.
REFIT_CORE_RECOMPUTED = ("state_branch", "rho_floor_crossings", "q_min_model_end", "q_axis_model_end")
#: The entries of a floor record kept in ``refit_record.region_single_slice``.
REFIT_REGION_KEYS = ("floor_branch", "acted", "rho_floor", "rho_floor_inner", "n_cells_flattened")
#: How the first slice's fitted corrections act in the later intervals (``SeriesSettings.first_slice_corrections``;
#: recorded).  ``"start_state_only"`` is not the default: it is kept only so that the engine cross-check and the ported
#: engine tests run at their original values.
FIRST_SLICE_CORRECTION_RULES = {
    "standing_source": ("the first slice's fitted corrections are the first standing non-inductive source (its "
                        "amplitudes, the steady-form shapes on each end's geometry) of the later intervals, until an "
                        "absorbed filter fit refits them; under the q floor the carried state is split into the model "
                        "part (floored) and the standing correction part (plain resistivity), as in the single-slice "
                        "closure, so a series of identical slices stands still on the first slice's state"),
    "start_state_only": ("NOT THE DEFAULT (kept for the engine cross-check and the ported engine tests only): the "
                         "first slice's corrections are in its starting state only and are no source of any later "
                         "interval; their current relaxes resistively; refused with filter=True")}
#: REPORTING level of the change of the standing amplitudes since the first slice [prior sigmas of each function]
#: (``standing_correction_change``): a plain flag for the reader where a magnitude exceeds it.  Not an acceptance
#: criterion; nothing reads it and it steers nothing.
STANDING_CHANGE_REPORT_LEVEL = 3.0
#: Radial classes of the MSE chords in the ``steady_state_check`` record: edges of ``|R_chord - R_axis|`` [m] (core
#: below the first, mid between, outer above the second); a reporting convention of that record only.
MSE_RADIAL_CLASSES_M = (0.15, 0.35)
STEADY_STATE_CHECK_NOTE = ("a record for the reader: the slice's model steady state with no fit (the unfitted "
                           "parameters on every slice, the slice's reference boundary as the anchor target), scored on "
                           "the same chords as the slice's own result; nothing reads it")
#: The floor of the steady-state check (recorded with it where the floor is not the default one).
STEADY_STATE_CHECK_FLOOR_NOTE = ("the check's steady state is made with the same q floor variant as the series' "
                                 "intervals (the same current-model settings: floor_state, fraction, mixing, edge); "
                                 "with floor_state 'corrected' and zero corrections the corrected state is the model "
                                 "state")
#: Which slices the steady-state check is made at (``SeriesSettings.steady_state_check_every``).
STEADY_STATE_CHECK_CADENCE_RULE = ("made at the first slice, at every steady_state_check_every-th slice after it "
                                   "(slice index a multiple of it) and at the last slice of the series; 1: every slice")


def check_series_settings(s):
    """Refuse the settings a time series does not take (ValueError / NotImplementedError; changes nothing).  Called
    when :class:`SeriesSettings` is built and again when a series starts (:func:`run_series`), so a settings object
    changed after it was built is refused before any solve."""
    if s.first_slice_corrections not in FIRST_SLICE_CORRECTION_RULES:
        raise ValueError(f"first_slice_corrections must be one of {tuple(FIRST_SLICE_CORRECTION_RULES)}")
    if s.first_slice_corrections == "start_state_only" and s.filter:
        raise ValueError("first_slice_corrections='start_state_only' is refused with filter=True: a filter fit "
                         "refits the standing corrections, which that rule does not have")
    if s.initial not in INITIAL_MODES:
        raise ValueError(f"initial must be one of {INITIAL_MODES}")
    if s.sawtooth not in SAWTOOTH_MODES:
        raise ValueError(f"sawtooth must be one of {SAWTOOTH_MODES}")
    if (s.sawtooth == "crash_times" or s.crash_table is not None or
            (s.crash_times is not None and len(s.crash_times) > 0) or s.crash_record_start is not None):
        raise NotImplementedError(CRASH_TIMES_REFUSAL)
    if s.crash_times is not None:
        raise ValueError("crash_times is empty (give None)")
    tol = float(s.initial_profile_domain_fraction_tolerance)
    if not 0.0 <= tol < 1.0:
        raise ValueError("initial_profile_domain_fraction_tolerance must lie in [0, 1)")
    if s.initial_profile_domain_fraction is not None and not (
            0.0 < float(s.initial_profile_domain_fraction) <= 1.0 + tol):
        raise ValueError("initial_profile_domain_fraction must lie in (0, 1 + "
                         "initial_profile_domain_fraction_tolerance] (default tolerance 0: (0, 1]); an enclosed "
                         "fraction above 1 means a negative current outside the domain edge")
    every = s.steady_state_check_every
    if isinstance(every, (bool, np.bool_)) or not isinstance(every, (int, np.integer)) or int(every) < 1:
        raise ValueError("steady_state_check_every must be an integer >= 1 (1: the check at every slice)")
    if s.initial_fit_nonconverged not in INITIAL_FIT_POLICIES:
        raise ValueError(f"initial_fit_nonconverged must be one of {INITIAL_FIT_POLICIES}")
    if s.filter_times is not None:
        if not s.filter:
            raise ValueError("filter_times select the slices of the filter: they need filter=True")
        if not tuple(float(t) for t in s.filter_times):
            raise ValueError("filter_times is empty (give None to fit at every slice)")
    if s.filter_fit is None:
        # as the d3d series front end: initial_fit None is the single-slice defaults, filter_fit None has no default
        # to put in its place other than the one the settings are built with (read with filter=False too: the prior
        # sigmas of the standing corrections)
        raise ValueError("filter_fit is None: give a FitSettings, or build the SeriesSettings without filter_fit for "
                         "its default")
    initial_fit = _fit.FitSettings() if s.initial_fit is None else s.initial_fit
    for name, fs in (("initial_fit", initial_fit), ("filter_fit", s.filter_fit)):
        if fs.core_start != "cold" and not (name == "initial_fit" and fs.core_start == "staged_on_failure"):
            raise NotImplementedError(f"{name}.core_start={fs.core_start!r} is refused (the staged start of the core "
                                      f"term): " + SERIES_NOT_CARRIED)
        bad = _cm.supplied_state_parameters_refused(fs.free)
        if bad:
            raise NotImplementedError(f"{name}.free names " + ", ".join(bad) + ", refused: " + SERIES_NOT_CARRIED)
    mult = [f"{name}.free names {n}" for name, fs in (("initial_fit", initial_fit), ("filter_fit", s.filter_fit))
            for n in SERIES_REFUSED_MULTIPLIERS if n in tuple(fs.free)]
    if mult:
        raise ValueError("; ".join(mult) + ": refused, " + SERIES_MULTIPLIER_REFUSAL)
    if initial_fit.core_start == "staged_on_failure" and s.initial_fit_nonconverged != "refuse":
        raise ValueError("initial_fit.core_start='staged_on_failure' (the first-slice retry) refuses the series when "
                         "the rerun is not converged either: it cannot be combined with initial_fit_nonconverged="
                         f"{s.initial_fit_nonconverged!r}")
    if initial_fit.ramp_rule == "held":
        raise NotImplementedError("initial_fit.ramp_rule='held': " + RAMP_FIRST_SLICE_REFUSAL)
    if s.filter_fit.ramp_rule == "held":
        raise ValueError("filter_fit.ramp_rule='held' is refused: a later slice of a series never applies the "
                         "ramp-up rule (" + RAMP_LATER_SLICES + ")")


@dataclass
class SliceData:
    """Inputs of one time slice: ``time`` [s], measurement set (with ``ip``), reference boundary
    (anchor), kinetic inputs, sources and the vacuum ``F0`` AT THAT TIME."""
    time: float
    measurements: Any
    reference_boundary: np.ndarray
    kinetics: Any
    sources: Any
    label: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    F0: Optional[float] = None       # vacuum R0 B_phi [T m] at this time (sign as the discharge); None: keep


@dataclass
class SeriesSettings:
    """Every setting of the series driver (recorded)."""
    initial: str = "auto"
    initial_profile: Optional[Any] = None                # (rho_tor_norm, <J.B> [A T/m^2]) for "from_profile"
    initial_profile_domain_fraction: Optional[float] = None   # scale it to carry f Ip inside the domain edge
    initial_profile_domain_fraction_tolerance: float = 0.0    # f may exceed 1 by up to this (excess recorded)
    initial_fit: Optional[_fit.FitSettings] = None       # None: FitSettings() (the single-slice defaults); its
    #                                                      core_start "staged_on_failure" is the first-slice retry
    #                                                      (FIRST_SLICE_RETRY_RULE)
    initial_fit_nonconverged: str = "refuse"             # INITIAL_FIT_POLICIES
    filter: bool = True                                  # default: a filter fit at every slice
    # default: the single-slice free set and priors (s_press fitted at every filtered slice), the moving anchor target
    # on, at most 2 moves per slice (the capped form; the bound along a carried chain is anchor_follow_total); the
    # ramp-up rule is never applied by a filter fit (RAMP_LATER_SLICES: "auto" is not applied, "held" is refused)
    filter_fit: _fit.FitSettings = field(default_factory=lambda: _fit.FitSettings(
        anchor_follow=True, anchor_follow_max_steps=2))
    pressure_factor_hold: bool = False       # EXPLICIT OPTION: hold the first-slice fit's s_press over the series
    #                                          (PRESSURE_FACTOR_HOLD_RULE); default: fitted per slice
    filter_times: Optional[Sequence[float]] = None       # with filter=True: fit only at these slice times [s]
    filter_time_tol: float = 1.0e-6                      # [s] match tolerance of filter_times
    steady_state_check: bool = True                      # record (steers nothing): unfitted steady state on MSE
    steady_state_check_every: int = 1                    # its cadence (STEADY_STATE_CHECK_CADENCE_RULE): the first
    #                                                      slice, every n-th slice and the last; 1: every slice
    dt_max: float = 1.0e-3                               # diffusion step [s]
    scheme: str = "trbdf2"
    sawtooth: str = "q_floor"                            # SAWTOOTH_MODES ("crash_times": refused in this build)
    crash_times: Optional[Sequence[float]] = None        # measured crash times [s]: refused in this build
    crash_table: Optional[Any] = None                    # crash times with their detection coverage: refused
    crash_record_start: Optional[float] = None           # [s] start of the crash detection: refused
    zeff_series_source: Optional[str] = None  # the series' ONE Z_eff source kind for the checked-source rule
    #                                            ("impurity_density" or "line_integrated"; see check_zeff_series)
    zeff_source_schedule: Optional[Sequence[Dict[str, Any]]] = None  # NON-DEFAULT: declared Z_eff source intervals
    #                                            (start, end, candidate, source); checked within each interval
    keep_going_after_failure: bool = False   # True: a failed slice is recorded and skipped; the next interval
    #                                          starts from the last consistent state (recorded per slice)
    # Moving anchor target in a series (only with FitSettings.anchor_follow on in the first-slice fit or the filter):
    anchor_carry_retest: bool = False        # True: a carried target is used on a slice only if its filter fit has a
    #                                          lower fitted chi^2 than the filter fit on the slice's own reference
    #                                          boundary (a second filter fit per slice with a carried target)
    anchor_follow_total: Optional[int] = 8      # at most this many kept moves along one carried chain (None: no bound)
    # FIRST_SLICE_CORRECTION_RULES: "standing_source" (default) or "start_state_only" (NOT the default; kept only so
    # that the engine cross-check and the ported engine tests run at their original values)
    first_slice_corrections: str = "standing_source"

    def __post_init__(self):
        check_series_settings(self)
        if self.filter_times is not None:
            self.filter_times = tuple(float(t) for t in self.filter_times)
        if self.initial_fit is None:
            self.initial_fit = _fit.FitSettings()

    def steady_state_check_at(self, k, n):
        """True when the steady-state check is made at slice ``k`` of ``n`` (:data:`STEADY_STATE_CHECK_CADENCE_RULE`;
        never with ``steady_state_check`` off)."""
        if not self.steady_state_check:
            return False
        return k == 0 or k == n - 1 or k % int(self.steady_state_check_every) == 0

    def filter_at(self, t):
        """True when the filter fits the slice at time ``t`` [s] (every slice without ``filter_times``)."""
        if not self.filter:
            return False
        if self.filter_times is None:
            return True
        return any(abs(float(t) - ft) <= self.filter_time_tol for ft in self.filter_times)

    def as_dict(self):
        d = {k: v for k, v in asdict(self).items() if k not in ("initial_profile", "crash_table")}
        d["initial_profile"] = None if self.initial_profile is None else "supplied (rho_tor_norm, <J.B>)"
        d["crash_table"] = None
        d["ramp_rule_later_slices"] = RAMP_LATER_SLICES
        d["sawtooth_rule"] = {
            "q_floor": ("time-averaged core: the resistive q floor (CurrentModelSettings.q_floor) on every diffusion "
                        "step -- the resistivity inside the single-slice region of the step's model sources set to "
                        "its value at the region's edge -- the floor on the model part only, the standing corrections' "
                        "part advanced with the plain resistivity"),
            "off": "EXPLICIT OPTION: no core treatment (a warning is recorded on every slice whose evolved q falls "
                   "below 1)"}[self.sawtooth]
        d["first_slice_core_relaxation"] = FIRST_SLICE_CORE[self.sawtooth]
        d["first_slice_corrections_rule"] = FIRST_SLICE_CORRECTION_RULES[self.first_slice_corrections]
        return d


def _layer_integrals(lag, sigma_ge, jni_ge):
    _, sl = _cm._domain_arrays(lag, sigma_ge, log=True)
    _, jl = _cm._domain_arrays(lag, jni_ge)
    L = lag["layer"]
    return float(L.integral(L.conductance_density(sl))), float(L.integral(L.source_density(jl))), float(L.fpol_lcfs)


def _jni(lag, kin, src, params):
    ph, ge = lag["phys"], lag["phys"]["psi_n"]
    p = _cm.full_params(params)
    jcd = p["s_cd"] * src.jdotb_at(ge, b2=ph["b2"], fpol=ph["F"], inv_r2=ph["inv_r2"], rho=ph["rho"])
    return p["s_bs"] * lag["jbs"] + jcd


def _conductivity(lag, cfg, params):
    """The conductivity on ``lag``'s physics grid under the parameters ``params``: with the core conductivity
    correction (:func:`.current_model.conductivity_correction`, as :func:`.current_model.assemble` takes it) where the
    parameters carry ``a_eta``, else ``lag["sigma"]`` itself."""
    p = _cm.full_params(params)
    if "a_eta" not in p:
        return lag["sigma"]
    return _cm.conductivity_correction(lag, cfg, _cm.conductivity_correction_amplitude(p))["sigma"]


def _eta_of(params):
    """The correction term ``a_eta`` the parameters carry, or None where they carry none."""
    p = _cm.full_params(params)
    return _cm.conductivity_correction_amplitude(p) if "a_eta" in p else None


def _standing_source(lag, cfg, ip, amps):
    """The first slice's standing correction source ``sum_k A_k g_k`` on ``lag``'s physics grid: the steady-form
    shapes of a single-slice fit (:func:`.current_model.correction_shapes`), summed in the order of
    :func:`.current_model.assemble`."""
    jc = np.zeros_like(np.asarray(lag["phys"]["psi_n"], float))
    for a, g in zip(amps, _cm.correction_shapes(lag, cfg, abs(float(ip)))):
        jc = jc + a * g
    return jc


def _standing_part0(lag, jni_model, cfg, amps, ip, st0, sigma=None):
    """The first slice's standing correction part ``(psi, psi_boundary)`` under the q floor: the plain steady state
    with the corrections among the sources minus the one without them (:func:`.current_model.assemble`, which adds
    exactly this to the floored model state), on ``st0``'s faces; ``sigma`` the conductivity on the physics grid
    (None: ``lag["sigma"]``; :func:`_conductivity`)."""
    ipv = abs(float(ip))
    st_c = _cm.build_solver(lag, jni_model + _standing_source(lag, cfg, ipv, amps), ipv,
                            sigma=sigma).steady_state(st0.rho_faces)
    st_m = _cm.build_solver(lag, jni_model, ipv, sigma=sigma).steady_state(st0.rho_faces)
    return (np.asarray(st_c.psi, float) - np.asarray(st_m.psi, float), float(st_c.psi_boundary - st_m.psi_boundary))



def floor_options(cfg):
    """The q floor's options of ``cfg`` as keyword arguments of :func:`.sawtooth.resistive_floor_steady` and
    :class:`.sawtooth.ResistiveFloor` (``mixing`` and, where not the defaults, ``edge``, ``fraction`` and
    ``fraction_mixing``): the arguments :func:`.current_model.assemble` gives the single-slice floor."""
    return dict(mixing=cfg.floor_mixing, **_cm._floor_edge_kw(cfg))


def on_corrected(s, cfg):
    """Whether the series' floor acts on the corrected state (``floor_state = "corrected"`` under the q floor; module
    docstring): the region decided on the step's full sources and applied to the whole carried state, no split."""
    return s.sawtooth == "q_floor" and getattr(cfg, "floor_state", "model") == "corrected"


def floor_settings_record(cfg):
    """RECORD of the floor variant of ``cfg`` where it is not the default one (floor_state, floor_fraction,
    floor_fraction_mixing, floor_mixing, floor_edge); empty for the default floor."""
    out = {}
    for name, default in FLOOR_OPTION_DEFAULTS:
        v = getattr(cfg, name, default)
        if v != default:
            out[name] = v
    return out


def _model_steady(lag, jni_model, ip, s, cfg, rf, sigma=None, floor_box=None):
    """The single-slice core-treated steady state of the sources ``jni_model`` at the Ip target ``ip`` on the
    faces ``rf``: the floored steady state under the q floor (:func:`.sawtooth.resistive_floor_steady` with the floor's
    options, as :func:`.current_model.assemble`), else the plain steady state; ``sigma`` as :func:`_standing_part0`.
    ``floor_box`` (a dict, optional): receives the floor's record under ``"record"`` (a record only)."""
    sol = _cm.build_solver(lag, jni_model, abs(float(ip)), sigma=sigma)
    if s.sawtooth == "q_floor":
        st, rec, _ = _saw.resistive_floor_steady(sol, rf, cfg.q_floor, **floor_options(cfg))
        if floor_box is not None:
            floor_box["record"] = rec
        return st
    return sol.steady_state(rf)


def _correction_response(lag, jni_model, cfg, amps, ip, rf, sigma=None):
    """The plain steady response ``(psi, psi_boundary)`` of the correction source ``sum_k a_k g_k`` at the Ip target
    ``ip`` on the faces ``rf``: the plain steady state with it among the sources minus the one without (what
    :func:`.current_model.assemble` adds to the floored model state); zero for zero amplitudes; ``sigma`` as
    :func:`_standing_part0`."""
    if amps is None or not any(float(a) != 0.0 for a in amps):
        return np.zeros(rf.size - 1), 0.0
    ipv = abs(float(ip))
    st_c = _cm.build_solver(lag, jni_model + _standing_source(lag, cfg, ipv, amps), ipv, sigma=sigma).steady_state(rf)
    st_m = _cm.build_solver(lag, jni_model, ipv, sigma=sigma).steady_state(rf)
    return np.asarray(st_c.psi, float) - np.asarray(st_m.psi, float), float(st_c.psi_boundary - st_m.psi_boundary)


def _single_slice_state(lag, sl, cfg, s, params, ip, rf, floor_box=None):
    """The single-slice state of the parameters ``params`` on ``lag`` at the Ip target ``ip`` on the faces ``rf``
    (what :func:`.current_model.assemble` makes without a supplied state, the series' core treatment in place of
    ``cfg.core_relaxation``), as ``(psi, psi_boundary, part)``: under the q floor the floored steady state of the model
    sources plus the plain steady response of the correction source (``part``, ``(psi, psi_boundary)``, the standing
    correction part); under the q floor on the corrected state (:func:`on_corrected`) the floored steady state with the
    corrections among the sources, as :func:`.current_model.assemble` makes it (``part`` None: no split); otherwise the
    plain steady state with the corrections among the sources (``part`` None).  The conductivity is the one of the
    parameters' core conductivity correction (:func:`_conductivity`).  ``floor_box``: as :func:`_model_steady` (the
    floor's record of the floored steady state; a record only)."""
    jni = _jni(lag, sl.kinetics, sl.sources, params)
    amps = tuple(float(v) for v in _cm.full_params(params)["a_corr"])
    sig = _conductivity(lag, cfg, params)
    if on_corrected(s, cfg):
        # every source in one solver, in the order of assemble (bootstrap + driven + corrections, zero when none)
        jc = (_standing_source(lag, cfg, abs(float(ip)), amps) if any(a != 0.0 for a in amps)
              else np.zeros_like(np.asarray(lag["phys"]["psi_n"], float)))
        m = _model_steady(lag, jni + jc, ip, s, cfg, rf, sigma=sig, floor_box=floor_box)
        return np.asarray(m.psi, float), float(m.psi_boundary), None
    if s.sawtooth == "q_floor":
        m = _model_steady(lag, jni, ip, s, cfg, rf, sigma=sig, floor_box=floor_box)
        r = _correction_response(lag, jni, cfg, amps, ip, rf, sigma=sig)
        return np.asarray(m.psi, float) + r[0], float(m.psi_boundary) + r[1], r
    if any(a != 0.0 for a in amps):
        jni = jni + _standing_source(lag, cfg, abs(float(ip)), amps)
    m = _model_steady(lag, jni, ip, s, cfg, rf, sigma=sig)
    return np.asarray(m.psi, float), float(m.psi_boundary), None


def _model_change(params, p_pred):
    """True when ``params`` differ from the prediction's ``p_pred`` in the amplitudes, the Ip target, the source
    multipliers or the core conductivity correction (what a filter fit's trial changes in the state beyond the
    geometry)."""
    pp, p0 = _cm.full_params(params), _cm.full_params(p_pred)
    return (tuple(float(v) for v in pp["a_corr"]) != tuple(float(v) for v in p0["a_corr"])
            or any(float(pp[k]) != float(p0[k]) for k in ("ip_rel", "s_bs", "s_cd"))
            or _cm.conductivity_correction_amplitude(pp) != _cm.conductivity_correction_amplitude(p0))


def _refit_state(lag, ref, sl, cfg, s, p_pred, params, amps_prev, ip_pred):
    """A filter fit's trial state (module docstring): the evolved state ``ref["end"]`` of the prediction (advanced
    with the standing amplitudes ``amps_prev``, None: none, to the predicted Ip target ``ip_pred``, under the
    prediction's parameters ``p_pred``, on the prediction's own accepted equilibrium ``ref["lag"]``) plus the
    single-slice state of the trial parameters ``params`` on the trial's geometry ``lag`` minus the single-slice state
    of the prediction's parameters on the prediction's geometry (:func:`_single_slice_state`; the latter is computed
    once per slice and kept in ``ref["single_slice"]``).  A change of the parameters, and the change of the geometry
    it brings, therefore act on the state exactly as in a single-slice fit (the single-slice columns); the evolution
    over the interval enters through the prediction.  Under the q floor the change of the plain correction response
    joins the standing correction part, the rest the model part.

    Returns ``(state, amplitudes, record)``: the trial's amplitudes (None when they and ``amps_prev`` are absent or
    zero) and what was added; the state is the prediction's evolved state itself (a copy) where the trial adds
    nothing (the prediction's own amplitudes, Ip target and multipliers on the prediction's own equilibrium), and the
    record is then None.  The trial's Ip target is the slice's measured Ip times ``1 + ip_rel`` (the base of
    ``ip_pred``)."""
    end = ref["end"]
    pp, p0 = _cm.full_params(params), _cm.full_params(p_pred)
    a_new = tuple(float(v) for v in pp["a_corr"])
    a_old = (0.0,) * len(a_new) if amps_prev is None else tuple(float(v) for v in amps_prev)
    same_model = (all(float(pp[k]) == float(p0[k]) for k in ("ip_rel", "s_bs", "s_cd"))
                  and _cm.conductivity_correction_amplitude(pp) == _cm.conductivity_correction_amplitude(p0))
    rf = end.rho_faces
    meta = dict(end.meta or {})
    if a_new == a_old and same_model and lag is ref["lag"]:
        return CurrentState(rf, end.psi, end.psi_boundary, end.time, meta), amps_prev, None
    ip_new = ip_pred if float(pp["ip_rel"]) == float(p0["ip_rel"]) else _slice_ip(sl) * (1.0 + float(pp["ip_rel"]))
    if "single_slice" not in ref:
        box0 = {}
        ref["single_slice"] = _single_slice_state(ref["lag"], sl, cfg, s, p_pred, ip_pred, rf, floor_box=box0)
        ref["single_slice_floor"] = box0.get("record")
    old = ref["single_slice"]
    box = {}
    new = _single_slice_state(lag, sl, cfg, s, params, ip_new, rf, floor_box=box)
    d_psi, d_pb = new[0] - old[0], new[1] - old[1]
    if a_new == a_old and same_model and not np.any(d_psi) and d_pb == 0.0:
        return CurrentState(rf, end.psi, end.psi_boundary, end.time, meta), amps_prev, None
    meta["ip_A"] = float(ip_new)
    if s.sawtooth == "q_floor" and not on_corrected(s, cfg):
        # the model-state floor: the change of the plain correction response joins the standing part (no split on the
        # corrected state: the whole state is the floored state of every source)
        part = standing_part(end)
        pp0, pb0 = (np.zeros(rf.size - 1), 0.0) if part is None else (np.asarray(part[0], float), float(part[1]))
        meta["standing_correction_part"] = (pp0 + (new[2][0] - old[2][0]), pb0 + (new[2][1] - old[2][1]))
    st = CurrentState(rf, np.asarray(end.psi, float) + d_psi, float(end.psi_boundary) + d_pb, end.time, meta)
    if (st.meta.get("core") or {}).get("core_relaxation") == "q_floor":
        # the core record describes the trial state, not the prediction's end (REFIT_CORE_RECORD_RULE; a record only)
        st.meta["core"] = _refit_core_record(st.meta["core"], st, lag["geom"].phi_b, ref.get("single_slice_floor"),
                                             box.get("record"))
    amps = a_new if (amps_prev is not None or any(a != 0.0 for a in a_new)) else None
    rec = dict(amplitudes_from=list(a_old), amplitudes_to=list(a_new), ip_target_from_A=float(ip_pred),
               ip_target_to_A=float(ip_new), model_change=not same_model,
               max_abs_dpsi_rel=float(np.max(np.abs(d_psi - d_pb)) / max(float(np.ptp(np.asarray(end.psi) -
                                                                                          float(end.psi_boundary))),
                                                                       1e-300)))
    return st, amps, rec


def _refit_core_record(core, state, phi_b, floor_pred, floor_trial):
    """The core record of a filter fit's trial ``state`` (:data:`REFIT_CORE_RECORD_RULE`; a record only, a new dict):
    the prediction's end record ``core`` with :data:`REFIT_CORE_RECOMPUTED` recomputed from the trial state's own q
    (:func:`.sawtooth.face_q` with the boundary toroidal flux ``phi_b`` of the trial's geometry) -- of its model part
    (the state minus its standing correction part, :func:`standing_part`) where it carries one, else of the whole
    state, as :func:`advance_q_floor` records the end state -- and ``refit_record``: the rule, the prediction's
    values of those entries, and the single-slice floor regions of the prediction's (``floor_pred``) and of the
    trial's (``floor_trial``) parameters (:data:`REFIT_REGION_KEYS`; None where not known).  The entries the
    assembly reads (the floor's region, its state and ``q_floor``) are not changed.  A numerical failure is recorded
    (``refit_record.computed`` False) and the prediction's values are kept."""
    out = dict(core)
    qf = float(core["q_floor"])
    prev = {k: copy.deepcopy(core.get(k)) for k in REFIT_CORE_RECOMPUTED}
    rec = dict(rule=REFIT_CORE_RECORD_RULE, recomputed=list(REFIT_CORE_RECOMPUTED), prediction=prev,
               region_single_slice=dict(
                   prediction=None if floor_pred is None else {k: floor_pred.get(k) for k in REFIT_REGION_KEYS},
                   trial=None if floor_trial is None else {k: floor_trial.get(k) for k in REFIT_REGION_KEYS}))
    try:
        part = standing_part(state)
        st = state
        if part is not None and core.get("floor_state") != "corrected":
            st = CurrentState(state.rho_faces, np.asarray(state.psi, float) - np.asarray(part[0], float),
                              float(state.psi_boundary) - float(part[1]), state.time)
        rec["state_part"] = "whole state" if st is state else "model part (the standing correction part removed)"
        q = _saw.face_q(st, phi_b)
        rf = np.asarray(st.rho_faces, float)
        try:
            branch = _saw.floor_region(rf, q, qf)["branch"]
        except _saw.QFloorRefused as exc:      # q below the floor at the domain edge: recorded, not refused here
            branch = None
            rec["state_branch_reason"] = f"{type(exc).__name__}: {exc}"[:300]
        out.update(state_branch=branch, rho_floor_crossings=_saw.floor_crossings(rf, q, qf),
                   q_min_model_end=float(np.nanmin(q)), q_axis_model_end=float(q[0]))
        rec["computed"] = True
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        out.update(prev)
        rec.update(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])
    out["refit_record"] = rec
    return out


def interval_solver(lag0, lag1, jni0, jni1, t0, t1, ip0, ip1, sigma0=None, sigma1=None):
    """Time-dependent :class:`CurrentDiffusion` on ``[t0, t1]`` between two slices' lagged inputs
    (module docstring).  The outer layer's ``|F|`` at the last closed surface is linear in time between the two
    slices' values (consistent with the domain's ``F`` at both ends).  ``sigma0`` / ``sigma1``: the conductivity at
    each end on that end's physics grid (None: the slice's own ``lag["sigma"]``; the core conductivity correction,
    :func:`_conductivity`)."""
    sg0 = lag0["sigma"] if sigma0 is None else sigma0
    sg1 = lag1["sigma"] if sigma1 is None else sigma1
    g0, g1 = lag0["geom"], lag1["geom"]
    if not np.array_equal(g0.rho, g1.rho):
        g1 = g1.resample(g0.rho)
    geos = [copy.copy(g0), copy.copy(g1)]
    for g in geos:
        g.dphib_dt = 0.0
    sched = GeometrySchedule([t0, t1], geos)
    rho = g0.rho
    s0, _ = _cm._domain_arrays(lag0, sg0, log=True)
    s1, _ = _cm._domain_arrays(lag1, sg1, log=True)
    j0, _ = _cm._domain_arrays(lag0, jni0)
    j1, _ = _cm._domain_arrays(lag1, jni1)
    a0, b0, f0 = _layer_integrals(lag0, sg0, jni0)
    a1, b1, f1 = _layer_integrals(lag1, sg1, jni1)
    c0, c1 = float(lag0["psi_n_edge"]), float(lag1["psi_n_edge"])
    if abs(c0 - c1) > 1e-12:
        raise ValueError(f"domain edge changed between slices ({c0} -> {c1}): not supported")
    flay = ((t0, t1), (f0, f1))
    layer = OuterLayer(c1, flay, ((t0, t1), (a0, a1)), ((t0, t1), (b0, b1)))
    sol = CurrentDiffusion(sched, ((t0, t1), rho, np.vstack((s0, s1))), IpBoundary(((t0, t1), (ip0, ip1))),
                           j_ni=((t0, t1), rho, np.vstack((j0, j1))), outer_layer=layer)
    return sol, dict(fpol_lcfs_used=[f0, f1], layer_fpol="linear", fpol_lcfs_change=f1 - f0,
                     dphib_dt=(g1.phi_b - g0.phi_b) / (t1 - t0), layer_A=(a0, a1), layer_B=(b0, b1))


def advance_plain(sol, state, t1, settings, dt):
    """Advance ``state`` to ``t1`` with no core treatment (``sawtooth="off"``).  Returns ``(end_state, events,
    trajectory_states)`` with no events (the measured-crash stage inserts its crash operator here)."""
    end = sol.advance(state, t1, dt=dt, scheme=settings.scheme)
    return end, [], []


def standing_part(state):
    """The standing correction part ``(psi, psi_boundary)`` a series state carries (``meta["standing_correction_part"]``,
    :func:`advance_q_floor`), or None."""
    return (state.meta or {}).get("standing_correction_part")


def advance_q_floor(sol, state, t1, settings, dt, q_floor, sol_standing=None, options=None, corrected=False):
    """Advance ``state`` to ``t1`` with the q floor (the default core treatment, module docstring); ``sol`` carries the
    MODEL sources only, or with ``corrected`` (floor_state "corrected") every source of the interval (model and
    standing corrections), and then the floor's region is decided on them and applied to the whole state
    (``sol_standing`` must be None: no split).  ``options``: the floor's options (:func:`floor_options`; None: the
    default floor), applied on every step through :class:`.sawtooth.ResistiveFloor` with its region decided per step
    (the region searched with them, the cap and, with mixing, the solver's non-inductive modifier on that region).

    Every step uses the resistivity of :class:`.sawtooth.ResistiveFloor` with its region decided per step -- inside
    the single-slice flattening region of ``sol``'s sources at the step's start time
    (:meth:`.sawtooth.ResistiveFloor.region_info`) the resistivity set to its value at the region's edge -- so the
    current stays continuous and Ip is the interval's Ip condition; q is not held at the floor but relaxed toward the
    single-slice floored state of the same sources.

    ``sol_standing`` (optional): the interval's solver with the first slice's standing corrections added to the model
    sources (module docstring, "The first slice's corrections in the later intervals"); ``state`` then carries its
    standing correction part (:func:`standing_part`; zero when it carries none).  As in the single-slice closure the
    floor acts on the MODEL part (``state`` minus the standing part) only, and the standing part is advanced with the
    plain resistivity: the new standing part is the plain advance of ``state`` with ``sol_standing`` minus the plain
    advance of the model part with ``sol``, and the end state is the floored model end state plus that new standing
    part.  The end state carries the new standing part.  A state whose model part is the
    floored steady state of the model sources and whose standing part is the plain steady response of the standing
    source is a fixed point (the floored and the plain operators each hold their own part).

    The region is decided once per step, so the series state depends on the step ``dt`` (``SeriesSettings.dt_max``)
    at first order.

    Returns ``(end_state, core_record)``: ``q_floor``, the number of steps and of steps on which the floor acted, and
    at the end of the interval the region at the end time (``rho_floor`` and ``rho_floor_inner``, the domain's rho;
    None where the floor does not act; ``floor_branch``; ``state_branch``, the branch the end state's own q would
    give, a record) with every crossing of the floor by the model end state's q (``rho_floor_crossings``, inner and
    outer), the outer edge used on the last step and the largest over the interval.  RECORD only: the model end
    state's axis q and minimum q against the same interval advanced from ``state`` without the floor (plain
    resistivity, model sources), and the change of the boundary loop voltage (relative), of ``li3`` (NaN in a series:
    the interval solver's outer layer carries no reference surfaces) and of the domain's ``li3_domain``, and the
    fraction of Ip moved from inside the region at the end time to outside it (0 where there is no region), made in a
    guard (a failure is recorded with ``floor_effect_computed`` False and never ends the series); also the floor's
    branch on every step (``branch_steps``, count per branch) and the smallest distance of the plain steady state's
    axis q from the floor over the steps.  Also, per step (:func:`_step_switch_record`): whether the floor acted, the
    region's outer edge, the number of switches between consecutive steps and the range of the edge, and the axis q of
    the plain steady state the region rule saw."""
    if corrected and sol_standing is not None:
        raise ValueError("the floor on the corrected state acts on the whole state: no standing solver (no split)")
    acc = dict(n_steps=0, n_acted=0, regions=[])
    mod = _saw.ResistiveFloor(sol, q_floor, **(options or {}))
    sol_f = mod.with_solver()
    whole = state
    if sol_standing is not None:
        # the model part: the state minus its standing correction part (the floor acts on it only)
        part = standing_part(state)
        if part is not None:
            state = CurrentState(state.rho_faces, np.asarray(state.psi, float) - np.asarray(part[0], float),
                                 float(state.psi_boundary) - float(part[1]), state.time, dict(state.meta or {}))
    acc["regions"].append(mod.region_info(state))

    def hook(st, t, solver):
        # the region of each step's END state is the one the next step uses (the last one: the end of the interval)
        acc["n_steps"] += 1
        acc["regions"].append(mod.region_info(st))
        return st

    end = sol_f.advance(state, t1, dt=dt, scheme=settings.scheme, post_step=hook)
    used = acc["regions"][:-1]
    acc["n_acted"] = sum(1 for r in used if r["k"] > 0)
    q_end = _saw.face_q(end, sol.geometry_at(end.time).phi_b)
    model_end_crossings = _saw.floor_crossings(end.rho_faces, q_end, q_floor)     # the model end state's q
    # the same interval advanced without the floor: the corrections' response needs it when they are given; otherwise
    # it is made for the record only, inside the record's guard
    e_mod = sol.advance(state, t1, dt=dt, scheme=settings.scheme) if sol_standing is not None else None
    try:
        effect = _interval_floor_effect(sol, sol_f, e_mod, end, q_end, q_floor, r_out=acc["regions"][-1]["rho_inv"],
                                        advance_plain=lambda: sol.advance(state, t1, dt=dt, scheme=settings.scheme),
                                        reference=(INTERVAL_FLOOR_EFFECT_REFERENCE_CORRECTED if corrected else
                                                   INTERVAL_FLOOR_EFFECT_REFERENCE))
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        effect = dict(floor_effect_computed=False, floor_effect_reason=f"{type(exc).__name__}: {exc}"[:300])
    if sol_standing is not None:
        # the standing part: plain advance of the whole state with the standing sources minus that of the model part
        e_st = sol_standing.advance(whole, t1, dt=dt, scheme=settings.scheme)
        new_part = (e_st.psi - e_mod.psi, float(e_st.psi_boundary - e_mod.psi_boundary))
        end = CurrentState(end.rho_faces, end.psi + (e_st.psi - e_mod.psi),
                           end.psi_boundary + (e_st.psi_boundary - e_mod.psi_boundary), end.time,
                           dict(end.meta, standing_correction_part=new_part))
    common = dict(core_relaxation="q_floor", q_floor=float(q_floor), n_steps=acc["n_steps"],
                  n_steps_floor_acted=acc["n_acted"], acted_in_interval=bool(acc["n_acted"]), dt=float(dt))
    if sol_standing is not None:
        common["standing_corrections"] = ("standing part advanced with the plain resistivity, the floor on the model "
                                          "part only")
    if corrected:
        common.update(floor_state="corrected", standing_corrections=CORRECTED_FLOOR_SERIES_RULE)
    for k, v in (options or {}).items():
        if dict(FLOOR_KW_DEFAULTS).get(k) != v:
            common[f"floor_{k}"] = v                 # the floor's options where not the defaults (a record)
    radii = [r["rho_inv"] for r in acc["regions"][:-1] if r["rho_inv"] is not None]
    r_end = acc["regions"][-1]
    core = dict(common, acted=bool(acc["n_acted"]), rho_floor=r_end["rho_inv"],
                rho_floor_inner=r_end["rho_inner"], floor_branch=r_end["branch"], floor_rule=mod.rule,
                state_branch=r_end.get("state_branch"),
                n_cells_flattened=int(r_end["k"]), rho_floor_crossings=model_end_crossings,
                rho_floor_last_step=acc["regions"][-2]["rho_inv"] if len(acc["regions"]) > 1 else None,
                rho_floor_max_interval=max(radii) if radii else None,
                q_min_model_end=float(np.nanmin(q_end)))
    try:                  # the branch of every step: a record only
        core.update(_step_branch_record(acc["regions"], q_floor))
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        core.update(branch_steps=None, branch_steps_reason=f"{type(exc).__name__}: {exc}"[:300])
    core.update(_step_switch_record(acc["regions"]))
    core.update(effect)
    return end, core


def _step_switch_record(regions):
    """RECORD of the floor on every diffusion step of one interval (the regions the steps used): whether it acted on
    each step (``floor_acted_steps``), the region's outer edge on each step (``rho_floor_steps``, the domain's rho;
    None where it did not act), the number of switches on or off between consecutive steps (``n_floor_switches``) and
    the range of the edge over the steps where it acted (``rho_floor_range_steps``, None where it never acted).  Also
    the axis q of the plain steady state the region rule saw on each step (``q_axis_model_steady_steps``, in step
    order with ``floor_acted_steps``) and at the end time (``q_axis_model_steady_end``); None where the rule gave none.
    Nothing reads it."""
    used = regions[:-1]
    acted = [bool(r["k"] > 0) for r in used]
    edges = [None if r["rho_inv"] is None else float(r["rho_inv"]) for r in used]
    on = [e for e in edges if e is not None]
    return dict(floor_acted_steps=acted, rho_floor_steps=edges,
                n_floor_switches=int(sum(1 for a, b in zip(acted[:-1], acted[1:]) if a != b)),
                rho_floor_range_steps=[min(on), max(on)] if on else None,
                q_axis_model_steady_steps=[_q_axis_seen(r) for r in used],
                q_axis_model_steady_end=_q_axis_seen(regions[-1]) if regions else None)


def _q_axis_seen(region):
    """The axis q of the plain steady state the floor's region rule saw (``q_axis_model_steady`` of
    :meth:`.sawtooth.ResistiveFloor.region_info`) as a float; None where the region carries none."""
    v = region.get("q_axis_model_steady")
    return None if v is None else float(v)


def _step_branch_record(regions, q_floor):
    """RECORD of the floor's branch on the diffusion steps of one interval (the regions the steps used, and the one at
    the end time): the count per branch (``branch_steps``) and the smallest distance of the plain steady state's axis
    q from the floor (``q_axis_model_steady_min_abs_dev_floor``).  A numerical failure is recorded
    (:data:`.fit.RECORD_ERRORS`); nothing reads it."""
    try:
        steps = {}
        for r in regions[:-1]:
            steps[str(r.get("branch"))] = steps.get(str(r.get("branch")), 0) + 1
        devs = [abs(float(r["q_axis_model_steady"]) - float(q_floor)) for r in regions
                if r.get("q_axis_model_steady") is not None and np.isfinite(r["q_axis_model_steady"])]
        return dict(branch_steps=steps, q_axis_model_steady_min_abs_dev_floor=min(devs) if devs else None)
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        return dict(branch_steps=None, branch_steps_reason=f"{type(exc).__name__}: {exc}"[:300])


#: The keys of the interval's floor-effect record (:func:`_interval_floor_effect`): only these are taken into the
#: interval's core record, so a record can never overwrite a key of the floor's region or branch.
INTERVAL_FLOOR_EFFECT_KEYS = ("q_axis_model_end", "q_axis_no_floor_end", "q_min_no_floor_end", "v_loop_plain",
                              "v_loop_floor", "d_v_loop_rel", "li3_plain", "li3_floor", "d_li3", "li3_domain_plain",
                              "li3_domain_floor", "d_li3_domain", "current_moved_outside_over_ip",
                              "floor_effect_reference")


#: The reference of the interval's floor-effect record (also where that record failed).
INTERVAL_FLOOR_EFFECT_REFERENCE = ("the same interval advanced from the same carried state without the floor "
                                   "(model sources, before the corrections)")
#: The same reference with the floor on the corrected state (floor_state "corrected").
INTERVAL_FLOOR_EFFECT_REFERENCE_CORRECTED = ("the same interval advanced from the same carried state without the "
                                             "floor (every source: model and standing corrections)")


def _interval_floor_effect(sol, sol_f, plain_end, end, q_end, q_floor, r_out="crossing", advance_plain=None,
                           reference=None):
    """RECORD of the floor's effect over one interval: the model end state (``end``, with the floor; ``sol_f`` the
    solver that made it) against the same interval advanced without the floor (``plain_end``, ``sol``; when it is
    None it is made here by ``advance_plain()``, inside this record's guard); the current moved is counted across
    ``r_out`` (the region's edge, None for no region; ``"crossing"``: the outermost upward crossing of the end state's
    q).  A numerical failure (:data:`.fit.RECORD_ERRORS`) is recorded, not raised: its own keys only
    (:data:`INTERVAL_FLOOR_EFFECT_KEYS`) with ``floor_effect_computed=True``, or, on such a failure, NaN values with ``floor_effect_computed=False`` and
    the reason (``floor_effect_reason``).  ``reference``: the text of the reference (None:
    :data:`INTERVAL_FLOOR_EFFECT_REFERENCE`)."""
    ref_text = INTERVAL_FLOOR_EFFECT_REFERENCE if reference is None else reference
    try:
        if plain_end is None:
            plain_end = advance_plain()
        out = _interval_floor_effect_values(sol, sol_f, plain_end, end, q_end, q_floor, r_out)
        out = {k: out[k] for k in INTERVAL_FLOOR_EFFECT_KEYS}
        out["floor_effect_reference"] = ref_text
        out["floor_effect_computed"] = True
        return out
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        out = dict.fromkeys(INTERVAL_FLOOR_EFFECT_KEYS, float("nan"))
        out.update(floor_effect_reference=ref_text, floor_effect_computed=False,
                   floor_effect_reason=f"{type(exc).__name__}: {exc}"[:300])
        return out


def _interval_floor_effect_values(sol, sol_f, plain_end, end, q_end, q_floor, r_out):
    """The values of :func:`_interval_floor_effect` (unguarded)."""
    p0, p1 = sol.profiles(plain_end), sol_f.profiles(end)
    q0 = np.asarray(p0["q"], float)
    if isinstance(r_out, str):
        r_out = _saw.floor_region(end.rho_faces, q_end, q_floor)["rho_outer"]
    ip = float(p0["ip"])
    moved = 0.0
    if r_out is not None and ip:
        rf = np.asarray(end.rho_faces, float)
        moved = float((np.interp(r_out, rf, p0["I_enclosed"]) - np.interp(r_out, rf, p1["I_enclosed"])) / ip)
    v0, v1 = float(p0["v_loop_boundary"]), float(p1["v_loop_boundary"])
    return dict(q_axis_model_end=float(q_end[0]), q_axis_no_floor_end=float(q0[0]),
                q_min_no_floor_end=float(np.nanmin(q0)),
                v_loop_plain=v0, v_loop_floor=v1, d_v_loop_rel=(v1 / v0 - 1.0) if v0 else float("nan"),
                li3_plain=float(p0["li3"]), li3_floor=float(p1["li3"]), d_li3=float(p1["li3"] - p0["li3"]),
                li3_domain_plain=float(p0["li3_domain"]), li3_domain_floor=float(p1["li3_domain"]),
                d_li3_domain=float(p1["li3_domain"] - p0["li3_domain"]),
                current_moved_outside_over_ip=moved,
                floor_effect_reference=INTERVAL_FLOOR_EFFECT_REFERENCE)


def _branch_log_open():
    """Open a branch log for one slice (:func:`.current_model.open_branch_log`); ``(None, None)`` on a numerical
    failure (:data:`.fit.RECORD_ERRORS`)."""
    try:
        return _cm.open_branch_log()
    except _fit.RECORD_ERRORS:  # a record's numerical failure never ends a series; others raise
        return None, None


def _branch_log_close(token):
    try:
        if token is not None:
            _cm.close_branch_log(token)
    except _fit.RECORD_ERRORS:  # a record's numerical failure never ends a series; others raise
        pass


def _branch_record(log, res, nested=None):
    """:func:`.current_model.branch_flip_record` of one slice's assemblies (a record only; a numerical failure is
    recorded).  ``nested``: the ``floor_branch_record`` of a fit run inside the slice (its filter fit), whose
    Jacobians are the slice's: their count, the mixed count and the mixed list are taken from it
    (``jacobians_from``); without one the slice computed no Jacobian (0)."""
    try:
        if log is None:
            return dict(computed=False, reason="no branch log")
        out = _cm.branch_flip_record(log, None, ((res.assembly or {}).get("core") if res is not None else None))
        if isinstance(nested, dict) and nested.get("n_jacobians") is not None:
            out.update(n_jacobians=int(nested["n_jacobians"]),
                       n_jacobians_mixed_branches=int(nested.get("n_jacobians_mixed_branches") or 0),
                       jacobians_mixed_branches=list(nested.get("jacobians_mixed_branches") or []),
                       jacobians_mixed_branches_total=int(nested.get("jacobians_mixed_branches_total") or 0),
                       jacobians_mixed_branches_truncated=bool(nested.get("jacobians_mixed_branches_truncated")),
                       jacobians_from="the slice's filter fit (its floor_branch_record)")
        else:
            out["jacobians_from"] = "no fit in this slice: no Jacobian computed"
        return out
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        return dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])


def _slice_ip(sl):
    if sl.measurements is None:
        return abs(float(sl.meta["ip"]))
    return abs(float(sl.measurements.groups["ip"].measured[0]))


def _anchor_offset(fm):
    """The moved anchor target's displacement from the slice's reference boundary
    (:meth:`.forward.ForwardModel.anchor_offset`), or ``None`` when nothing was moved (always, unless
    ``FitSettings.anchor_follow`` is on in the first-slice fit or the filter fit).  Never raises."""
    try:
        get = getattr(fm, "anchor_offset", None)
        return None if get is None else get()
    except Exception:  # noqa: BLE001 -- carrying nothing is the default behavior
        return None


def _carry_anchor(fm, offset):
    """Moving anchor target in a series: the previous slice's displacement of the anchor target from its reference
    boundary, as a function of the poloidal angle about the magnetic axis, is applied to this slice's reference
    boundary before its solves (:meth:`.forward.ForwardModel.apply_anchor_offset`).  ``None`` when nothing was moved
    (the target is then the slice's reference boundary).  Returns the record for the slice."""
    if offset is None:
        return None
    try:
        return fm.apply_anchor_offset(offset)
    except Exception as exc:  # noqa: BLE001 -- the slice then runs on its reference boundary, and the record says so
        return dict(carried=False, reason=f"{type(exc).__name__}: {exc}"[:300])


def _probe_labels(fm):
    """Labels of the poloidal-field probes in the forward model's solve (its probe mask over the measurement set's
    ``bpol_probe`` group), in the order of ``fm.probe_correction``; ``None`` when the model states no such mask."""
    p = getattr(fm, "_probe", None) or {}
    ms = getattr(fm, "ms", None)
    if ms is None or "mask" not in p or "bpol_probe" not in ms.groups:
        return None
    labels = ms.groups["bpol_probe"].labels
    return [str(labels[i]) for i in np.nonzero(np.asarray(p["mask"], bool))[0]]


def _carry_probe_correction(fm, pc_prev, labels_prev):
    """The previous slice's probe correction on this slice's probes, by name: a probe in the solve of both slices
    takes its previous value; a probe new to this slice starts at 0, the value every slice's first pass starts from
    (the pass loop then computes it on this slice's state, :meth:`.forward.ForwardModel.update_probe_correction`);
    a probe no longer in the solve is dropped.  With the same probes in the same order this is the previous array
    itself.  Without probe labels on either side (a stand-in model), the previous array is kept as it is."""
    labels = _probe_labels(fm)
    pc_prev = np.asarray(pc_prev, float)
    if labels is None or labels_prev is None or list(labels) == list(labels_prev):
        return pc_prev.copy()
    if len(set(labels)) != len(labels) or len(set(labels_prev)) != len(labels_prev):
        raise ValueError("series: the poloidal-field probe labels are not unique, so the probe correction cannot "
                         "be carried to the next slice by name")
    prev = dict(zip(labels_prev, pc_prev))
    return np.array([prev.get(lab, 0.0) for lab in labels], dtype=float)


def _covariance_record(fr):
    """RECORD of a fit's covariance in the single-slice record's layout (key ``covariance``): the square matrix of the
    fit's own covariance as nested lists, rows and columns in the order of ``free`` (None where the fit returned
    none).  Nothing reads it."""
    cov = getattr(fr, "covariance", None)
    return None if cov is None else np.asarray(cov, float).tolist()


#: Reason of a slice's ``q_axis_uncertainty`` record where no fit was made at the slice.
Q_AXIS_UNCERTAINTY_NO_FIT = ("no fit at this slice (the evolved, unfitted prediction or the given starting state): no "
                             "final Jacobian, so no axis-q uncertainty")
#: Note of a filter fit's ``q_axis_uncertainty`` record when the fit is not absorbed.
Q_AXIS_UNCERTAINTY_NOT_ABSORBED = ("the filter fit is not absorbed: this record is of the fit's own last center, not of "
                                   "the slice's scored equilibrium (the evolved, unfitted prediction)")
#: Reason of a slice's ``q_axis_uncertainty`` record where the slice's filter fit is not absorbed.
Q_AXIS_UNCERTAINTY_FILTER_NOT_ABSORBED = (
    "the filter fit at this slice is not absorbed: the slice's scored equilibrium is the evolved, unfitted prediction, "
    "which has no final Jacobian, so no axis-q uncertainty; the discarded fit's own record is "
    "filter['q_axis_uncertainty'] (not carried: filter['not_carried'])")


def _q_axis_uncertainty_of(fr):
    """RECORD: the fit's axis-q record (:func:`.fit.q_axis_uncertainty_record`), or a record that says it is absent."""
    q = (getattr(fr, "record", None) or {}).get("q_axis_uncertainty")
    return q if q is not None else dict(computed=False, reason="the fit's record holds no axis-q record")


def _slice_q_axis_uncertainty(fit_rec, filt_rec):
    """RECORD: the slice's axis-q record (``q_axis_uncertainty``): that of the fit made at the slice (the first-slice
    fit, else an absorbed filter fit, with ``fit_role``); where the filter fit is not absorbed, ``computed`` False with
    :data:`Q_AXIS_UNCERTAINTY_FILTER_NOT_ABSORBED` (the discarded fit's record stays in the filter block); else
    :data:`Q_AXIS_UNCERTAINTY_NO_FIT`."""
    if isinstance(fit_rec, dict) and fit_rec.get("q_axis_uncertainty") is not None:
        return dict(fit_rec["q_axis_uncertainty"], fit_role="first-slice fit")
    if isinstance(filt_rec, dict) and filt_rec.get("q_axis_uncertainty") is not None:
        if not filt_rec.get("absorbed"):
            return dict(computed=False, reason=Q_AXIS_UNCERTAINTY_FILTER_NOT_ABSORBED,
                        fit_role="filter fit (not absorbed)")
        return dict(filt_rec["q_axis_uncertainty"], fit_role="filter fit (absorbed)")
    return dict(computed=False, reason=Q_AXIS_UNCERTAINTY_NO_FIT)


def _slice_record(fm, res, sl, label, extra=None):
    """Distilled record of one solved slice (no measured values).  The solver's statistics go through the single-slice
    record's function (:func:`.fit.stats_record`): q as |q|, the solver's signed values in ``q_solver_signed``."""
    ms = sl.measurements
    tab = rep = None
    summ = None
    if ms is not None and res.converged:
        groups = [g for g in ("flux_loop", "bpol_probe", "ip", "pf_current", "mse") if g in ms.groups]
        tab = score(fm.gs, ms, groups=groups, orientation=_fit._score_map(fm))
        # headline scores without the coils the source left free (reported apart), and the degrees of freedom with
        # the coil solve's effective parameter count (forward.ForwardModel.inner_dof) on these channels
        roles = {n: v.get("role") for n, v in (getattr(fm, "rows_record", {}) or {}).get("coils", {})
                 .get("per_coil", {}).items()}
        summ = _fit.headline_summary(tab, ms, roles)
        excl = {}
        if "pf_current" in tab.model:
            grp = ms.groups["pf_current"]
            names = [str(n) for n in grp.geometry.get("coil_names", grp.labels)]
            excl["pf_current"] = np.array([roles.get(n, "free") == "free" for n in names], dtype=bool)
        inner = fm.inner_dof_data(groups) if hasattr(fm, "inner_dof_data") else 0.0
        # the parameters fitted to these channels: the free parameters of the fit whose center the slice scores (the
        # first-slice fit, or an absorbed filter fit), none on an evolved, unfitted slice
        filt, fit0 = (extra or {}).get("filter") or {}, (extra or {}).get("fit") or {}
        n_fit = (len(filt.get("free") or ()) if filt.get("absorbed") else len(fit0.get("free") or ()))
        rep = chi2_report(tab, n_params=n_fit, inner_dof=inner, exclude=excl)
    asm = res.assembly
    st = res.solve.stats if res.solve is not None else {}
    lag = res.lag
    out = dict(label=label, time=sl.time, status=res.status, passes=res.passes, wall_s=res.wall_s,
               chi2=summ,
               chi2_report=rep, stats=_fit.stats_record(st), q_check=res.record.get("q_check"), reason=res.record.get("reason"),
               pass_trace=[{k: p.get(k) for k in ("k", "dj", "q_max_rel", "solve_status", "its", "anderson_mixed",
                                                  "anderson_fallback", "anderson_restart", "d_axis_m")}
                           for p in res.record.get("passes", [])],
               q_axis_traced=None if lag is None else lag["phys"].get("q_axis"),
               q0_axis=((res.record.get("q_check") or {}).get("axis") or {}).get("q0_eq"),
               fractions=asm["fractions"] if asm else None, currents_A=asm["currents_A"] if asm else None,
               core=asm.get("core") if asm else None,
               v_loop=asm["v_loop"] if asm else None,
               v_loop_lab=_ori.loop_voltage_to_lab(float(asm["v_loop"]), fm.orientation) if asm else None,
               v_loop_frame=("v_loop: positive-current frame (positive along the current); v_loop_lab: times "
                             "sign(Ip)"),
               sawtooth=asm["sawtooth"] if asm else None,
               q_model=dict(rho=np.asarray(asm["q_model"]["rho"]).tolist(), q=np.asarray(asm["q_model"]["q"]).tolist())
               if asm else None,
               profiles_rho={k: np.asarray(v).tolist() for k, v in asm["profiles_rho"].items()} if asm else None,
               boundary=fm.boundary_distance() if res.converged else None)
    out["ip_fit"] = _fit.ip_record(tab, ms, (asm or {}).get("params") or {}, bool((extra or {}).get("ip_fitted")))
    out["flux_offset"] = None if tab is None else flux_offset_record(tab)
    out["pressure_frames"] = _fit.pressure_frames_record(res.solve, fm)
    out["pressure_factor"] = (asm or {}).get("pressure_factor")
    out["coil_residuals"] = _fit.coil_residual_record(tab, ms, {
        n: v.get("role") for n, v in (getattr(fm, "rows_record", {}) or {}).get("coils", {}).get("per_coil", {}).items()})
    st_meta = dict(getattr((asm or {}).get("state"), "meta", None) or {})
    if "profile_scale" in st_meta:
        out["initial_profile_scale"] = dict(profile_scale=st_meta["profile_scale"],
                                            domain_fraction=st_meta.get("domain_fraction"),
                                            domain_fraction_excess=st_meta.get("domain_fraction_excess"))
    if lag is not None and res.converged:
        out["state_psi"] = dict(rho_faces=asm["state"].rho_faces.tolist(), psi=asm["state"].psi.tolist(),
                                psi_boundary=asm["state"].psi_boundary)
    if lag is not None:
        out["q_eq"] = dict(rho=np.asarray(lag["phys"]["rho"]).tolist(), q=np.asarray(lag["phys"]["q"]).tolist())
    out["ip_convention"] = "carried fitted offset (series.IP_CONVENTION)"
    out.update(extra or {})
    try:      # a record only: nothing reads it
        out["core_vs_floor"] = _cm.core_vs_floor_record(out.get("core"), out.get("correction_core_effect"))
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        out["core_vs_floor"] = dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])
    try:      # a record only: nothing reads it
        out["floor_effect"] = _cm.floor_effect_record(out.get("core"), out.get("q_check"),
                                                      None if lag is None else lag["phys"].get("q"),
                                                      out.get("q_axis_traced"), (st or {}).get("q_0"))
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        out["floor_effect"] = dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])
    return out


@_rows.keep_constraints()        # the solver's constraint set kept between score calls (solver_rows; no value changes)
def check_series_model_settings(cfg, s=None):
    """Refuse (changes nothing) the current-model settings a series does not carry yet: any of
    :data:`.current_model.SUPPLIED_STATE_MODEL_DEFAULTS` (core_radius) other than its default (NotImplementedError,
    :data:`SERIES_NOT_CARRIED`); and, with the series settings ``s`` given, the q floor's options
    (:data:`FLOOR_OPTION_DEFAULTS`, floor_during_ramp) other than their defaults when the series has no q floor
    (``sawtooth`` other than "q_floor"; ValueError), ``q_floor`` included; and any core treatment
    (``core_relaxation``) other than the series' own (:data:`FIRST_SLICE_CORE`, set by ``SeriesSettings.sawtooth``),
    the setting's default included (ValueError naming the value to pass; :data:`CORE_RELAXATION_SERIES_REFUSAL`).
    Called when a series starts (:func:`run_series`), before any solve and before the first slice's core setting is
    derived from ``cfg``."""
    bad = _cm.supplied_state_settings_refused(cfg)
    if bad:
        raise NotImplementedError("the current-model settings " + ", ".join(bad) + " are refused in a series: "
                                  + SERIES_NOT_CARRIED)
    if s is not None and s.sawtooth != "q_floor":
        opts = [f"{k}={v!r}" for k, v in floor_settings_record(cfg).items()]
        if float(getattr(cfg, "q_floor", _saw.DEFAULT_Q_FLOOR)) != float(_saw.DEFAULT_Q_FLOOR):
            opts.append(f"q_floor={cfg.q_floor!r}")
        if getattr(cfg, "floor_during_ramp", "apply") != "apply":
            opts.append(f"floor_during_ramp={cfg.floor_during_ramp!r}")
        if opts:
            raise ValueError("the current-model settings " + ", ".join(opts) + " are options of the q floor: refused "
                             f"in a series with sawtooth={s.sawtooth!r} (no q floor)")
    if s is not None:
        own = FIRST_SLICE_CORE[s.sawtooth]
        core = getattr(cfg, "core_relaxation", None)
        if core != own:
            raise ValueError(f"the current-model setting core_relaxation={core!r} is refused in a series with "
                             f"SeriesSettings.sawtooth={s.sawtooth!r}: pass core_relaxation={own!r} (the series' own) "
                             "or choose another SeriesSettings.sawtooth; " + CORE_RELAXATION_SERIES_REFUSAL)


def run_series(fm, slices: List[SliceData], cfg, settings=None, start_psi=None, initial_profiles=None,
               callback=None, speed=None, slice_hook=None):
    """Evolve the current through ``slices`` (module docstring).

    ``fm``: :class:`.forward.ForwardModel` configured for ``slices[0]`` (its rows are rebuilt for
    every slice with :meth:`~.forward.ForwardModel.reconfigure`); ``cfg``:
    :class:`.current_model.CurrentModelSettings` (``n_cells`` sets the carried state's grid);
    ``start_psi``/``initial_profiles``: first-slice starting state of the solver (as :func:`.fit.reconstruct`).
    ``callback(record)`` is called after every slice.  ``slice_hook(index, record, result, slice_data)`` (optional)
    is called after every slice that has a solved result, before ``callback``, with the solver at the slice's scored
    equilibrium and ``result`` the slice's consistent-solve result (:func:`.current_model.consistent_solve`; the
    first-slice fit's center result); it may use the solver (an export solve, written files): the solver's state and
    probe correction are restored after it (:func:`_call_slice_hook`), so it changes nothing the series computes.  A
    value it returns is stored in the slice record as ``slice_output``.  Returns a dict with ``slices`` (one record each),
    ``settings``, ``solver`` (:meth:`.forward.ForwardModel.solver_record`) and the totals.  ``speed``:
    :class:`.speed.SpeedSettings` (changes no result; not given: ``SpeedSettings()``; recorded as ``speed`` when
    given).  The options in effect are recorded as ``speed_in_effect`` in every series record
    (:func:`.speed.in_effect`).
    """
    from . import speed as _speed
    eff = _speed.effective(speed)                     # the default SpeedSettings() when none is given
    _speed.check_speed(eff, fm)
    with _speed.speed_scope(eff):                     # each in-process option set as in eff, also when off
        effect = _speed.in_effect(speed)
        out = _run_series(fm, slices, cfg, settings=settings, start_psi=start_psi, initial_profiles=initial_profiles,
                          callback=callback, speed=speed, slice_hook=slice_hook)
    if isinstance(out, dict):
        out["speed_in_effect"] = effect                    # the options in effect, in every series record
    if speed is not None and isinstance(out, dict):
        out["speed"] = dict(settings=speed.as_dict())      # the settings as given
    return out


def _first_slice_ramp_record(fit0, fr):
    """RECORD of the first-slice fit's ramp-up choice under "auto" (:data:`RAMP_FIRST_SLICE_START_RULE`; it decides
    nothing): ``at_start``, the fit's own choice (made on the starting geometry for a measured rising current; for any
    other measure "off" whatever the state, ``made_on`` says where the fit formed s_meas), and ``after_fit``, the same
    measure on the fitted state (:func:`.fit.ramp_auto_choice` on the returned center's assembly, no solve), and
    whether the two classify the slice differently."""
    keys = ("choice", "s_meas", "reason", "dip_dt_A_per_s", "i_ind_A")
    r = fr.record.get("ramp")
    at = None
    if isinstance(r, dict):
        at = {k: r.get(k) for k in keys}
        at["made_on"] = r.get("source") or "the first center's solved state (the fit's RAMP_AUTO_RULE)"
    try:
        asm = fr.record["center"]["res"].assembly
        choice, why, dip, i_ind, s_a = _fit.ramp_auto_choice(fit0.ramp_measure, asm)
        after = dict(choice=choice, s_meas=s_a, reason=why, dip_dt_A_per_s=dip, i_ind_A=i_ind)
        after["made_on"] = "the returned center's assembly (the fitted state)"
    except (KeyError, TypeError, AttributeError) + _fit.RECORD_ERRORS as exc:  # a record never ends a series
        after = dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])
    differs = (None if at is None or "choice" not in after else at.get("choice") != after.get("choice"))
    return dict(rule=RAMP_FIRST_SLICE_START_RULE, at_start=at, after_fit=after, classification_differs=differs)


def _speed_kw(speed):
    """``speed`` as a keyword only when it is given (the calls without it are the calls as before)."""
    return {} if speed is None else dict(speed=speed)


def _call_slice_hook(slice_hook, fm, index, rec, res, sl):
    """``slice_hook`` of :func:`run_series` on one slice: the solver's state and probe correction are kept before it
    and restored after it (also when it raises), so a hook that solves on the solver or reads it changes nothing the
    series computes afterwards; its return value (when not None) is the record's ``slice_output``."""
    if slice_hook is None:
        return
    _rows.release_all()                              # the hook may use the solver: no constraint set kept
    snap, pc = fm.snapshot(), fm.probe_correction.copy()
    try:
        value = slice_hook(index, rec, res, sl)
    finally:
        fm.restore(snap)
        fm.probe_correction = pc
    if value is not None:
        rec["slice_output"] = value


def _run_series(fm, slices, cfg, settings=None, start_psi=None, initial_profiles=None, callback=None, speed=None,
                slice_hook=None):
    """:func:`run_series` inside its speed scope."""
    s = settings or SeriesSettings()
    check_series_settings(s)          # again at the start: a settings object changed after it was built
    if s.initial_fit is None:
        # set to None after the settings were built: resolved before any solve as when they are built (the
        # single-slice defaults), on a copy (the caller's object is not changed)
        s = dataclasses.replace(s, initial_fit=_fit.FitSettings())
    check_series_model_settings(cfg, s)  # the single-slice core options a series does not carry yet
    t_all = time.perf_counter()
    n_solves0 = fm.n_solves
    its0 = len(getattr(fm, "iteration_log", None) or [])
    times = np.array([float(x.time) for x in slices])
    if np.any(np.diff(times) <= 0):
        raise ValueError("slice times must increase strictly")
    out = dict(settings=s.as_dict(), model_settings=cfg.as_dict(), slices=[], times=times.tolist(),
               ip_convention=IP_CONVENTION, solver=fm.solver_record(), frame=fm.orientation.record())
    # the q floor's variant on every interval and steady state (module docstring); recorded where not the default
    corrected = on_corrected(s, cfg)
    fopts = floor_options(cfg)
    if floor_settings_record(cfg):
        out["floor_variant"] = dict(floor_settings_record(cfg),
                                    rule=CORRECTED_FLOOR_SERIES_RULE if corrected else
                                    "the floor on the model state with the options given, as in a single-slice fit")
    if getattr(cfg, "floor_during_ramp", "apply") != "apply":
        out["floor_during_ramp"] = dict(value=cfg.floor_during_ramp, note=FLOOR_DURING_RAMP_SERIES_NOTE)
    out["zeff_series"] = check_zeff_series(slices, s.zeff_series_source, s.zeff_source_schedule)
    zeff_flags = set(out["zeff_series"].get("failing_slices") or []) | set(out["zeff_series"].get("unverified_slices")
                                                                         or [])
    sl0 = slices[0]
    mode = s.initial
    if mode == "auto":
        groups0 = {} if sl0.measurements is None else sl0.measurements.groups
        mse = groups0.get("mse")
        if mse is not None and bool(mse.meta.get("er_corrected", False)):
            mode = "mse_fit"
        elif any(g in groups0 for g in MAGNETIC_GROUPS):
            mode = "magnetics_fit"
        else:
            mode = "relaxed"
        out["initial_auto_choice"] = mode
    case_id = fm.case_id           # every slice's rows are rebuilt under the series' case id
    p_relaxed = {}
    # the first slice's core treatment follows the series' mode (recorded; FIRST_SLICE_CORE)
    cfg0 = dataclasses.replace(cfg, core_relaxation=FIRST_SLICE_CORE[s.sawtooth])
    out["first_slice_core_relaxation"] = cfg0.core_relaxation
    # ---------------------------------------------------------------- slice 0
    t0 = time.perf_counter()
    n0 = fm.n_solves
    fitrec = None
    f0rec0 = _apply_f0(fm, sl0)
    if start_psi is not None:
        fm.set_psi(start_psi)
    anchor_moves0 = 0
    if mode in FIT_START_MODES:
        fit0 = s.initial_fit
        if mode == "magnetics_fit":
            fit0 = dataclasses.replace(fit0, fit_groups=tuple(g for g in fit0.fit_groups if g != "mse"))
            out["initial_fit_groups"] = list(fit0.fit_groups)
        def refuse_held(r_start, _sl0=sl0, _n0=n0):
            # RAMP_FIRST_SLICE_START_RULE: a "held" choice on the starting geometry refuses the series before any
            # solve of the first-slice fit; the series record up to the refusal (a record only) goes with the error
            err = NotImplementedError(f"first slice {_sl0.label}: the ramp-up rule chose 'held' on the starting "
                                      f"geometry (s_meas {r_start.get('s_meas')!r}/s), before its fit: "
                                      + RAMP_FIRST_SLICE_REFUSAL)
            out["first_slice_ramp"] = dict(rule=RAMP_FIRST_SLICE_START_RULE, at_start=r_start, after_fit=None)
            out["slices"].append(dict(label=_sl0.label, time=_sl0.time, status=REFUSED_FIRST_SLICE_RAMP_HELD,
                                      fit_status=None, n_solves=fm.n_solves - _n0, reason=str(err),
                                      ramp=dict(r_start, rule="auto", threshold=_fit.RAMP_AUTO_MIN_RATE,
                                                measure_rule=_fit.SERIES_FIRST_SLICE_RAMP_RULE)))
            out.update(status=REFUSED_FIRST_SLICE_RAMP_HELD, reason=str(err), n_solves=fm.n_solves - n_solves0,
                       wall_s=round(time.perf_counter() - t_all, 2))
            _note_iterations(out, fm, its0)
            err.series_record = out
            raise err

        with (_fit.series_first_slice_ramp(refuse_held) if fit0.ramp_rule == "auto" else contextlib.nullcontext()):
            fr = _fit.reconstruct(fm, sl0.kinetics, sl0.sources, cfg0, fit0, params0=p_relaxed,
                                  initial_profiles=initial_profiles, label=f"{sl0.label}:{mode}", **_speed_kw(speed))
        anchor_moves0 = int((fr.record.get("anchor_follow") or {}).get("n_moves_kept") or 0)
        retry0 = None
        if fit0.core_start == "staged_on_failure":
            # the first-slice retry (FIRST_SLICE_RETRY_RULE): the library's record of whether the fit was rerun
            on_f = (fr.record.get("core_start") or {}).get("on_failure") or {}
            retry0 = dict(rule=FIRST_SLICE_RETRY_RULE, rerun=on_f.get("rerun"), direct=on_f.get("direct"),
                          status=fr.status)
            out["initial_fit_retry"] = retry0
        if fr.record.get("center") is None:
            c0 = fr.record.get("center0") or {}
            its = fr.record.get("iterations", [])
            out["initial_fit_failure"] = dict(
                status=fr.status, center0_status=c0.get("status"), center0_reason=c0.get("reason"),
                n_iterations=len(its), last_jacobian=(its[-1].get("jacobian") if its else None),
                last_trials=[{k: t.get(k) for k in ("lam", "status", "chi2")} for t in (its[-1].get("trials", []) if its else [])])
            out["slices"].append(dict(label=sl0.label, time=sl0.time, status=f"initial_{fr.status}",
                                      fit_status=fr.status, n_solves=fm.n_solves - n0))
            out.update(status="failed_initial", n_solves=fm.n_solves - n_solves0,
                       wall_s=round(time.perf_counter() - t_all, 2))
            _note_iterations(out, fm, its0)
            return out
        if fit0.ramp_rule == "auto":
            out["first_slice_ramp"] = _first_slice_ramp_record(fit0, fr)
        r_ramp = fr.record.get("ramp") if isinstance(fr.record.get("ramp"), dict) else None
        if (r_ramp is not None and r_ramp.get("choice", r_ramp.get("rule")) == "held") or \
                _cm.ramp_rate(_cm.full_params(fr.params)) is not None:
            err = NotImplementedError(f"first slice {sl0.label}: the ramp-up rule chose 'held' "
                                      f"(s_meas {None if r_ramp is None else r_ramp.get('s_meas')!r}/s): "
                                      + RAMP_FIRST_SLICE_REFUSAL)
            # the series record up to the refusal (a record only), for a caller that writes it: the first-slice
            # fit's own record (as a started series records it) and the refusal
            out["slices"].append(dict(
                label=sl0.label, time=sl0.time, status=REFUSED_FIRST_SLICE_RAMP_HELD, fit_status=fr.status,
                n_solves=fm.n_solves - n0, reason=str(err),
                fit=dict(status=fr.status, free=list(fr.free), theta=fr.theta.tolist(), sigma=fr.sigma.tolist(),
                         covariance=_covariance_record(fr), q_axis_uncertainty=_q_axis_uncertainty_of(fr),
                         prior={n: fr.record["specs"].get(n, {}).get("prior") for n in fr.free}, chi2=fr.chi2,
                         params=fr.params, n_solves=fr.record.get("n_solves"), wall_s=fr.record.get("wall_s"),
                         iterations=len(fr.record.get("iterations") or ()),
                         stopping_summary=fr.record.get("stopping_summary"), ip_fit=fr.record.get("ip_fit"),
                         ramp=fr.record.get("ramp"), settings=fr.record.get("settings"))))
            out.update(status=REFUSED_FIRST_SLICE_RAMP_HELD, reason=str(err), n_solves=fm.n_solves - n_solves0,
                       wall_s=round(time.perf_counter() - t_all, 2))
            _note_iterations(out, fm, its0)
            err.series_record = out
            raise err
        res0 = fr.record["center"]["res"]
        fm.restore(fr.record["center"]["snap"])
        fm.probe_correction = fr.record["center"]["probe_correction"].copy()
        start_note = None
        if fr.status == "converged_within_noise":
            start_note = ("the first-slice fit ended 'converged_within_noise' (stopped at the optimum to within the "
                          "measured noise); the series starts from its center with that label")
        elif fr.status not in ACCEPTED_FIT_STATUSES:
            # the same standard as the filter: a series does not start from a fit that is not converged
            # unless the caller asked for it explicitly, and then the start is labeled
            start_note = (f"the first-slice fit ended '{fr.status}', not converged; the series starts from its "
                          f"center by explicit option (initial_fit_nonconverged='proceed_labeled')")
            if s.initial_fit_nonconverged == "refuse":
                msg = (f"first-slice fit ended '{fr.status}', not converged: the series is not started from it "
                       "(set initial_fit_nonconverged='proceed_labeled' to start from its center, labeled)")
                if retry0 is not None:
                    msg = (f"first-slice fit not converged after the first-slice retry (core_start "
                           f"'staged_on_failure'): the direct fit ended '{(retry0.get('direct') or {}).get('status')}'"
                           + (f", its staged rerun '{fr.status}'" if retry0.get("rerun") else "")
                           + ": the series is refused")
                out["slices"].append(dict(label=sl0.label, time=sl0.time, status="initial_fit_not_converged",
                                          fit_status=fr.status, stopping_summary=fr.record.get("stopping_summary"),
                                          n_solves=fm.n_solves - n0, reason=msg))
                out.update(status="refused_initial_fit_not_converged", reason=msg, n_solves=fm.n_solves - n_solves0,
                           wall_s=round(time.perf_counter() - t_all, 2))
                _note_iterations(out, fm, its0)
                return out
            out["initial_fit_nonconverged_start"] = dict(status=fr.status, policy=s.initial_fit_nonconverged,
                                                         note=start_note)
        fitrec = dict(status=fr.status, start_label=start_note, free=list(fr.free), theta=fr.theta.tolist(), sigma=fr.sigma.tolist(),
                      covariance=_covariance_record(fr), q_axis_uncertainty=_q_axis_uncertainty_of(fr),
                      prior={n: fr.record["specs"].get(n, {}).get("prior") for n in fr.free}, chi2=fr.chi2,
                      n_solves=fr.record["n_solves"], wall_s=fr.record["wall_s"],
                      iterations=len(fr.record["iterations"]), stopping=fr.record.get("final_stopping_tests"),
                      stopping_summary=fr.record.get("stopping_summary"),
                      noise=fr.record.get("noise"), column_flags=fr.record.get("covariance_column_flags"),
                      ip_fit=fr.record.get("ip_fit"),
                      correction_size=_correction_size(fr.params, cfg0, fit0),
                      ramp=fr.record.get("ramp"),
                      settings=fr.record.get("settings"))     # the settings the fit used (its own record)
        if _eta_of(fr.params) is not None:
            fitrec["a_eta"] = _eta_of(fr.params)
        if retry0 is not None:
            fitrec["retry"] = retry0
        cce0 = fr.record.get("correction_core_effect")
        branch0 = fr.record.get("floor_branch_record")
        params0 = fr.params
        # the first slice's steady-state check, made after the fit with the unfitted parameters on the reference
        # boundary (the solver is restored to the fit's center afterwards; its solves are stated in its record)
        ssc0 = (_steady_state_check(fm, sl0, cfg, s) if s.steady_state_check else
                dict(computed=False, reason="switched off (steady_state_check=False)"))
    else:
        state_fn0 = None
        if mode == "from_profile":
            def state_fn0(lag):
                return _given_state(lag, s, cfg, _slice_ip(sl0))
        blog0, btok0 = _branch_log_open()
        try:
            res0 = _cm.consistent_solve(fm, sl0.kinetics, sl0.sources, p_relaxed, cfg0, label=f"{sl0.label}:{mode}",
                                        initial_profiles=initial_profiles, state_fn=state_fn0)
        finally:
            _branch_log_close(btok0)
        branch0 = _branch_record(blog0, res0)
        params0 = p_relaxed
        cce0 = dict(computed=False, reason=f"no fit at the first slice (initial mode '{mode}'): no corrections")
        ssc0 = dict(computed=False, reason=f"no fit at the first slice (initial mode '{mode}'): its own result is the "
                                           "unfitted model steady state")
    # the first slice's steady-state check: its solves are stated there, not in the slice's count
    n_chk0 = int((ssc0 or {}).get("n_solves") or 0)
    ip_c0 = (float(res0.assembly["ip"]) if res0.converged and res0.assembly and res0.assembly.get("ip")
             else _slice_ip(sl0))
    rec0 = _slice_record(fm, res0, sl0, sl0.label, dict(initial_mode=mode, fit=fitrec,
                                                        n_solves=fm.n_solves - n0 - n_chk0,
                                                        ip_carried_A=ip_c0,
                                                        ip_offset_carried=ip_c0 / _slice_ip(sl0) - 1.0,
                                                        **({"zeff_flag": "the series' Z_eff source fails its tests or "
                                                            "is unverified at this slice"}
                                                           if float(sl0.time) in zeff_flags else {}),
                                                        wall_total_s=round(time.perf_counter() - t0, 2),
                                                        vacuum_F0=f0rec0, correction_core_effect=cce0,
                                                        floor_branch_record=branch0,
                                                        ip_fitted=bool(fitrec and "ip_rel" in fitrec["free"]),
                                                        q_axis_uncertainty=_slice_q_axis_uncertainty(fitrec, None)))
    rec0.update(_eta_slice_record(None, fitrec, res0.assembly if res0.converged else None, _eta_of(params0),
                                  "first-slice fit"))
    # the pressure factor over the series (module docstring, "Pressure factor in a series"): fitted per slice, or
    # held from the first-slice fit under the explicit option pressure_factor_hold
    press_held, press_rec = _pressure_factor_held(s, fitrec, params0)
    out["pressure_factor_series"] = press_rec
    rec0["pressure_factor_carry"] = dict(held_value=press_rec["held_value"], held_source=press_rec["held_source"],
                                         set_by_this_slice_fit=press_rec["free_in_first_slice_fit"],
                                         value_used=((res0.assembly or {}).get("pressure_factor") or {}).get("value"))
    rec0["pressure_factor_fit"] = _pressure_factor_fit_record(fitrec, rec0["pressure_factor_carry"]["value_used"],
                                                              "first-slice fit")
    # the value a slice with no fit uses (default rule): the most recent fitted slice's (None: nothing fitted yet)
    press_carry = (dict(value=float(_cm.full_params(params0)["s_press"]), slice=0, time=float(times[0]))
                   if fitrec and "s_press" in (fitrec.get("free") or ()) else None)
    rec0["pressure_factor_source"] = _pressure_factor_source(
        s.pressure_factor_hold, None, "fitted" if press_carry is not None else "default",
        rec0["pressure_factor_carry"]["value_used"])
    n_corr = _cm.N_CORRECTIONS
    sig_filter = _fit.correction_prior_sigmas(s.filter_fit)
    n_absorbed = 0
    if s.steady_state_check:
        rec0["steady_state_check"] = ssc0
    w0 = _sawtooth_warning(s, res0, float(times[0]), float(times[0]), [])
    if w0 is not None:
        rec0["q_below_one"] = w0
        if w0["warn"]:
            rec0["sawtooth_warning"] = w0
            out.setdefault("warnings", []).append(dict(slice=0, time=float(times[0]), sawtooth=w0["text"]))
    out["slices"].append(rec0)
    _call_slice_hook(slice_hook, fm, 0, rec0, res0, sl0)
    if callback:
        _rows.release_all()                          # the callback may use the solver: no constraint set kept
        callback(rec0)
    if res0.converged and mode in ("relaxed",) + FIT_START_MODES:
        out["relaxed_start_guard"] = _relaxed_start_guard(res0, sl0, mode)
    if not res0.converged:
        out.update(status="failed_initial", n_solves=fm.n_solves - n_solves0, wall_s=round(time.perf_counter() - t_all, 2))
        _note_iterations(out, fm, its0)
        return out
    out["crash_times_used"] = []          # the measured-crash stage inserts its crash times here
    st0 = res0.assembly["state"]
    lag_prev = res0.lag
    jni_prev = _jni(lag_prev, sl0.kinetics, sl0.sources, params0)
    # the core conductivity correction carried to the next interval (CORE_CONDUCTIVITY_SERIES_RULE): the first slice's
    # value where its parameters carry one, else none
    eta_carry = _eta_of(params0)
    # the first slice's corrections as a standing source of every later interval (default; module docstring)
    st_amps = None
    if s.first_slice_corrections == "standing_source" and mode in FIT_START_MODES:
        a0 = tuple(float(v) for v in _cm.full_params(params0)["a_corr"])
        if any(a != 0.0 for a in a0):
            st_amps = a0
    meta0 = dict(initial_mode=mode, ip_A=ip_c0)
    if st_amps is not None and s.sawtooth == "q_floor" and not corrected:
        # the model-state floor: the first slice's standing part (no split on the corrected state)
        meta0["standing_correction_part"] = _standing_part0(lag_prev, jni_prev, cfg0, st_amps, ip_c0, st0,
                                                            sigma=_conductivity(lag_prev, cfg0, params0))
    carried = CurrentState(st0.rho_faces, st0.psi, st0.psi_boundary, times[0], meta0)
    out["slices"][-1]["carried_state"] = _state_record(carried)
    out["first_slice_corrections"] = dict(rule=s.first_slice_corrections,
                                          text=FIRST_SLICE_CORRECTION_RULES[s.first_slice_corrections],
                                          standing_source=None if st_amps is None else list(st_amps))
    out["slices"][-1]["standing_correction_source"] = None if st_amps is None else list(st_amps)
    st_amps0 = st_amps            # the first standing amplitudes (the reference of standing_correction_change)
    out["slices"][-1]["standing_correction_change"] = _standing_change_record(st_amps, st_amps0, 0, sig_filter)
    # current corrections in the evolution (module docstring): the standing source; a filter fit refits it
    out["filter_correction"] = dict(form="standing_refit", rule=FILTER_CORRECTION_RULE)
    # Ip convention (module docstring, "Plasma current in a series"): the carried state's current is the first
    # slice's solved target, and the relative offset of the fitted from the measured Ip (0 without an Ip fit) is
    # carried forward: every later interval is driven from the carried current to the NEXT measured Ip times
    # (1 + carried offset); a filter fit that is absorbed updates the offset (one rescale by the change of the offset)
    ip_carried = ip_c0
    ip_off = float(ip_carried / _slice_ip(sl0) - 1.0)
    snap_prev = fm.snapshot()
    pc_prev = fm.probe_correction.copy()
    pl_prev = _probe_labels(fm)         # the probes of pc_prev (the correction is carried by probe name)
    off_prev = _anchor_offset(fm)       # a moved anchor target (FitSettings.anchor_follow) is carried slice to slice
    anchor_box = dict(moves=anchor_moves0, carried=False)      # kept moves along the carried chain
    status = "completed"
    for k in range(1, len(slices)):
        sl = slices[k]
        t1, tp = times[k], carried.time      # the interval starts at the carried (last consistent) state
        tk0 = time.perf_counter()
        nk = fm.n_solves
        fm.restore(snap_prev)
        f0rec = _apply_f0(fm, sl)
        anchor_rec = None
        if sl.measurements is None:     # generation mode (synthetic truth series)
            fm.reconfigure(None, sl.reference_boundary, case_id=case_id, ip=_slice_ip(sl),
                           generation_coil_reg=sl.meta["generation_coil_reg"])
        else:
            pf = sl.measurements.groups.get("pf_current")
            roles = sl.meta.get("coil_roles") or (pf.meta.get("coil_roles") if pf is not None else None)
            if not roles:      # no roles stated for this slice: the previous slice's roles are kept (recorded)
                roles = {n: v["role"] for n, v in fm.rows_record.get("coils", {}).get("per_coil", {}).items()}
            fm.reconfigure(sl.measurements, sl.reference_boundary, coil_roles=roles, case_id=case_id,
                           **_reference_points_kw(sl))
            fm.probe_correction = _carry_probe_correction(fm, pc_prev, pl_prev)
            anchor_rec = _carry_anchor(fm, off_prev)
        ip0, ip1 = ip_carried, _slice_ip(sl) * (1.0 + ip_off)
        holder = {}
        p_pred = dict(s_bs=params0.get("s_bs", 1.0) if isinstance(params0, dict) else 1.0, ip_rel=ip_off,
                      a_corr=tuple(st_amps) if st_amps is not None else (0.0,) * n_corr)
        if press_held is not None:      # pressure_factor_hold: held from the first-slice fit (where it freed s_press)
            p_pred["s_press"] = press_held
        if eta_carry is not None:       # the carried core conductivity correction (CORE_CONDUCTIVITY_SERIES_RULE)
            p_pred["a_eta"] = eta_carry
        # a filter fit starts s_press at the carried value (the most recent fitted slice's; a start point only: the
        # prior's center and width are the single-slice ones); one that does not free it holds that value fixed
        p_start = dict(p_pred)
        if not s.pressure_factor_hold and press_carry is not None:
            p_pred["s_press"] = press_carry["value"]       # the most recent fitted slice's value (default rule)
            p_start["s_press"] = press_carry["value"]
        shapes_prev = {}
        ref = {}        # the prediction's accepted equilibrium and evolved state (set before a filter fit)

        def state_fn(lag, params=None, sl=sl, t1=t1, tp=tp, ip0=ip0, ip1=ip1, carried=carried, lag_prev=lag_prev,
                     jni_prev=jni_prev, holder=holder, shapes_prev=shapes_prev, st_amps=st_amps, p_pred=p_pred,
                     ref=ref):
            jni1 = _jni(lag, sl.kinetics, sl.sources, p_pred)
            if params is not None and ref:
                # a filter fit's trial (module docstring): the prediction's evolved state plus the single-slice state
                # of the trial's parameters on the trial's geometry minus the one of the prediction's on its own
                end, amps, refit = _refit_state(lag, ref, sl, cfg, s, p_pred, params, st_amps, ip1)
                if amps is not None:
                    end.meta["standing_correction_source"] = tuple(amps)
                holder.clear()
                holder.update(end=end, events=ref["events"], states=ref["states"], info=ref["info"], jni1=jni1,
                              amps=amps, refit=refit)
                return end
            if params is not None and _model_change(params, p_pred):
                raise ValueError("a state with parameters other than the prediction's is a filter fit's trial: it "
                                 "needs the prediction's reference (set before the filter fit)")
            j0, j1 = jni_prev, jni1
            # the standing corrections (module docstring): steady-form shapes on each end, over every interval
            m0, m1 = jni_prev, jni1
            if st_amps is not None:
                if "standing" not in shapes_prev:
                    shapes_prev["standing"] = _standing_source(lag_prev, cfg, ip0, st_amps)
                m0, m1 = jni_prev + shapes_prev["standing"], jni1 + _standing_source(lag, cfg, ip1, st_amps)
                if s.sawtooth != "q_floor" or corrected:
                    j0, j1 = m0, m1          # one solver with every source (no core treatment, or the corrected floor)
            # the conductivity at both ends: the carried core conductivity correction where the prediction carries one
            # (each end on its own geometry), else each slice's own
            if "sigma" not in shapes_prev:
                shapes_prev["sigma"] = _conductivity(lag_prev, cfg, p_pred)
            sg0, sg1 = shapes_prev["sigma"], _conductivity(lag, cfg, p_pred)
            sol, info = interval_solver(lag_prev, lag, j0, j1, tp, t1, ip0, ip1, sigma0=sg0, sigma1=sg1)
            core = None
            if corrected:
                # floor_state "corrected" (CORRECTED_FLOOR_SERIES_RULE): the region decided every step on the solver
                # with every source and applied to the whole carried state
                end, core = advance_q_floor(sol, carried, t1, s, s.dt_max, cfg.q_floor, options=fopts, corrected=True)
                events, states = [], []
            elif s.sawtooth == "q_floor":
                # the floor acts on the model state after every step; the standing corrections' part is advanced with
                # the plain resistivity (advance_q_floor)
                sol_s = (interval_solver(lag_prev, lag, m0, m1, tp, t1, ip0, ip1, sigma0=sg0, sigma1=sg1)[0]
                         if st_amps is not None else None)
                end, core = advance_q_floor(sol, carried, t1, s, s.dt_max, cfg.q_floor, sol_standing=sol_s,
                                            options=fopts)
                events, states = [], []
            else:
                end, events, states = advance_plain(sol, carried, t1, s, s.dt_max)
            holder.clear()
            end.meta["ip_A"] = float(ip1)
            end.meta["current_scale"] = None          # this interval made no rescale
            end.meta["core"] = core if core is not None else dict(core_relaxation=f"series mode {s.sawtooth!r}")
            # the prediction (and every pass before a filter fit): the evolved state on this geometry, under the
            # prediction's own parameters
            amps = st_amps
            if amps is not None:
                end.meta["standing_correction_source"] = tuple(amps)
            holder.update(end=end, events=events, states=states, info=info, jni1=jni1, amps=amps, refit=None)
            return end

        state_fn.takes_parameters = True
        blog, btok = _branch_log_open()          # the floor's branch at every assembly of this slice (a record)
        try:
            res = _cm.consistent_solve(fm, sl.kinetics, sl.sources, p_pred, cfg, label=f"{sl.label}:evolve",
                                       state_fn=state_fn)
            if res.converged:
                # the loop's last state-function call was made on the equilibrium of the solve AFTER the accepted
                # pass; re-advance on the accepted pass's equilibrium, so that the state carried on is the state
                # scored
                _cm.call_state_fn(state_fn, res.lag, p_pred)
            filt = None
            if res.converged and s.filter_at(t1):
                # the filter fit's reference: the prediction's accepted equilibrium and the state evolved on it
                ref.update(lag=res.lag, end=holder["end"], events=holder.get("events", []),
                           states=holder.get("states", []), info=holder.get("info", {}))
                anchor_box["carried"] = bool(anchor_rec and anchor_rec.get("carried"))
                filt, res = _filter_carried(fm, sl, cfg, s, p_start, state_fn, holder, res, ip1, anchor_box,
                                            **_speed_kw(speed))
            cce = _interval_correction_effect(sl, cfg, s, state_fn, res, filt)
        finally:
            _branch_log_close(btok)
        crash_rec = [dict(time=e.time, active=bool(e.record.active), rho_mix=getattr(e.record, "rho_mix", None),
                          dpsi_max=getattr(e.record, "dpsi_max", None)) for e in holder.get("events", [])]
        extra = dict(n_solves=fm.n_solves - nk, interval=dict(holder.get("info", {}), start_s=float(tp), end_s=float(t1),
                                                              ip_start_A=float(ip0), ip_end_A=float(ip1),
                                                              ip_offset_used=ip_off,
                                                              standing_correction_source=(None if st_amps is None
                                                                                          else list(st_amps))),
                     ip_fitted=bool(filt and filt.get("absorbed") and "ip_rel" in (filt.get("free") or [])),
                     crashes=crash_rec if res.converged else [],
                     filter=filt, vacuum_F0=f0rec,
                     correction_core_effect=cce, wall_total_s=round(time.perf_counter() - tk0, 2),
                     floor_branch_record=_branch_record(blog, res, (filt or {}).get("floor_branch_record")),
                     q_axis_uncertainty=_slice_q_axis_uncertainty(None, filt))
        st_next = st_amps
        eta_next = eta_carry
        if res.converged and filt and filt.get("absorbed"):
            # the refitted amplitudes stand from this slice on (module docstring)
            st_next = tuple(float(v) for v in filt["a_corr"])
            n_absorbed += 1
            if filt.get("a_eta") is not None:      # the refitted core conductivity correction is carried on
                eta_next = float(filt["a_eta"])
        extra["standing_correction_source"] = None if st_next is None else list(st_next)
        extra["standing_correction_change"] = _standing_change_record(st_next, st_amps0, n_absorbed, sig_filter)
        if res.converged:
            extra["carried_state"] = _state_record(holder["end"])
            sc, ca = res.assembly["state"], holder["end"]
            same = bool(np.array_equal(np.asarray(sc.psi), np.asarray(ca.psi)) and sc.psi_boundary == ca.psi_boundary)
            extra["scored_vs_carried_state"] = dict(
                zip(("max_dpsi_rel", "dpsi_boundary"), _psi_shape_diff(ca, sc)), same_state=same,
                note=("the scored state is the carried end state (identical arrays)" if same else
                      "the scored and the carried states differ"))
        # what the next interval starts from (taken before the callback, which may use the solver)
        nxt = dict(carried=holder.get("end"), jni1=holder.get("jni1"), ip=float(holder.get("ip_end", ip1)),
                   ip_off=float(holder.get("ip_offset_end", ip_off)))
        if res.converged:
            extra.update(ip_carried_A=nxt["ip"], ip_offset_carried=nxt["ip_off"])
        else:
            extra.update(ip_carried_A=None, ip_offset_carried=None,
                         ip_carry_note="slice not consistent: the previous carried state, current and offset are kept")
        if float(sl.time) in zeff_flags:
            extra["zeff_flag"] = "the series' Z_eff source fails its tests or is unverified at this slice"
        rec = _slice_record(fm, res, sl, sl.label, extra)
        rec["ramp_rule"] = RAMP_LATER_SLICES
        rec.update(_eta_slice_record(eta_carry, filt, res.assembly if res.converged else None,
                                     eta_next if res.converged else eta_carry, "filter fit"))
        rec["pressure_factor_carry"] = _pressure_factor_carry_record(press_rec, filt, res.assembly if res.converged
                                                                     else None)
        fitted_here = bool(res.converged and filt and filt.get("absorbed") and "s_press" in (filt.get("free") or ()))
        rec["pressure_factor_source"] = _pressure_factor_source(
            s.pressure_factor_hold, press_carry, "fitted" if fitted_here else ("carried" if press_carry is not None else "default"),
            rec["pressure_factor_carry"]["value_used"])
        rec["pressure_factor_fit"] = _pressure_factor_fit_record(
            filt if (filt and filt.get("absorbed")) else None, rec["pressure_factor_carry"]["value_used"],
            "filter fit (absorbed)")
        if anchor_rec is not None:
            rec["anchor_target"] = anchor_rec
        if s.steady_state_check and res.converged:
            # a record (module docstring); the solver is restored to the slice's own result afterwards; at a slice
            # the cadence skips, the record says so
            rec["steady_state_check"] = (_steady_state_check(fm, sl, cfg, s)
                                         if s.steady_state_check_at(k, len(slices)) else
                                         steady_state_check_skipped(s))
        w = _sawtooth_warning(s, res, float(tp), float(t1), holder.get("events", []))
        if w is not None:
            rec["q_below_one"] = w
            if w["warn"]:
                rec["sawtooth_warning"] = w
                out.setdefault("warnings", []).append(dict(slice=k, time=float(t1), sawtooth=w["text"]))
        out["slices"].append(rec)
        _call_slice_hook(slice_hook, fm, k, rec, res, sl)
        if callback:
            _rows.release_all()                      # the callback may use the solver: no constraint set kept
            callback(rec)
        if not res.converged:
            status = f"failed_at_slice_{k}"
            if not s.keep_going_after_failure:
                break
            continue
        carried = nxt["carried"]
        st_amps = st_next
        eta_carry = eta_next
        if fitted_here and not s.pressure_factor_hold:
            j = list(filt["free"]).index("s_press")
            press_carry = dict(value=float(filt["theta"][j]), slice=k, time=float(t1))
        ip_carried, ip_off = nxt["ip"], nxt["ip_off"]
        lag_prev = res.lag
        jni_prev = nxt["jni1"]
        snap_prev = fm.snapshot()
        pc_prev = fm.probe_correction.copy()
        pl_prev = _probe_labels(fm)
        off_prev = _anchor_offset(fm)
    out["pressure_factor_trace"] = _pressure_factor_trace(out["slices"])
    out["boundary_displacement"] = boundary_displacement_history(out["slices"])
    out.update(status=status, n_solves=fm.n_solves - n_solves0, wall_s=round(time.perf_counter() - t_all, 2))
    _note_iterations(out, fm, its0)
    return out


def _eta_slice_record(eta_interval, fit, asm, eta_carried, role):
    """RECORD of the core conductivity correction at one slice (:data:`CORE_CONDUCTIVITY_SERIES_RULE`), as
    ``{"core_conductivity_correction": ...}``, or an empty dict where the slice has none of it (no carried value, none
    in its scored parameters, none in its fit): ``a_eta_interval`` the carried value the interval and the prediction
    used (None at the first slice), the fit's value, 1-sigma and prior where the fit (``fit``: the first-slice fit's
    or the filter fit's record; ``role`` names it) freed it, whether that fit was absorbed, the value of the scored
    equilibrium's parameters, the value carried to the next interval, and the scored assembly's
    ``conductivity_correction`` record."""
    fit = fit if isinstance(fit, dict) else {}
    a_scored = _eta_of((asm or {}).get("params") or {})
    free = list(fit.get("free") or ())
    if eta_interval is None and eta_carried is None and a_scored is None and "a_eta" not in free:
        return {}
    out = dict(rule=CORE_CONDUCTIVITY_SERIES_RULE, a_eta_interval=eta_interval, fitted=False, fit_role=role,
               fit_value=None, fit_sigma=None, prior=None, absorbed=None, a_eta_scored=a_scored,
               a_eta_carried=eta_carried, conductivity_correction=(asm or {}).get("conductivity_correction"))
    if "a_eta" in free:
        j = free.index("a_eta")
        sg = (fit.get("sigma") or [None] * (j + 1))[j]
        out.update(fitted=True, fit_value=float(fit["theta"][j]), fit_sigma=None if sg is None else float(sg),
                   prior=(fit.get("prior") or {}).get("a_eta"),
                   absorbed=bool(fit.get("absorbed", role == "first-slice fit")))
    return dict(core_conductivity_correction=out)


def _pressure_factor_held(s, fitrec, params0):
    """The pressure factor over a series: ``(value, record)``.  By default (:data:`PRESSURE_FACTOR_SERIES_RULE`)
    nothing is held: ``value`` is ``None`` (a prediction slice and a filter fit's start then state no ``s_press`` to the
    solver: the model default 1).  Under ``pressure_factor_hold`` (:data:`PRESSURE_FACTOR_HOLD_RULE`) ``value`` is the
    first-slice fit's ``s_press`` where that fit freed it, else ``None``."""
    first_free = bool(fitrec and "s_press" in (fitrec.get("free") or ()))
    filter_free = bool(s.filter and "s_press" in tuple(s.filter_fit.free))
    if not s.pressure_factor_hold:
        return None, dict(rule=PRESSURE_FACTOR_SERIES_RULE, hold=False, free_in_first_slice_fit=first_free,
                          free_in_filter_fit=filter_free, held_value=None, held_fit_sigma=None,
                          held_source="not held (pressure_factor_hold=False): fitted per slice")
    value = sigma = None
    if first_free:
        value = float(_cm.full_params(params0)["s_press"])
        j = list(fitrec["free"]).index("s_press")
        sg = (fitrec.get("sigma") or [None] * (j + 1))[j]
        sigma = None if sg is None else float(sg)
    rec = dict(rule=PRESSURE_FACTOR_HOLD_RULE, hold=True, free_in_first_slice_fit=first_free,
               free_in_filter_fit=filter_free,
               held_value=value if first_free else 1.0, held_fit_sigma=sigma,
               held_source=(f"first-slice fit (status {fitrec.get('status')})" if first_free else
                            "model default (not free in the first-slice fit)"))
    return value, rec


def _pressure_factor_source(held, carry, kind, value_used):
    """RECORD of which pressure factor a slice's scored equilibrium used: ``fitted`` (its own fit), ``carried`` (the
    most recent fitted slice's value, with that slice's index and time), ``default`` (no fitted slice before it: the
    model default) or ``held`` (``pressure_factor_hold``)."""
    if held and kind != "fitted":
        kind = "held"
    out = dict(kind=kind, value=value_used)
    if kind == "carried":
        out.update(from_slice=carry["slice"], from_time=carry["time"], carried_value=carry["value"])
    return out


def _pressure_factor_carry_record(held, filt, asm):
    """RECORD of one evolved slice: the held pressure factor, the value its scored equilibrium used, and whether the
    slice's own filter fit set that value (absorbed with ``s_press`` free)."""
    fitted = bool(filt and filt.get("absorbed") and "s_press" in (filt.get("free") or ()))
    out = dict(held_value=held["held_value"], held_source=held["held_source"], set_by_this_slice_fit=fitted,
               value_used=((asm or {}).get("pressure_factor") or {}).get("value"))
    if filt and "s_press" in (filt.get("free") or ()):
        j = list(filt["free"]).index("s_press")
        out.update(filter_value=float(filt["theta"][j]), filter_fit_sigma=float(filt["sigma"][j]),
                   filter_absorbed=bool(filt.get("absorbed")))
    return out


def _pressure_factor_fit_record(fit, value_used, source):
    """RECORD of one slice's pressure factor: the value its scored equilibrium used, and, where the fit whose center
    the slice scores (``fit``: the first-slice fit's or an absorbed filter fit's record, or None) freed ``s_press``,
    its fitted value and 1-sigma uncertainty (``sigma``; None where the slice did not fit it)."""
    out = dict(value=value_used, sigma=None, fitted=False, source="not fitted at this slice")
    if fit and "s_press" in (fit.get("free") or ()):
        j = list(fit["free"]).index("s_press")
        sg = (fit.get("sigma") or [None] * (j + 1))[j]
        out.update(fitted=True, fit_value=float(fit["theta"][j]), sigma=None if sg is None else float(sg),
                   source=source)
    return out


def _pressure_factor_trace(slice_records):
    """The pressure factor over the series (time, value used, fitted 1-sigma, fitted or not) from the slice records'
    ``pressure_factor_fit`` (slices without one are left out)."""
    out = []
    for r in slice_records:
        p = r.get("pressure_factor_fit") if isinstance(r, dict) else None
        if p is not None:
            out.append(dict(time=r.get("time"), value=p["value"], sigma=p["sigma"], fitted=p["fitted"]))
    return out


def _note_iterations(out, fm, start):
    """``out["solver_iterations"]``: every solve's iteration count over the series and the iteration limit in effect
    (:meth:`.forward.ForwardModel.iteration_record` from index ``start``); a record only (a numerical failure is
    recorded), absent for a forward model without the log."""
    get_its = getattr(fm, "iteration_record", None)
    if get_its is None:
        return
    try:
        out["solver_iterations"] = get_its(start=start)
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        out["solver_iterations"] = dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])


def check_zeff_series(slices, source=None, schedule=None):
    """One Z_eff source for the whole series (the checked-source rule's series provision): every slice's
    kinetic inputs must use the same source, never switched between slices.

    * kinetics without a Z_eff record (e.g. :class:`.current_model.KineticProfiles`): nothing to check (recorded);
    * slices whose kinetic inputs name different Z_eff candidates are refused (``ValueError``);
    * when the slices were assembled with the checked-source rule (``record["zeff_rule"]``), the series needs
      its source named (``source``: ``"impurity_density"`` or ``"line_integrated"``,
      :func:`.zeff_sources.series_source`; without a name it is refused with the per-slice outcomes), every
      slice must have used that source (assemble them with ``zeff_rule={"override": ...}`` when the rule would
      pick another), and the slices on which it fails its tests or is unverified are flagged
      (``failing_slices`` / ``unverified_slices``, slice times), never switched.

    ``schedule`` (NON-DEFAULT; e.g. named sources by phase of a discharge): a list of declared intervals
    ``{"start": t0, "end": t1, "candidate": name, "source": rule source or None}`` [s] (``start <= t < end``),
    declared up front.  Every slice must lie in exactly one interval and use that interval's candidate (anything
    else is refused); the check above -- including the checked-source rule with the interval's ``source`` and
    its failure / unverified flags -- is applied WITHIN each interval.  The declared list is returned
    (``schedule``) with the per-interval results; the flags are the union over the intervals.
    """
    if schedule is not None:
        decl = [dict(start=float(d["start"]), end=float(d["end"]), candidate=str(d["candidate"]),
                     source=d.get("source")) for d in schedule]
        if any(not d["end"] > d["start"] for d in decl):
            raise ValueError("Z_eff schedule: every interval needs end > start")
        srt = sorted(decl, key=lambda d: d["start"])
        over = [(a, b) for a, b in zip(srt[:-1], srt[1:]) if b["start"] < a["end"]]
        if over:
            raise ValueError("Z_eff schedule: intervals overlap ("
                             + "; ".join(f"[{a['start']}, {a['end']}) and [{b['start']}, {b['end']})" for a, b in over)
                             + "): every slice must lie in exactly one declared interval")
        out = dict(applied=True, schedule=decl, intervals=[], failing_slices=[], unverified_slices=[],
                   note="NON-DEFAULT: Z_eff sources declared by interval; the one-source check applied within each")
        for d in decl:
            sel = [sl for sl in slices if d["start"] <= float(sl.time) < d["end"]]
            if not sel:
                out["intervals"].append(dict(d, n_slices=0))
                continue
            names = {(getattr(sl.kinetics, "record", None) or {}).get("zeff_source") for sl in sel}
            if names != {d["candidate"]}:
                raise ValueError(f"Z_eff schedule: the slices in [{d['start']}, {d['end']}) use "
                                 f"{sorted(map(str, names))}, declared {d['candidate']!r}")
            r = check_zeff_series(sel, d["source"])
            out["intervals"].append(dict(d, n_slices=len(sel), result=r))
            out["failing_slices"] += list(r.get("failing_slices") or [])
            out["unverified_slices"] += list(r.get("unverified_slices") or [])
        outside = [float(sl.time) for sl in slices
                   if not any(d["start"] <= float(sl.time) < d["end"] for d in decl)]
        if outside:
            raise ValueError(f"Z_eff schedule: slices at {outside} lie in no declared interval")
        return out
    from . import zeff_sources as _zr
    recs = [dict(getattr(sl.kinetics, "record", None) or {}) for sl in slices]
    names = [r.get("zeff_source") for r in recs]
    if not any(n is not None for n in names):
        return dict(applied=False, note="the kinetic inputs carry no Z_eff record: one-source check not applicable")
    if None in names:
        raise ValueError("Z_eff: some slices carry a Z_eff source record and some do not; one source per series")
    if len(set(names)) > 1:
        raise ValueError(f"Z_eff source switches within the series ({sorted(set(names))}): a series takes one "
                         "named source (or declare the intervals with zeff_source_schedule)")
    rules = [r.get("zeff_rule") for r in recs]
    out = dict(applied=True, candidate=names[0], failing_slices=[], unverified_slices=[])
    if not any(rr is not None for rr in rules):
        out["note"] = "every slice uses the same named candidate (no checked-source rule)"
        return out
    if None in rules:
        raise ValueError("Z_eff: the checked-source rule was applied on some slices only; one source per series")
    rr = [dict(r, time=float(sl.time)) for r, sl in zip(rules, slices)]
    res = _zr.series_source(rr, source)
    used = [r["decision"]["source"] for r in rules]
    if any(u != source for u in used):
        bad = [float(sl.time) for u, sl in zip(used, slices) if u != source]
        raise ValueError(f"Z_eff: the series source is {source!r} but the slices at {bad} used another source; "
                         "assemble them with zeff_rule={'override': <the named candidate>}")
    out.update(source=source, failing_slices=list(res["failing_slices"]),
               unverified_slices=list(res["unverified_slices"]), per_slice=res["per_slice"])
    return out


def _sawtooth_warning(s, res, t0, t1, events):
    """The q < 1 record of the explicit option ``sawtooth="off"`` (module docstring), or None when the slice's solved
    q stays >= 1 or the mode is ``"q_floor"``.  ``warn`` says whether it is a WARNING (listed in the series'
    ``warnings``); ``kind`` ``no_record`` (warning): no crash record, no crashes applied.  The measured-crash stage
    adds the kinds of a crash record (``not_covered``, ``crash_recorded_not_active``, ``covered_no_crash``,
    ``between_crashes``).  The record holds ``q_min``."""
    if not res.converged or res.lag is None or s.sawtooth == "q_floor":
        # q_floor: a q below the floor can come only from the fitted corrections and is recorded in the slice's core
        # record, not classified here
        return None
    q = np.abs(np.asarray(res.lag["phys"]["q"], float))
    qmin = float(np.min(q[np.isfinite(q)])) if np.any(np.isfinite(q)) else None
    if qmin is None or qmin >= 1.0 or any(bool(e.record.active) for e in events):
        return None
    rec = dict(q_min=qmin, interval=[t0, t1])
    kind, why = "no_record", "no crash record: no crashes applied (sawtooth off)"
    warn = kind != "between_crashes"
    text = f"evolved q_min = {qmin:.3f} < 1 at t = {t1:.4f} s; {why}"
    if warn:
        import warnings
        warnings.warn(text, RuntimeWarning, stacklevel=3)
    rec.update(text=text, kind=kind, warn=warn)
    return rec


#: Relaxed-start applicability guard (warning only): reference q_min and non-inductive fraction limits.
RELAXED_GUARD_Q_MIN = 1.2
RELAXED_GUARD_F_NI = 0.5


def _relaxed_start_guard(res0, sl0, mode):
    """Warn when the first slice's relaxed-current start is applied outside its range: reference q_min >
    :data:`RELAXED_GUARD_Q_MIN` or non-inductive (bootstrap + driven) current fraction >
    :data:`RELAXED_GUARD_F_NI`.  The reference q_min is ``sl0.meta["reference_q_min"]`` when given (e.g. the
    reference equilibrium's), else the first slice's solved equilibrium's q on rho_tor,norm <= 0.95; it is compared
    and recorded as |q| (a q given in a frame with B_T < 0 is negative), the value as given beside it
    (``q_min_as_given``).  A warning only (recorded); nothing is refused."""
    import warnings
    ph = res0.lag["phys"] if res0.lag is not None else None
    qmin, qsrc = sl0.meta.get("reference_q_min"), "slice meta reference_q_min"
    if qmin is None and ph is not None:
        m = np.asarray(ph["rho"]) <= 0.95
        qmin = float(np.min(np.abs(np.asarray(ph["q"])[m])))
        qsrc = "first slice's solved equilibrium (rho_tor,norm <= 0.95)"
    q_given = qmin
    if qmin is not None:
        qmin = abs(float(qmin))
    fr = (res0.assembly or {}).get("fractions") or {}
    fni = float(fr.get("bootstrap", 0.0) + fr.get("driven", 0.0)) if fr else None
    reasons = []
    if qmin is not None and qmin > RELAXED_GUARD_Q_MIN:
        reasons.append(f"reference q_min = {qmin:.3g} > {RELAXED_GUARD_Q_MIN}")
    if fni is not None and fni > RELAXED_GUARD_F_NI:
        reasons.append(f"non-inductive fraction = {fni:.3g} > {RELAXED_GUARD_F_NI}")
    rec = dict(mode=mode, q_min=qmin, q_min_as_given=q_given, q_min_source=qsrc, f_ni=fni,
               q_min_limit=RELAXED_GUARD_Q_MIN, f_ni_limit=RELAXED_GUARD_F_NI, warned=bool(reasons), reasons=reasons)
    if reasons:
        warnings.warn(f"the first slice's start rests on a relaxed ohmic current ({mode}) outside its range of "
                      f"applicability: {'; '.join(reasons)}", RuntimeWarning, stacklevel=3)
    return rec


def _apply_f0(fm, sl):
    """Set the slice's vacuum ``F0`` on the forward model (kept when the slice gives none)."""
    if sl.F0 is None:
        return dict(F0=float(fm.F0), source="not given for this slice: the previous value is kept")
    fm.set_F0(float(sl.F0))
    return dict(F0=float(fm.F0), source="slice")


def _state_record(st):
    m = st.meta or {}
    return dict(time=float(st.time), rho_faces=np.asarray(st.rho_faces).tolist(), psi=np.asarray(st.psi).tolist(),
                psi_boundary=float(st.psi_boundary), ip_A=m.get("ip_A"), current_scale=m.get("current_scale"))


def _psi_shape_diff(a, b):
    """``max |(a - b) - (a - b)[0]| / max |b - b[0]|`` on the cells (the gauge-free size of a state
    difference relative to the state's psi span) and the boundary-value difference [Wb/rad]."""
    d = np.asarray(a.psi, float) - np.asarray(b.psi, float)
    span = float(np.max(np.abs(np.asarray(b.psi, float) - float(b.psi[0])))) or 1.0
    return float(np.max(np.abs(d - d[0])) / span), float(a.psi_boundary - b.psi_boundary)


def _follow_settings(s, box):
    """The filter-fit settings of this slice under the bound on kept moves along a carried chain
    (``SeriesSettings.anchor_follow_total``): the moving target's cap is the smaller of the filter fit's own and what
    the bound leaves; with nothing left the fit runs without further moves."""
    ff = s.filter_fit
    if not ff.anchor_follow or s.anchor_follow_total is None:
        return ff
    left = int(s.anchor_follow_total) - int(box.get("moves", 0))
    if left <= 0:
        return dataclasses.replace(ff, anchor_follow=False)
    return dataclasses.replace(ff, anchor_follow_max_steps=min(int(ff.anchor_follow_max_steps), left))


def _kept_moves(filt):
    return int(((filt or {}).get("anchor_follow") or {}).get("n_moves_kept") or 0)


def _filter_carried(fm, sl, cfg, s, p_pred, state_fn, holder, res, ip1, box, speed=None):
    """The filter fit of a slice with the moving anchor target (:func:`_filter_slice` otherwise, unchanged).

    Where the slice's anchor target was carried from the previous slice and ``SeriesSettings.anchor_carry_retest`` is
    on, two filter fits are made from the same evolved state: one on the slice's own reference boundary (no moves) and
    one on the carried target (with the further moves the settings allow).  The carried one is used only if it is
    absorbed and its fitted chi^2 (``chi2["data"]``) is lower than the reference one's (or the reference one is not
    absorbed); otherwise the reference fit is the slice's answer, the target is the reference boundary again, and
    nothing is carried on.  Where neither fit is absorbed nothing carried changes (:data:`RETEST_NEITHER_RULE`): the
    slice keeps its evolved prediction on the carried target with the move count as before.  The comparison is
    recorded (``filter["anchor_retest"]``).

    With ``anchor_follow_defer_final_jacobian`` on in ``SeriesSettings.filter_fit`` (the default) the reference fit's
    final Jacobian is made only if the reference fit is the slice's answer (:data:`RETEST_DEFERRAL_RULE`); the
    answer, the carried state and the comparison are those of the form without the option."""
    kw = _speed_kw(speed)
    if not (box.get("carried") and s.anchor_carry_retest and hasattr(fm, "set_anchor_target")):
        ff = _follow_settings(s, box)
        if ff is not s.filter_fit:      # only when the bound changes the settings: otherwise the call is as it always was
            kw = dict(kw, filter_fit=ff)
        filt, out = _filter_slice(fm, sl, cfg, s, p_pred, state_fn, holder, res, ip1, **kw)
        # a fit that is not absorbed changes nothing that is carried: its kept moves do not count (its target is put
        # back by _filter_absorb)
        box["moves"] = (int(box.get("moves", 0)) + (_kept_moves(filt) if filt.get("absorbed") else 0)
                        if _anchor_offset(fm) is not None else 0)
        return filt, out
    pre = dict(snap=fm.snapshot(), pc=fm.probe_correction.copy(), holder=dict(holder), target=fm.anchor_target())

    def chi(f):
        return float((f.get("chi2") or {}).get("data")) if f.get("absorbed") else None

    fm.set_anchor_target(fm.reference_boundary)
    dbox = {} if s.filter_fit.anchor_follow_defer_final_jacobian else None
    filt_r, res_r = _filter_slice(fm, sl, cfg, s, p_pred, state_fn, holder, res, ip1,
                                  filter_fit=dataclasses.replace(s.filter_fit, anchor_follow=False), defer_box=dbox,
                                  **kw)
    pending = res_r if dbox is not None and "complete" in dbox else None
    ref = None
    if pending is None:
        ref = dict(snap=fm.snapshot(), pc=fm.probe_correction.copy(), holder=dict(holder))
    fm.restore(pre["snap"])
    fm.probe_correction = pre["pc"].copy()
    holder.clear()
    holder.update(pre["holder"])
    fm.set_anchor_target(pre["target"])
    filt_c, res_c = _filter_slice(fm, sl, cfg, s, p_pred, state_fn, holder, res, ip1,
                                  filter_fit=_follow_settings(s, box), **kw)
    c_c = chi(filt_c)
    fj = None
    if pending is not None:
        # the reference fit came back converged without its final Jacobian: its center's chi^2 decides as the
        # absorbed fit's would (the same number); it is completed only where it can be the answer
        c_p = float((pending["fr"].chi2 or {}).get("data"))
        if c_c is not None and c_c < c_p:
            fj = dict(computed=False, n_solves_without=pending["n_solves"],
                      note="the reference fit's final Jacobian was not made: the carried fit is the answer")
            filt_r = dict(status=pending["fr"].status, absorbed=True, n_solves=pending["n_solves"],
                          chi2=pending["fr"].chi2)
        else:
            # the reference fit can be the answer: its final Jacobian now, at its own center and anchor target, then
            # absorbed exactly as without the option (the carried fit's absorbed state is kept in case the reference
            # fit does not end absorbed, when the carried one is the answer as without the option)
            keep_c = dict(snap=fm.snapshot(), pc=fm.probe_correction.copy(), holder=dict(holder),
                          target=fm.anchor_target())
            fm.set_anchor_target(fm.reference_boundary)
            fr_full = dbox.pop("complete")()
            filt_r, res_r = _filter_absorb(fm, sl, cfg, s, state_fn, fr_full, pending["pred"], holder)
            ref = dict(snap=fm.snapshot(), pc=fm.probe_correction.copy(), holder=dict(holder))
            fj = dict(computed=True, status=fr_full.status,
                      note="the reference fit's final Jacobian was made after the carried fit (it could be the answer)")
            if not filt_r.get("absorbed") and c_c is not None:
                fm.restore(keep_c["snap"])
                fm.probe_correction = keep_c["pc"].copy()
                holder.clear()
                holder.update(keep_c["holder"])
                fm.set_anchor_target(keep_c["target"])
    c_r = chi(filt_r)
    use_carried = c_c is not None and (c_r is None or c_c < c_r)
    neither = c_r is None and c_c is None
    rec = dict(chi2_reference=c_r, chi2_carried=c_c, status_reference=filt_r.get("status"),
               status_carried=filt_c.get("status"),
               kept="carried" if use_carried else ("neither" if neither else "reference"),
               n_solves_reference=filt_r.get("n_solves"), n_solves_carried=filt_c.get("n_solves"),
               rule="the carried target is used only if its filter fit is absorbed with a lower fitted chi^2 than "
                    "the filter fit on the slice's own reference boundary")
    if fj is not None:
        rec["final_jacobian_reference"] = dict(fj, rule=RETEST_DEFERRAL_RULE)
    if use_carried:
        box["moves"] = int(box.get("moves", 0)) + _kept_moves(filt_c)
        filt_c["anchor_retest"] = rec
        return filt_c, res_c
    if neither:
        # neither fit is absorbed: nothing carried changes -- the solver, probe correction, carried state and anchor
        # target are those before the slice's fits, and the moves along the carried chain stay counted
        fm.restore(pre["snap"])
        fm.probe_correction = pre["pc"].copy()
        holder.clear()
        holder.update(pre["holder"])
        fm.set_anchor_target(pre["target"])
        rec["neither_rule"] = RETEST_NEITHER_RULE
        filt_r["anchor_retest"] = rec
        return filt_r, res
    fm.set_anchor_target(fm.reference_boundary)
    fm.restore(ref["snap"])
    fm.probe_correction = ref["pc"].copy()
    holder.clear()
    holder.update(ref["holder"])
    box["moves"] = 0
    filt_r["anchor_retest"] = rec
    return filt_r, res_r


def _filter_slice(fm, sl, cfg, s, p_pred, state_fn, holder, res, ip1, speed=None, filter_fit=None, defer_box=None):
    """Filter fit of one evolved slice (module docstring).  Returns ``(record, result)``; on return
    the solver holds the slice's answer and ``holder`` the state to carry.  ``filter_fit``: the fit settings in place
    of ``s.filter_fit`` (the moving anchor target's per-slice settings, :func:`_filter_carried`).  ``defer_box``
    (:func:`.fit.reconstruct`; the re-test's reference fit): when the fit comes back without its final Jacobian the
    return is ``(None, pending)``, ``pending`` holding the result, the prediction to put back and the fit's solve
    count, nothing absorbed; :func:`_filter_absorb` finishes it once completed.  The prediction keeps the anchor target
    before the fit (``target``; None for a forward model without one) and the anchor's dropped-row state
    (``anchor_drop``, :meth:`.forward.ForwardModel.anchor_drop_state`; None for a forward model without one), both put
    back when the fit is not absorbed."""
    pred = dict(res=res, holder=dict(holder), snap=fm.snapshot(), pc=fm.probe_correction.copy(),
                target=fm.anchor_target() if hasattr(fm, "anchor_target") else None,
                anchor_drop=fm.anchor_drop_state() if hasattr(fm, "anchor_drop_state") else None)
    n0 = fm.n_solves
    fr = _fit.reconstruct(fm, sl.kinetics, sl.sources, cfg, filter_fit or s.filter_fit, params0=p_pred,
                          start=pred["snap"], label=f"{sl.label}:filter", state_fn=state_fn, **_speed_kw(speed),
                          **({} if defer_box is None else dict(defer_box=defer_box)))
    if defer_box is not None and "complete" in defer_box:
        return None, dict(fr=fr, pred=pred, n_solves=fm.n_solves - n0)
    return _filter_absorb(fm, sl, cfg, s, state_fn, fr, pred, holder)


#: The entries of a filter fit's record that are the fit's own fitted values and chi^2 terms (a record of a fit that
#: is not absorbed names those it holds in ``filter["not_carried"]``).
FILTER_NOT_CARRIED_ENTRIES = ("free", "theta", "sigma", "covariance", "a_corr", "a_eta", "correction_size", "chi2",
                              "flux_offset", "ip_fit", "q_axis_uncertainty")
#: The rule recorded with a filter fit that is not absorbed (``filter["not_carried"]["rule"]``).
FILTER_NOT_CARRIED_RULE = (
    "the filter fit is not absorbed: the fitted parameters and chi^2 terms named in 'entries' are those of the fit's "
    "own last center and are NOT carried; the slice's scored equilibrium, its chi^2 and the state carried on are the "
    "evolved, unfitted prediction's, and the standing corrections, the core conductivity correction, the Ip offset "
    "and the pressure factor stay those of the most recent fitted slice; the anchor target is the one before the fit "
    "(moves the fit kept are neither carried nor counted)")


def _filter_absorb(fm, sl, cfg, s, state_fn, fr, pred, holder):
    """The filter fit ``fr`` of a slice absorbed (or not) from the prediction ``pred`` (:func:`_filter_slice`), with
    ``holder`` as the fit's last solve left it."""
    stale = holder.get("end")       # advanced by the LAST solve of the fit (a column, a trial or the center)
    c = fr.record.get("center")
    filt = dict(status=fr.status, absorbed=False, free=list(fr.free), theta=fr.theta.tolist(), sigma=fr.sigma.tolist(),
                covariance=_covariance_record(fr), q_axis_uncertainty=_q_axis_uncertainty_of(fr),
                ip_fit=fr.record.get("ip_fit"), flux_offset=(fr.chi2 or {}).get("flux_offset"),
                prior={n: fr.record["specs"].get(n, {}).get("prior") for n in fr.free}, chi2=fr.chi2,
                n_solves=fr.record["n_solves"], wall_s=fr.record["wall_s"],
                stopping=fr.record.get("final_stopping_tests"), stopping_summary=fr.record.get("stopping_summary"),
                floor_branch_record=fr.record.get("floor_branch_record"),
                anchor_follow=fr.record.get("anchor_follow"),      # None unless FitSettings.anchor_follow is on
                a_corr=[float(v) for v in _cm.full_params(fr.params)["a_corr"]],
                correction_size=_correction_size(fr.params, cfg, s.filter_fit),
                settings=fr.record.get("settings"))     # the settings this filter fit used (its own record)
    if _eta_of(fr.params) is not None:
        filt["a_eta"] = _eta_of(fr.params)
    if c is None or fr.status not in ACCEPTED_FIT_STATUSES:
        # not absorbed (stalled, max_iter, failed Jacobian or trials, failures): the slice stays at its evolved,
        # unfitted equilibrium and state, and on the anchor target it had before the fit (a target the fit moved is
        # not carried)
        fm.restore(pred["snap"])
        fm.probe_correction = pred["pc"].copy()
        if pred.get("anchor_drop") is not None:
            # the anchor's rows as before the fit (a fit with anchor_xpoint_points="drop" removed some)
            fm.set_anchor_drop_state(pred["anchor_drop"])
        if pred.get("target") is not None:
            fm.set_anchor_target(pred["target"])
        holder.clear()
        holder.update(pred["holder"])
        filt["note"] = (f"filter fit not converged ({fr.status}): its corrections are not absorbed; the evolved, "
                        "unfitted equilibrium is scored and its state carried")
        filt["not_carried"] = dict(entries=[k for k in FILTER_NOT_CARRIED_ENTRIES if k in filt],
                                   rule=FILTER_NOT_CARRIED_RULE)
        filt["q_axis_uncertainty"] = dict(filt["q_axis_uncertainty"], note=Q_AXIS_UNCERTAINTY_NOT_ABSORBED)
        return filt, pred["res"]
    res = c["res"]
    fm.restore(c["snap"])
    fm.probe_correction = c["probe_correction"].copy()
    # re-make the carried state on the accepted center's own equilibrium (the geometry its assembly used); the
    # fitted Ip offset is carried on
    ip_meas = _slice_ip(sl)
    off_new = float(_cm.full_params(fr.params).get("ip_rel", 0.0) or 0.0)
    ip_fit = ip_meas * (1.0 + off_new)
    ac = _cm.full_params(fr.params)["a_corr"]
    asm_st = res.assembly["state"]
    # the state of the center's parameters re-made on the center's own equilibrium (the same function the fit
    # evaluated, fit._scaled_state_fn): the prediction's evolved state plus the single-slice state of the center's
    # parameters on the center's geometry minus the prediction's on its own (module docstring); it already carries the
    # fitted Ip target (no rescale), and the refitted amplitudes stand from this slice on
    use_c = _fit._scaled_state_fn(state_fn, fr.params, ip_meas)(res.lag)
    holder["ip_end"] = ip_fit
    holder["ip_offset_end"] = off_new
    e = holder["end"]
    holder["end"] = CurrentState(e.rho_faces, e.psi, e.psi_boundary, e.time,
                                 dict(e.meta, filter_corrections_absorbed=list(ac)))
    filt.update(absorbed=True,
                carried_from=("the prediction's evolved state plus the single-slice state of the center's "
                              "parameters on the accepted center's equilibrium minus the prediction's on its own; "
                              "the refitted amplitudes stand from this slice on"),
                refit=holder.get("refit"),
                center_state_check=dict(zip(("max_dpsi_rel", "dpsi_boundary"), _psi_shape_diff(use_c, asm_st))),
                last_solve_state_vs_center=(dict(zip(("max_dpsi_rel", "dpsi_boundary"),
                                                     _psi_shape_diff(stale, holder["end"])))
                                            if stale is not None else None))
    return filt, res


def _interval_correction_effect(sl, cfg, s, state_fn, res, filt):
    """The corrections' effect on the core at an evolved slice (:func:`.current_model.correction_core_effect`; a
    record only), in the single-slice form: for an absorbed filter fit, the slice's state re-made with the correction
    amplitudes set to zero -- the slice's state minus the plain steady response of the fitted standing amplitudes (the
    refit's own rule, module docstring), on the accepted center's geometry and Ip target -- and assembled on the same
    geometry.  Nothing the series carries is touched (a separate state holder).  A prediction slice or a fit that was
    not absorbed fits no corrections: none is computed there."""
    if not res.converged:
        return dict(computed=False, reason="slice not consistent")
    if not (filt and filt.get("absorbed")):
        return dict(computed=False, reason=("no fit of the corrections at this slice (" +
                                            ("prediction slice" if filt is None else "filter fit not absorbed") +
                                            "); the standing corrections are those of the most recent fit"))
    try:
        asm = res.assembly
        p0 = _cm.zero_corrections(asm["params"])
        fn0 = functools.partial(state_fn, holder={})
        fn0.takes_parameters = bool(getattr(state_fn, "takes_parameters", False))
        st0 = _fit._scaled_state_fn(fn0, p0, _slice_ip(sl))(res.lag)
        asm0 = _cm.assemble(res.lag, sl.kinetics, sl.sources, p0, cfg, asm["ip"], state=st0)
        how = ("single-slice form: the slice's state with the plain steady response of the fitted standing amplitudes "
               "removed, on the accepted center's geometry and Ip target, and assembled there; no new equilibrium "
               "solve")
        return _cm.correction_core_effect(res.lag, asm, asm0, cfg, _fit.correction_prior_sigmas(s.filter_fit),
                                          how)
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        return dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])


def _prior_units(amps, sigmas):
    """Amplitudes divided by their prior sigmas (NaN where a prior sigma is missing or not positive)."""
    a = np.asarray([float(v) for v in (amps or [])], float)
    sg = np.asarray([np.nan if v is None or not float(v) > 0 else float(v) for v in sigmas], float)
    if a.size != sg.size:
        return np.full(sg.size, np.nan)
    return a / sg


def _correction_size(params, cfg, fit_settings):
    """RECORD: one fit's current corrections in units of their prior sigma -- per function and root-sum-square."""
    try:
        sig = _fit.correction_prior_sigmas(fit_settings)
        r = _prior_units(_cm.full_params(params)["a_corr"], sig)
        return dict(ratio_to_prior_sigma=[float(v) for v in r], rss_prior_sigma=float(np.sqrt(np.sum(r ** 2))),
                    prior_sigma=[None if v is None else float(v) for v in sig],
                    dipole_lobes=[list(z) for z in _cm.CORRECTION_ZONES])
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        return dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])


def _standing_change_record(amps, amps0, n_absorbed, sigmas):
    """RECORD: the change of the standing amplitudes since the first slice per function [prior sigmas of the filter
    fit] (``amps`` the amplitudes standing after the slice, ``amps0`` the first slice's; None: zero) and the reader's
    flag at :data:`STANDING_CHANGE_REPORT_LEVEL`."""
    lvl = STANDING_CHANGE_REPORT_LEVEL
    a = np.zeros(_cm.N_CORRECTIONS) if amps is None else np.asarray(amps, float)
    a0 = np.zeros(_cm.N_CORRECTIONS) if amps0 is None else np.asarray(amps0, float)
    d = _prior_units(list(a - a0), sigmas)
    flags = [f"standing correction of function {k} changed by {v:+.2f} prior sigmas since the first slice "
             f"(reporting level {lvl:g})" for k, v in enumerate(d) if abs(v) > lvl]
    return dict(per_function_prior_sigma=[float(v) for v in d], n_absorbed=int(n_absorbed),
                prior_sigma=[None if v is None else float(v) for v in sigmas], report_level_prior_sigma=lvl,
                flagged=bool(flags), flags=flags,
                meaning="standing amplitudes after this slice minus the first slice's, in prior sigmas",
                note="a record for the reader: the reporting level is not an acceptance criterion and steers nothing")


def mse_by_radius(fm, ms):
    """chi^2/N of the MSE chords of the solver's present equilibrium by ``|R - R_axis|`` class
    (:data:`MSE_RADIAL_CLASSES_M`)."""
    tab = score(fm.gs, ms, groups=["mse"], orientation=_fit._score_map(fm))
    g = ms.groups["mse"]
    use = np.asarray(tab.used("mse"), bool)
    res = np.asarray(tab.residual("mse"), float)
    ra = float(np.asarray(fm.gs.o_point, float)[0])
    d = np.abs(np.asarray(g.geometry["r"], float)[use] - ra)
    e1, e2 = MSE_RADIAL_CLASSES_M
    out = dict(r_axis_m=ra, class_edges_m=list(MSE_RADIAL_CLASSES_M))
    for name, m in (("core", d < e1), ("mid", (d >= e1) & (d <= e2)), ("outer", d > e2), ("all", np.ones_like(d, bool))):
        out[name] = dict(n=int(np.count_nonzero(m)), chi2_per_n=float(np.mean(res[m] ** 2)) if np.any(m) else None)
    return out


def steady_state_check(fm, kin, src, cfg, params, ms, label):
    """RECORD that steers nothing (``steady_state_check``; on by default in series): the slice's unfitted model steady
    state -- the consistent solve of ``params`` with the corrections zero, the core treatment of ``cfg``, the slice's
    own inputs and Ip target -- scored on the MSE chords by radius (:func:`mse_by_radius`), next to the score of the
    solver's present state (the slice's own result).  The solver's state and probe correction are restored afterwards
    to the state found on entry.  Its solves are counted on the forward model as every solve is and stated here
    (``n_solves``); callers take their own counts before it.  The steady state is solved on the slice's reference
    boundary as the anchor target with every anchor row (a target moved by a fit and rows a fit removed with
    ``anchor_xpoint_points="drop"`` are put back afterwards; ``anchor_target``).  Recorded with it:
    the parameters evaluated (``parameters``, in full), the core record of its assembly (``core``: whether the
    check's own floor acted, its region) and ``q_0_abs`` (|q_0|; ``q_0`` is the solver's signed value, the sign of
    B_T in its frame).  A numerical failure (:data:`.fit.RECORD_ERRORS`) is recorded; other errors raise."""
    try:
        if ms is None or "mse" not in ms.groups:
            return dict(computed=False, reason="no MSE group at this slice")
        own = mse_by_radius(fm, ms)
        snap, pc = fm.snapshot(), fm.probe_correction.copy()
        n0, t0 = fm.n_solves, time.perf_counter()
        p = dict(params, a_corr=(0.0,) * _cm.N_CORRECTIONS)
        target = None
        if hasattr(fm, "anchor_target") and hasattr(fm, "set_anchor_target"):
            t_now = fm.anchor_target()
            if not np.array_equal(t_now, np.asarray(fm.reference_boundary, float)):
                target = t_now
        # anchor rows removed by a fit (anchor_xpoint_points="drop") are suspended: the check scores the clean
        # reference anchor, every row at the weight of all rows; put back afterwards
        drop = fm.anchor_drop_state() if hasattr(fm, "anchor_drop_state") else None
        if drop is not None and drop["drop"] is None:
            drop = None
        try:
            if target is not None:
                fm.set_anchor_target(fm.reference_boundary)
            if drop is not None:
                fm.set_anchor_drop(None)
            r = _cm.consistent_solve(fm, kin, src, p, cfg, label=label)
            ss = mse_by_radius(fm, ms) if r.converged else None
            stats = (r.solve.stats if r.solve is not None else {}) or {}
            q0 = stats.get("q_0")
            st = dict(status=r.status, l_i=stats.get("l_i"), q_0=q0, steady_state=ss,
                      q_0_abs=None if q0 is None else abs(float(q0)),
                      core=(r.assembly or {}).get("core"))
        finally:
            fm.restore(snap)
            fm.probe_correction = pc
            if target is not None:
                fm.set_anchor_target(target)
            if drop is not None:
                fm.set_anchor_drop_state(drop)
        at = dict(used="the slice's reference boundary", moved_target_put_back=target is not None)
        if drop is not None:
            at["dropped_rows_put_back"] = True
        return dict(computed=True, own=own, **st, n_solves=fm.n_solves - n0, wall_s=round(time.perf_counter() - t0, 2),
                    parameters=_cm.full_params(p), anchor_target=at, note=STEADY_STATE_CHECK_NOTE)
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a fit or a series; others raise
        return dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])


def steady_state_check_skipped(s):
    """The ``steady_state_check`` record of a consistent slice the cadence skips
    (``SeriesSettings.steady_state_check_every``): no check made there, and no value of another slice."""
    return dict(computed=False, skipped=True, every=int(s.steady_state_check_every),
                reason=f"not made at this slice: {STEADY_STATE_CHECK_CADENCE_RULE} "
                       f"(steady_state_check_every = {int(s.steady_state_check_every)})")


def _steady_state_check(fm, sl, cfg, s):
    """RECORD (``steady_state_check``, on by default; steers nothing): :func:`steady_state_check` of the slice with
    the series' first-slice core treatment, the slice's own inputs and Ip target, on every slice with the unfitted
    parameters (``{}``: no corrections, no core conductivity correction, pressure factor 1, no Ip offset) and the
    slice's reference boundary as the anchor target (:data:`STEADY_STATE_CHECK_NOTE`).  The q floor is the variant of
    the series' intervals (the same ``cfg``: floor_state, fraction, mixing, edge), recorded as ``floor_variant`` where
    it is not the default floor (:data:`STEADY_STATE_CHECK_FLOOR_NOTE`).  A numerical failure is recorded."""
    try:
        ms = sl.measurements
        if ms is None or "mse" not in ms.groups:
            return dict(computed=False, reason="no MSE group at this slice")
        cfg_ss = dataclasses.replace(cfg, core_relaxation=FIRST_SLICE_CORE[s.sawtooth])
        rec = steady_state_check(fm, sl.kinetics, sl.sources, cfg_ss, {}, ms, f"{sl.label}:steady_check")
        if floor_settings_record(cfg_ss):
            # the floor variant of the check's steady state: the intervals' own (the same cfg), recorded where it is
            # not the default floor
            rec["floor_variant"] = dict(floor_settings_record(cfg_ss), note=STEADY_STATE_CHECK_FLOOR_NOTE)
        return rec
    except _fit.RECORD_ERRORS as exc:  # a record's numerical failure never ends a series; others raise
        return dict(computed=False, reason=f"{type(exc).__name__}: {exc}"[:300])


def _reference_points_kw(sl):
    """``reference_points`` of a slice (``sl.meta["reference_points"]``) for :meth:`.forward.ForwardModel.reconfigure`
    (records only); empty when the slice gives none."""
    rp = (sl.meta or {}).get("reference_points")
    return {} if rp is None else dict(reference_points=rp)


#: Boundary-displacement quantities summarized over a series (mm; :meth:`.forward.ForwardModel.boundary_displacement`).
BOUNDARY_SUMMARY_KEYS = ("rms", "max", "mean", "outboard_midplane", "inboard_midplane")


def boundary_displacement_history(slice_records):
    """Per-slice history of the boundary displacement from the anchor boundary (mm) and its summary statistics over
    the slices that have one (median, mean, max |.|, n; also for each X-point and strike point by name)."""
    hist = []
    for r in slice_records:
        d = (r.get("boundary") or {}).get("displacement_mm") if isinstance(r, dict) else None
        if not d or "error" in d:
            continue
        h = dict(time=r.get("time"), **{k: d.get(k) for k in BOUNDARY_SUMMARY_KEYS})
        for x in d.get("x_points") or []:
            h[f"x_point_{x['position']}"] = x.get("distance")
        for name, v in (d.get("strike_points") or {}).items():
            h[f"strike_{name}"] = v.get("distance")
        hist.append(h)
    keys = sorted({k for h in hist for k in h if k != "time"})
    summ = {}
    for k in keys:
        v = np.array([h[k] for h in hist if h.get(k) is not None and np.isfinite(h[k])], float)
        if v.size:
            summ[k] = dict(median=float(np.median(v)), mean=float(np.mean(v)), max_abs=float(np.max(np.abs(v))),
                           n=int(v.size))
    return dict(units="mm", history=hist, summary=summ,
                note="displacement of the achieved boundary from the anchor (reference) boundary per consistent slice")


def _given_state(lag, s, cfg, ip):
    """State of a supplied <J.B>(rho_tor,norm) on the current pass's geometry (the profile is held, the
    state follows the geometry; the profile is evaluated inside its table only, edge-clipped)."""
    if s.initial_profile is None:
        raise ValueError("initial='from_profile' needs initial_profile = (rho_tor_norm, <J.B>)")
    from scipy.interpolate import PchipInterpolator
    r, j = (np.asarray(v, float) for v in s.initial_profile)
    rq = np.clip(lag["phys"]["rho"], r[0], r[-1])
    jb = PchipInterpolator(r, j)(rq)
    st = _cm.state_from_jdotb(lag, jb, ip, cfg.n_cells)
    if s.initial_profile_domain_fraction is None:
        return st
    scale = float(s.initial_profile_domain_fraction) * abs(float(ip)) / st.meta["enclosed_current_domain_edge"]
    st = _cm.state_from_jdotb(lag, scale * jb, ip, cfg.n_cells)
    f = float(s.initial_profile_domain_fraction)
    st.meta.update(profile_scale=scale, domain_fraction=f, domain_fraction_excess=max(0.0, f - 1.0),
                   domain_fraction_tolerance=float(s.initial_profile_domain_fraction_tolerance))
    return st
