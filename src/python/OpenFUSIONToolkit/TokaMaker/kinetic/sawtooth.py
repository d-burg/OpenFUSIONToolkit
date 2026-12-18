#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
r'''! Resistive q floor of the current model's 1-D poloidal-flux state (the time-averaged core)

This module acts on the state of :mod:`.diffusion` (``psi`` on a fixed ``rho = rho_tor_norm`` finite-volume grid,
positive frame) and uses only its public interface (:class:`~.diffusion.CurrentDiffusion`,
:class:`~.diffusion.CurrentState`, the ``resistivity_modifier`` of the solver).

Time-averaged core
------------------
The core treatment of the current model holds the minimum of the core q at a floor (``q_floor``, default
:data:`DEFAULT_Q_FLOOR` = 1) through the RESISTIVITY, with the stationary-sawtooth model that FUSE attributes to
Jardin:

.. code-block:: text

    eta(rho) -> eta(rho_inv)   inside the flattening region,   unchanged outside                (F1)

i.e. the resistivity inside the region is set to its own value at the region's outer edge ``rho_inv``.  Inside, the
ohmic current then follows the (flat) resistivity instead of the peaked one, so the core current is flatter and q
higher; the resistivity is continuous across the edges (its slope breaks), so ``<J.B>`` has no jump there, and Ip is
untouched (the diffusion keeps its Ip condition).

OPTIONAL mixing of the non-inductive current in the same region (``mixing``, :data:`FLOOR_MIXINGS`; ``"none"`` by
default, the floor of (F1) alone, bit for bit):

.. code-block:: text

    <J_NI.B>_i -> (1 - w_i) <J_NI.B>_i + w_i jbar,   jbar = sum_i w_i W_i <J_NI.B>_i / sum_i w_i W_i         (F2)

on the diffusion cells, ``W_i = V'_i h_i / (2 pi F_i^2)`` the cell's source weight (the diffusion's source is
``s_c = W <J_NI.B>``), ``w_i`` the cell's mixing weight: ``"complete"`` the overlap of the cell with the region (1
inside, 0 outside, the fraction for the cut cell: complete reconnection inside the region), ``"tapered"`` the cell
average of ``u(rho) = (1 - (rho / rho_inv)^2)^2`` on ``[0, rho_inv]`` (1 on the axis, value and slope 0 at
``rho_inv``; integrated exactly).  The tapered weight's shape HAS NO DERIVATION: it is a hand-chosen smooth weight
(FUSE uses a flattening factor 0.5 and a smoothing width instead), a modeling choice like the complete one.  What (F2)
conserves exactly (to round-off), with either weight: ``sum_i W_i <J_NI.B>_i``, the non-inductive part of ``I/F`` at the
region's edge, so the enclosed non-inductive current there; cells with ``w = 0`` keep their values bit for bit, so
nothing outside the region changes.  The mixing acts on the source of the solver it is given: with the current
model's default floor state only the MODEL's non-inductive current (bootstrap and driven) is mixed, never the fit's
current corrections, core term or ramp-up term; with its floor state "corrected" the solver carries all of them and
all are mixed.  The region is decided with the mixing in the floor's
steady states (the region search below).  With mixing, q0 sits closer to the floor partly BY CONSTRUCTION: q0 is no
evidence for the mixing.

What FUSE does, and what this module takes from it.  FUSE's sawtooth treatment is TWO steps that its compound
actors (``ActorStationaryPlasma``, ``ActorDynamicPlasma``) run together: (1) its current-diffusion actor
(``ActorQED``, ``src/actors/current/qed_actor.jl``, parameter ``qmin_desired``, default 1.0) flattens the
RESISTIVITY inside the inversion radius as in (F1) (``QED.eta_JBni_sawteeth`` in ``ext/IMAS_Ext.jl`` of QED.jl);
(2) a separate sawtooth source actor (``ActorSawteethSource``, ``src/actors/hcd/sawteeth_source_actor.jl``) writes
a ``sawteeth`` source that FLATTENS THE NON-INDUCTIVE CURRENT inside the same radius (its parameters: the
flattening factor ``flat_factor``, default 0.5; a smoothing width ``min(rho/4, 0.05)``; ``period``, infinite by
default), and ``ActorQED`` reads that source back as part of the non-inductive current.  (FUSE and QED.jl are public,
ProjectTorreyPines on GitHub; the rule is re-implemented here, no code is taken from there.)  BY DEFAULT THIS MODULE
IMPLEMENTS STEP (1), THE RESISTIVITY, ALONE; the non-inductive (mostly bootstrap) current is left as the sources give
it.  What that implies for q: the bootstrap current inside the radius is usually hollow, so the total current dips
toward the axis, q_min sits near the outer edge of the region (at the floor, where the floor is met) and the axis q0
lies ABOVE the floor; with a step (2) as well (the optional mixing (F2) above: complete, or tapered, where FUSE uses a
flattening factor 0.5 and a smoothing width), q is flatter near the floor inside the radius.  Read a q0 above the
floor as a property of the one-step model, not as a measurement of the core.

The flattening region is decided by the MODEL's q, never by classifying data: the q of the steady state of the
model sources WITHOUT the floor (:func:`floor_region`; the face q of :func:`face_q`, the axis value extrapolated):

* (a) q below the floor ON AXIS: the region is ``[0, rho_inv]`` (FUSE's rule, with a continuous edge, below);
* (b) q at or above the floor on axis and below it OFF AXIS only (reversed shear): the floor does NOT act; the state
  is left as it is and the record says so (``floor_branch = "off_axis"``, ``acted = False``, ``q_floor_met_floored_uncorrected =
  False``, the crossings of the sub-floor region kept).  Reason: a resistivity floor can only take OHMIC current out
  of the region it flattens.  Flattening from the axis out past an off-axis minimum (FUSE's rule in this case) sets
  the whole core's resistivity to its value outside the minimum; the core's current is then mostly the ohmic one,
  it falls by about that resistivity ratio (times the rise of the loop voltage) and q0 rises by about the same
  factor, several times the floor where the minimum is carried by non-inductive current.  Flattening only the
  annulus between the crossings leaves such a minimum where it is (the current inside it is non-inductive), lowers
  q0 through the higher loop voltage and drives the axis q toward zero where the annulus reaches close to the axis.
  The stationary-sawtooth model is a model of a core with q below the floor on axis, which an off-axis minimum is
  not;
* (c) q at or above the floor everywhere: nothing changes.

Limitations (recorded, not hidden): (i) in case (a), where the current that holds q below the floor off axis is
largely non-inductive (a strong off-axis source), the region must still reach past that minimum and q0 rises far
above the floor by the mechanism of (b); the record shows it (``q_axis_floored_uncorrected``, ``eta_ratio_inv_to_axis``).  FUSE's
second step (the non-inductive flattening; here the optional mixing (F2), off by default) is what keeps such a core
near the floor there.
(ii) At the boundary between (a) and (b) -- the plain q0 crossing the floor while an off-axis minimum lies below
it -- the state is not continuous: on the (a) side the region reaches past the minimum, on the (b) side nothing
acts; the jump is of the size of what the floor must lift there (small where the bootstrap current leaves a shallow
dip next to the axis; the full rise of (i) where a strong off-axis source carries the minimum).

``rho_inv`` is continuous, not a grid face (rule ``"continuous"``, the default, :func:`resistive_floor_steady`):

* ``rho_inv`` is the smallest outer edge whose steady state has q >= floor on every face, searched from the axis out
  to the plain state's outermost upward crossing of the floor: the faces in between are scanned outward to bracket
  the first such edge and the edge is then bisected to round-off (:data:`RADIUS_ROUND_OFF`) inside the bracket, so
  where the floor is met q_min equals it to round-off.  If even the outermost crossing does not meet it, that
  crossing is kept (as FUSE keeps its outermost node) and recorded (``q_floor_met_floored_uncorrected = False``);
* the resistivity enters the diffusion per cell (the cell integral of the conductivity, midpoint rule); a cell cut
  by the region's edge takes the OVERLAP-WEIGHTED conductivity ``w sigma(rho_inv) + (1 - w) sigma_cell``
  (``w`` the fraction of the cell inside the region; 1 or 0 exactly for a cell wholly inside or outside), so the
  state is continuous in ``rho_inv`` and converges with the grid instead of stepping with it.

OPTIONAL smooth edge of the cap (``edge``, :data:`FLOOR_EDGES`; ``"sharp"`` by default, the rule above bit for bit).
The sharp cap has a corner at ``rho_inv`` (the conductivity's slope jumps from 0 to sigma'), which puts a kink in
``<J.B>``.  ``"smooth"``: the same cell formula with ``w`` the exact CELL AVERAGE of a C^1 window

.. code-block:: text

    W(rho) = 1                                  rho <= rho_inv
           = 1 - S((rho - rho_inv) / delta)     rho_inv < rho < rho_inv + delta,   S(s) = 3 s^2 - 2 s^3          (F3)
           = 0                                  rho >= rho_inv + delta
    delta  = min(FLOOR_EDGE_WIDTH * rho_inv, rho_edge - rho_inv)

so pointwise ``sigma_s = W sigma(rho_inv) + (1 - W) sigma``: inside ``rho_inv`` exactly the sharp cap; in the band a
convex combination of the plain conductivity and the cap -- never above the larger of the two, so no overshoot above
the cap where the conductivity falls outward (and none below the plain value), monotone where the conductivity is
monotone (``sigma_s' = -S'/delta (sigma(rho_inv) - sigma) + (1 - W) sigma'``, both terms of one sign), C^1 at both
band ends (``W' = 0`` there).  ``delta -> 0`` gives the overlap weights, i.e. the sharp cap.  :data:`FLOOR_EDGE_WIDTH`
is HAND-SET (the number of FUSE's sawtooth smoothing width ``rho/4``, without its cap; no derivation), not approved.
The band raises the conductivity OUTSIDE ``rho_inv`` (towards the cap), so the region search (unchanged: scan and
bisection of ``rho_inv`` on the criterion q >= floor on every face) meets the floor at a smaller ``rho_inv`` than the
sharp cap, and the face where q reaches the floor need not be at ``rho_inv``: the record gives ``q`` at ``rho_inv``
and the minimum of q in ``[0, rho_inv + delta]`` with its rho.  Defined for a region from the axis only.

OPTIONAL partial flattening (``fraction`` ``f`` in (0, 1]; 1 by default, everything above bit for bit).  With
``f < 1``, on the branch (a) only (the other branches unchanged), the region is ``[0, rho_1]`` and inside it

.. code-block:: text

    sigma(rho) -> (1 - f) sigma(rho) + f sigma(rho_1),     <J_NI.B> -> (1 - f) <J_NI.B> + f jbar           (F4)

the cut cell with the weight ``f w`` (``w`` its overlap) in both, i.e. eq. F1 and the complete mixing of eq. F2 with
their weights times ``f``.  OPTIONAL mixing of the partial flattening (``fraction_mixing``,
:data:`FRACTION_MIXINGS`; ``"complete"`` by default, as just stated): ``"tapered"`` mixes the non-inductive current
with the tapered weights of eq. F2 times ``f`` instead (the conductivity blend is unchanged).  ``jbar`` does not
depend on a common factor of the weights, so ``<J_NI.B> -> <J_NI.B> + f (T(<J_NI.B>) - <J_NI.B>)``, ``T`` the tapered
mixing of eq. F2: the tapered mixing scaled by ``f`` (``f = 1``: ``T`` itself).  ``sum W <J_NI.B>`` in the region is
conserved as before; the weight and its slope vanish at ``rho_1``, so the mixed current is continuous there, where the
complete weights leave a step of ``f (jbar - <J_NI.B>(rho_1))``.  The CONDUCTIVITY is blended, not the resistivity: the diffusion takes the cell integral of
the conductivity, the cut cell's overlap rule is a blend of conductivities, and at a fixed loop voltage the inductive
current is ``sigma E``, so ``f`` is the fraction by which the inductive current is flattened, as it is for the
non-inductive current (a blend of resistivities would flatten by a fraction that depends on the resistivity ratio).
Both are continuous at ``rho_1`` (the blend equals the plain value there) and in ``rho_1`` (the cut cell);
``sum W <J_NI.B>`` inside the region is conserved.  The region is the q < floor region of the RESULTING state itself:
``rho_1`` is the fixed point of ``g(r)`` = (the outermost upward crossing of the floor by the state flattened on
``[0, r]``, 0 if none) ``- r``, so q is below the floor inside ``rho_1`` and at or above it outside, q = floor at
``rho_1`` to round-off, and q falls from the floor at ``rho_1`` to ``q0`` < floor on the axis.  ``g(0) > 0`` (the plain
state's crossing).  As ``f -> 1`` the weights become those of eq. F1 with the complete mixing (the region rules
differ: that of F1 is the smallest edge whose state has q >= floor everywhere); ``f = 1`` itself is eq. F1 with the
``mixing`` given.  Neither the tapered mixing nor the smooth edge combines with ``f < 1``.

``rule="grid"`` (an argument of :func:`resistive_floor_steady` only, for comparison) is FUSE's grid rule: the radius
snapped to a grid face (the first face whose steady state meets the floor) and the region always starting at the
axis.

In a time series (:mod:`.series`) the region is decided per diffusion step (:class:`ResistiveFloor` with
``rho_inv=None``): on every step the region is the single-slice region of the solver's sources at the step's start
time (the region a single-slice fit would use for those sources, with the floor's mixing, edge, fraction and
fraction mixing), and the cap and the mixing of that step use it, so the core current relaxes toward the single-slice
floored state of the same sources; q is not held at the floor.  The region does not depend on the evolving state
(which is read only for the refusal at the domain edge and the record): it changes only as the sources change in
time, and the floor switches on or off between steps only where the steady state of the sources crosses from one
branch to another (FUSE's rule, from the previous step's q, switches with the state itself).

The floor needs no sawtooth parameter, crash time or amplitude.  It is a time-averaged model of a sawtoothing core,
not a clamp.  A state whose q is below the floor at the domain edge is refused (:class:`QFloorRefused`; FUSE has no
such refusal).  Further differences from FUSE's actor (none adds a number): the grid is this diffusion grid
(``n_cells`` uniform cells) and the resistivity is set per cell, where FUSE sets it on the nodes of its core-profile
grid and interpolates log(eta) between them.

Record only (nothing reads it): the floor's branch, both edges, q0 and q_min before and after, and its effect against
the same model without the floor -- the loop voltage, l_i(3) (``li3``) and the fraction of Ip moved from inside
``rho_inv`` to outside it.  The effect is computed in a guard: a failure of it is recorded (``floor_effect_computed``
False, ``floor_effect_reason``) and never ends or alters a fit.

@authors Daniel Burgess
@date November 2026
@ingroup doxy_oft_python
'''

import copy

import numpy as np

from .diffusion import _boundary_gradient_weights

__all__ = [
    "DEFAULT_Q_FLOOR",
    "QFloorRefused",
    "floor_crossings",
    "floor_region",
    "FLOOR_BRANCHES",
    "RESISTIVE_FLOOR_RULES",
    "RADIUS_ROUND_OFF",
    "face_q",
    "ResistiveFloor",
    "FLOOR_MIXINGS",
    "FLOOR_EDGES",
    "FLOOR_EDGE_WIDTH",
    "check_floor_fraction",
    "FRACTION_MIXINGS",
    "edge_window",
    "edge_width",
    "mix_in_region",
    "resistive_floor_steady",
]


#: Default floor of the time-averaged q-floor core treatment (one documented setting).  The value is FUSE's
#: ``ActorQED`` default ``qmin_desired = 1.0`` (``src/actors/current/qed_actor.jl``), which FUSE's compound actors
#: also pass to its separate sawtooth source actor (``ActorSawteethSource``: non-inductive current flattened inside the
#: same radius; ``flat_factor`` 0.5, width ``min(rho/4, 0.05)``, ``period`` infinite by default).  This package applies
#: the floor through the resistivity alone by default (module docstring), so q_min sits at the floor and q0 above it.
DEFAULT_Q_FLOOR = 1.0
#: Branches of the resistive floor, decided by the model state's q (:func:`floor_region`): ``"axis"`` (q below the
#: floor on axis: the region from the axis), ``"off_axis"`` (q below it off axis only: no change, recorded),
#: ``"none"``.
FLOOR_BRANCHES = ("axis", "off_axis", "none")
#: Rules for the flattening radius of the resistive floor: ``"continuous"`` (default; the radius to round-off, the cut
#: cells overlap-weighted, the region by :func:`floor_region`) and ``"grid"`` (FUSE's grid rule: the radius snapped
#: to a face, the region from the axis; comparison only).
RESISTIVE_FLOOR_RULES = ("continuous", "grid")
#: Mixing of the non-inductive current in the floor's region (module docstring, eq. F2): ``"none"`` (default; the
#: resistivity alone), ``"tapered"`` (weight ``(1 - (rho / rho_inv)^2)^2``, cell-averaged; a hand-chosen shape with no
#: derivation) or ``"complete"`` (weight 1 inside the region, the overlap for the cut cell).
FLOOR_MIXINGS = ("none", "tapered", "complete")
#: Mixing of the non-inductive current with a floor fraction ``f < 1`` (module docstring, eq. F4): ``"complete"``
#: (default; the overlap weights times ``f``) or ``"tapered"`` (the tapered weights of eq. F2 times ``f``).
FRACTION_MIXINGS = ("complete", "tapered")
#: Edge of the floor's conductivity cap (module docstring, eq. F3): ``"sharp"`` (default; the overlap-weighted cut cell)
#: or ``"smooth"`` (the cell averages of the C^1 window of eq. F3).
FLOOR_EDGES = ("sharp", "smooth")
#: Width of the smooth edge's band as a fraction of ``rho_inv`` (eq. F3; ``edge="smooth"`` only).  HAND-SET, NOT
#: APPROVED: the number of FUSE's sawtooth smoothing width (``rho/4``, there with a cap of 0.05 that is not taken); no
#: derivation.
FLOOR_EDGE_WIDTH = 0.25
#: Bisection stop of the steady-state flattening radius, in rho (0..1): round-off, not a tolerance.
RADIUS_ROUND_OFF = 1e-14
_RADIUS_BISECTIONS = 80     # loop bound only: the bracket is at most one cell wide, 2^-80 of it is far below round-off


class QFloorRefused(ValueError):
    """The q floor cannot act without changing the current at the domain edge: q below the floor at the domain
    edge."""


def check_floor_fraction(fraction):
    """The flattening fraction ``f`` of eq. F4 checked: a finite number in (0, 1]."""
    if isinstance(fraction, (bool, np.bool_, str, bytes)):
        raise ValueError("the floor fraction must be a number in (0, 1]")
    f = float(fraction)
    if not (np.isfinite(f) and 0.0 < f <= 1.0):
        raise ValueError("the floor fraction must be a number in (0, 1]")
    return f


def _check_partial(mixing, edge):
    """A fraction below 1 (eq. F4) carries its own mixing: the tapered mixing and the smooth edge are refused."""
    if mixing == "tapered":
        raise ValueError("a floor fraction below 1 mixes the non-inductive current with its own weight: it cannot be "
                         "combined with the tapered mixing")
    if edge != "sharp":
        raise ValueError("a floor fraction below 1 is defined with the sharp edge only")


def _fraction_mixing_weights(faces, r_out, fraction, fraction_mixing):
    """The mixing weights of the partial flattening (eq. F4): ``f`` times the overlap with ``[0, r_out]``
    (``"complete"``) or ``f`` times the tapered weights of eq. F2 (``"tapered"``)."""
    if fraction_mixing == "tapered":
        return fraction * _tapered_weights(faces, r_out)
    return fraction * _overlap_weights(faces, 0.0, r_out)


def _check_fraction_mixing(fraction_mixing):
    if fraction_mixing not in FRACTION_MIXINGS:
        raise ValueError(f"fraction_mixing must be one of {FRACTION_MIXINGS}")
    return fraction_mixing


def _check_q_floor(q_floor):
    qf = float(q_floor)
    if not (np.isfinite(qf) and qf > 0.0):
        raise ValueError("q_floor must be finite and > 0")
    return qf



def floor_crossings(rho_faces, q, q_floor):
    """Every radius where ``q`` crosses ``q_floor`` between two faces (linear in q between them), innermost first,
    each with its direction: ``"up"`` where q rises through the floor going outward (the outer edge of a region below
    the floor), ``"down"`` where it falls through it (the inner edge of an off-axis region, reversed shear)."""
    rf = np.asarray(rho_faces, float)
    d = np.asarray(q, float) - float(q_floor)
    out = []
    for i in range(d.size - 1):
        a, b = d[i], d[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or (a < 0.0) == (b < 0.0):
            continue
        r = float(rf[i] + (-a) * (rf[i + 1] - rf[i]) / (b - a)) if b != a else float(rf[i])
        out.append(dict(rho=r, direction="up" if a < 0.0 else "down"))
    return out


def face_q(state, phi_b):
    """q on the faces of ``state`` from its own psi, with the formulas of
    :meth:`.diffusion.CurrentDiffusion.profiles` (``q = Phi_b rho / (pi psi')``; interior faces two-point, the domain
    edge through ``psi_boundary`` and the two outer cells, the axis value extrapolated as ``q0 + c rho^2``), without
    evaluating any coefficient, so it can be used inside a ``resistivity_modifier``.  ``phi_b``: the boundary toroidal
    flux [Wb] at the state's time."""
    rf = np.asarray(state.rho_faces, float)
    rc = 0.5 * (rf[1:] + rf[:-1])
    n = rc.size
    dpsi = np.zeros(n + 1)
    dpsi[1:n] = np.diff(state.psi) / np.diff(rc)
    wb, w1, w2 = _boundary_gradient_weights(rc)
    dpsi[n] = wb * state.psi_boundary + w1 * state.psi[-1] + w2 * state.psi[-2]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = float(phi_b) * rf / (np.pi * dpsi)
    q[0] = q[1] - (q[2] - q[1]) * rf[1] ** 2 / (rf[2] ** 2 - rf[1] ** 2)
    return q


def floor_region(rho_faces, q, q_floor):
    """The region the resistive floor flattens, from a state's face q (module docstring, branches (a)-(c)).

    Returns ``dict(branch, rho_inner, rho_outer, crossings)``: ``branch`` one of :data:`FLOOR_BRANCHES` -- ``"axis"``
    where q is below the floor on the axis face (the extrapolated axis value): the floor acts on ``[0, rho_outer]``;
    ``"off_axis"`` where q is at or above it on axis and below it on some other face: the floor does not act, and
    ``[rho_inner, rho_outer]`` (``rho_inner`` the innermost downward crossing) is the extent of the sub-floor region,
    for the record; ``"none"`` where q >= floor on every face (both edges None).  ``rho_outer`` is the outermost upward
    crossing.  Crossings are linear in q between faces
    (:func:`floor_crossings`, also returned).  A q below the floor at the last face is refused
    (:class:`QFloorRefused`).  A face q that is not finite counts as below the floor."""
    qf = _check_q_floor(q_floor)
    rf = np.asarray(rho_faces, float)
    q = np.asarray(q, float)
    if not q[-1] >= qf:
        raise QFloorRefused(f"q = {q[-1]:.4g} at the domain edge is below the floor q_floor = {qf:g}: the core "
                            "cannot be held at the floor")
    cr = floor_crossings(rf, q, qf)
    below = ~(q >= qf)
    if not np.any(below):
        return dict(branch="none", rho_inner=None, rho_outer=None, crossings=cr)
    ups = [c["rho"] for c in cr if c["direction"] == "up"]
    if below[0]:
        return dict(branch="axis", rho_inner=0.0, rho_outer=float(ups[-1]), crossings=cr)
    downs = [c["rho"] for c in cr if c["direction"] == "down"]
    return dict(branch="off_axis", rho_inner=float(downs[0]), rho_outer=float(ups[-1]), crossings=cr)



def _overlap_weights(faces, r_in, r_out):
    """Fraction of each cell ``[f_i, f_i+1]`` inside ``[r_in, r_out]``: exactly 1 for a cell wholly inside, exactly 0
    for a cell wholly outside, the overlap over the cell width for a cut cell."""
    f = np.asarray(faces, float)
    lo, hi = f[:-1], f[1:]
    w = np.clip(np.minimum(hi, r_out) - np.maximum(lo, r_in), 0.0, None) / (hi - lo)
    w[(lo >= r_in) & (hi <= r_out)] = 1.0
    w[(hi <= r_in) | (lo >= r_out)] = 0.0
    return w



def _smooth_edge_weights(faces, r_out, delta):
    """Cell averages of the smooth edge's window (module docstring, eq. F3): 1 on ``[0, r_out]``, ``1 - S((rho - r_out)
    / delta)`` on the band, 0 beyond; integrated exactly (``int_0^s S = s^3 - s^4/2``).  Exactly 1 for a cell wholly
    inside ``r_out``, exactly 0 for a cell wholly beyond the band; ``delta = 0``: the overlap weights."""
    if not delta > 0.0:
        return _overlap_weights(faces, 0.0, r_out)
    f = np.asarray(faces, float)
    lo, hi = f[:-1], f[1:]
    r, d = float(r_out), float(delta)
    inner = np.clip(np.minimum(hi, r) - lo, 0.0, None)
    a, b = np.clip(lo, r, r + d), np.clip(hi, r, r + d)
    sa, sb = (a - r) / d, (b - r) / d

    def G(x):            # antiderivative of S(s) = 3 s^2 - 2 s^3
        return x ** 3 - 0.5 * x ** 4

    w = (inner + (b - a) - d * (G(sb) - G(sa))) / (hi - lo)
    w[hi <= r] = 1.0
    w[lo >= r + d] = 0.0
    return np.clip(w, 0.0, 1.0)


def edge_window(rho, rho_inv, delta):
    """The smooth edge's window ``W(rho)`` of eq. F3 at points ``rho`` (1 inside ``rho_inv``, ``1 - S`` on the band, 0
    beyond; ``delta = 0``: the indicator of ``rho <= rho_inv``)."""
    x = np.asarray(rho, float)
    if not delta > 0.0:
        return np.where(x <= rho_inv, 1.0, 0.0)
    sv = np.clip((x - float(rho_inv)) / float(delta), 0.0, 1.0)
    return 1.0 - (3.0 * sv ** 2 - 2.0 * sv ** 3)


def edge_width(rho_inv, rho_edge):
    """The smooth edge's band width ``delta = min(FLOOR_EDGE_WIDTH * rho_inv, rho_edge - rho_inv)`` (eq. F3)."""
    return max(0.0, min(FLOOR_EDGE_WIDTH * float(rho_inv), float(rho_edge) - float(rho_inv)))


def _tapered_weights(faces, r_out):
    """Cell averages of the tapered mixing weight ``u(rho) = (1 - (rho / r_out)^2)^2`` on ``[0, r_out]`` (0 outside),
    integrated exactly: exactly 0 for a cell with ``lo >= r_out``."""
    f = np.asarray(faces, float)
    lo, hi = f[:-1], f[1:]
    r = float(r_out)
    w = np.zeros(lo.size)
    if not r > 0.0:
        return w
    a, b = np.clip(lo, 0.0, r), np.clip(hi, 0.0, r)

    def U(x):            # antiderivative of (1 - (x/r)^2)^2
        return x - 2.0 * x ** 3 / (3.0 * r ** 2) + x ** 5 / (5.0 * r ** 4)

    w = (U(b) - U(a)) / (hi - lo)
    w[lo >= r] = 0.0
    return np.clip(w, 0.0, 1.0)


def mix_in_region(jni, weight, w):
    r"""Eq. F2 of the module docstring on cell values: ``jbar = sum(w W j) / sum(w W)``, ``j -> (1 - w) j + w jbar``
    (``W`` = ``weight``, ``w`` the cells' mixing weights).  Cells with ``w = 0`` are returned unchanged; ``sum(W j)`` is
    conserved; with no weight anywhere the input is returned."""
    j = np.asarray(jni, float)
    W = np.asarray(weight, float)
    w = np.asarray(w, float)
    m = w > 0.0
    if not np.any(m):
        return j
    den = float(np.sum(w[m] * W[m]))
    if not den > 0.0:
        raise ValueError("the mixing region has no source weight")
    jbar = float(np.sum(w[m] * W[m] * j[m])) / den
    out = j.copy()
    out[m] = (1.0 - w[m]) * j[m] + w[m] * jbar
    return out


class ResistiveFloor:
    r"""Resistivity modifier of the resistive q floor (module docstring, eq. F1): inside the flattening region
    ``[rho_inner, rho_inv]`` the conductivity is the solver's conductivity AT the region's outer edge ``rho_inv``; a
    cell cut by an edge of the region takes the overlap-weighted conductivity.  With ``mixing`` other than ``"none"``
    (:data:`FLOOR_MIXINGS`) it also mixes the non-inductive current in the region (eq. F2; :meth:`mix_noninductive`),
    and :meth:`with_solver` attaches both.  ``mixing``, ``edge``, ``fraction`` and ``fraction_mixing`` apply to a
    fixed region and to the region decided per step (``rho_inv=None``) alike: per step, the region is searched with
    them (:func:`resistive_floor_steady`) and the step's cap and mixing use that region.

    For :class:`~.diffusion.CurrentDiffusion` (``resistivity_modifier``; :meth:`with_solver` attaches it to a copy
    of a solver).  The region is either fixed (``rho_inv=...`` with ``rho_inner``, default 0: the steady state,
    :func:`resistive_floor_steady`) or, with ``rho_inv=None``, decided per diffusion step at the time of the state
    the diffusion passes in (the state at the start of the step; :meth:`region_info`; module docstring, "In a time
    series"): the single-slice region of the solver's sources at that time (:func:`resistive_floor_steady`, rule
    ``"continuous"``; no change in its ``"off_axis"`` and ``"none"`` branches).  A state with q below the floor at the
    domain edge is refused (:class:`QFloorRefused`).  The outer layer is never touched (the diffusion's
    ``resistivity_modifier`` acts on the domain cells only).  ``rho_faces``: the grid's faces where no state is passed
    (the steady state); otherwise the state's own.

    ``last`` holds the region of the latest state examined (:meth:`region_info`).
    """

    def __init__(self, solver, q_floor, rho_inv=None, rho_faces=None, rho_inner=0.0, mixing="none", edge="sharp",
                 fraction=1.0, fraction_mixing="complete"):
        self.solver = solver
        self.q_floor = _check_q_floor(q_floor)
        self.rho_inv = None if rho_inv is None else float(rho_inv)
        self.rho_inner = float(rho_inner)
        self.rho_faces = None if rho_faces is None else np.asarray(rho_faces, float)
        if self.rho_inv is not None and self.rho_faces is None:
            raise ValueError("a fixed region (rho_inv given) needs rho_faces")
        self.rule = "continuous"
        self._seen = None
        self.last = None
        self.fraction = check_floor_fraction(fraction)
        self.fraction_mixing = _check_fraction_mixing(fraction_mixing)
        if self.fraction < 1.0:
            _check_partial(mixing, edge)
            if self.rho_inner != 0.0:
                raise ValueError("the partial flattening is defined for a region from the axis only (rho_inner = 0)")
        if mixing not in FLOOR_MIXINGS:
            raise ValueError(f"mixing must be one of {FLOOR_MIXINGS}")
        if mixing == "tapered" and self.rho_inner != 0.0:
            raise ValueError("the tapered mixing is defined for a region from the axis only (rho_inner = 0)")
        self.mixing = mixing
        if edge not in FLOOR_EDGES:
            raise ValueError(f"edge must be one of {FLOOR_EDGES}")
        if edge == "smooth" and self.rho_inner != 0.0:
            raise ValueError("the smooth edge is defined for a region from the axis only (rho_inner = 0)")
        self.edge = edge

    def _steady_kw(self):
        """The options of this floor as arguments of :func:`resistive_floor_steady` (only those that are not its
        defaults, so the default floor's call is the call without them)."""
        kw = {}
        if self.mixing != "none":
            kw["mixing"] = self.mixing
        if self.edge != "sharp":
            kw["edge"] = self.edge
        if self.fraction != 1.0:
            kw["fraction"] = self.fraction
        if self.fraction_mixing != "complete":
            kw["fraction_mixing"] = self.fraction_mixing
        return kw

    def _edges(self, state):
        """``(rho_inner, rho_inv)`` of the region in use: the fixed region, or with the region decided per step the
        region of :meth:`region_info` at ``state`` (``(None, None)`` where the floor does not act there)."""
        if self.rho_inv is not None:
            return self.rho_inner, self.rho_inv
        if state is None:
            raise ValueError("the time-dependent q floor needs the state at the start of the step")
        info = self.region_info(state)
        if info["rho_inv"] is None:
            return None, None
        return info["rho_inner"], info["rho_inv"]

    def cap_weights(self, faces, rho_inv=None):
        """The cells' weights ``w`` of the cap (``sigma_cell -> w sigma(rho_inv) + (1 - w) sigma_cell``): the overlap
        with the region (``"sharp"``) or the cell averages of the window of eq. F3 (``"smooth"``); with a fraction
        ``f < 1`` (eq. F4) the overlap times ``f``.  ``rho_inv``: the region's outer edge (None: the fixed one)."""
        r = self.rho_inv if rho_inv is None else float(rho_inv)
        if self.fraction < 1.0:
            return self.fraction * _overlap_weights(faces, 0.0, r)
        if self.edge == "smooth":
            f = np.asarray(faces, float)
            return _smooth_edge_weights(f, r, edge_width(r, f[-1]))
        return _overlap_weights(faces, self.rho_inner, r)

    def region_info(self, state):
        """The region at the time of ``state`` under the time-dependent rule: ``dict(k, rho_inv, rho_inner, branch,
        q, ...)`` with ``k`` the number of cells whose resistivity is changed (cut cells included; 0 when none),
        ``rho_inv`` the outer edge (None when ``k`` is 0), ``rho_inner`` the inner edge (0) and ``branch`` one of
        :data:`FLOOR_BRANCHES`.

        The region is the SINGLE-SLICE region of the solver's sources at the state's time -- :func:`resistive_floor_steady`
        of ``self.solver`` (the sources without the floor) at ``t = state.time`` on the state's faces -- so ``branch``
        and ``rho_inv`` are those of the steady rule; the state itself is read only for the refusal at the domain edge
        and for the record (``state_branch``, its own :func:`floor_region` branch).  Also recorded:
        ``q_axis_model_steady`` and ``q_min_model_steady`` (the plain steady state's axis q and minimum),
        ``q_floor_met_steady`` (the floored steady state meets the floor) and ``n_steady_states`` (the steady states
        the search formed)."""
        if self._seen is not None and self._seen[0] is state:
            return self._seen[1]
        q = face_q(state, self.solver.geometry_at(state.time).phi_b)
        rf = np.asarray(state.rho_faces, float)
        # the state's own q: the refusal at the domain edge and its branch, for the record only
        reg = floor_region(rf, q, self.q_floor)
        # the region: the single-slice region of the step's sources at this time, with this floor's options (module
        # docstring)
        _, rs, _ = resistive_floor_steady(self.solver, rf, self.q_floor, t=state.time, **self._steady_kw())
        common = dict(state_branch=reg["branch"], q_axis_model_steady=rs["q_axis_before"],
                      q_min_model_steady=rs["q_min_before"],
                      q_floor_met_steady=rs["q_floor_met_floored_uncorrected"],
                      n_steady_states=rs["n_steady_states"], q=q)
        if rs["acted"]:
            w = _overlap_weights(rf, 0.0, rs["rho_floor"])
            out = dict(k=int(np.count_nonzero(w > 0.0)), rho_inv=float(rs["rho_floor"]), rho_inner=0.0,
                       branch=rs["floor_branch"], **common)
        else:
            out = dict(k=0, rho_inv=None, rho_inner=None, branch=rs["floor_branch"], **common)
        self._seen = (state, out)
        self.last = out
        return out

    def region(self, state):
        """``(k, rho_inv)`` of :meth:`region_info`."""
        info = self.region_info(state)
        return info["k"], info["rho_inv"]

    def __call__(self, t, rho_cells, eta, state):
        r_in, r_out = self._edges(state)
        if r_out is None:
            return eta
        faces = np.asarray(state.rho_faces, float) if state is not None else self.rho_faces
        if self.edge == "smooth" or self.fraction < 1.0:
            # the smooth edge (eq. F3) or the partial flattening (eq. F4): the cut-cell formula with these weights
            w = self.cap_weights(faces, r_out)
            if not np.any(w > 0.0):
                return eta
            eta = np.array(eta, dtype=float)
            s_r = float(np.asarray(self.solver.sigma_fn(t, np.array([r_out])), float).ravel()[0])
            m = w > 0.0
            eta[m] = 1.0 / (w[m] * s_r + (1.0 - w[m]) / eta[m])
            return eta
        w = _overlap_weights(faces, r_in, r_out)
        if not np.any(w > 0.0):
            return eta
        eta = np.array(eta, dtype=float)
        s_r = float(np.asarray(self.solver.sigma_fn(t, np.array([r_out])), float).ravel()[0])
        full = w == 1.0
        cut = (w > 0.0) & ~full
        eta[full] = 1.0 / s_r
        eta[cut] = 1.0 / (w[cut] * s_r + (1.0 - w[cut]) / eta[cut])
        return eta

    def mixing_weights(self, faces, rho_inv=None, rho_inner=None):
        """The cells' mixing weights ``w`` of eq. F2 (``"complete"``: the overlap with the region; ``"tapered"``: the
        cell average of ``(1 - (rho / rho_inv)^2)^2``; ``"none"``: zero).  With a fraction ``f < 1`` (eq. F4): the
        overlap times ``f`` (``fraction_mixing`` "complete") or the tapered weights times ``f`` ("tapered"), whatever
        ``mixing`` says.  ``rho_inv`` / ``rho_inner``: the region's edges (None: the fixed ones)."""
        r = self.rho_inv if rho_inv is None else float(rho_inv)
        r_in = self.rho_inner if rho_inner is None else float(rho_inner)
        if self.fraction < 1.0:
            return _fraction_mixing_weights(faces, r, self.fraction, self.fraction_mixing)
        if self.mixing == "complete":
            return _overlap_weights(faces, r_in, r)
        if self.mixing == "tapered":
            return _tapered_weights(faces, r)
        return np.zeros(len(faces) - 1)

    @property
    def mixes(self):
        """Whether this floor mixes the non-inductive current (a mixing other than ``"none"``, or ``f < 1``)."""
        return self.mixing != "none" or self.fraction < 1.0

    def mix_noninductive(self, t, rho_cells, jni, weight, state):
        r"""The non-inductive current mixed in the region (module docstring, eq. F2): the diffusion's
        ``noninductive_modifier``.  ``jni``: <J_NI.B> on the cells; ``weight``: their source weights
        ``V' h / (2 pi F^2)`` (:func:`mix_in_region`).  With the region decided per step: the region of the step's
        start state (the one the resistivity uses on the same step); none where the floor does not act there."""
        r_in, r_out = self._edges(state)
        if r_out is None:
            return jni
        faces = np.asarray(state.rho_faces, float) if state is not None else self.rho_faces
        return mix_in_region(jni, weight, self.mixing_weights(faces, r_out, r_in))

    def with_solver(self):
        """A shallow copy of the solver with this modifier as its ``resistivity_modifier`` and, with mixing, its
        :meth:`mix_noninductive` as the ``noninductive_modifier`` (the solver itself is not changed); refused when the
        solver already has either."""
        if self.solver.resistivity_modifier is not None:
            raise ValueError("the solver already has a resistivity modifier")
        if getattr(self.solver, "noninductive_modifier", None) is not None:
            raise ValueError("the solver already has a non-inductive modifier")
        s = copy.copy(self.solver)
        s.resistivity_modifier = self
        if self.mixes:
            s.noninductive_modifier = self.mix_noninductive
        return s

    def added_mixing(self, model_jni_fn):
        """A ``noninductive_modifier`` that adds the change the mixing makes to the MODEL's non-inductive current
        ``model_jni_fn(t, rho)`` and leaves the rest of a solver's source (corrections, core term, ramp-up term) as it
        is: for the profiles of a state made of the floored model state plus the corrections' plain steady response
        (``current_model.assemble``), so that their ``<J_NI.B>`` is the source that state carries (the mixing is
        linear in the source for a fixed region)."""
        def fn(t, rho_cells, jni, weight, state):
            jm = np.asarray(model_jni_fn(t, rho_cells), dtype=float)
            return np.asarray(jni, float) + (self.mix_noninductive(t, rho_cells, jm, weight, state) - jm)
        return fn


def _min_face_q(q):
    q = np.asarray(q, float)
    return float(np.min(np.where(np.isfinite(q), q, -np.inf)))


def _floor_effect(solver, st0, sol_f, st_f, r_out):
    """Record of what the floor did against the same sources without it (``st0``, plain resistivity): the loop
    voltage and l_i(3) of both (``li3``, the full plasma, NaN where the outer layer carries no reference surfaces; and
    ``li3_domain``, the diffusion domain normalized with its edge current, always available), and the fraction of Ip
    moved from inside ``r_out`` to outside it (the enclosed current at ``r_out``, linear between faces, plain minus
    floored, over Ip)."""
    p0, p1 = solver.profiles(st0), sol_f.profiles(st_f)
    rf = np.asarray(st0.rho_faces, float)
    ip = float(p0["ip"])
    i0 = float(np.interp(r_out, rf, p0["I_enclosed"]))
    i1 = float(np.interp(r_out, rf, p1["I_enclosed"]))
    v0, v1 = float(st0.meta.get("v_loop", p0["v_loop_boundary"])), float(st_f.meta.get("v_loop", p1["v_loop_boundary"]))
    return dict(v_loop_plain=v0, v_loop_floor=v1, d_v_loop_rel=(v1 / v0 - 1.0) if v0 else float("nan"),
                li3_plain=float(p0["li3"]), li3_floor=float(p1["li3"]), d_li3=float(p1["li3"] - p0["li3"]),
                li3_domain_plain=float(p0["li3_domain"]), li3_domain_floor=float(p1["li3_domain"]),
                d_li3_domain=float(p1["li3_domain"] - p0["li3_domain"]),
                current_moved_outside_over_ip=(i0 - i1) / ip if ip else float("nan"),
                d_enclosed_current_max_over_ip=(float(np.max(np.abs(np.asarray(p1["I_enclosed"]) -
                                                                    np.asarray(p0["I_enclosed"])))) / ip
                                                if ip else float("nan")))


#: The keys of :func:`_floor_effect` (the record of what the floor did): only these are taken from it into a floor
#: record, so a record can never overwrite a key the floor's region is read from (``acted``, ``rho_floor``, ...).
FLOOR_EFFECT_KEYS = ("v_loop_plain", "v_loop_floor", "d_v_loop_rel", "li3_plain", "li3_floor", "d_li3",
                     "li3_domain_plain", "li3_domain_floor", "d_li3_domain", "current_moved_outside_over_ip",
                     "d_enclosed_current_max_over_ip")


#: The errors of a failed floor-effect evaluation (:func:`_floor_effect_record`): numerical failures of its steady-state
#: solves.  Any other error is a defect and raises.
FLOOR_EFFECT_ERRORS = (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


def _floor_effect_record(solver, st0, sol_f, st_f, r_out):
    """:func:`_floor_effect` as a RECORD that cannot end or alter a result: its own keys only
    (:data:`FLOOR_EFFECT_KEYS`) with ``floor_effect_computed=True``; if it raises or returns anything else, those keys
    are NaN with ``floor_effect_computed=False`` and the reason (``floor_effect_reason``)."""
    try:
        eff = _floor_effect(solver, st0, sol_f, st_f, r_out)
        out = {k: eff[k] for k in FLOOR_EFFECT_KEYS}
        out["floor_effect_computed"] = True
    except FLOOR_EFFECT_ERRORS as exc:     # a numerical failure of the reference solve; other errors raise
        out = dict.fromkeys(FLOOR_EFFECT_KEYS, float("nan"))
        out.update(floor_effect_computed=False, floor_effect_reason=f"{type(exc).__name__}: {exc}"[:300])
    return out


def resistive_floor_steady(solver, rho_faces, q_floor=DEFAULT_Q_FLOOR, t=0.0, psi_boundary=0.0, rule="continuous",
                           mixing="none", edge="sharp", fraction=1.0, fraction_mixing="complete"):
    r"""Steady state of ``solver`` with the resistive q floor (module docstring, eq. F1 and the steady-state rule).

    The plain steady state first.  The branch is the one of :func:`floor_region` (``rule="continuous"``, default):
    where the plain q is below ``q_floor`` on axis (:func:`face_q`, the extrapolated axis value), the region starts at
    the axis and its outer edge ``rho_inv`` is the smallest one whose steady state (:class:`ResistiveFloor` with that
    region) has q >= ``q_floor`` on every face, searched from the axis out to the plain state's outermost upward
    crossing; where it is below the floor off axis only, or nowhere, the plain state is returned (recorded as
    ``floor_branch`` ``"off_axis"`` with ``q_floor_met_floored_uncorrected = False``, or ``"none"``).  The search: the faces between the
    axis and that crossing are scanned outward, the first one that meets the floor brackets the edge with the point
    before it, and the edge is bisected inside the bracket to :data:`RADIUS_ROUND_OFF`; the upper end of the final
    bracket (which meets the floor) is taken.  If not even the outermost crossing meets the floor, that crossing is
    taken (as FUSE's actor keeps its outermost node), recorded as ``q_floor_met_floored_uncorrected = False``.  ``rule="grid"``
    (comparison only): FUSE's grid rule -- the region from the axis, its edge scanned over the faces
    ``k = 1 ... k_max`` (``k_max`` the outermost face where the plain state's q is below the floor), the first face
    whose steady state meets the floor, else ``k_max``.  Ip is the solver's Ip condition throughout.  Refused
    (:class:`QFloorRefused`): q below the floor at the domain edge.

    Returns ``(state, record, solver_used)``: the state (the plain steady state itself where nothing is flattened),
    ``solver_used`` the solver whose conductivity made it (``solver`` itself, or a copy carrying the modifier).
    ``record``: ``core_relaxation``, ``q_floor``, ``floor_rule``, ``floor_branch`` (:data:`FLOOR_BRANCHES`),
    ``acted`` (the resistivity was changed), ``q_min_before`` and its ``rho``, ``q_axis_before``, ``q_edge``, every
    crossing of the floor by the plain state's q (``rho_floor_crossings``: inner and outer edges of each region below
    the floor), ``rho_floor`` (the outer edge ``rho_inv``; the domain's rho, 0..1), ``rho_floor_inner`` (the inner
    edge), ``n_cells_flattened`` (the number of cells whose resistivity was changed, cut cells included; 0 when
    nothing acted) and ``n_cells_cut``, the resistivity ratio ``eta(rho_inv)/eta(axis cell)`` of the plain profile,
    ``q_min_floored_uncorrected`` and its rho, ``q_axis_floored_uncorrected``, ``q_floor_met_floored_uncorrected``, the number of steady states formed, the flux moved
    on the axis cell, and -- a RECORD of the floor's effect against the plain steady state of the same sources -- the
    loop voltage and ``li3`` of both and their changes (``d_v_loop_rel``, ``d_li3``), the fraction of Ip moved from
    inside ``rho_inv`` to outside it (``current_moved_outside_over_ip``) and the largest change of the enclosed
    current (fraction of Ip).  That record is made in a guard (:func:`_floor_effect_record`): where the floor acted it
    carries ``floor_effect_computed``, and a failure of the record leaves its values NaN with the reason
    (``floor_effect_reason``) and never ends this call or changes the state, the region or any other key.

    ``mixing`` (:data:`FLOOR_MIXINGS`, default ``"none"``): the mixing of the non-inductive current (eq. F2) in every
    floored steady state, the region search included; recorded as ``floor_mixing`` when not ``"none"``.

    ``edge`` (:data:`FLOOR_EDGES`, default ``"sharp"``): the cap's edge (eq. F3) in every floored steady state, the
    region search included; with ``"smooth"`` recorded as ``floor_edge`` with ``edge_width`` (delta), ``rho_band_outer_domain``,
    ``q_at_rho_floor`` (the face q interpolated at ``rho_floor``), ``q_min_in_band`` and its
    ``rho_q_min_in_band_domain`` (the minimum over the faces in ``[0, rho_floor + delta]``; rho of the domain); ``n_cells_flattened`` and ``n_cells_cut`` then count the
    cells with a window weight above 0 and below 1.

    ``fraction`` (``f``, default 1: everything above, bit for bit): with ``f < 1`` the partial flattening of eq. F4 on
    the branch ``"axis"`` (rule ``"continuous"``, sharp edge, no tapered mixing; the other branches unchanged), its
    region ``[0, rho_1]`` the fixed point ``g(rho_1) = 0`` (module docstring): the faces from the axis outward are
    scanned for the first ``r`` with ``g(r) <= 0`` (``g(0) > 0``: the plain state's crossing), and ``r`` is bisected
    to :data:`RADIUS_ROUND_OFF` inside that bracket; the upper end is taken.  No such face inside the domain is refused
    (:class:`QFloorRefused`).  Recorded: ``floor_fraction``, ``rho_floor`` (= ``rho_1``), ``q_at_rho_floor`` (the
    face q interpolated there), ``fixed_point`` (``g`` at both ends of the final bracket and its width).

    ``fraction_mixing`` (:data:`FRACTION_MIXINGS`, default ``"complete"``): the mixing weights of eq. F4 with
    ``f < 1``; ``"tapered"`` is recorded as ``floor_fraction_mixing``; refused with ``f = 1`` (nothing to act on).
    """
    if rule not in RESISTIVE_FLOOR_RULES:
        raise ValueError(f"rule must be one of {RESISTIVE_FLOOR_RULES}")
    if mixing not in FLOOR_MIXINGS:
        raise ValueError(f"mixing must be one of {FLOOR_MIXINGS}")
    if edge not in FLOOR_EDGES:
        raise ValueError(f"edge must be one of {FLOOR_EDGES}")
    qf = _check_q_floor(q_floor)
    frac = check_floor_fraction(fraction)
    _check_fraction_mixing(fraction_mixing)
    if fraction_mixing != "complete" and frac == 1.0:
        raise ValueError("fraction_mixing is the mixing of a floor fraction below 1: it needs fraction < 1")
    if frac < 1.0:
        _check_partial(mixing, edge)
        if rule != "continuous":
            raise ValueError("a floor fraction below 1 needs the continuous rule")
    rf = np.asarray(rho_faces, dtype=float)
    st0 = solver.steady_state(rf, t=t, psi_boundary=psi_boundary)
    phi_b = solver.geometry_at(t).phi_b
    q0 = face_q(st0, phi_b)
    jmin = int(np.argmin(np.where(np.isfinite(q0), q0, np.inf)))
    rec = dict(core_relaxation="q_floor", q_floor=qf, floor_rule=rule, floor_branch="none",
               q_min_before=float(q0[jmin]), rho_q_min_before=float(rf[jmin]), q_axis_before=float(q0[0]),
               q_edge=float(q0[-1]), rho_floor_crossings=floor_crossings(rf, q0, qf), acted=False,
               n_cells_flattened=0, n_cells_cut=0, rho_floor=None, rho_floor_inner=None, eta_ratio_inv_to_axis=None,
               q_min_floored_uncorrected=float(q0[jmin]), rho_q_min_floored_uncorrected=float(rf[jmin]),
               q_axis_floored_uncorrected=float(q0[0]), q_floor_met_floored_uncorrected=bool(np.all(q0 >= qf)),
               n_steady_states=1, d_enclosed_current_max_over_ip=0.0,
               d_psi_axis_cell=0.0, d_v_loop_rel=0.0, d_li3=0.0, current_moved_outside_over_ip=0.0)
    if mixing != "none":
        rec["floor_mixing"] = mixing
    if frac < 1.0:
        rec["floor_fraction"] = frac
        if fraction_mixing != "complete":
            rec["floor_fraction_mixing"] = fraction_mixing
    if edge != "sharp":
        rec["floor_edge"] = edge
    if not q0[-1] >= qf:
        raise QFloorRefused(f"q = {q0[-1]:.4g} at the domain edge is below the floor q_floor = {qf:g}: the core "
                            "cannot be held at the floor")
    if rule == "grid":
        below = np.flatnonzero(~(q0 >= qf))
        k_max = int(below[-1]) if below.size else 0
        if k_max < 1:
            return st0, rec, solver
        st = sol = q = None
        for k in range(1, k_max + 1):
            sol = ResistiveFloor(solver, qf, rho_inv=rf[k], rho_faces=rf, mixing=mixing, edge=edge).with_solver()
            st = sol.steady_state(rf, t=t, psi_boundary=psi_boundary)
            rec["n_steady_states"] += 1
            q = face_q(st, phi_b)
            if np.all(q >= qf):
                break
        r_in, r_use, branch = 0.0, float(rf[k]), "axis"
    else:
        reg = floor_region(rf, q0, qf)
        if reg["branch"] == "none":
            return st0, rec, solver
        if reg["branch"] == "off_axis":
            # below the floor off axis only: the floor does not act (module docstring, case (b)); recorded
            rec.update(floor_branch="off_axis", q_floor_met_floored_uncorrected=False)
            return st0, rec, solver
        r_in, r_max = 0.0, reg["rho_outer"]
        branch = "axis"

        def ev(r):
            s_ = ResistiveFloor(solver, qf, rho_inv=r, rho_inner=r_in, rho_faces=rf, mixing=mixing,
                                edge=edge, fraction=frac, fraction_mixing=fraction_mixing).with_solver()
            st_ = s_.steady_state(rf, t=t, psi_boundary=psi_boundary)
            rec["n_steady_states"] += 1
            q_ = face_q(st_, phi_b)
            if frac < 1.0:
                # eq. F4: g(r) = the state's outermost upward crossing of the floor minus r (0 - r if none)
                if not q_[-1] >= qf:
                    raise QFloorRefused(f"q = {q_[-1]:.4g} at the domain edge is below the floor q_floor = {qf:g}")
                ups = [c["rho"] for c in floor_crossings(rf, q_, qf) if c["direction"] == "up"]
                return -((ups[-1] if ups else 0.0) - r), (st_, s_, q_)
            return _min_face_q(q_) - qf, (st_, s_, q_)

        lo, hi, best = r_in, None, None
        if frac < 1.0:
            g_lo = r_max                     # the plain state (empty region): its outermost crossing
            scan = [float(x) for x in rf if r_in < x < rf[-1]]
        else:
            scan = [float(x) for x in rf if r_in < x < r_max] + [r_max]
        for r in scan:
            fr, cand = ev(r)
            best = cand
            if fr >= 0.0:
                hi, g_hi = r, -fr
                break
            lo = r
            if frac < 1.0:
                g_lo = -fr
        if hi is None:
            if frac < 1.0:
                raise QFloorRefused(f"floor fraction {frac:g}: no region [0, r] whose state's q = q_floor radius is r "
                                    "(eq. F4 has no fixed point inside the domain)")
            r_use = r_max                    # not even the outermost crossing meets the floor: keep it (as FUSE)
        else:
            for _ in range(_RADIUS_BISECTIONS):
                mid = 0.5 * (lo + hi)
                if hi - lo <= RADIUS_ROUND_OFF or not lo < mid < hi:
                    break
                fm, cand = ev(mid)
                if fm >= 0.0:
                    hi, best = mid, cand
                    if frac < 1.0:
                        g_hi = -fm
                else:
                    lo = mid
                    if frac < 1.0:
                        g_lo = -fm
            r_use = hi
            if frac < 1.0:
                rec["fixed_point"] = dict(g_upper=float(g_hi), g_lower=float(g_lo), r_lower=float(lo),
                                          bracket=float(hi - lo))
        st, sol, q = best
    rc = 0.5 * (rf[1:] + rf[:-1])
    if edge == "smooth":
        dlt = edge_width(r_use, rf[-1])
        w = _smooth_edge_weights(rf, r_use, dlt)
        band = (rf <= r_use + dlt) & np.isfinite(q)
        jb = int(np.flatnonzero(band)[np.argmin(q[band])])
        rec.update(edge_width=float(dlt), rho_band_outer_domain=float(r_use + dlt),
                   q_at_rho_floor=float(np.interp(r_use, rf, q)), q_min_in_band=float(q[jb]),
                   rho_q_min_in_band_domain=float(rf[jb]))
    else:
        w = _overlap_weights(rf, r_in, r_use)
    if frac < 1.0:
        rec["q_at_rho_floor"] = float(np.interp(r_use, rf, q))
    sig = np.asarray(solver.sigma_fn(t, np.array([rc[0], r_use])), float)
    j1 = int(np.argmin(np.where(np.isfinite(q), q, np.inf)))
    rec.update(acted=True, floor_branch=branch, n_cells_flattened=int(np.count_nonzero(w > 0.0)),
               n_cells_cut=int(np.count_nonzero((w > 0.0) & (w < 1.0))), rho_floor=float(r_use),
               rho_floor_inner=float(r_in), eta_ratio_inv_to_axis=float(sig[0] / sig[1]),
               q_min_floored_uncorrected=float(q[j1]), rho_q_min_floored_uncorrected=float(rf[j1]),
               q_axis_floored_uncorrected=float(q[0]), q_floor_met_floored_uncorrected=bool(np.all(q >= qf)),
               d_psi_axis_cell=float(st.psi[0] - st0.psi[0]))
    eff = _floor_effect_record(solver, st0, sol, st, r_use)
    rec.update({k: eff[k] for k in FLOOR_EFFECT_KEYS + ("floor_effect_computed", "floor_effect_reason") if k in eff})
    st.meta = dict(st.meta or {}, q_floor=dict(q_floor=qf, form="resistive", rule=rule, branch=branch, acted=True,
                                               rho_floor=float(r_use), rho_floor_inner=float(r_in),
                                               q_floor_met_floored_uncorrected=rec["q_floor_met_floored_uncorrected"]))
    if edge != "sharp":
        st.meta["q_floor"]["edge"] = edge
    if frac < 1.0:
        st.meta["q_floor"]["fraction"] = frac
    return st, rec, sol
