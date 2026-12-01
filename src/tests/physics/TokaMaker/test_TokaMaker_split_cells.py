#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
# TokaMaker tests: splitting of plasma-boundary cells in the plasma integrals (argument `split_nlev`)
import pytest
import numpy as np
from tokamaker_testing import (mp_run, validate_dict, ITER_eq_dict, ITER_isoflux_pts, ITER_x_point,
                               create_ITER_mesh, setup_ITER_gs, set_ITER_constraints, solve_ITER_eq)
from test_TokaMaker_cut_cells import (ITER_edge_ref_dict, plasma_integral_checks,
                                      check_plasma_integrals)
from OpenFUSIONToolkit import OFT_env
from OpenFUSIONToolkit._interface import oftpy_dump_cov
from OpenFUSIONToolkit.TokaMaker import TokaMaker
from OpenFUSIONToolkit.TokaMaker.meshing import load_gs_mesh
from OpenFUSIONToolkit.TokaMaker.util import create_power_flux_fun


def set_ITER_edge_case(mygs):
    '''Constraints and profiles of the edge case of `test_ITER_edge_cut_cells` (P' = 1 - psi_N^4 + 0.3, shape and
    X-point targets moved up by 6 cm)'''
    set_ITER_constraints(mygs)
    shift = np.array([0.0, 0.06])
    mygs.set_isoflux(np.vstack((ITER_isoflux_pts,ITER_x_point))+shift)
    mygs.set_saddles(ITER_x_point+shift)
    ffp_prof = create_power_flux_fun(40,1.5,2.0)
    pp_prof = create_power_flux_fun(40,4.0,1.0)
    pp_prof['y'] += 0.3
    mygs.set_profiles(ffp_prof=ffp_prof,pp_prof=pp_prof)


def run_split_setting(mp_q):
    try:
        create_ITER_mesh()
    except Exception as e:
        print(e)
        mp_q.put(None)
        return
    myOFT = OFT_env(nthreads=-1)
    mygs = TokaMaker(myOFT)
    mesh_pts,mesh_lc,mesh_reg,coil_dict,cond_dict = load_gs_mesh('ITER_mesh.h5')
    rejected = 0
    for split_nlev in (-1, 1.5, True):
        try:
            mygs.setup_model(mesh_pts, mesh_lc, reg=mesh_reg, cond_dict=cond_dict, coil_dict=coil_dict, order=2,
                             split_nlev=split_nlev)
        except ValueError:
            rejected += 1
    # The failed setups leave a clean state, so a valid one succeeds afterwards
    mygs.setup_model(mesh_pts, mesh_lc, reg=mesh_reg, cond_dict=cond_dict, coil_dict=coil_dict, order=2, split_nlev=1)
    mp_q.put([{'rejected': rejected}])


def run_ITER_eq_split(lcfs_rule,mp_q):
    try:
        create_ITER_mesh()
    except Exception as e:
        print(e)
        mp_q.put(None)
        return
    myOFT = OFT_env(nthreads=-1)
    mygs = setup_ITER_gs(myOFT,2,split_nlev=2)
    set_ITER_constraints(mygs)
    mygs.settings.lcfs_rule = lcfs_rule
    mygs.update_settings()
    try:
        EQ_obj, _ = solve_ITER_eq(mygs)
    except ValueError:
        mp_q.put(None)
        return
    eq_info = EQ_obj.get_stats(li_normalization='ITER')
    Lmat = mygs.get_coil_Lmat()
    eq_info['LCS1'] = Lmat[mygs.coil_sets['CS1U']['id'],mygs.coil_sets['CS1U']['id']]
    eq_info['MCS1_plasma'] = Lmat[mygs.coil_sets['CS1U']['id'],-1]
    eq_info['Lplasma'] = Lmat[-1,-1]
    mp_q.put([eq_info])
    oftpy_dump_cov()


def run_ITER_edge_split(mp_q):
    try:
        create_ITER_mesh()
    except Exception as e:
        print(e)
        mp_q.put(None)
        return
    myOFT = OFT_env(nthreads=-1)
    mygs = setup_ITER_gs(myOFT,2,split_nlev=2)
    set_ITER_edge_case(mygs)
    mygs.settings.lcfs_rule = 1
    mygs.update_settings()
    mygs.init_psi(6.3, 0.56, 2.0, 1.4, 0.0)
    try:
        _, nl_its = mygs.solve(return_its=True)
    except ValueError:
        mp_q.put(None)
        return
    eq_info = mygs.get_stats(li_normalization='ITER')
    eq_info['nl_its'] = nl_its
    eq_info.update(plasma_integral_checks(mygs,15.6E6))
    # Plasma volume and current through a small vertical tilt of psi (see run_ITER_edge_case)
    psi0 = mygs.get_psi(False)
    tilt = (mygs.r[:,1]-mygs.o_point[1])*abs(mygs.psi_bounds[1]-mygs.psi_bounds[0])
    vol_vals = []
    Ip_vals = []
    for eps in np.linspace(-2.E-4,2.E-4,401):
        mygs.set_psi(psi0+eps*tilt,update_bounds=True)
        Ip, _, vol, _, _, _, _ = mygs.get_globals()
        vol_vals.append(vol)
        Ip_vals.append(Ip)
    for key, vals in (('vol', vol_vals), ('Ip', Ip_vals)):
        steps = np.abs(np.diff(vals))
        eq_info['{0}_step_ratio'.format(key)] = np.max(steps)/np.median(steps)
    mp_q.put([eq_info])
    oftpy_dump_cov()


def run_split_accuracy(split_nlev,mp_q):
    '''Plasma current and volume of a fixed psi (the converged edge case, saved by `run_split_accuracy_psi`) with cut
    cells on boundary cells split `split_nlev` times'''
    try:
        create_ITER_mesh()
    except Exception as e:
        print(e)
        mp_q.put(None)
        return
    myOFT = OFT_env(nthreads=-1)
    mygs = setup_ITER_gs(myOFT,2,split_nlev=split_nlev)
    set_ITER_edge_case(mygs)
    mygs.settings.lcfs_rule = 1
    mygs.update_settings()
    psi0 = np.load('split_accuracy_psi.npy')
    mygs.set_psi(psi0,update_bounds=True)
    Ip, _, vol, _, _, _, _ = mygs.get_globals()
    mp_q.put([{'Ip': Ip, 'vol': vol}])
    oftpy_dump_cov()


def run_split_accuracy_psi(mp_q):
    try:
        create_ITER_mesh()
    except Exception as e:
        print(e)
        mp_q.put(None)
        return
    myOFT = OFT_env(nthreads=-1)
    mygs = setup_ITER_gs(myOFT,2)
    set_ITER_edge_case(mygs)
    mygs.init_psi(6.3, 0.56, 2.0, 1.4, 0.0)
    try:
        mygs.solve()
    except ValueError:
        mp_q.put(None)
        return
    np.save('split_accuracy_psi.npy',mygs.get_psi(False))
    mp_q.put([{}])


def test_split_nlev_setting():
    '''`split_nlev` must be a non-negative integer; a rejected value leaves the object ready for a valid setup'''
    results = mp_run(run_split_setting,())
    assert results is not None
    assert results[0]['rejected'] == 3


@pytest.mark.coverage
@pytest.mark.parametrize("lcfs_rule", (0,1))
def test_ITER_eq_split(lcfs_rule):
    '''The ITER equilibrium of test_ITER_eq with boundary cells split (`split_nlev = 2`), with the point test and
    with cut cells: splitting changes the discrete answer only by the boundary discretization error, so global
    quantities and the plasma-coil inductances (which use the same quadrature) match the reference values'''
    eq_dict = {key: val for key, val in ITER_eq_dict.items() if not key.startswith('fsa_')}
    results = mp_run(run_ITER_eq_split,(lcfs_rule,))
    assert validate_dict(results,eq_dict)


@pytest.mark.coverage
def test_ITER_edge_split_cut_cells():
    '''The edge case of test_ITER_edge_cut_cells with cut cells on split boundary cells (`lcfs_rule = 1`,
    `split_nlev = 2`): it converges, matches the refined-mesh reference values, the plasma integrals agree with each
    other and with the traced LCFS, and the plasma volume and current change smoothly in a small vertical tilt of psi
    (the rule stays continuous inside the split cells)'''
    results = mp_run(run_ITER_edge_split,())
    assert results is not None
    assert results[0]['nl_its'] > 0
    assert validate_dict(results,ITER_edge_ref_dict)
    assert results[0]['vol_step_ratio'] < 3.0
    assert results[0]['Ip_step_ratio'] < 3.0
    assert check_plasma_integrals(results[0])


@pytest.mark.coverage
def test_split_accuracy_cut_cells():
    '''On a fixed psi, the plasma current and volume with cut cells converge as boundary cells are split: the
    difference to `split_nlev = 3` shrinks by at least half per level (measured 3 to 4.5 times per level on the ITER
    test mesh). The point test is not checked this way: its integrals change by steps as points cross the boundary
    and do not approach their limit monotonically on a fixed mesh.'''
    assert mp_run(run_split_accuracy_psi,()) is not None
    vals = []
    for split_nlev in (0, 1, 2, 3):
        results = mp_run(run_split_accuracy,(split_nlev,))
        assert results is not None
        vals.append(results[0])
    for key in ('Ip', 'vol'):
        diffs = [abs(v[key]/vals[3][key]-1.0) for v in vals[:3]]
        print(key, diffs)
        assert diffs[1] < 0.5*diffs[0]
        assert diffs[2] < 0.5*diffs[1]
