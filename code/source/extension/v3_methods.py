"""Fixed-budget v3 fits. Row-batched structured LP elimination uses integer slopes."""
import json

import numpy as np
from scipy import __version__ as SCIPY_VERSION
from scipy.optimize import linprog


TAU = 0.9
# Thousandths; -1 denotes b=0. First entry wins a CV tie.
CANDIDATES = (-1, 100, 30, 10, 3, 1)
METHODS = ("local", "uniform", "matched_uniform", "unpenalized", "penalized", "target_penalized")
CV_TOL = 1e-10
SOLVER = "v3 integer-slope LP elimination 1"


def rank90(n):
    """Exact integer ceil(.9*(n+1))."""
    return (9 * (n + 1) + 9) // 10


def order90(x):
    n = x.shape[1]
    k = rank90(n)
    if k > n:
        return np.full(len(x), np.inf)
    return np.partition(x, k - 1, axis=1)[:, k - 1]


def pinball(error):
    return np.maximum(0.9 * error, -0.1 * error)


class ProfileLP:
    """Solve the separable pinball LP by eliminating its slack variables.

    For a fixed a, the least-|b| optimum t_g=a+b_g projects a onto
    [lo_g,hi_g], the outer empirical quantiles at tau +/- n*lambda/n_g.
    The profiled objective slope at a regular point, multiplied by n,
    is sum_g clip(count(r_g<=a)-tau*n_g, -n*lambda,n*lambda).
    Its changes at the ordered knots give the entire optimal interval of a.
    Inside it, minimize sum_g distance(a,[lo_g,hi_g]) and then a.
    """
    def __init__(self, residuals, atoms, n_atoms):
        self.rows, self.n = residuals.shape
        self.n_atoms = n_atoms
        order = np.argsort(residuals, axis=1, kind="stable")
        self.knots = np.take_along_axis(residuals, order, axis=1)
        sorted_atoms = np.take_along_axis(atoms, order, axis=1)
        self.counts = np.empty((self.rows, n_atoms), dtype=int)
        self.within_atom = np.empty_like(sorted_atoms)
        self.values_by_atom = []
        for group in range(n_atoms):
            member = sorted_atoms == group
            self.counts[:, group] = member.sum(axis=1)
            self.within_atom[member] = np.cumsum(member, axis=1)[member]
            self.values_by_atom.append(np.sort(np.where(member, self.knots, np.inf), axis=1))
        atom_size = np.take_along_axis(self.counts, sorted_atoms, axis=1)
        self.slope_after = 1000 * self.within_atom - 900 * atom_size
        self.row_index = np.arange(self.rows)

    def solve(self, penalty):
        if penalty == -1:
            # The smallest empirical minimizer at tau (no n+1 adjustment for fitting).
            rank = (9 * self.n + 9) // 10
            a = self.knots[:, rank - 1]
            return a, np.zeros_like(self.counts, dtype=float)

        cap = penalty * self.n
        lower = np.empty_like(self.counts, dtype=float)
        upper = np.empty_like(lower)
        for group, values in enumerate(self.values_by_atom):
            count = self.counts[:, group]
            target_lo = 900 * count - cap
            target_hi = 900 * count + cap
            ilo = np.clip((target_lo + 999) // 1000 - 1, 0, self.n - 1)
            ihi = np.clip(target_hi // 1000, 0, self.n - 1)
            lower[:, group] = np.where(target_lo <= 0, -1.0, values[self.row_index, ilo])
            upper[:, group] = np.where(target_hi >= 1000 * count, 1.0, values[self.row_index, ihi])

        if cap:
            jumps = (np.clip(self.slope_after, -cap, cap)
                     - np.clip(self.slope_after - 1000, -cap, cap))
            initial = np.maximum(-900 * self.counts, -cap).sum(axis=1)
            slopes = initial[:, None] + np.cumsum(jumps, axis=1)
            profile_lo = self.knots[self.row_index, np.argmax(slopes >= 0, axis=1)]
            profile_hi = self.knots[self.row_index, np.argmax(slopes > 0, axis=1)]
        else:
            profile_lo, profile_hi = -1.0, 1.0
        endpoints = np.sort(np.concatenate((lower, upper), axis=1), axis=1)
        smallest_l1_minimizer = endpoints[:, self.n_atoms - 1]
        a = np.clip(smallest_l1_minimizer, profile_lo, profile_hi)
        b = np.clip(a[:, None], lower, upper) - a[:, None]
        return a, b


def select_fit(residuals, atoms, n_atoms):
    rows, n = residuals.shape
    losses = np.zeros((rows, len(CANDIDATES)))
    # The input row already follows the prespecified random, label-blind order.
    folds = np.arange(n) % 4
    for fold in range(4):
        hold = folds == fold
        model = ProfileLP(residuals[:, ~hold], atoms[:, ~hold], n_atoms)
        for col, penalty in enumerate(CANDIDATES):
            a, b = model.solve(penalty)
            prediction = a[:, None] + np.take_along_axis(b, atoms[:, hold], axis=1)
            losses[:, col] += pinball(residuals[:, hold] - prediction).sum(axis=1)
    losses /= n
    chosen = np.argmax(losses <= losses.min(axis=1, keepdims=True) + CV_TOL, axis=1)
    a, b = np.empty(rows), np.empty((rows, n_atoms))
    for col, penalty in enumerate(CANDIDATES):
        selected = chosen == col
        if selected.any():
            model = ProfileLP(residuals[selected], atoms[selected], n_atoms)
            a[selected], b[selected] = model.solve(penalty)
    return a, b, np.asarray(CANDIDATES)[chosen], losses


def corrected_threshold(scores, atoms, source, a, b):
    # Eliminate the common a by translation before ranking, preserving b=0
    # exactly. q is the correction relative to the full f=source+a+b.
    offset = source[None, :] + b
    residual = scores - np.take_along_axis(offset, atoms, axis=1)
    q_centered = order90(residual)
    return offset + q_centered[:, None], q_centered - a


def penalty_label(penalty):
    return "common" if penalty == -1 else penalty / 1000.0


def highs_reference(residual, atom, n_atoms, penalty, lexicographic=False):
    """Independent general-form LP, including secondary and tertiary optima on request."""
    n = len(residual)
    # x = [a, b[K], u[n], v[n], z[K]]
    b = np.arange(1, 1 + n_atoms)
    u = 1 + n_atoms + np.arange(n)
    v = u + n
    z = 1 + n_atoms + 2*n + np.arange(n_atoms)
    dim = int(z[-1]) + 1
    eq = np.zeros((n, dim))
    eq[:, 0] = 1
    eq[np.arange(n), b[atom]] = 1
    eq[np.arange(n), u] = 1
    eq[np.arange(n), v] = -1
    ub = np.zeros((4*n_atoms, dim))
    g = np.arange(n_atoms)
    ub[g, b] = 1
    ub[g+n_atoms, b] = -1
    ub[g, z] = ub[g+n_atoms, z] = -1
    ub[g+2*n_atoms, 0] = ub[g+2*n_atoms, b] = 1
    ub[g+3*n_atoms, 0] = ub[g+3*n_atoms, b] = -1
    rhs = np.repeat((0.,1.), 2*n_atoms)
    bounds = [(-1,1)] + [(0,0) if penalty == -1 or not (atom == i).any() else (-2,2)
                          for i in range(n_atoms)] + [(0,None)]*(2*n + n_atoms)
    criterion = np.zeros(dim)
    criterion[u], criterion[v], criterion[z] = TAU/n, (1-TAU)/n, max(0,penalty)/1000.
    l1 = np.zeros(dim)
    l1[z] = 1
    smallest_a = np.zeros(dim)
    smallest_a[0] = 1
    y = np.asarray(residual)
    objectives = [criterion, l1, smallest_a] if lexicographic else [criterion]
    primary = None
    for objective in objectives:
        sol = linprog(objective, A_ub=ub, b_ub=rhs, A_eq=eq, b_eq=y, bounds=bounds,
                      method="highs-ds", options={"primal_feasibility_tolerance": 1e-9,
                                                  "dual_feasibility_tolerance": 1e-9})
        if not sol.success:
            raise ArithmeticError(f"HiGHS verification failed: {sol.message}")
        if primary is None:
            primary = sol.fun
        eq = np.vstack((eq, objective))
        y = np.append(y, sol.fun)
    return float(primary), float(sol.x[0]), sol.x[b]


def fit_budget(scores, atoms, source_by_atom):
    scores = np.asarray(scores, dtype=float)
    raw_atoms = np.asarray(atoms)
    source = np.asarray(source_by_atom, dtype=float)
    if (scores.ndim != 1 or raw_atoms.shape != scores.shape or source.ndim != 1
            or not len(source) or not np.issubdtype(raw_atoms.dtype, np.integer)
            or not np.all((raw_atoms >= 0) & (raw_atoms < len(source)))
            or not np.all((source >= 0) & (source <= 1))
            or not np.all((scores >= 0) & (scores <= 1))
            or len(scores) not in (32,64,128,256)):
        raise ValueError("Expected a locked budget, valid THR scores, source cutoffs, and dense atom IDs.")
    atom = raw_atoms.astype(int)
    half = len(scores) // 2
    counts = np.bincount(atom[:half], minlength=len(source))
    thresholds, diagnostics = {}, {}
    for name in METHODS:
        baseline = np.zeros_like(source) if name in ("local", "target_penalized") else source
        use_fit = name in ("penalized", "target_penalized", "unpenalized")
        start_cal = 0 if name in ("local", "uniform") else half
        residual = scores[:half] - baseline[atom[:half]]
        a, b = np.zeros(1), np.zeros((1,len(source)))
        selected = -1
        cv = {}
        status = {"status": "fixed"}
        if use_fit:
            if name == "unpenalized":
                selected = 0
                a, b = ProfileLP(residual[None,:], atom[None,:half], len(source)).solve(0)
            else:
                a, b, chosen, losses = select_fit(residual[None,:], atom[None,:half], len(source))
                selected = int(chosen[0])
                cv = {str(penalty_label(p)): float(x) for p,x in zip(CANDIDATES, losses[0])}
            minimum, _, _ = highs_reference(residual, atom[:half], len(source), selected)
            actual = pinball(residual-a[0]-b[0,atom[:half]]).mean() + max(0, selected)/1000*np.abs(b).sum()
            if abs(actual-minimum) > 2e-8:
                raise ArithmeticError(f"Structured LP/HiGHS objective discrepancy {actual-minimum}")
            status = {"solver": SOLVER, "status": "optimal", "primary": float(actual),
                      "highs_reference": minimum, "scipy": SCIPY_VERSION}
        boundary, q = corrected_threshold(scores[None,start_cal:], atom[None,start_cal:], baseline, a, b)
        n_cal = len(scores) - start_cal
        thresholds[name] = boundary[0]
        diagnostics[name] = {"a": float(a[0]), "b": b[0].tolist(),
                             "counts": (counts if use_fit else np.zeros_like(counts)).tolist(),
                             "lambda": penalty_label(selected) if use_fit else None, "cv": cv,
                             "n_fit": half if use_fit else 0, "n_cal": n_cal,
                             "m": n_cal, "k": rank90(n_cal), "q": float(q[0]),
                             "optimization": status}
    return thresholds, diagnostics


def method_selftest():
    """Synthetic mathematical checks; never reads image data."""
    tests = {}
    g = np.minimum(1., np.array([.16/.2,.16/.1]))
    assert np.allclose(g,[.8,1]) and np.isclose(g.mean(),.9)
    tests["overall_vs_group"] = g.tolist()
    two = np.array([[.8,1.],[1.,.8]])
    assert np.isclose(np.maximum(0,.9-two.min(axis=1)).mean(),.1)
    assert np.isclose(max(0,.9-two.mean(axis=0).min()),0.)
    tests["per_repeat_shortfall_then_mean"] = [.1,0.]
    assert [rank90(n) for n in (16,32,64,128,256)] == [16,30,59,117,232]
    assert np.isposinf(order90(np.zeros((1,8)))[0]) and order90(np.zeros((1,9)))[0] == 0
    assert (np.array([.5,.5]) <= order90(np.full((1,16),.5))[0]).all()
    tests["ranks_and_ties"] = True
    raw = np.array([[-.5,-.5,.5,.5]])
    ids = np.array([[0,0,1,1]])
    a,b = ProfileLP(raw,ids,3).solve(0)
    np.testing.assert_allclose(a,[-.5])
    np.testing.assert_allclose(b,[[0.,1.,0.]])
    tests["empty_atom_and_lexicographic_tie"] = True
    rng = np.random.default_rng(1113)
    largest = 0.
    comparisons = 0
    for n in (12,20,40,64):
        for tied in (False,True):
            residual = rng.uniform(-.7,.7,n)
            if tied:
                residual = np.round(residual,1)
            ids = rng.integers(0,4,n)
            lp = ProfileLP(residual[None,:],ids[None,:],5)
            for p in (0,*CANDIDATES):
                a,b = lp.solve(p)
                opt,ref_a,ref_b = highs_reference(residual,ids,5,p,lexicographic=True)
                value = pinball(residual-a[0]-b[0,ids]).mean()+max(0,p)/1000*np.abs(b).sum()
                error = max(abs(opt-value),abs(ref_a-a[0]),np.abs(ref_b-b[0]).max())
                largest = max(largest,error)
                assert error < 2e-7, (n,tied,p,error,ref_a,a,ref_b,b)
                comparisons += 1
    tests["general_lp_comparisons"] = comparisons
    tests["max_lp_disagreement"] = float(largest)
    scores = np.full(32,.5)
    ids = np.arange(32)%3
    t,d = fit_budget(scores,ids,np.full(4,.2))
    assert d["penalized"]["lambda"] == "common"
    assert np.array_equal(t["uniform"], t["local"])
    assert np.array_equal(t["penalized"], t["matched_uniform"])
    assert all(np.allclose(t[m],.5) for m in METHODS)
    tests["common_cv_tie_and_calibration_translation"] = True
    fixture = rng.uniform(0,1,64)
    atom = rng.integers(0,4,64)
    cut = np.array([.2,.25,.4,.65])
    th,logs = fit_budget(fixture,atom,cut)
    shifted = fixture.copy()
    shifted[32:] = 1.-shifted[32:]
    _,other = fit_budget(shifted,atom,cut)
    for name in ("unpenalized","penalized","target_penalized"):
        for key in ("lambda","cv","a","b","counts"):
            assert logs[name][key] == other[name][key]
        assert logs[name]["n_fit"] == logs[name]["n_cal"] == 32
        assert np.isfinite(th[name]).all()
    tests["final_calibration_held_out"] = True
    return tests


if __name__ == "__main__":
    print(json.dumps(method_selftest(),indent=2))
