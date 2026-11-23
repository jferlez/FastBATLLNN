"""
Test of lower bound verification (TLLHypercubeReach.verifyLB, searchBound) for TLLs with CONSTANT local linear
functions.

verifyLB enumerates the regions of the arrangement of the hyperplanes {l_i(x) = lb}. A constant function has no
such hyperplane; its row has a zero normal, which the normalization of the hyperplanes turned into
[inf, nan, ..., nan] ("c must not contain values inf, nan" / a NaN in an LP, depending on the solver). And when
the bound was exactly the value of a constant function (e.g. "max(x0 - x1, 0) >= 0"), the row was [0, ..., 0] and
no root region could be found. TLLs compiled from ReLU networks contain constant functions as a rule (the 0 of
a ReLU), so this affected most of them.

TLLHypercubeReach now keeps constant functions out of the arrangement and accounts for them in the selector
sets, for each bound. Checked here against a dense grid evaluation of each TLL on [-1,1]^2:

  * bounds below and above the minimum of the TLL;
  * bounds equal to the value of every constant function (equal counts as "not below": TLL >= lb is not strict);
  * a counterexample, when one is returned, is in the input set and has a value below the bound;
  * TLLs made of constants only, min terms that are a single constant, several outputs of which only some have
    constant functions, and TLLs without constant functions (unchanged code path);
  * searchBound finds the minimum;
  * random TLLs in which a third of the functions are constant.

Usage:  charmrun +p4 tests/constantFnsLB/test_constantFnsLB.py [numRandom]
"""
import charm4py
from charm4py import charm, Chare
import sys, itertools
import numpy as np
import TLLnet
import TLLHypercubeReach
charm.options.local_msg_buf_size = 10000

GRID = 401          # grid step 0.005
LBOPTS = {'hashStoreUseBits': True, 'prefilter': True, 'solver': 'glpk', 'verbose': 0}
failures = []

def check(name, cond, detail=''):
    print(f'{"PASS" if cond else "FAIL"}  {name}{("   " + detail) if detail and not cond else ""}', flush=True)
    if not cond:
        failures.append(name)

def makeTLL(outputs):
    # outputs: list of (kernel rows, biases, selector sets), all with the same number of functions
    N = len(outputs[0][0]); n = len(outputs[0][0][0]); M = max(len(o[2]) for o in outputs)
    tll = TLLnet.TLLnet(input_dim=n, output_dim=len(outputs), linear_fns=N, uo_regions=M)
    tll.setLocalLinearFns([[np.ascontiguousarray(np.array(k, dtype=np.float64)), np.ascontiguousarray(np.array(b, dtype=np.float64))] for k, b, _ in outputs])
    tll.setSelectorSets([[frozenset(s) for s in sets] for _, _, sets in outputs])
    return tll

def gridValues(kern, bias, sets):
    g = np.linspace(-1.0, 1.0, GRID)
    X = np.array(list(itertools.product(g, g)))
    V = X @ np.array(kern, dtype=np.float64).T + np.array(bias, dtype=np.float64)[None, :]
    return np.max(np.stack([np.min(V[:, sorted(s)], axis=1) for s in sets], axis=1), axis=1)

def evalTLL(kern, bias, sets, x):
    v = np.array(kern, dtype=np.float64) @ np.array(x, dtype=np.float64).flatten() + np.array(bias, dtype=np.float64)
    return float(max(min(v[sorted(s)]) for s in sets))

def runBounds(reach, name, out, fn, bounds):
    # bounds: list of (bound, expected) with expected True/False (TLL >= bound on the box), or None (too close to call)
    kern, bias, sets = fn
    for bound, expected in bounds:
        res = reach.verifyLB(float(bound), out=out, opts=dict(LBOPTS), ret=True).get()
        if expected is not None:
            check(f'{name} out {out}: TLL >= {bound:+.7g} is {expected}', bool(res) == expected, f'verifyLB returned {res}')
        if not res:
            x, val = reach.getCounterExamplePoint(ret=True).get()
            ok = x is not None and np.all(np.abs(np.array(x).flatten()) <= 1.0 + 1e-9) and evalTLL(kern, bias, sets, x) < bound + 1e-9
            check(f'{name} out {out}: counterexample for {bound:+.7g} is in the box and below the bound', ok, f'x = {None if x is None else np.array(x).flatten().tolist()}')

def boundsFor(fn, margin):
    kern, bias, sets = fn
    T = gridValues(kern, bias, sets)
    mn = float(T.min())
    consts = [float(bias[i]) for i in range(len(bias)) if not np.any(np.array(kern[i]) != 0)]
    bounds = [(mn - margin, True), (mn + margin, False)]
    for c in sorted(set(consts)):
        # a bound equal to a constant: decided by the grid unless it is too close to the minimum
        bounds.append((c, (True if c <= mn - margin else (False if c >= mn + margin else None))))
        bounds.append((c + 1e-3, (True if c + 1e-3 <= mn - margin else (False if c + 1e-3 >= mn + margin else None))))
    return mn, bounds

fixed = {
    # (control, no constant functions)  max(min(x0, x1), min(-x0, -x1))
    'control':   ([[1, 0], [0, 1], [-1, 0], [0, -1]], [0, 0, 0, 0], [{0, 1}, {2, 3}]),
    # max(min(x0, 0.5), min(x1, -x0))
    'const1':    ([[1, 0], [0, 0], [0, 1], [-1, 0]], [0, 0.5, 0, 0], [{0, 1}, {2, 3}]),
    # max(min(x0, 0.5), min(x1, 0.25))
    'constEach': ([[1, 0], [0, 0], [0, 1], [0, 0]], [0, 0.5, 0, 0.25], [{0, 1}, {2, 3}]),
    # max(x0 - x1, 0): a min term that is one constant, as produced by a ReLU
    'relu':      ([[1, -1], [0, 0]], [0, 0], [{0}, {1}]),
    # max(min(x0, 0.5), 0.2)
    'floor':     ([[1, 0], [0, 0], [0, 0]], [0, 0.5, 0.2], [{0, 1}, {2}]),
    # min(x0 + 2, 0.5) = 0.5
    'cap':       ([[1, 0], [0, 0]], [2, 0.5], [{0, 1}]),
    # only constants: max(0.3, -0.2)
    'allConst':  ([[0, 0], [0, 0]], [0.3, -0.2], [{0}, {1}]),
    # duplicate constants and a constant shared by two min terms
    'shared':    ([[1, 1], [0, 0], [0, 0], [-1, 1]], [0, 0.1, 0.1, 0], [{0, 1}, {3, 2}, {1, 2}]),
}
# exact answers at bounds that EQUAL a constant (the grid contains the minimizers of these functions)
exact = {
    'relu':  [(0.0, True), (1e-6, False)],
    'floor': [(0.2, True), (0.2 + 1e-6, False), (0.5, False)],
    'cap':   [(0.5, True), (0.5 + 1e-6, False), (0.4, True)],
    'allConst': [(0.3, True), (0.3 + 1e-6, False), (-0.2, True)],
    'shared': [(0.1, True), (0.1 + 1e-6, False)],
}

def main(args):
    numRandom = int(args[1]) if len(args) > 1 else 12
    A = np.vstack([np.eye(2), -np.eye(2)]); b = -np.ones((4,))
    pes = {'poset': [(0, charm.numPes(), 1)], 'hash': [(0, charm.numPes(), 1)]}
    reach = Chare(TLLHypercubeReach.TLLHypercubeReach, args=[pes])
    charm.awaitCreation(reach)

    for name, fn in fixed.items():
        reach.initialize(makeTLL([fn]), [A, b], 100, False, awaitable=True).get()
        mn, bounds = boundsFor(fn, 0.05)
        runBounds(reach, name, 0, fn, bounds + exact.get(name, []))
        found = reach.searchBound(mn - 0.7, out=0, lb=True, tol=1e-3, opts=dict(LBOPTS), ret=True).get()
        check(f'{name}: searchBound finds the minimum {mn:+.4f}', abs(found - mn) <= 0.03, f'found {found}')

    # Two outputs, only one of which has constant functions (and the other way round)
    twoA = ([[1, -1], [0, 0], [0, 1]], [0, 0, 0.3], [{0}, {1, 2}])        # max(x0 - x1, min(0, x1 + 0.3))
    twoB = ([[1, 0], [0, 1], [-1, -1]], [0, 0, 0.1], [{0, 1}, {2}])       # max(min(x0, x1), -x0 - x1 + 0.1)
    for label, outs in (('two outputs (constants in output 0)', [twoA, twoB]), ('two outputs (constants in output 1)', [twoB, twoA])):
        reach.initialize(makeTLL(outs), [A, b], 100, False, awaitable=True).get()
        # (alternate between the outputs, so that each call follows one for the other output)
        allBounds = [boundsFor(fn, 0.05)[1] for fn in outs]
        for k in range(max(len(bd) for bd in allBounds)):
            for out, fn in enumerate(outs):
                if k < len(allBounds[out]):
                    runBounds(reach, label, out, fn, [allBounds[out][k]])

    # Random TLLs: a third of the functions constant
    rng = np.random.default_rng(0)
    for trial in range(numRandom):
        N, M = int(rng.integers(4, 9)), int(rng.integers(2, 5))
        kern = rng.normal(size=(N, 2)); bias = rng.normal(scale=0.5, size=(N,))
        const = rng.choice(N, size=max(1, N // 3), replace=False)
        kern[const, :] = 0.0
        sets = [set(int(i) for i in rng.choice(N, size=int(rng.integers(1, 4)), replace=False)) for _ in range(M)]
        fn = (kern.tolist(), bias.tolist(), sets)
        reach.initialize(makeTLL([fn]), [A, b], 100, False, awaitable=True).get()
        # the grid minimum is within  (Lipschitz constant) * (grid step) / sqrt(2)  of the true one
        margin = 0.01 + float(np.max(np.linalg.norm(kern, axis=1))) * (2.0 / (GRID - 1))
        runBounds(reach, f'random {trial} (N={N}, {len(const)} constant, M={M})', 0, fn, boundsFor(fn, margin)[1])

    print(f'\n{"ALL TESTS PASSED" if len(failures) == 0 else str(len(failures)) + " TEST(S) FAILED"}', flush=True)
    charm.exit(0 if len(failures) == 0 else 1)

charm.start(main, modules=['posetFastCharm', 'DistributedHash', 'TLLHypercubeReach'])
