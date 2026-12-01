"""
Test of TLLHypercubeReach with a TLLnetMulti whose outputs have DIFFERENT numbers of local linear functions and
of selector sets (a TLL with several outputs is a list of single-output TLLnet objects; until that, all outputs
had to have the same N and M).

For random TLLs with three outputs of different sizes (some with constant local linear functions) on [-1,1]^2,
checked against a dense grid evaluation of every output:

  * verifyLB below and above the minimum of each output, and verifyUB above and below its maximum (verifyUB
    returns True when the bound is reached somewhere), alternating between the outputs;
  * a counterexample of verifyLB is in the box and has a value below the bound; the point returned with a
    reached upper bound is in the box and has a value that reaches it;
  * computeReach returns the minimum and the maximum of every output;
  * every output gives the same answers when it is verified on its own, as the TLLnet multi[k];
  * LTITLLReach.initialize accepts a TLLnetMulti as the controller (the assertion that it is a TLL).

Usage:  charmrun +p4 tests/multiOutput/test_multiOutput.py [numRandom]
"""
import charm4py
from charm4py import charm, Chare
import sys, itertools
import numpy as np
import TLLnet
import TLLHypercubeReach
import LTITLLReach
charm.options.local_msg_buf_size = 10000

GRID = 401          # grid step 0.005
LBOPTS = {'hashStoreUseBits': True, 'prefilter': True, 'solver': 'glpk', 'verbose': 0}
failures = []

def check(name, cond, detail=''):
    print(f'{"PASS" if cond else "FAIL"}  {name}{("   " + detail) if detail and not cond else ""}', flush=True)
    if not cond:
        failures.append(name)

def gridValues(kern, bias, sets):
    g = np.linspace(-1.0, 1.0, GRID)
    X = np.array(list(itertools.product(g, g)))
    V = X @ kern.T + bias[None, :]
    return np.max(np.stack([np.min(V[:, sorted(s)], axis=1) for s in sets], axis=1), axis=1)

def evalTLL(kern, bias, sets, x):
    v = kern @ np.array(x, dtype=np.float64).flatten() + bias
    return float(max(min(v[sorted(s)]) for s in sets))

def inBox(x):
    return x is not None and bool(np.all(np.abs(np.array(x).flatten()) <= 1.0 + 1e-9))

def answers(reach, out, fn, mn, mx, margin, label):
    # the four verification calls for one output, with the checks of the points that come back; returns the answers
    kern, bias, sets = fn
    res = []
    for bound, expected in ((mn - margin, True), (mn + margin, False)):
        r = reach.verifyLB(float(bound), out=out, opts=dict(LBOPTS), ret=True).get(); res.append(bool(r))
        check(f'{label} out {out}: TLL >= {bound:+.5f} is {expected}', bool(r) == expected, f'verifyLB returned {r}')
        if not r:
            x, val = reach.getCounterExamplePoint(ret=True).get()
            check(f'{label} out {out}: the counterexample is in the box and below the bound', inBox(x) and evalTLL(kern, bias, sets, x) < bound + 1e-9, f'x = {x}')
    for bound, expected in ((mx + margin, False), (mx - margin, True)):
        r = reach.verifyUB(float(bound), out=out, ret=True).get(); res.append(bool(r))
        check(f'{label} out {out}: bound {bound:+.5f} is reached: {expected}', bool(r) == expected, f'verifyUB returned {r}')
        if r:
            x, val = reach.getCounterExamplePoint(ret=True).get()
            check(f'{label} out {out}: the point returned reaches the bound', inBox(x) and evalTLL(kern, bias, sets, x) >= bound - 1e-7, f'x = {x}')
    return res

def main(args):
    numRandom = int(args[1]) if len(args) > 1 else 4
    A = np.vstack([np.eye(2), -np.eye(2)]); b = -np.ones((4,))
    pes = {'poset': [(0, charm.numPes(), 1)], 'hash': [(0, charm.numPes(), 1)]}
    reach = Chare(TLLHypercubeReach.TLLHypercubeReach, args=[pes])
    charm.awaitCreation(reach)

    rng = np.random.default_rng(0)
    for trial in range(numRandom):
        sizes = [(3, 2), (7, 4), (2, 1)] if trial == 0 else [(int(rng.integers(2, 9)), int(rng.integers(1, 5))) for _ in range(3)]
        if trial > 0 and len(set(sizes)) == 1: sizes[0] = (sizes[0][0] + 1, sizes[0][1])
        fns = []
        for k, (N, M) in enumerate(sizes):
            kern = rng.normal(size=(N, 2)); bias = rng.normal(scale=0.5, size=(N,))
            if k == 1: kern[rng.choice(N, size=max(1, N // 3), replace=False), :] = 0.0       # constant functions in one output
            fns.append((kern, bias, [frozenset(int(i) for i in rng.choice(N, size=int(rng.integers(1, min(N, 3) + 1)), replace=False)) for _ in range(M)]))
        multi = TLLnet.TLLnetMulti(input_dim=2, output_dim=3, linear_fns=[s[0] for s in sizes], uo_regions=[s[1] for s in sizes])
        multi.setLocalLinearFns([[np.ascontiguousarray(k), np.ascontiguousarray(bi)] for k, bi, _ in fns])
        multi.setSelectorSets([sets for _, _, sets in fns])
        label = f'TLL {trial} (N = {multi.NPerOutput}, M = {multi.MPerOutput})'
        grids = [gridValues(*fn) for fn in fns]
        mins = [float(g.min()) for g in grids]; maxs = [float(g.max()) for g in grids]
        # the grid extremes are within  (Lipschitz constant) * (grid step) / sqrt(2)  of the true ones
        margins = [0.01 + float(np.max(np.linalg.norm(fn[0], axis=1))) * (2.0 / (GRID - 1)) for fn in fns]

        reach.initialize(multi, [A, b], 100, False, awaitable=True).get()
        # (the outputs in turn, twice, so that each call follows calls for the other outputs)
        multiAnswers = {}
        for rnd in range(2):
            for out in (2, 0, 1):
                multiAnswers[out] = answers(reach, out, fns[out], mins[out], maxs[out], margins[out], label + (' again' if rnd else ''))
        box = reach.computeReach(lbSeed=-1, ubSeed=1, tol=1e-3, opts=dict(LBOPTS), ret=True).get()
        ok = box.shape == (3, 2) and all(mins[k] - margins[k] <= box[k, 0] <= mins[k] + 1e-2 and maxs[k] - 1e-2 <= box[k, 1] <= maxs[k] + margins[k] for k in range(3))
        check(f'{label}: computeReach returns the minimum and the maximum of every output', ok, f'{box.tolist()} vs {list(zip(mins, maxs))}')

        # every output on its own, as a single-output TLLnet
        same = True
        for out in range(3):
            reach.initialize(multi[out], [A, b], 100, False, awaitable=True).get()
            r = []
            for bound in (mins[out] - margins[out], mins[out] + margins[out]):
                r.append(bool(reach.verifyLB(float(bound), out=0, opts=dict(LBOPTS), ret=True).get()))
            for bound in (maxs[out] + margins[out], maxs[out] - margins[out]):
                r.append(bool(reach.verifyUB(float(bound), out=0, ret=True).get()))
            same = same and r == multiAnswers[out]
        check(f'{label}: each output verified on its own (as the TLLnet multi[k]) gives the same answers', same)

    # LTITLLReach takes a TLLnetMulti as the controller (2 states, 3 controller outputs)
    lti = LTITLLReach.LTITLLReach.__new__(LTITLLReach.LTITLLReach)
    lti.tllReach = [None] * 5
    try:
        lti.initialize(tllController=multi, A=np.eye(2), B=np.ones((2, 3)), polytope={'A': A, 'b': b, 'polyDefinition': 'Ax >= b'})
        check('LTITLLReach.initialize accepts a TLLnetMulti controller', lti.initialized and lti.m == 3 and lti.n == 2)
    except Exception as e:
        check('LTITLLReach.initialize accepts a TLLnetMulti controller', False, f'{type(e).__name__}: {e}')
    try:
        lti.initialize(tllController='not a TLL', A=np.eye(2), B=np.ones((2, 3)), polytope={'A': A, 'b': b, 'polyDefinition': 'Ax >= b'})
        check('LTITLLReach.initialize refuses something that is not a TLL', False)
    except AssertionError:
        check('LTITLLReach.initialize refuses something that is not a TLL', True)

    print(f'\n{"ALL TESTS PASSED" if len(failures) == 0 else str(len(failures)) + " TEST(S) FAILED"}', flush=True)
    charm.exit(0 if len(failures) == 0 else 1)

charm.start(main, modules=['posetFastCharm', 'DistributedHash', 'TLLHypercubeReach', 'LTITLLReach'])
