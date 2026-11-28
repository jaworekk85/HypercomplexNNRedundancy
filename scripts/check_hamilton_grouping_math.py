"""Finite checks supporting (not replacing) the proofs in the mathematical note."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from src.compression.component_reassembly import hamilton_basis

ROOT = Path(__file__).resolve().parents[1]


def basis(inputs=1):
    b = hamilton_basis().numpy()
    return np.stack([np.concatenate([b[c] if j == k else np.zeros((4, 4))
                                    for j in range(inputs)], axis=1)
                     for k in range(inputs) for c in range(4)])


def belongs(a, b):
    coefficients = np.einsum('...ij,cij->...c', a, b)/4
    return np.allclose(a, np.einsum('...c,cij->...ij', coefficients, b), atol=1e-12, rtol=0)


def main():
    b = basis()
    counts = {'unsigned_input': 0, 'signed_input': 0, 'unsigned_joint': 0}
    for perm in itertools.permutations(range(4)):
        p = np.eye(4)[list(perm)]
        counts['unsigned_input'] += int(belongs(b @ p, b))
        counts['unsigned_joint'] += int(belongs(p @ b @ p.T, b))
        for signs in itertools.product((-1, 1), repeat=4):
            counts['signed_input'] += int(belongs(b @ (np.diag(signs) @ p), b))
    assert counts == {'unsigned_input': 1, 'signed_input': 8, 'unsigned_joint': 12}
    # Unit-major layout here; conjugate by a fixed reindexing for component-blocked.
    b2 = basis(2)
    preserving = []
    for perm in itertools.permutations(range(8)):
        # Every basis matrix is a signed permutation restricted to one input unit.
        # Entrywise exact membership is faster than floating matrix multiplication.
        if belongs(b2[:, :, list(perm)], b2):
            preserving.append(list(perm))
    assert len(preserving) == 2
    rng = np.random.default_rng(20261128)
    checked = []
    for _ in range(100):
        x = rng.normal(size=(5, 40))
        w, wh = rng.normal(size=(2, 7, 5))
        d = rng.normal(size=7)
        bias = rng.normal(size=(7, 1))
        downstream = rng.normal(size=(3, 7))
        delta = np.maximum(0, d[:, None]*(wh@x)+bias)-np.maximum(0, d[:, None]*(w@x)+bias)
        actual = np.linalg.norm(downstream@delta, 'fro')/np.sqrt(x.shape[1])
        moment = x@x.T/x.shape[1]
        dw = d[:, None]*(wh-w)
        bound = np.linalg.norm(downstream, 2)*np.sqrt(np.trace(dw@moment@dw.T))
        assert actual <= bound+1e-10
        checked.append(float(actual/bound))
    # Improving feature distance need not improve refitted output reconstruction.
    h, y = np.array([1., 0.]), np.array([1., 0.])
    examples = []
    for z in (np.array([2., 0.]), np.array([1., .1])):
        fitted = z*(z@y)/(z@z)
        examples.append({'feature_sse': float(np.sum((z-h)**2)),
                         'refitted_output_sse': float(np.sum((fitted-y)**2))})
    assert examples[1]['feature_sse'] < examples[0]['feature_sse']
    assert examples[1]['refitted_output_sse'] > examples[0]['refitted_output_sse']
    # A signed Hamilton symmetry fails split-ReLU equivariance in general.
    q = b[1]
    x = np.array([1., -2., 3., -4.])
    assert not np.array_equal(np.maximum(q@x, 0), q@np.maximum(x, 0))
    paths = ['scripts/check_hamilton_grouping_math.py',
             'src/compression/component_reassembly.py', 'src/models/quaternion_conv_torch.py']
    result = {'status': 'passed', 'seed': 20261128, 'counts': counts,
              'unsigned_input_permutations_two_units': len(preserving),
              'two_unit_preserving_permutations_unit_major': preserving,
              'empirical_bound_checks': 100, 'maximum_actual_over_bound': max(checked),
              'nonmonotonic_refit_counterexample': examples,
              'numpy': np.__version__, 'torch': torch.__version__,
              'source_hashes': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
              'scientific_training': False, 'test_evaluated': False,
              'finite_enumeration_is_not_general_proof': True}
    out = ROOT/'results/hamilton_grouping_math'
    out.mkdir(parents=True, exist_ok=True)
    (out/'checks.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
