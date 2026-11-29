from copy import deepcopy

import pytest
import torch

from src.compression.component_reassembly import packing_indices
from src.compression.grouping_severity import (assignments, contrasts, fit_block,
                                              retained_units, ridge_penalty, skeleton)
from src.models.cifar_resnet import BasicBlock
from scripts.resnet_component_reassembly_pilot import read, ROOT


@pytest.fixture
def packs():
    torch.set_num_threads(2)
    torch.manual_seed(77)
    source = BasicBlock('quaternion', 2, 8).eval()
    result = {}
    for name in ('fit', 'check_calibration'):
        x = torch.randn(5, 8, 5, 5)
        with torch.no_grad():
            h = torch.relu(source.bn1(source.conv1(x)))
            y = source.conv2(h)
        result[name] = dict(inputs=x, features=h, targets=y)
    return source, result


def test_masks_nested_ties_stable_and_all_scalar_sets_match(packs):
    _, p = packs
    features = p['fit']['features']
    mild = assignments(features, .75, 2026, 0, 210000)
    strong = assignments(features, .25, 2026, 0, 210000)
    assert set(strong['kept_units']) <= set(mild['kept_units'])
    assert strong['fit_energy_ranking'] == mild['fit_energy_ranking']
    assert retained_units(torch.ones_like(features), .25)[0] == [0, 1]
    for a in (mild, strong):
        reference = sorted(packing_indices(a['groups']['original'], 8))
        for case, qs in a['groups'].items():
            assert sorted(packing_indices(qs, 8)) == reference
            if case == 'role_100_0':
                assert all(s//8 == r for q in qs for r, s in enumerate(q))
            if case != 'original':
                assert all(len({s % 8 for s in q}) > 1 for q in qs)
        assert a == assignments(features, len(a['kept_units'])/8, 2026, 0, 210000)


@pytest.mark.parametrize('fraction', [0, 1, .125, .3])
def test_invalid_fractions_rejected(packs, fraction):
    _, p = packs
    with pytest.raises(ValueError):
        retained_units(p['fit']['features'], fraction)


def test_nonfinite_fit_ranking_rejected(packs):
    _, p = packs
    features = p['fit']['features'].clone()
    features[0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='Nonfinite'):
        retained_units(features, .25)


@pytest.mark.parametrize('fraction,expected', [(.75, 233434), (.25, 157114)])
def test_actual_counts_fixed_sites_and_residual_outputs(fraction, expected):
    baseline = read(ROOT/'configs/resnet20_baselines.json')
    model = skeleton(baseline, [0, 7, 8], fraction)
    parent = skeleton(baseline, [0, 7, 8], .5)
    assert sum(p.numel() for p in model.parameters()) == expected
    assert [b.outputs for b in model.blocks] == [b.outputs for b in parent.blocks]
    for i, b in enumerate(model.blocks):
        if i not in (0, 7, 8):
            assert b.conv1.out_channels == b.outputs
    with torch.no_grad():
        assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_original_producer_exact_check_labels_do_not_fit_weights(packs):
    source, p = packs
    a = assignments(p['fit']['features'], .25, 2026, 0, 210000)
    penalty = ridge_penalty(source, p['fit'], a['kept_units'], .001)
    compiled, report = fit_block(source, p, a['groups']['original'], penalty, 'cpu', 2)
    assert report['fit']['producer_feature_mse']['fit'] < 1e-12
    changed = deepcopy(p)
    changed['check_calibration']['targets'] += 7
    other, new_report = fit_block(source, changed, a['groups']['original'], penalty, 'cpu', 2)
    for k, v in compiled.state_dict().items():
        torch.testing.assert_close(v, other.state_dict()[k], rtol=0, atol=0)
    assert report['fit']['check_mse'] != new_report['fit']['check_mse']


def test_severity_contrast_signs_and_incomplete_pairs():
    rows = []
    for level, original, role, free in [('mild', .9, .89, .88), ('strong', .8, .76, .75)]:
        for case, acc in [('original', original), ('role_100_0', role), ('free_100_0', free)]:
            rows.append({'level': level, 'seed': 2026, 'case': case,
                         'snapshots': [{'epoch': e, 'metrics': {'validation':
                             {'accuracy': acc, 'cross_entropy': 1-acc}}} for e in (0, 30)]})
    gaps, interactions = contrasts(rows)
    assert len(gaps) == 4 and len(interactions) == 2
    assert all(r['accuracy_gap_interaction_pp'] == pytest.approx(3.) for r in interactions)
    assert all(r['ce_gap_interaction'] == pytest.approx(.03) for r in interactions)
    assert contrasts(rows[:3])[1] == []
