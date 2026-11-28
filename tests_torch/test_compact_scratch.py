from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from src.compact_scratch import fresh_model, trajectory
from src.compression.eurosat_grouping import make_compact
from scripts.resnet_component_reassembly_pilot import make_model
from tests_torch.test_grouping_repair_curve import tiny_fixture

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('dataset', ['cifar10', 'eurosat'])
def test_exact_architecture_and_initialization_does_not_load_teacher(dataset):
    torch.set_num_threads(2)
    config = json.loads((ROOT/'configs/compact_scratch_study.json').read_text())
    baseline = json.loads((ROOT/config['baselines'][dataset]).read_text())
    hidden = config['hidden_widths'][dataset]
    fresh = fresh_model(dataset, baseline, hidden).eval()
    inherited_shape = make_model(baseline, hidden) if dataset == 'cifar10' else make_compact(baseline, hidden)
    assert sum(p.numel() for p in fresh.parameters()) == config['expected_parameters'][dataset]
    assert {n: list(v.shape) for n, v in fresh.state_dict().items()} == {
        n: list(v.shape) for n, v in inherited_shape.state_dict().items()}
    inherited_shape.load_state_dict(fresh.state_dict()); inherited_shape.eval()
    x = torch.randn(2, 3 if dataset == 'cifar10' else 4, 32, 32)
    with torch.no_grad(): torch.testing.assert_close(fresh(x), inherited_shape(x), rtol=0, atol=0)


def fixture(optimizer):
    model, reload_model, tensors, labels, mean, std, recipe = tiny_fixture()
    recipe.update(optimizer=optimizer, order_seed_offset=40, augment_seed_offset=50)
    if optimizer == 'SGD':
        recipe.update(momentum=.9, warmup_epochs=1, warmup_start_lr=.0005,
                      milestones=[2], gamma=.1)
    return model, reload_model, tensors, labels, mean, std, recipe


@pytest.mark.parametrize('optimizer', ['SGD', 'AdamW'])
def test_interruption_resume_and_completed_replay(tmp_path, optimizer):
    model, reload_model, tensors, labels, mean, std, config = fixture(optimizer)
    initial = deepcopy(model)
    full = trajectory(model, reload_model, tensors, labels, mean, std, config, 31,
                      tmp_path/'full', [0,1,2])
    def interrupt(count):
        if count == 3: raise RuntimeError('technical partial epoch')
    with pytest.raises(RuntimeError, match='technical partial epoch'):
        trajectory(deepcopy(initial), reload_model, tensors, labels, mean, std, config,
                   31, tmp_path/'resume', [0,1,2], after_batch=interrupt)
    resumed = trajectory(deepcopy(initial), reload_model, tensors, labels, mean, std,
                         config, 31, tmp_path/'resume', [0,1,2])
    assert full['optimizer_counts'] == resumed['optimizer_counts'] == {'attempted': 4, 'successful': 4}
    for name in ['epoch_002', 'selected_validation_ce']:
        a = torch.load(tmp_path/'full'/name/'model.pt', weights_only=True)['model']
        b = torch.load(tmp_path/'resume'/name/'model.pt', weights_only=True)['model']
        assert all(torch.equal(v, b[n]) for n, v in a.items())
    for a,b in zip(full['history'], resumed['history']):
        assert {k:v for k,v in a.items() if k!='epoch_seconds_including_evaluation'} == {
            k:v for k,v in b.items() if k!='epoch_seconds_including_evaluation'}
    assert trajectory(deepcopy(initial), reload_model, tensors, labels, mean, std,
                      config, 31, tmp_path/'resume', [0,1,2]) == resumed
    with pytest.raises(ValueError, match='recipe changed'):
        trajectory(deepcopy(initial), reload_model, tensors, labels, mean, std,
                   {**config, 'learning_rate': .2}, 31, tmp_path/'resume', [0,1,2])


@pytest.mark.parametrize('optimizer', ['SGD', 'AdamW'])
def test_completed_epoch_snapshot_recovery(tmp_path, optimizer):
    model, reload_model, tensors, labels, mean, std, config = fixture(optimizer)
    initial = deepcopy(model)
    def interrupt(row, counts):
        if row['epoch'] == 1: raise RuntimeError('callback interruption')
    with pytest.raises(RuntimeError, match='callback interruption'):
        trajectory(model, reload_model, tensors, labels, mean, std, config, 31,
                   tmp_path, [0,1,2], progress=interrupt)
    (tmp_path/'epoch_001/result.json').unlink()
    result = trajectory(initial, reload_model, tensors, labels, mean, std, config,
                        31, tmp_path, [0,1,2])
    assert result['snapshots'][1]['epoch'] == 1
    with (tmp_path/'epoch_001/model.pt').open('ab') as handle: handle.write(b'corrupted')
    with pytest.raises(ValueError, match='artifact changed'):
        trajectory(initial, reload_model, tensors, labels, mean, std, config,
                   31, tmp_path, [0,1,2])
