from copy import deepcopy

import numpy as np
import pytest
import torch

from src.compensation_diagnostics import (fit_direct, gram_condition, logits_metrics,
    project_consumers, record_first_epoch_losses, validation_modes)
from src.go_no_go_compensation import parent_bank, direct_model
from src.go_no_go_training import repair
from src.cnn_training import prepare_batch
from tests_torch.test_go_no_go import fixture
from tests_torch.test_go_no_go_followup import training_fixture


def test_hamilton_projection_identity_in_real_network():
    model, tensors, mean, std = fixture()
    before = deepcopy(model.state_dict())
    with torch.no_grad():
        x = prepare_batch(tensors['fit'], mean, std)
        expected = model(x)
        audit = project_consumers(model)
        actual = model(x)
    assert len(audit) == 5
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert torch.equal(expected, actual)


def test_metrics_and_condition_against_explicit_reference():
    x = torch.tensor([[3., 1.], [1., 2.]])
    assert logits_metrics(x, torch.tensor([0, 1]))['accuracy'] == 1
    g = np.array([[2., .5], [.5, 1.]])
    actual = gram_condition(g, .2)
    assert actual['ridge_gram_condition'] == pytest.approx(np.linalg.cond(g + .2*np.eye(2)))


def test_fixed_grail_and_zero_center_match_equations():
    parent, tensors, mean, std = fixture()
    bank = parent_bank(parent, tensors, mean, std, splits=('fit',))
    masks = [[0]]*6
    expected, _ = direct_model(parent, masks, bank, tensors, mean, std)
    actual, _ = fit_direct(parent, masks, bank, tensors, mean, std, .001, conditioning=True)
    assert all(torch.equal(v, actual.state_dict()[k]) for k, v in expected.state_dict().items())
    from unittest.mock import patch
    import src.go_no_go_compensation as comp
    original = comp.solve_centered
    checked = []
    def check(g, b, yy, prior, alpha):
        assert not np.any(prior)
        values, audit = original(g, b, yy, prior, alpha)
        np.testing.assert_allclose(values, np.linalg.solve(g + audit['lambda']*np.eye(len(g)), b), rtol=1e-10, atol=1e-10)
        checked.append(True)
        return values, audit
    with patch.object(comp, 'solve_centered', check):
        fit_direct(parent, masks, bank, tensors, mean, std, .1, center='zero')
    assert len(checked) == 6


def test_loss_recorder_leaves_training_identical(tmp_path):
    model, tensors, labels, mean, std, recipe = training_fixture()
    expected, *_ = repair(deepcopy(model), tensors, labels, mean, std, recipe, 2026, tmp_path/'reference.pt')
    observed = deepcopy(model)
    with record_first_epoch_losses(observed, batches=3, interval=1) as rows:
        actual, *_ = repair(observed, tensors, labels, mean, std, recipe, 2026, tmp_path/'observed.pt')
    assert len(rows) == 3
    assert all(torch.equal(v, actual.state_dict()[k]) for k, v in expected.state_dict().items())


def test_bn_diagnostic_does_not_mutate_source():
    model, tensors, mean, std = fixture()
    before = deepcopy(model.state_dict())
    labels = torch.arange(len(tensors['fit'])) % 10
    result = validation_modes(model, tensors['fit'], labels, mean, std, 2026, batch=4, bn_train=True, augmentation=True)
    assert np.isfinite(result['ce'])
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
