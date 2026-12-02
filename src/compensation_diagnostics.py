"""Post-hoc diagnostics around immutable compensation/repair implementations."""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src import go_no_go_compensation as compensation
from src.compression import multilayer as old
from src.compression.component_reassembly import project_hamilton_kernel
from src.models.quaternion_conv_torch import QuaternionConv2d, hamilton_kernel
from src.cnn_training import prepare_batch


def logits_metrics(logits, labels):
    logits = torch.as_tensor(logits).double()
    labels = torch.as_tensor(labels).long().to(logits.device)
    correct = int((logits.argmax(1) == labels).sum())
    return {'accuracy': correct / len(labels), 'ce': float(F.cross_entropy(logits, labels)),
            'correct': correct, 'n': len(labels)}


def gram_condition(gram, penalty):
    eigen = np.linalg.eigvalsh((gram + gram.T) / 2)
    lower, upper = float(eigen[0] + penalty), float(eigen[-1] + penalty)
    if lower <= 0 or not np.isfinite(upper):
        raise AssertionError('Non-positive/nonfinite regularized Gram')
    return {'gram_eigen_min': float(eigen[0]), 'gram_eigen_max': float(eigen[-1]),
            'ridge_gram_condition': upper / lower, 'ridge_eigen_min': lower,
            'ridge_eigen_max': upper, 'gram_dimension': len(gram)}


def fit_direct(parent, masks, bank, tensors, mean, std, alpha, center='grail',
               grail_alpha=.001, batch=100, conditioning=False):
    """Fix GRAIL alpha; vary only local ridge. Never change a registered source."""
    if center not in ('grail', 'zero'):
        raise ValueError(center)
    grail_original, solve_original = compensation.grail_model, compensation.solve_centered
    records = []

    def fixed_grail(parent, masks, bank, projected=False, alpha=.001):
        return grail_original(parent, masks, bank, projected, grail_alpha)

    def solve(g, b, yy, prior, alpha):
        reference = prior if center == 'grail' else np.zeros_like(prior)
        values, audit = solve_original(g, b, yy, reference, alpha)
        record = {**audit, 'alpha': alpha, 'ridge_center': center,
                  'solver': 'numpy.linalg.solve_float64', 'iterative': False}
        if conditioning:
            record.update(gram_condition(g, audit['lambda']))
        records.append(record)
        return values, record

    with patch.object(compensation, 'grail_model', fixed_grail), \
            patch.object(compensation, 'solve_centered', solve):
        model, audit = compensation.direct_model(parent, masks, bank, tensors, mean, std, alpha, batch)
    audit.update(grail_alpha=grail_alpha, ridge_center=center, local_solver='closed_form_linear_system')
    return model, audit


@torch.no_grad()
def project_consumers(model):
    records = []
    for i, site in enumerate(old.sites(model)):
        layer = old.consumer(model, site)
        if not isinstance(layer, QuaternionConv2d):
            continue
        before = layer.kernel.detach().double().clone()
        expanded = hamilton_kernel(before)
        after = project_hamilton_kernel(expanded)
        coefficient_error = float((before - after).abs().max())
        weight_error = float((expanded - hamilton_kernel(after)).abs().max())
        if max(coefficient_error, weight_error) > 1e-12:
            raise AssertionError('Hamilton projection is not an identity on Hamilton weights')
        layer.kernel.copy_(after.to(layer.kernel))
        records.append({'site_index': i, 'site': str(site), 'coefficient_max_change': coefficient_error,
                        'expanded_weight_max_change': weight_error})
    return records


def real_weight(layer):
    return hamilton_kernel(layer.kernel).detach().double() if isinstance(layer, QuaternionConv2d) \
        else layer.weight.detach().double()


def weight_stats(model, parent, masks):
    records = []
    for i, site in enumerate(old.sites(parent)):
        source = old.consumer(parent, site)
        weight = real_weight(source)
        incoming = compensation.channels(parent, masks, i)
        outgoing = compensation.channels(parent, masks, i + 1) if i + 1 < len(masks) \
            else list(range(source.out_features))
        restricted = weight[outgoing][:, incoming]
        fitted = real_weight(old.consumer(model, site))
        record = {'site_index': i, 'site': str(site), 'fitted_shape': str(tuple(fitted.shape)),
                  'parent_shape': str(tuple(weight.shape))}
        for name, value in [('fitted', fitted), ('parent_full', weight), ('parent_retained', restricted)]:
            record[name + '_frobenius'] = float(torch.linalg.vector_norm(value))
            record[name + '_max_abs'] = float(value.abs().max())
        records.append(record)
    return records


@torch.no_grad()
def validation_modes(model, images, labels, mean, std, seed, batch=128,
                     bn_train=False, augmentation=False):
    probe = deepcopy(model).eval()
    if bn_train:
        for layer in probe.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.train()
    generator = torch.Generator(device=mean.device).manual_seed(seed + 90000)
    logits = []
    for start in range(0, len(images), batch):
        x = prepare_batch(images[start:start + batch], mean, std, augmentation, generator)
        logits.append(probe(x).detach().cpu())
    values = torch.cat(logits)
    return logits_metrics(values, labels.cpu())


@contextmanager
def record_first_epoch_losses(model, batches, interval=10):
    """Passive recorder: no additional forwards, RNG draws, gradients or updates."""
    original = F.cross_entropy
    rows, state = [], {'calls': 0}

    def observed(*args, **kwargs):
        loss = original(*args, **kwargs)
        if model.training and torch.is_grad_enabled():
            state['calls'] += 1
            n = state['calls']
            if n <= batches and n % interval == 0:
                rows.append({'iteration': n, 'loss': float(loss.detach())})
        return loss

    with patch('torch.nn.functional.cross_entropy', observed):
        yield rows
