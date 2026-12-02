"""Fixed-mask residual compensation using existing Hamilton and ridge solvers."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.cnn_training import prepare_batch
from src.compression.component_reassembly import project_hamilton_kernel
from src.compression.direct_consumer import q_normal_equations, theta, kernel_of, solve_centered
from src.compression.quaternion_channels import component_indices
from src.compression.resnet_core import compact
from src.go_no_go_compensation import grail_map
from src.models.quaternion_conv_torch import QuaternionConv2d, hamilton_kernel


def masks_for_parent(parent, fraction=.5):
    masks = []
    for block in parent.blocks:
        width = block.conv1.out_channels
        scores = block.bn1.weight.detach().cpu().double().abs().reshape(4, width).sum(0)
        count = width - round(width * fraction)
        masks.append(sorted(sorted(range(width), key=lambda u: (-float(scores[u]), u))[:count]))
    return masks


def consumers(model):
    return [block.conv2 for block in model.blocks] + [model.readout]


@torch.no_grad()
def compact_model(parent, masks):
    current = deepcopy(parent).eval()
    for index, kept in enumerate(masks):
        current, actual = compact(current, index, sorted(set(range(parent.blocks[index].conv1.out_channels)) - set(kept)))
        if actual != kept:
            raise AssertionError('Physical compaction changed mask')
    return current.eval()


@torch.no_grad()
def teacher_bank(parent, tensors, mean, std, batch=50, splits=('fit', 'check_calibration')):
    bank = {}
    parent.eval()
    for split in splits:
        rows = [{'gram': None, 'outputs': []} for _ in consumers(parent)]
        handles = []
        for i, layer in enumerate(consumers(parent)):
            def capture(module, args, output, i=i):
                if split == 'fit':
                    x = args[0]
                    x = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]) if x.ndim == 4 else x
                    gram = (x.double().T @ x.double()).cpu()
                    rows[i]['gram'] = gram if rows[i]['gram'] is None else rows[i]['gram'] + gram
                rows[i]['outputs'].append(output.detach().cpu())
            handles.append(layer.register_forward_hook(capture))
        try:
            for raw in tensors[split].split(batch):
                parent(prepare_batch(raw, mean, std))
        finally:
            for handle in handles:
                handle.remove()
        for row in rows:
            row['outputs'] = torch.cat(row['outputs'])
        bank[split] = rows
    return bank


@torch.no_grad()
def projected_grail(parent, masks, bank, alpha=.001):
    model = compact_model(parent, masks)
    audits = []
    for i, kept in enumerate(masks):
        original, target = parent.blocks[i].conv2, model.blocks[i].conv2
        ids = component_indices(kept, original.in_channels)
        mapping = grail_map(bank['fit'][i]['gram'], ids, alpha)
        original_weight = hamilton_kernel(original.kernel).detach().cpu().double()
        merged = torch.einsum('oihw,ik->okhw', original_weight, mapping)
        projected = project_hamilton_kernel(merged)
        target.kernel.copy_(projected.to(target.kernel))
        audits.append({'consumer': i, 'projection_residual_squared': float((merged-hamilton_kernel(projected)).square().sum()),
                       'fixed_original_parent_inputs': True, 'alpha': alpha})
    return model.eval(), audits


@torch.no_grad()
def fit_consumer(model, layer, target, images, mean, std, alpha, batch):
    state = {'gram': None, 'rhs': None, 'yy': 0., 'start': 0}
    def accumulate(module, args, output):
        x = args[0]
        y = target[state['start']:state['start']+len(x)].to(x.device)
        if isinstance(module, nn.Linear):
            x = x.double()
            y = y.double() - module.bias.double() if module.bias is not None else y.double()
        else:
            patches = F.unfold(x, module.kernel.shape[-2:], padding=module.padding, stride=module.stride)
            x = patches.transpose(1, 2).reshape(-1, patches.shape[1]).double()
            y = y.permute(0, 2, 3, 1).reshape(-1, y.shape[1]).double()
        gram, rhs = (x.T @ x).cpu().numpy(), (x.T @ y).cpu().numpy()
        state['gram'] = gram if state['gram'] is None else state['gram']+gram
        state['rhs'] = rhs if state['rhs'] is None else state['rhs']+rhs
        state['yy'] += float(y.square().sum())
    handle = layer.register_forward_hook(accumulate)
    try:
        model.eval()
        for start in range(0, len(images), batch):
            state['start'] = start
            model(prepare_batch(images[start:start+batch], mean, std))
    finally:
        handle.remove()
    gram, rhs = state['gram'], state['rhs']
    if isinstance(layer, QuaternionConv2d):
        gram, rhs = q_normal_equations(gram, rhs, layer.out_channels)
        prior = theta(layer.kernel.detach().cpu().double().numpy())
    else:
        prior = layer.weight.detach().cpu().double().numpy().T
    fitted, audit = solve_centered(gram, rhs, state['yy'], prior, alpha)
    if isinstance(layer, QuaternionConv2d):
        layer.kernel.copy_(torch.as_tensor(kernel_of(fitted, tuple(layer.kernel.shape))).to(layer.kernel))
    else:
        layer.weight.copy_(torch.as_tensor(fitted.T).to(layer.weight))
    audit.update(sequential=True, fixed_original_parent_targets=True, fit_images=len(images),
                 ridge_center='projected_GRAIL' if isinstance(layer, QuaternionConv2d) else 'inherited_readout',
                 solver='closed_form', inherited_bias_fixed=True)
    return audit


@torch.no_grad()
def direct_fit(initial, bank, tensors, mean, std, alpha=.001, batch=50, progress=None):
    model, records = deepcopy(initial).eval(), []
    for i, layer in enumerate(consumers(model)):
        if progress:
            progress(i)
        audit = fit_consumer(model, layer, bank['fit'][i]['outputs'], tensors['fit'], mean, std, alpha, batch)
        records.append({'consumer': i, **audit})
    return model.eval(), records


@torch.no_grad()
def check_errors(model, bank, tensors, mean, std, batch=50):
    rows = [{'sse': 0., 'elements': 0} for _ in consumers(model)]
    handles, offset = [], {'start': 0}
    for i, layer in enumerate(consumers(model)):
        def capture(module, args, output, i=i):
            expected = bank['check_calibration'][i]['outputs'][offset['start']:offset['start']+len(output)]
            delta = output.detach().cpu().double()-expected.double()
            rows[i]['sse'] += float(delta.square().sum())
            rows[i]['elements'] += delta.numel()
        handles.append(layer.register_forward_hook(capture))
    try:
        model.eval()
        for start in range(0, len(tensors['check_calibration']), batch):
            offset['start'] = start
            model(prepare_batch(tensors['check_calibration'][start:start+batch], mean, std))
    finally:
        for handle in handles:
            handle.remove()
    for row in rows:
        row['mse'] = row['sse']/row['elements']
    return {'per_consumer': rows, 'pooled_mse': sum(r['sse'] for r in rows)/sum(r['elements'] for r in rows)}
