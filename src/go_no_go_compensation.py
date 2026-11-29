"""Adapters around verified compaction, Hamilton solvers and official GRAIL code."""
import ast
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.cnn_training import prepare_batch
from src.compression import multilayer as old
from src.compression.component_reassembly import project_hamilton_kernel
from src.compression.direct_consumer import q_normal_equations, theta, kernel_of, solve_centered
from src.compression.quaternion_channels import component_indices
from src.compression.structure_cost import release_consumers, describe
from src.models.quaternion_conv_torch import QuaternionConv2d, hamilton_kernel

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT/'.cache/third_party/grail/grail-vision/compensation/prune_compensation.py'


def official_compensator():
    """Execute the reviewed unmodified standalone class, without unused model imports."""
    tree = ast.parse(OFFICIAL.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='ResNet18_PruneCompensation')
    space = dict(torch=torch, nn=nn, Dict=Dict, List=List)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(OFFICIAL), 'exec'), space)
    return space[cls.name]


def grail_map(gram, kept, alpha=.001):
    """Official ridge convention: reconstruct ALL channels, including retained ones."""
    g = torch.as_tensor(gram, dtype=torch.float64)
    k = torch.as_tensor(kept, dtype=torch.long)
    pp = g[k][:, k]
    penalty = alpha*(float(pp.diag().mean())+1e-12)
    return torch.linalg.solve(pp+penalty*torch.eye(len(k), dtype=g.dtype), g[k]).T.contiguous()


def names(model):
    return [next(n for n, layer in model.named_modules() if layer is old.consumer(model, site)) for site in old.sites(model)]


@torch.no_grad()
def parent_bank(parent, tensors, mean, std, batch=100, splits=('fit','check_calibration')):
    """Original consumer-input Grams and original outputs, FIT/CHECK only."""
    parent.eval()
    banks = {}
    for split in splits:
        rows = [{'gram': None, 'outputs': []} for _ in old.sites(parent)]
        handles = []
        for i, site in enumerate(old.sites(parent)):
            def hook(layer, args, output, i=i):
                x = args[0]
                x = x.permute(0,2,3,1).reshape(-1,x.shape[1]) if x.ndim==4 else x.reshape(-1,x.shape[-1])
                if split=='fit':
                    g = (x.double().T@x.double()).cpu()
                    rows[i]['gram'] = g if rows[i]['gram'] is None else rows[i]['gram']+g
                rows[i]['outputs'].append(output.detach().cpu())
            handles.append(old.consumer(parent, site).register_forward_hook(hook))
        try:
            for x in tensors[split].split(batch):
                parent(prepare_batch(x,mean,std))
        finally:
            for h in handles: h.remove()
        for r in rows:
            r['outputs'] = torch.cat(r['outputs'])
        banks[split] = rows
    return banks


def bn_masks(parent, fraction):
    kept = []
    for site in old.sites(parent):
        conv,bn = old.producer(parent, site)
        width = conv.out_channels
        score = bn.weight.detach().cpu().double().abs().reshape(4,width).sum(0)
        count = width-round(width*fraction)
        kept.append(sorted(sorted(range(width), key=lambda u:(-float(score[u]),u))[:count]))
    return kept


def channels(parent, masks, i):
    width = old.units(parent, old.sites(parent)[i])
    return component_indices(masks[i], width) if parent.kind=='quaternion' else masks[i]


@torch.no_grad()
def plain(parent, masks):
    current = deepcopy(parent).eval()
    for site, kept in zip(old.sites(parent), masks):
        current = old.compact_site(current, site, kept).eval()
    return current


def source_maps(gram, kept, width, alpha, pairwise=False):
    m = old.SiteMoments(np.asarray(gram), 1, True)
    victims = sorted(set(range(width))-set(kept))
    if not pairwise:
        return old.site_maps(m, victims, alpha, 'quaternion_right')
    result = []
    for v in victims:
        choices = [(m.fit(v,[k],alpha,'quaternion_right')[1], k) for k in kept]
        k = min(choices)[1]
        matrices = np.zeros((len(kept),4,4), dtype=np.float64)
        matrices[kept.index(k)] = m.fit(v,[k],alpha,'quaternion_right')[0][0]
        result.append({'victim':v,'kept':kept,'mode':'quaternion_right','matrices':matrices.tolist()})
    return result


@torch.no_grad()
def feature_model(parent, masks, bank, alpha=.001, pairwise=False):
    current = deepcopy(parent).eval()
    for i, site in enumerate(old.sites(parent)):
        width = old.units(parent, site)
        maps = source_maps(bank['fit'][i]['gram'], masks[i], width, alpha, pairwise)
        current, _, _ = old.compress_site(current, site, sorted(set(range(width))-set(masks[i])), maps)
    return current


@torch.no_grad()
def grail_model(parent, masks, bank, projected=False, alpha=.001):
    current = plain(parent, masks)
    if not projected and parent.kind=='quaternion': current = release_consumers(current)
    diagnostics = []
    sites = old.sites(parent)
    for i, site in enumerate(sites):
        source, target = old.consumer(parent,site), old.consumer(current,site)
        incoming = channels(parent,masks,i)
        outgoing = channels(parent,masks,i+1) if i+1<len(sites) else list(range(source.out_features))
        b = grail_map(bank['fit'][i]['gram'],incoming,alpha)
        weight = (hamilton_kernel(source.kernel).detach().cpu().double() if isinstance(source,QuaternionConv2d)
                  else source.weight.detach().cpu().double())
        weight = weight[outgoing]
        if isinstance(source,nn.Linear):
            merged = weight@b
            target.weight.copy_(merged.to(target.weight))
            diagnostics.append({'site':list(site),'consumer':'real_readout','projected_energy_fraction':None})
        else:
            merged = torch.einsum('oihw,ik->okhw',weight,b)
            retained = weight[:,incoming]
            coefficients = project_hamilton_kernel(merged) if parent.kind=='quaternion' else None
            if coefficients is not None:
                projected_weight = hamilton_kernel(coefficients)
                residual = merged-projected_weight
                correction = merged-retained
                lost, energy = float(residual.square().sum()),float(correction.square().sum())
                diagnostics.append({'site':list(site),'projected_away_squared_energy':lost,
                    'total_correction_squared_energy':energy,
                    'projected_energy_fraction':lost/energy if energy>0 else 0.,
                    'full_merged_squared_energy':float(merged.square().sum())})
            if isinstance(target,QuaternionConv2d): target.kernel.copy_(coefficients.to(target.kernel))
            else: target.weight.copy_(merged.to(target.weight))
    return current.eval(), diagnostics


@torch.no_grad()
def direct_model(parent, masks, bank, tensors, mean, std, alpha=.001, batch=100):
    current, projection = grail_model(parent,masks,bank,True,alpha)
    records = []
    for i,site in enumerate(old.sites(parent)):
        layer = old.consumer(current,site)
        out_ids = channels(parent,masks,i+1) if i+1<len(masks) else list(range(layer.out_features))
        y_all = bank['fit'][i]['outputs'][:,out_ids]
        state = {'g':None,'b':None,'yy':0.,'n':0,'start':0}
        def hook(module,args,output):
            x = args[0]
            y = y_all[state['start']:state['start']+len(x)].to(x.device)
            if isinstance(module,nn.Linear):
                x = x.double()
                y = (y-module.bias).double() if module.bias is not None else y.double()
            else:
                x = F.unfold(x,module.kernel.shape[-2:],padding=module.padding,stride=module.stride)
                x = x.transpose(1,2).reshape(-1,x.shape[1]).double()
                y = y.permute(0,2,3,1).reshape(-1,y.shape[1]).double()
            g,b = (x.T@x).cpu().numpy(),(x.T@y).cpu().numpy()
            state['g'] = g if state['g'] is None else state['g']+g
            state['b'] = b if state['b'] is None else state['b']+b
            state['yy'] += float(y.square().sum());state['n'] += y.numel()
        handle = layer.register_forward_hook(hook)
        try:
            for start in range(0,len(tensors['fit']),batch):
                state['start'] = start
                current(prepare_batch(tensors['fit'][start:start+batch],mean,std))
        finally:
            handle.remove()
        if isinstance(layer,QuaternionConv2d):
            g,b = q_normal_equations(state['g'],state['b'],layer.out_channels)
            prior = theta(layer.kernel.detach().cpu().numpy())
        else:
            g,b,prior = state['g'],state['b'],layer.weight.detach().cpu().double().numpy().T
        values,audit = solve_centered(g,b,state['yy'],prior,alpha)
        if isinstance(layer,QuaternionConv2d):
            layer.kernel.copy_(torch.as_tensor(kernel_of(values,tuple(layer.kernel.shape))).to(layer.kernel))
        else: layer.weight.copy_(torch.as_tensor(values.T).to(layer.weight))
        records.append({'site':list(site),'fit_images':len(tensors['fit']),'label_free':True,
                        'fixed_original_parent_targets':True,**audit})
    return current.eval(), {'projection_reference':projection,'direct_fits':records}


@torch.no_grad()
def reconstruction(model, parent, masks, bank, tensors, mean, std, batch=100):
    records = [{'sse':0.,'elements':0} for _ in masks]
    offset = {'start':0}
    handles = []
    for i,site in enumerate(old.sites(model)):
        out_ids = channels(parent,masks,i+1) if i+1<len(masks) else list(range(parent.readout.out_features))
        expected = bank['check_calibration'][i]['outputs'][:,out_ids]
        def hook(module,args,output,i=i,expected=expected):
            target = expected[offset['start']:offset['start']+len(output)]
            delta = output.detach().cpu().double()-target.double()
            records[i]['sse'] += float(delta.square().sum());records[i]['elements'] += delta.numel()
        handles.append(old.consumer(model,site).register_forward_hook(hook))
    try:
        model.eval()
        for start in range(0,len(tensors['check_calibration']),batch):
            offset['start']=start
            model(prepare_batch(tensors['check_calibration'][start:start+batch],mean,std))
    finally:
        for h in handles:h.remove()
    for r in records:r['mse']=r['sse']/r['elements']
    return {'per_site':records,'pooled_mse':sum(r['sse'] for r in records)/sum(r['elements'] for r in records)}


@torch.no_grad()
def verify_official(parent, masks, bank, alpha=.001):
    if parent.kind!='real':raise ValueError('Official CNN6 equivalence check uses real counterpart')
    official = plain(parent,masks).double()
    reference = deepcopy(parent).double()
    cls = official_compensator()
    runner = cls(official,ridge_lambda=alpha)
    entries,grams = [],{}
    for i,(site,name) in enumerate(zip(old.sites(reference),names(reference))):
        layer = old.consumer(reference,site)
        out = masks[i+1] if i+1<len(masks) else None
        entries.append({'layer_name':name,'weight_full':layer.weight,'bias_full':layer.bias,
                        'original_shape':tuple(layer.weight.shape),'in_keep':masks[i],'out_keep':out})
        grams[name]=bank['fit'][i]['gram']
    runner.load_compression_state(entries);runner.load_gram_stats(grams);runner.apply()
    adapter,_ = grail_model(reference,masks,bank,False,alpha)
    errors=[]
    for site in old.sites(reference):
        a,b = old.consumer(official,site).weight,old.consumer(adapter,site).weight
        errors.append(float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a).clamp_min(1e-30)))
    if max(errors)>=1e-6:raise AssertionError('Official GRAIL merged-weight verification failed')
    return {'status':'passed','maximum_relative_weight_difference':max(errors),
            'per_consumer_relative_differences':errors,'official_class_executed':True,
            'official_full_architecture_pipeline_used':False,'actual_cnn6_consumers':6,
            'adaptation':'unmodified standalone official class and metadata adapter; no algorithm substitution'}
