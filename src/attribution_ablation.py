"""Factorial attribution around fixed masks, original targets and frozen solvers."""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.cnn_training import prepare_batch
from src.compression import multilayer as old
from src.compression.direct_consumer import q_normal_equations, theta, kernel_of, solve_centered
from src.compression.component_reassembly import project_hamilton_kernel
from src.compression.structure_cost import release_consumers
from src.go_no_go_compensation import grail_model, channels
from src.models.quaternion_conv_torch import QuaternionConv2d, hamilton_kernel


@torch.no_grad()
def input_bank(parent, images, mean, std, batch=100):
    rows=[[] for _ in old.sites(parent)]
    handles=[]
    for i,site in enumerate(old.sites(parent)):
        def capture(layer,args,output,i=i):
            rows[i].append(args[0].detach().cpu())
        handles.append(old.consumer(parent,site).register_forward_hook(capture))
    try:
        for raw in images.split(batch):
            parent(prepare_batch(raw,mean,std))
    finally:
        for handle in handles:handle.remove()
    return [torch.cat(parts) for parts in rows]


def patches(x, layer):
    if isinstance(layer,nn.Linear):return x.double()
    size=layer.kernel.shape[-2:] if isinstance(layer,QuaternionConv2d) else layer.kernel_size
    result=F.unfold(x,size,padding=layer.padding,stride=layer.stride)
    return result.transpose(1,2).reshape(-1,result.shape[1]).double()


def features(x):
    return x.permute(0,2,3,1).reshape(-1,x.shape[1]).double() if x.ndim==4 else x.double()


@torch.no_grad()
def local_moments(current, parent, site_index, masks, bank, inputs, tensors, mean, std,
                  objective, sequential, batch=100):
    site=old.sites(parent)[site_index]
    layer=old.consumer(current,site)
    selected=channels(parent,masks,site_index)
    outgoing=channels(parent,masks,site_index+1) if site_index+1<len(masks) else list(range(parent.readout.out_features))
    target_all=inputs[site_index] if objective=='activation' else bank['fit'][site_index]['outputs'][:,outgoing]
    state={'g':None,'b':None,'yy':0.,'start':0}
    def accumulate(x):
        y=target_all[state['start']:state['start']+len(x)].to(x.device)
        if objective=='activation':
            x,y=features(x),features(y)
        else:
            x=patches(x,layer)
            if isinstance(layer,nn.Linear):
                y=(y-layer.bias).double() if layer.bias is not None else y.double()
            else:y=y.permute(0,2,3,1).reshape(-1,y.shape[1]).double()
        g,b=(x.T@x).cpu().numpy(),(x.T@y).cpu().numpy()
        state['g']=g if state['g'] is None else state['g']+g
        state['b']=b if state['b'] is None else state['b']+b
        state['yy']+=float(y.square().sum())
    if sequential:
        handle=layer.register_forward_hook(lambda module,args,output:accumulate(args[0]))
        try:
            for start in range(0,len(tensors['fit']),batch):
                state['start']=start
                current(prepare_batch(tensors['fit'][start:start+batch],mean,std))
        finally:handle.remove()
    else:
        for start in range(0,len(tensors['fit']),batch):
            state['start']=start
            accumulate(inputs[site_index][start:start+batch,selected].to(mean.device))
    return state['g'],state['b'],state['yy']


@torch.no_grad()
def factorial_fit(parent,masks,bank,inputs,tensors,mean,std,objective,structure,sequential,
                  alpha=.001,batch=100):
    if objective not in ('output','activation') or structure not in ('hamilton','dense'):
        raise ValueError('Unknown factorial cell')
    current,_=grail_model(parent,masks,bank,True,alpha)
    if structure=='dense':current=release_consumers(current)
    records=[]
    for i,site in enumerate(old.sites(parent)):
        layer=old.consumer(current,site)
        if objective=='activation' and not sequential:
            ids=torch.as_tensor(channels(parent,masks,i),dtype=torch.long)
            full=bank['fit'][i]['gram']
            g,b,yy=full[ids][:,ids].numpy(),full[ids].numpy(),0.
        else:
            g,b,yy=local_moments(current,parent,i,masks,bank,inputs,tensors,mean,std,objective,sequential,batch)
        if objective=='output':
            if isinstance(layer,QuaternionConv2d):
                g,b=q_normal_equations(g,b,layer.out_channels)
                prior=theta(layer.kernel.detach().cpu().numpy())
            else:prior=layer.weight.detach().cpu().double().flatten(1).numpy().T
            values,audit=solve_centered(g,b,yy,prior,alpha)
            if isinstance(layer,QuaternionConv2d):
                layer.kernel.copy_(torch.as_tensor(kernel_of(values,tuple(layer.kernel.shape))).to(layer.kernel))
            else:layer.weight.copy_(torch.as_tensor(values.T.reshape(tuple(layer.weight.shape))).to(layer.weight))
            audit.update(ridge_center='shared_nonsequential_GRAIL_plus_projection')
        else:
            gram=torch.from_numpy(g)
            rhs=torch.from_numpy(b)
            penalty=alpha*(float(gram.diag().mean())+1e-12)
            system=gram+penalty*torch.eye(len(g),dtype=gram.dtype)
            mapping=torch.linalg.solve(system,rhs)
            residual=float(torch.linalg.vector_norm(system@mapping-rhs)/max(1.,float(torch.linalg.vector_norm(rhs))))
            if residual>1e-8 or not bool(torch.isfinite(mapping).all()):
                raise AssertionError('Sequential activation regression failed')
            source=old.consumer(parent,site)
            outgoing=channels(parent,masks,i+1) if i+1<len(masks) else list(range(source.out_features))
            weight=hamilton_kernel(source.kernel).detach().cpu().double() if isinstance(source,QuaternionConv2d) else source.weight.detach().cpu().double()
            weight=weight[outgoing]
            matrix=mapping.T.contiguous()
            merged=weight@matrix if isinstance(source,nn.Linear) else torch.einsum('oihw,ik->okhw',weight,matrix)
            if isinstance(layer,QuaternionConv2d):layer.kernel.copy_(project_hamilton_kernel(merged).to(layer.kernel))
            else:layer.weight.copy_(merged.to(layer.weight))
            audit={'lambda':penalty,'normal_equation_relative_residual':residual,'ridge_center':'zero_activation_map'}
        records.append({'site_index':i,'objective':objective,'structure':structure,
            'sequential':sequential,'fit_images':len(tensors['fit']),**audit})
    return current.eval(),records


def without_readout_compensation(direct,plain):
    result=deepcopy(direct)
    result.readout.load_state_dict(plain.readout.state_dict())
    for name,value in direct.state_dict().items():
        expected=plain.state_dict()[name] if name.startswith('readout.') else value
        if not torch.equal(result.state_dict()[name],expected):
            raise AssertionError('Readout ablation changed another parameter or buffer')
    return result.eval()


@contextmanager
def all_first_epoch_losses(model,batches):
    original=F.cross_entropy
    values=[]
    def observed(*args,**kwargs):
        loss=original(*args,**kwargs)
        if model.training and torch.is_grad_enabled() and len(values)<batches:
            values.append(float(loss.detach()))
        return loss
    with patch('torch.nn.functional.cross_entropy',observed):yield values
