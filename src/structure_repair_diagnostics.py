"""Matched in-family versus fit/project controls; frozen-BN repair adapter."""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.attribution_ablation import local_moments
from src.compression import multilayer as old
from src.compression.direct_consumer import q_normal_equations,solve_centered,kernel_of,sse
from src.compression.component_reassembly import project_hamilton_kernel
from src.go_no_go_compensation import grail_model,channels
from src.go_no_go_training import repair
from src.models.quaternion_conv_torch import QuaternionConv2d,hamilton_kernel


def solve_fixed_penalty(g,b,yy,penalty):
    if penalty<=0 or not np.isfinite(penalty):raise ValueError('Positive finite expanded-map penalty required')
    system=g+penalty*np.eye(len(g))
    values=np.linalg.solve(system,b)
    residual=float(np.linalg.norm(system@values-b)/max(1.,np.linalg.norm(b)))
    objective=sse(g,b,yy,values)+penalty*float(np.square(values).sum())
    if not np.isfinite(values).all() or residual>1e-8 or objective>yy+1e-7*max(1.,yy):
        raise AssertionError('Constrained activation ridge check failed')
    return values,{'coefficient_penalty':penalty,'normal_equation_relative_residual':residual,
                   'regularized_objective':objective}


def hamilton_coordinates(merged):
    o,i,h,w=merged.shape
    coefficients=merged.reshape(4,o//4,4,i//4,h,w)[:,:,0].contiguous()
    error=float((hamilton_kernel(coefficients)-merged).abs().max())
    if error>1e-10*max(1.,float(merged.abs().max())):
        raise AssertionError('Folded constrained map is not Hamilton')
    return coefficients,error


def stacked_rank(weight):
    matrix=weight.permute(0,2,3,1).reshape(-1,weight.shape[1]).numpy()
    singular=np.linalg.svd(matrix,compute_uv=False)
    tolerance=max(matrix.shape)*np.finfo(np.float64).eps*float(singular[0])
    rank=int(np.count_nonzero(singular>tolerance))
    return {'stacked_rows':matrix.shape[0],'stacked_columns':matrix.shape[1],
        'stacked_rank':rank,'rank_tolerance':tolerance,'singular_max':float(singular[0]),
        'singular_min':float(singular[-1]),'full_column_rank':rank==matrix.shape[1],
        'kernel_constraint_equivalent_to_map_constraint':rank==matrix.shape[1]}


@torch.no_grad()
def structure_fit(parent,masks,bank,inputs,tensors,mean,std,variant,alpha=.001,batch=100):
    if variant not in ('output_fit_then_project','activation_fit_in_family'):raise ValueError(variant)
    current,_=grail_model(parent,masks,bank,True,alpha)
    records=[]
    for i,site in enumerate(old.sites(parent)):
        layer=old.consumer(current,site)
        objective='output' if variant=='output_fit_then_project' else 'activation'
        g,b,yy=local_moments(current,parent,i,masks,bank,inputs,tensors,mean,std,objective,True,batch)
        if objective=='output':
            prior=(hamilton_kernel(layer.kernel).detach().cpu().double().flatten(1).numpy().T
                   if isinstance(layer,QuaternionConv2d) else layer.weight.detach().cpu().double().numpy().T)
            values,audit=solve_centered(g,b,yy,prior,alpha)
            if isinstance(layer,QuaternionConv2d):
                merged=torch.from_numpy(values.T.reshape(4*layer.out_channels,4*layer.in_channels,*layer.kernel.shape[-2:]))
                coefficients=project_hamilton_kernel(merged)
                projected=hamilton_kernel(coefficients).flatten(1).numpy().T
                audit.update(expanded_weight_penalty=audit['lambda'],ridge_center='nonsequential_GRAIL_plus_projection',
                    projected_regularized_objective=sse(g,b,yy,projected)+audit['lambda']*float(np.square(projected-prior).sum()),
                    projection_timing='immediate_per_site_before_next_fit')
                layer.kernel.copy_(coefficients.to(layer.kernel))
            else:layer.weight.copy_(torch.from_numpy(values.T).to(layer.weight))
        else:
            raw_gram=torch.from_numpy(g)
            penalty=alpha*(float(raw_gram.diag().mean())+1e-12)
            source=old.consumer(parent,site)
            outgoing=channels(parent,masks,i+1) if i+1<len(masks) else list(range(source.out_features))
            if isinstance(layer,QuaternionConv2d):
                full_units=b.shape[1]//4;kept_units=g.shape[0]//4
                qg,qb=q_normal_equations(g,b,full_units)
                values,audit=solve_fixed_penalty(qg,qb,yy,4*penalty)
                coefficients=kernel_of(values,(4,full_units,kept_units,1,1))
                mapping=hamilton_kernel(torch.from_numpy(coefficients))[:,:,0,0]
                weight=hamilton_kernel(source.kernel).detach().cpu().double()[outgoing]
                merged=torch.einsum('oihw,ik->okhw',weight,mapping)
                stored,closure_error=hamilton_coordinates(merged)
                layer.kernel.copy_(stored.to(layer.kernel))
                audit.update(closure_max_abs_error=closure_error,coefficient_extraction='first_component_column_no_projection',
                             **stacked_rank(weight))
            else:
                system=raw_gram+penalty*torch.eye(len(g),dtype=raw_gram.dtype)
                values=torch.linalg.solve(system,torch.from_numpy(b))
                mapping=values.T.contiguous()
                residual=float(torch.linalg.vector_norm(system@values-torch.from_numpy(b))/max(1.,float(torch.linalg.vector_norm(torch.from_numpy(b)))))
                if residual>1e-8:raise AssertionError('Unconstrained readout activation map solve failed')
                weight=source.weight.detach().cpu().double()[outgoing]
                layer.weight.copy_((weight@mapping).to(layer.weight))
                audit={'normal_equation_relative_residual':residual,'readout_map_unconstrained':True}
            audit.update(expanded_map_penalty=penalty,ridge_center='zero_activation_map')
        records.append({'site_index':i,'variant':variant,**audit})
    return current.eval(),records


def bn_buffers(model):
    return {name+'.'+key:value.detach().clone() for name,layer in model.named_modules()
        if isinstance(layer,nn.modules.batchnorm._BatchNorm)
        for key,value in layer.named_buffers(recurse=False)}


def assert_bn_fixed(model,expected):
    actual=bn_buffers(model)
    if actual.keys()!=expected.keys() or any(not torch.equal(value,actual[k]) for k,value in expected.items()):
        raise AssertionError('Frozen BN running statistics/counters changed')


@contextmanager
def frozen_bn_training(model):
    original=model.train
    norms=[layer for layer in model.modules() if isinstance(layer,nn.modules.batchnorm._BatchNorm)]
    if any(not layer.affine or not layer.weight.requires_grad or not layer.bias.requires_grad for layer in norms):
        raise AssertionError('BN affine parameters must remain trainable')
    def train(mode=True):
        result=original(mode)
        for layer in norms:layer.eval()
        return result
    def check(module,args):
        if module.training:raise AssertionError('BN entered training mode during frozen recipe')
    handles=[layer.register_forward_pre_hook(check) for layer in norms]
    with patch.object(model,'train',train):
        train(model.training)
        try:yield
        finally:
            for handle in handles:handle.remove()


def repair_frozen_bn(model,tensors,labels,mean,std,recipe,seed,checkpoint,
                     stop_path=None,on_epoch=None,after_batch=None):
    expected=bn_buffers(model)
    def progress(row,counts):
        assert_bn_fixed(model,expected)
        if on_epoch is not None:on_epoch(row,counts)
    with frozen_bn_training(model):
        result=repair(model,tensors,labels,mean,std,recipe,seed,checkpoint,stop_path,progress,after_batch)
    assert_bn_fixed(model,expected)
    return result
