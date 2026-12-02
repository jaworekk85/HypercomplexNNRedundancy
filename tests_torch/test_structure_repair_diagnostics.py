from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from src.structure_repair_diagnostics import (structure_fit,hamilton_coordinates,stacked_rank,
    solve_fixed_penalty,frozen_bn_training,bn_buffers,assert_bn_fixed,repair_frozen_bn)
from src.attribution_ablation import input_bank
from src.go_no_go_compensation import parent_bank
from src.compression.direct_consumer import q_normal_equations,kernel_of
from src.models.quaternion_conv_torch import hamilton_kernel
from tests_torch.test_go_no_go import fixture
from tests_torch.test_go_no_go_followup import training_fixture


def test_constrained_map_normal_equations_and_closure():
    rng=np.random.default_rng(42);x=rng.normal(size=(80,8));y=rng.normal(size=(80,12))
    g,b=x.T@x,x.T@y;qg,qb=q_normal_equations(g,b,3)
    penalty=.001*(np.diag(g).mean()+1e-12)
    values,_=solve_fixed_penalty(qg,qb,float(np.square(y).sum()),4*penalty)
    mapping=hamilton_kernel(torch.from_numpy(kernel_of(values,(4,3,2,1,1))))[:,:,0,0]
    residual=((g@mapping.numpy().T-b).T+penalty*mapping.numpy())[:,:,None,None]
    from src.compression.component_reassembly import project_hamilton_kernel
    assert float(project_hamilton_kernel(torch.from_numpy(residual)).abs().max())<1e-10
    parent=hamilton_kernel(torch.randn(4,4,3,3,3,dtype=torch.float64))
    merged=torch.einsum('oihw,ik->okhw',parent,mapping)
    coeff,error=hamilton_coordinates(merged)
    assert error<1e-12 and stacked_rank(parent)['full_column_rank']
    torch.testing.assert_close(hamilton_kernel(coeff),merged,rtol=0,atol=1e-12)
    zero,audit=solve_fixed_penalty(np.zeros((8,8)),np.zeros((8,3)),1.,4e-15)
    assert not np.any(zero)


def test_both_structure_cells_and_unconstrained_readout():
    parent,tensors,mean,std=fixture();masks=[[0]]*6
    bank=parent_bank(parent,tensors,mean,std,4)
    inputs=input_bank(parent,tensors['fit'],mean,std,4)
    for variant in ['output_fit_then_project','activation_fit_in_family']:
        model,records=structure_fit(parent,masks,bank,inputs,tensors,mean,std,variant,batch=4)
        assert len(records)==6 and all(torch.isfinite(v).all() for v in model.state_dict().values())
        if variant=='activation_fit_in_family':
            assert records[-1]['readout_map_unconstrained']
            assert all(r['closure_max_abs_error']<1e-12 for r in records[:-1])
        else:assert all(r['projection_timing'].startswith('immediate') for r in records[:-1])


def test_frozen_bn_keeps_dropout_active_and_affine_trainable():
    torch.manual_seed(55)
    model=nn.Sequential(nn.BatchNorm1d(4),nn.Dropout(.25),nn.Linear(4,2))
    before=bn_buffers(model);weight=model[0].weight.detach().clone();bias=model[0].bias.detach().clone()
    with frozen_bn_training(model):
        model.train()
        assert model.training and model[1].training and not model[0].training
        loss=model(torch.randn(20,4)).square().mean();loss.backward()
        assert model[0].weight.grad is not None and model[0].bias.grad is not None
        torch.optim.SGD(model.parameters(),lr=.1).step()
        assert_bn_fixed(model,before)
    assert not torch.equal(weight,model[0].weight) and not torch.equal(bias,model[0].bias)
    model.train();assert model[0].training


def test_frozen_bn_repair_resumes_exactly(tmp_path):
    model,tensors,labels,mean,std,recipe=training_fixture()
    for layer in model.modules():
        if isinstance(layer,nn.Dropout):layer.p=.2
    before=bn_buffers(model)
    expected,_,counts,done=repair_frozen_bn(deepcopy(model),tensors,labels,mean,std,recipe,2026,tmp_path/'full.pt')
    assert done and counts['attempted']==6;assert_bn_fixed(expected,before)
    def stop(n):
        if n==4:raise InterruptedError('Test partial epoch')
    with pytest.raises(InterruptedError):
        repair_frozen_bn(deepcopy(model),tensors,labels,mean,std,recipe,2026,tmp_path/'resume.pt',after_batch=stop)
    actual,*_=repair_frozen_bn(deepcopy(model),tensors,labels,mean,std,recipe,2026,tmp_path/'resume.pt')
    assert all(torch.equal(value,actual.state_dict()[name]) for name,value in expected.state_dict().items())
