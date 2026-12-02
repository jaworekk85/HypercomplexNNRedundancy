from copy import deepcopy

import numpy as np
import torch

from src.attribution_ablation import (input_bank,factorial_fit,without_readout_compensation,
    all_first_epoch_losses)
from src.go_no_go_compensation import parent_bank,direct_model,grail_model,plain
from src.go_no_go_training import repair
from src.compression.direct_consumer import q_normal_equations,theta,solve_centered,kernel_of
from src.models.quaternion_conv_torch import hamilton_kernel
from tests_torch.test_go_no_go import fixture
from tests_torch.test_go_no_go_followup import training_fixture


def test_factorial_reference_cells_reproduce_frozen_solvers():
    parent,tensors,mean,std=fixture()
    bank=parent_bank(parent,tensors,mean,std,4)
    inputs=input_bank(parent,tensors['fit'],mean,std,4)
    masks=[[0]]*6
    expected,_=direct_model(parent,masks,bank,tensors,mean,std,batch=4)
    actual,_=factorial_fit(parent,masks,bank,inputs,tensors,mean,std,'output','hamilton',True,batch=4)
    assert all(torch.equal(v,actual.state_dict()[k]) for k,v in expected.state_dict().items())
    for structure in ('hamilton','dense'):
        expected,_=grail_model(parent,masks,bank,structure=='hamilton')
        actual,_=factorial_fit(parent,masks,bank,inputs,tensors,mean,std,'activation',structure,False,batch=4)
        assert all(torch.equal(v,actual.state_dict()[k]) for k,v in expected.state_dict().items())


def test_all_cells_trainable_and_sequential_is_distinct():
    parent,tensors,mean,std=fixture()
    bank=parent_bank(parent,tensors,mean,std,4)
    inputs=input_bank(parent,tensors['fit'],mean,std,4)
    for objective in ('output','activation'):
        for structure in ('hamilton','dense'):
            results=[]
            for sequential in (False,True):
                model,audit=factorial_fit(parent,[[0]]*6,bank,inputs,tensors,mean,std,objective,structure,sequential,batch=4)
                assert len(audit)==6 and all(torch.isfinite(v).all() for v in model.state_dict().values())
                results.append(model.readout.weight)
            assert not torch.equal(*results)


def test_hamilton_ridge_has_matched_expanded_weight_penalty():
    rng=np.random.default_rng(814)
    x=rng.normal(size=(90,8));y=rng.normal(size=(90,8))
    g,b=x.T@x,x.T@y
    qg,qb=q_normal_equations(g,b,2)
    np.testing.assert_allclose(np.diag(qg).mean(),4*np.diag(g).mean(),rtol=1e-12)
    delta=torch.from_numpy(rng.normal(size=(4,2,2,1,1)))
    expanded=hamilton_kernel(delta).numpy().reshape(8,8)
    np.testing.assert_allclose(np.square(expanded).sum(),4*np.square(delta.numpy()).sum(),rtol=1e-12)
    # Explicit expanded normal-equation gradient is orthogonal to the H subspace.
    prior=np.zeros((8,2))
    values,audit=solve_centered(qg,qb,float(np.square(y).sum()),prior,.001)
    kernel=kernel_of(values,(4,2,2,1,1))
    weight=hamilton_kernel(torch.from_numpy(kernel)).numpy().reshape(8,8)
    residual=(g@weight.T-b).T+.001*np.diag(g).mean()*weight
    from src.compression.component_reassembly import project_hamilton_kernel
    projected=project_hamilton_kernel(torch.from_numpy(residual[:,:,None,None]))
    assert float(projected.abs().max())<1e-10


def test_readout_only_ablation_and_full_loss_recorder(tmp_path):
    model,tensors,labels,mean,std,recipe=training_fixture()
    untouched=deepcopy(model)
    changed=deepcopy(model)
    with torch.no_grad():changed.readout.weight.add_(1)
    reverted=without_readout_compensation(changed,untouched)
    assert all(torch.equal(v,reverted.state_dict()[k]) for k,v in untouched.state_dict().items())
    expected,*_=repair(deepcopy(model),tensors,labels,mean,std,recipe,2026,tmp_path/'reference.pt')
    observed=deepcopy(model)
    with all_first_epoch_losses(observed,3) as values:
        actual,*_=repair(observed,tensors,labels,mean,std,recipe,2026,tmp_path/'observed.pt')
    assert len(values)==3 and max(values)/values[0]>=1
    assert all(torch.equal(v,actual.state_dict()[k]) for k,v in expected.state_dict().items())
