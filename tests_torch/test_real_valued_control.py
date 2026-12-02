from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from src.real_valued_control import (make_real,parameter_count,matched_widths,masks_for_widths,
    fit_real,rank_correlation,reversal,midranks)
from src.go_no_go_compensation import plain,parent_bank,verify_official
from src.attribution_ablation import input_bank,factorial_fit
from src.compression import multilayer as old


def config():return {'quaternion_widths':[8,16,32],'real_widths':[16,32,64],'dropout':[0,0,0]}


def test_exact_budgets_are_actual_parameters_and_input_channels_match():
    for ds,inputs in [('cifar',3),('eurosat',4)]:
        parent=make_real(ds,config()).eval()
        assert parent.blocks[0][0].in_channels==inputs
        source=tuple(old.units(parent,site) for site in old.sites(parent))
        for fraction,target in [(.25,42034),(.5,19098),(.75,5090)]:
            widths=matched_widths(source,inputs,fraction,target)
            model=plain(parent,masks_for_widths(parent,widths))
            assert sum(p.numel() for p in model.parameters())==target==parameter_count(widths,inputs)
            assert tuple(old.units(model,s) for s in old.sites(model))==widths


def test_real_solvers_use_no_hamilton_projection_and_match_official_class():
    torch.manual_seed(55)
    for ds,inputs in [('cifar',3),('eurosat',4)]:
        conf={**config(),'real_widths':[4,4,4]};parent=make_real(ds,conf).eval()
        tensors={s:torch.randint(0,256,(12,inputs,8,8),dtype=torch.uint8) for s in ['fit','check_calibration']}
        mean=torch.zeros(1,inputs,1,1);std=torch.ones_like(mean)
        masks=masks_for_widths(parent,[3]*6)
        bank=parent_bank(parent,tensors,mean,std,4);inputs_bank=input_bank(parent,tensors['fit'],mean,std,4)
        assert verify_official(parent,masks,bank)['status']=='passed'
        with patch('src.go_no_go_compensation.project_hamilton_kernel',side_effect=AssertionError('No real-model projection')), \
             patch('src.attribution_ablation.project_hamilton_kernel',side_effect=AssertionError('No real-model projection')):
            for method in ['C_none','official_GRAIL','sequential_GRAIL','sequential_dense_direct']:
                model,audit=fit_real(parent,masks,bank,inputs_bank,tensors,mean,std,method,batch=4)
                assert model.kind=='real' and all(torch.isfinite(v).all() for v in model.state_dict().values())
            expected,_=factorial_fit(parent,masks,bank,inputs_bank,tensors,mean,std,'activation','dense',False,batch=4)
            actual,_=fit_real(parent,masks,bank,inputs_bank,tensors,mean,std,'official_GRAIL',batch=4)
            assert all(torch.equal(value,actual.state_dict()[name]) for name,value in expected.state_dict().items())


def test_ranking_ties_and_reversal_direction():
    assert rank_correlation([1,2,3,4],[4,3,2,1])==pytest.approx(-1)
    assert rank_correlation([1,1,1,1],[4,3,2,1]) is None
    assert midranks([.5,.5,.7,.9])==[1.5,1.5,3.,4.]
    r=reversal(.9,.8,.7,.85)
    assert r['positive_then_negative'] and r['strict_rank_reversal']
    assert not reversal(.8,.8,.7,.85)['strict_rank_reversal']
    assert reversal(.7,.8,.9,.85)['negative_then_positive']
