from copy import deepcopy
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pytest
import torch

from src.go_no_go_data import test_guard as guarded_access, ForbiddenEvaluationData, require_split, npz_selected_rows
from src.go_no_go_compensation import (parent_bank,plain,grail_map,grail_model,verify_official,
                                       direct_model,reconstruction)
from src.go_no_go_decision import evaluate
from src.models.cifar_cnn_torch import CifarCNN
from src.models.quaternion_conv_torch import QuaternionConv2d, hamilton_kernel
from src.compression.component_reassembly import project_hamilton_kernel,hamilton_basis

torch.set_num_threads(2)


def fixture(kind='quaternion'):
    torch.manual_seed(116)
    model=CifarCNN(kind,q_widths=(2,2,2),real_widths=(4,4,4),dropout=(0,0,0)).eval()
    tensors={k:torch.randint(0,256,(12,3,8,8),dtype=torch.uint8) for k in ('fit','check_calibration')}
    return model,tensors,torch.zeros(1,3,1,1),torch.ones(1,3,1,1)


def test_official_grail_class_matches_adapter_on_real_cnn6():
    parent,tensors,mean,std=fixture('real')
    bank=parent_bank(parent,tensors,mean,std,4)
    report=verify_official(parent,[[0,2]]*6,bank)
    assert report['official_class_executed'] and report['maximum_relative_weight_difference']<1e-6


def test_projection_is_orthogonal_nearest_hamilton_and_idempotent():
    torch.manual_seed(7)
    weight=torch.randn(8,12,3,3,dtype=torch.float64)
    coeff=project_hamilton_kernel(weight);projected=hamilton_kernel(coeff)
    residual=(weight-projected).reshape(4,2,4,3,3,3)
    inner=torch.einsum('cab,aobihw->coihw',hamilton_basis(),residual)
    assert float(inner.abs().max())<1e-10
    torch.testing.assert_close(project_hamilton_kernel(projected),coeff,rtol=0,atol=1e-14)


def test_direct_exact_redundancy_and_hamilton_structure():
    parent,tensors,mean,std=fixture()
    conv=parent.blocks[0][0]
    with torch.no_grad():conv.kernel[:,1].copy_(2*conv.kernel[:,0])
    bank=parent_bank(parent,tensors,mean,std,4)
    masks=[[0],*[list(range(2)) for _ in range(5)]]
    coarse,_=direct_model(parent,masks,bank,tensors,mean,std,alpha=.001,batch=4)
    coarse_error=reconstruction(coarse,parent,masks,bank,tensors,mean,std,4)['per_site'][0]['mse']
    compact,record=direct_model(parent,masks,bank,tensors,mean,std,alpha=1e-6,batch=4)
    errors=reconstruction(compact,parent,masks,bank,tensors,mean,std,4)
    # Positive ridge has bias even for exactly representable targets. Check the
    # near-zero weak-ridge limit, and explicitly retain the default-ridge floor.
    assert coarse_error<1e-6
    assert errors['per_site'][0]['mse']<1e-11 and errors['per_site'][0]['mse']<coarse_error
    for module in compact.modules():
        if isinstance(module,QuaternionConv2d):
            w=hamilton_kernel(module.kernel.double())
            torch.testing.assert_close(hamilton_kernel(project_hamilton_kernel(w)),w,rtol=0,atol=1e-12)


def test_positive_ridge_grail_does_not_fix_retained_identity():
    g=torch.tensor([[4.,1.],[1.,3.]],dtype=torch.float64)
    b=grail_map(g,[0],.001)
    assert b[0,0]<1 and b[1,0]>0
    assert float(abs(b[0,0]-1))>1e-5


@pytest.mark.parametrize('fraction,expected',[(.25,42034),(.5,19098),(.75,5090)])
def test_physical_compact_counts(fraction,expected):
    source=CifarCNN().eval()
    widths=[8,8,16,16,32,32]
    masks=[list(range(w-round(w*fraction))) for w in widths]
    model=plain(source,masks)
    assert sum(p.numel() for p in model.parameters())==expected


def test_forbidden_loader_split_and_archive_member_are_blocked(tmp_path):
    p=tmp_path/'split_indices.npz';np.savez(p,train=np.arange(3),test=np.arange(4))
    fake=tmp_path/'fake.tar'
    with tarfile.open(fake,'w') as tar:
        b=b'no real test data';info=tarfile.TarInfo('cifar-10-batches-py/test_batch');info.size=len(b);tar.addfile(info,io.BytesIO(b))
    with guarded_access():
        with pytest.raises(ForbiddenEvaluationData):require_split('test')
        with np.load(p) as z:
            assert len(z['train'])==3
            with pytest.raises(ForbiddenEvaluationData):z['test']
        with tarfile.open(fake) as tar:
            with pytest.raises(ForbiddenEvaluationData):tar.extractfile('cifar-10-batches-py/test_batch')
        from src.data.cifar_cached import load_cached_cifar
        with pytest.raises(ForbiddenEvaluationData):load_cached_cifar(Path('unused'))


def test_streaming_npz_materializes_only_requested_rows(tmp_path):
    data=np.arange(90,dtype=np.int16).reshape(10,3,3)
    p=tmp_path/'bank.npz';np.savez_compressed(p,images=data)
    chosen=npz_selected_rows(p,'images',[0,2,3,8])
    np.testing.assert_array_equal(chosen,data[[0,2,3,8]])


def test_mechanical_e0_boundary_and_missing_pairs():
    root=Path(__file__).resolve().parents[1]
    config=json.loads((root/'configs/go_no_go_e0.json').read_text())
    assert evaluate([],config['thresholds'])['decision_summary']=='PENDING'
    rows=[]
    for dataset in ('cifar','eurosat'):
        for seed in (2026,2027,2028):
            for method,correct in [('GRAIL+proj',800),('C_direct',810)]:
                rows.append(dict(dataset=dataset,seed=seed,method=method,fraction=.5,budget=0,
                                 selection='S1',repair_recipe='FT-low',label_setting='CE',
                                 validation_correct=correct,validation_n=1000))
    result=evaluate(rows,config['thresholds'])
    assert result['E0']['verdict']=='GO' and result['decision_summary']=='PENDING'
    rows[-1]['validation_correct']=809
    assert evaluate(rows,config['thresholds'])['decision_summary']=='STAY'
