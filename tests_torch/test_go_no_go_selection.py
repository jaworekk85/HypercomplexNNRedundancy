import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from src.compression import multilayer as old
from src.cnn_training import prepare_batch
from src.go_no_go_selection import taylor_fo, check_importance, DegenerateTaylorImportance
from tests_torch.test_go_no_go import fixture


def test_taylor_matches_individual_identity_gate_derivative_and_preserves_parent():
    parent, tensors, mean, std = fixture()
    before = {k:v.clone() for k,v in parent.state_dict().items()}
    config = json.loads(Path('configs/go_no_go_e0.json').read_text())['S5']
    config = {**config,'batch_size':4}
    result = taylor_fo(parent,tensors['fit'],mean,std,2026,config)
    assert result['true_labels_used'] is False and result['gates'] == 1.
    assert all(torch.equal(v,before[k]) for k,v in parent.state_dict().items())
    assert all(p.requires_grad for p in parent.parameters())
    layer = old.consumer(parent,old.sites(parent)[0])
    expected = torch.zeros(2,dtype=torch.float64)
    for images in tensors['fit'].split(4):
        x = prepare_batch(images,mean,std)
        with torch.no_grad():pseudo = parent(x).argmax(1)
        gate = torch.ones(8,requires_grad=True)
        handle = layer.register_forward_pre_hook(lambda module,args:(args[0]*gate.view(1,-1,1,1),))
        try:
            loss = F.cross_entropy(parent(x),pseudo)
            derivative, = torch.autograd.grad(loss,gate)
            expected += derivative.double().reshape(4,2).sum(0).square()/3
        finally:handle.remove()
    torch.testing.assert_close(torch.tensor(result['sites'][0]['scores']),expected.float(),rtol=1e-5,atol=1e-15)


def test_taylor_stops_above_ten_percent_zero_and_on_constant_or_nonfinite():
    for scores in ([0.,0.,1.,2.,3.,4.,5.,6.,7.,8.],[1.,1.,1.],[1.,float('nan')]):
        with pytest.raises(DegenerateTaylorImportance):check_importance(torch.tensor(scores))
    assert check_importance(torch.tensor([0.,1.,2.,3.,4.,5.,6.,7.,8.,9.]))['status']=='passed'
