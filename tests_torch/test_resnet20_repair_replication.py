"""Scientific checks for the new topology adapter, using synthetic images only."""
from copy import deepcopy

import torch

from src.attribution_ablation import without_readout_compensation
from src.models.cifar_resnet import CifarResNet20
from src.models.quaternion_conv_torch import hamilton_kernel
from src.compression.component_reassembly import project_hamilton_kernel
from src.resnet20_repair_replication import (masks_for_parent, compact_model,
    teacher_bank, projected_grail, direct_fit, check_errors)


def test_resnet_fixed_mask_fit_and_readout_ablation():
    torch.set_num_threads(2)
    torch.manual_seed(44)
    parent = CifarResNet20('quaternion', quaternion_widths=(2, 2, 2)).eval()
    full = [list(range(2)) for _ in parent.blocks]
    images = torch.randint(0, 256, (8, 3, 8, 8), dtype=torch.uint8)
    tensors = {'fit': images[:6], 'check_calibration': images[6:]}
    mean, std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    identity = compact_model(parent, full)
    assert torch.equal(parent(images.float()/255), identity(images.float()/255))
    kernel = parent.blocks[0].conv2.kernel.detach().double()
    torch.testing.assert_close(project_hamilton_kernel(hamilton_kernel(kernel)), kernel, atol=1e-12, rtol=0)
    masks = masks_for_parent(parent)
    bank = teacher_bank(parent, tensors, mean, std, 2)
    none = compact_model(parent, masks)
    grail, _ = projected_grail(parent, masks, bank)
    direct, fits = direct_fit(grail, bank, tensors, mean, std, batch=2)
    assert len(fits) == 10
    assert all(r['fit_direct_regularized_objective'] <= r['fit_prior_sse']+1e-7*max(1., r['fit_prior_sse']) for r in fits)
    ablated = without_readout_compensation(direct, none)
    assert torch.equal(ablated.readout.weight, none.readout.weight)
    for name, value in direct.state_dict().items():
        if not name.startswith('readout.'):
            assert torch.equal(value, ablated.state_dict()[name])
    for name, value in parent.state_dict().items():
        if '.conv1.' not in name and '.bn1.' not in name and '.conv2.' not in name:
            assert torch.equal(value, none.state_dict()[name])
    assert all(block.conv1.out_channels == 1 for block in none.blocks)
    assert len({sum(p.numel() for p in m.parameters()) for m in (none, grail, direct, ablated)}) == 1
    assert all(torch.isfinite(p).all() for p in direct.parameters())
    assert check_errors(direct, bank, tensors, mean, std, 2)['pooled_mse'] >= 0
