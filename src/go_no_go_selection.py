"""Whole-unit selection helpers for the user-approved go/no-go pilot.

S5 is Taylor-FO (Molchanov et al., 2019) with teacher pseudo-labels.
This module is separate from the already frozen E0 implementation.
"""
import torch
from torch.nn import functional as F

from src.cnn_training import prepare_batch, seed_everything
from src.compression import multilayer as old


class DegenerateTaylorImportance(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__('S5 importance failed its preregistered numerical checks: '+str(report))


def check_importance(scores, absolute=1e-24, relative=1e-12, maximum_zero_fraction=.1):
    scores = scores.detach().cpu().double()
    finite = bool(torch.isfinite(scores).all())
    peak = float(scores.max()) if len(scores) else 0.
    threshold = max(absolute, relative*peak)
    zero_fraction = float((scores <= threshold).double().mean()) if len(scores) else 1.
    constant = not len(scores) or float(scores.max()-scores.min()) <= relative*max(peak,1e-30)
    result = {'scores':scores.tolist(), 'finite':finite, 'zero_threshold':threshold,
              'numerically_zero_fraction':zero_fraction, 'constant':constant,
              'status':'passed' if finite and not constant and zero_fraction <= maximum_zero_fraction else 'failed'}
    if result['status'] != 'passed':raise DegenerateTaylorImportance(result)
    return result


def taylor_fo(parent, fit_images, mean, std, seed, config):
    """Identity gates, no true labels, mean minibatch squared grouped CE gradient.

    Gate order is component-blocked, exactly as in QuaternionConv2d. All six
    gates are simultaneously one, so every derivative is at the original net.
    No teacher weight or BN buffer is updated. The caller must retain any
    DegenerateTaylorImportance.report and stop rather than silently substitute.
    """
    if parent.kind != 'quaternion':raise ValueError('Grouped quaternion S5 required')
    if config['loss'] != 'cross_entropy_teacher_argmax' or config['gate'] != 1.:
        raise ValueError('Only the user-approved S5 definition is allowed')
    seed_everything(seed)
    training = parent.training
    flags = [p.requires_grad for p in parent.parameters()]
    handles = []
    try:
        parent.eval()
        for p in parent.parameters():p.requires_grad_(False)
        batches = list(fit_images.split(config['batch_size']))
        pseudo = []
        with torch.no_grad():
            for images in batches:
                pseudo.append(parent(prepare_batch(images,mean,std)).argmax(1))
        gates = []
        for site in old.sites(parent):
            width = old.units(parent,site)
            gate = torch.ones(4*width, device=mean.device, requires_grad=True)
            gates.append(gate)
            def apply_gate(module, args, gate=gate):
                shape = (1,-1,1,1) if args[0].ndim == 4 else (1,-1)
                return (args[0]*gate.view(*shape), *args[1:])
            handles.append(old.consumer(parent,site).register_forward_pre_hook(apply_gate))
        accumulated = [torch.zeros(g.numel()//4,dtype=torch.float64,device='cpu') for g in gates]
        for images, target in zip(batches,pseudo):
            logits = parent(prepare_batch(images,mean,std))
            loss = F.cross_entropy(logits,target)
            gradients = torch.autograd.grad(loss,gates)
            for total, gradient in zip(accumulated,gradients):
                grouped = gradient.detach().double().reshape(4,-1).sum(0)
                total.add_(grouped.square().cpu())
        reports = []
        for index,total in enumerate(accumulated):
            try:
                reports.append(check_importance(total/len(batches),config['zero_absolute'],
                    config['zero_relative'],config['stop_zero_fraction_above']))
            except DegenerateTaylorImportance as exc:
                exc.report['site_index'] = index
                exc.report['completed_site_checks'] = reports
                raise
        return {'criterion':'Taylor-FO (Molchanov et al., 2019) with teacher pseudo-labels',
                'gates':1.,'loss':'cross_entropy_teacher_argmax','true_labels_used':False,
                'fit_images':len(fit_images),'batch_size':config['batch_size'],
                'minibatches':len(batches),'seed':seed,'sites':reports}
    finally:
        for handle in handles:handle.remove()
        for parameter,flag in zip(parent.parameters(),flags):parameter.requires_grad_(flag)
        parent.train(training)
