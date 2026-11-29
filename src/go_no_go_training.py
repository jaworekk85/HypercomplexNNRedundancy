"""Validation-only adapter around the frozen epoch-resumable repair loop.

The AST edit changes exactly one evaluation-split tuple. Optimizer, losses,
AMP, pairing and resume machinery are reused. Frozen source is never edited.
An optional scheduler adapter supplies epoch-wise parent/scratch LR schedules.
"""
import ast
import inspect
import math
from unittest.mock import patch

import torch

import src.trainable_map_repair as original


def validation_repair():
    tree=ast.parse(inspect.getsource(original.repair));changes=0
    for node in ast.walk(tree):
        if isinstance(node,ast.For) and isinstance(node.iter,ast.Tuple):
            values=[n.value if isinstance(n,ast.Constant) else None for n in node.iter.elts]
            if values==['validation','check_calibration']:
                node.iter.elts=node.iter.elts[:1];changes+=1
    if changes!=1:raise AssertionError('Frozen repair adapter expected exactly one evaluation tuple')
    tree=ast.fix_missing_locations(tree);space=vars(original).copy()
    exec(compile(tree,inspect.getfile(original.repair)+'[validation-only]','exec'),space)
    return space['repair']


def epoch_lr(base,minimum,total,epoch):
    return minimum+.5*(base-minimum)*(1+math.cos(math.pi*epoch/total))


def repair(model,tensors,labels,mean,std,recipe,seed,checkpoint,stop_path=None,on_epoch=None,after_batch=None):
    loop=validation_repair()
    if recipe.get('schedule','step_cosine')=='step_cosine':
        return loop(model,tensors,labels,mean,std,recipe,seed,checkpoint,stop_path,on_epoch,after_batch)
    batches=(len(tensors['train'])+recipe['batch_size']-1)//recipe['batch_size']
    schedule=recipe['epoch_schedule'];offset=schedule.get('offset',0)
    initial=recipe['learning_rate']
    def construct(optimizer,**kwargs):
        # LambdaLR performs the same epoch-boundary LR updates as the parent.
        def multiplier(step):
            return epoch_lr(schedule['base'],schedule['minimum'],schedule['total'],offset+step//batches)/initial
        return torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=multiplier)
    with patch('src.trainable_map_repair.torch.optim.lr_scheduler.CosineAnnealingLR',construct):
        return loop(model,tensors,labels,mean,std,recipe,seed,checkpoint,stop_path,on_epoch,after_batch)
