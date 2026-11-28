"""Fresh exact compact Hamilton architectures and resumable source-recipe training."""
from copy import deepcopy
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.cnn_training import evaluate, prepare_batch, seed_everything
from src.grouping_repair_curve import (preserved_rng, save_snapshot, checked_snapshot,
                                       discarded_update_audit)
from src.models.cifar_resnet import CifarResNet20
from src.models.eurosat_cnn import make_fourband
from src.models.quaternion_conv_torch import QuaternionConv2d
from src.resnet_training import learning_rate
from src.trainable_map_repair import atomic_save
from scripts.resnet_component_reassembly_pilot import read, write


def fresh_model(dataset, baseline, hidden):
    """No source checkpoint, channel gather, projection or inherited weights."""
    if dataset == 'cifar10':
        return CifarResNet20('quaternion', baseline['real_widths'], baseline['quaternion_widths'],
                            baseline['classes'], hidden_widths=hidden)
    if dataset != 'eurosat':
        raise ValueError(dataset)
    model = make_fourband(baseline, 'quaternion')
    if len(hidden) != 3:
        raise ValueError('Expected three EuroSAT hidden widths')
    for block, width in zip(model.blocks, hidden):
        original = block[0]
        if width != original.out_channels:
            block[0] = QuaternionConv2d(original.in_channels, width)
            block[1] = nn.BatchNorm2d(4*width)
            block[3] = QuaternionConv2d(width, block[3].out_channels)
    return model


def train(model, tensors, labels, mean, std, config, seed, checkpoint, stop_path=None,
          on_epoch=lambda *args: None, after_batch=None):
    device = mean.device
    seed_everything(seed)
    if config['optimizer'] == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'],
                                    momentum=config['momentum'], weight_decay=config['weight_decay'])
        scheduler = None
    elif config['optimizer'] == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                      weight_decay=config['weight_decay'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config['epochs'], eta_min=config['minimum_learning_rate'])
    else:
        raise ValueError('Unregistered optimizer')
    scaler = torch.amp.GradScaler(device.type, enabled=config['mixed_precision'] and device.type == 'cuda')
    order = torch.Generator().manual_seed(seed+config['order_seed_offset'])
    augmentation = torch.Generator(device=device).manual_seed(seed+config['augment_seed_offset'])
    history, counts, best = [], {'attempted': 0, 'successful': 0}, None
    optimizer.register_step_post_hook(lambda *args: counts.__setitem__('successful', counts['successful']+1))

    def save():
        atomic_save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler else None, 'scaler': scaler.state_dict(),
            'config': config, 'seed': seed, 'history': history, 'counts': dict(counts), 'best': best,
            'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                    'order': order.get_state(), 'augmentation': augmentation.get_state()}}, checkpoint)

    if Path(checkpoint).exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['config'] != config or saved['seed'] != seed:
            raise ValueError('Scratch resume recipe changed')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        if scheduler: scheduler.load_state_dict(saved['scheduler'])
        history, best = saved['history'], saved['best']; counts.update(saved['counts'])
        rng = saved['rng']
        random.setstate(rng['python']); np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if device.type == 'cuda': torch.cuda.set_rng_state_all(rng['cuda'])
        order.set_state(rng['order']); augmentation.set_state(rng['augmentation'])
        del saved
    else:
        save()
    for epoch in range(len(history)+1, config['epochs']+1):
        if stop_path is not None and Path(stop_path).exists(): return model, history, counts, best, False
        start = time.perf_counter()
        if scheduler is None:
            for group in optimizer.param_groups: group['lr'] = learning_rate(config, epoch)
        lr = optimizer.param_groups[0]['lr']
        model.train(); loss_sum, correct, previous = 0., 0, counts['successful']
        for index in torch.randperm(len(tensors['train']), generator=order).split(config['batch_size']):
            index = index.to(device)
            x = prepare_batch(tensors['train'][index], mean, std, True, augmentation)
            y = labels['train'][index]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=scaler.is_enabled()):
                outputs = model(x); loss = F.cross_entropy(outputs, y)
            if not bool(torch.isfinite(loss)): raise RuntimeError('Nonfinite scratch loss')
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            counts['attempted'] += 1
            loss_sum += float(loss.detach())*len(index)
            correct += int((outputs.detach().argmax(1) == y).sum())
            if after_batch is not None: after_batch(counts['attempted'])
            if stop_path is not None and Path(stop_path).exists(): return model, history, counts, best, False
        if counts['successful'] == previous: raise RuntimeError('All scratch epoch updates skipped')
        scores = {s: evaluate(model, tensors[s], labels[s], mean, std, config['batch_size'])[0]
                  for s in ('validation', 'check_calibration')}
        if not all(np.isfinite(v['cross_entropy']) for v in scores.values()):
            raise RuntimeError('Nonfinite scratch evaluation')
        if best is None or scores['validation']['cross_entropy'] < best['metrics']['validation']['cross_entropy']:
            best = {'epoch': epoch, 'metrics': scores,
                    'model': {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}}
        # Epoch-wise cosine as in the EuroSAT parent; the SGD schedule uses epoch LR directly.
        if scheduler: scheduler.step()
        row = {'epoch': epoch, 'learning_rate': lr, 'learning_rate_end': optimizer.param_groups[0]['lr'],
               'train_augmented_loss': loss_sum/len(tensors['train']),
               'train_augmented_accuracy': correct/len(tensors['train']), **scores,
               'epoch_seconds_including_evaluation': time.perf_counter()-start,
               'attempted_updates': counts['attempted'], 'successful_updates': counts['successful']}
        history.append(row); save(); on_epoch(row, dict(counts))
    return model.eval(), history, counts, best, True


def trajectory(model, reload_model, tensors, labels, mean, std, config, seed, folder,
               snapshots, stop_path=None, progress=lambda *args: None, after_batch=None):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    if snapshots[0] != 0 or snapshots[-1] != config['epochs'] or sorted(set(snapshots)) != snapshots:
        raise ValueError('Invalid scratch snapshot schedule')
    if (folder/'result.json').exists():
        result = read(folder/'result.json')
        if result['config'] != config or result['seed'] != seed or result['snapshot_epochs'] != snapshots:
            raise ValueError('Completed scratch recipe changed')
        for ep in snapshots: checked_snapshot(folder/f'epoch_{ep:03d}')
        checked_snapshot(folder/'selected_validation_ce')
        with preserved_rng():
            final = reload_model(folder/f"epoch_{config['epochs']:03d}"/'model.pt')
            save_snapshot(final, reload_model, tensors, labels, mean, std, config['batch_size'],
                          folder/f"epoch_{config['epochs']:03d}", config['epochs'], result['optimizer_counts'])
        return result
    save_snapshot(model, reload_model, tensors, labels, mean, std, config['batch_size'],
                  folder/'epoch_000', 0, {'attempted': 0, 'successful': 0})
    if not (folder/'discarded_update_audit.json').exists():
        write(folder/'discarded_update_audit.json', discarded_update_audit(model, tensors, labels, mean, std))
    last = folder/'last.pt'
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['config'] != config or saved['seed'] != seed: raise ValueError('Scratch resume recipe changed')
        model.load_state_dict(saved['model'])
        ep = len(saved['history'])
        if ep in snapshots:
            save_snapshot(model, reload_model, tensors, labels, mean, std, config['batch_size'],
                          folder/f'epoch_{ep:03d}', ep, saved['counts'])
        del saved
    def on_epoch(row, counts):
        if row['epoch'] in snapshots:
            save_snapshot(model, reload_model, tensors, labels, mean, std, config['batch_size'],
                          folder/f"epoch_{row['epoch']:03d}", row['epoch'], counts)
        progress(row, counts)
    model, history, counts, best, complete = train(model, tensors, labels, mean, std, config,
        seed, last, stop_path, on_epoch, after_batch)
    if not complete: return None
    primary = [checked_snapshot(folder/f'epoch_{ep:03d}') for ep in snapshots]
    with preserved_rng():
        selected = deepcopy(model); selected.load_state_dict(best['model'])
        selected_counts = {'attempted': history[best['epoch']-1]['attempted_updates'],
                           'successful': history[best['epoch']-1]['successful_updates']}
        secondary = save_snapshot(selected, reload_model, tensors, labels, mean, std,
            config['batch_size'], folder/'selected_validation_ce', best['epoch'], selected_counts,
            expected_scores=best['metrics'])
    result = {'seed': seed, 'config': config, 'snapshot_epochs': snapshots, 'snapshots': primary,
              'history': history, 'optimizer_counts': counts, 'secondary_selected': secondary,
              'primary_checkpoint': 'fixed_final_epoch', 'secondary_checkpoint': 'minimum_validation_ce_epochs_1_to_final',
              'real_trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'test_evaluated': False, 'pretrained_weights_used': False}
    write(folder/'result.json', result)
    return result
