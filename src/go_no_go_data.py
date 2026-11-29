"""Allowlisted data access for the v2 pilot. Never materialize official test rows."""
from contextlib import contextmanager
import json
from pathlib import Path
import pickle
import tarfile
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from src.data.cifar_cached import ARCHIVE_SHA256, file_sha256

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = frozenset(('train', 'validation', 'fit', 'check_calibration'))


class ForbiddenEvaluationData(RuntimeError):
    pass


def require_split(name):
    if name not in ALLOWED:
        raise ForbiddenEvaluationData('Pilot forbids this split/dataset: '+str(name))


@contextmanager
def test_guard():
    """Block legacy CIFAR test-reading loader and explicit forbidden archive keys."""
    original_tar, original_zip, original_load = tarfile.TarFile.extractfile, zipfile.ZipFile.open, np.load
    def allowed(name):
        value = str(getattr(name, 'name', getattr(name, 'filename', name))).lower()
        if any(x in value for x in ('test_batch', 'test.npy', 'cifar10.1', 'cifar-10.1', 'cifar_10_1')):
            raise ForbiddenEvaluationData('Forbidden pilot data access: '+value)
    def extract(source, member, *args, **kwargs):
        allowed(member)
        return original_tar(source, member, *args, **kwargs)
    def opening(source, member, *args, **kwargs):
        allowed(member)
        return original_zip(source, member, *args, **kwargs)
    def forbidden(*args, **kwargs):
        raise ForbiddenEvaluationData('Legacy loader reads official test; use allowlisted pilot loader')
    class GuardedNpz:
        def __init__(self, value): self.value = value
        def __getitem__(self, key):
            if 'test' in str(key).lower():
                raise ForbiddenEvaluationData('Forbidden test partition access')
            return self.value[key]
        def __getattr__(self, name): return getattr(self.value, name)
        def __enter__(self): return self
        def __exit__(self, *args): self.value.close()
    def loading(path, *args, **kwargs):
        allowed(path)
        value = original_load(path, *args, **kwargs)
        return GuardedNpz(value) if isinstance(value, np.lib.npyio.NpzFile) else value
    with patch.object(tarfile.TarFile, 'extractfile', extract), patch.object(zipfile.ZipFile, 'open', opening), \
         patch('src.data.cifar_cached.load_cached_cifar', forbidden), patch.object(np, 'load', loading):
        yield


def npz_selected_rows(path, member, requested):
    """Stream a .npy member forward, returning requested rows only.

    ZIP decompression may skip intervening bytes; no excluded image/label is
    returned or instantiated as a NumPy row. No test member/loader is opened.
    """
    rows = np.asarray(requested, dtype=np.int64)
    if not len(rows) or list(rows) != sorted(set(rows.tolist())) or rows[0] < 0:
        raise ValueError('Expected sorted unique allowed rows')
    with zipfile.ZipFile(path) as archive, archive.open(member+'.npy') as handle:
        version = np.lib.format.read_magic(handle)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(handle) if version == (1, 0)
                                  else np.lib.format.read_array_header_2_0(handle))
        if fortran or dtype.hasobject or rows[-1] >= shape[0]:
            raise ValueError('Unsupported/invalid source array')
        offset = handle.tell()
        stride = int(np.prod(shape[1:], dtype=np.int64))*dtype.itemsize
        result = np.empty((len(rows), *shape[1:]), dtype=dtype)
        first = 0
        while first < len(rows):
            end = first+1
            while end < len(rows) and rows[end] == rows[end-1]+1:
                end += 1
            handle.seek(offset+int(rows[first])*stride)
            raw = handle.read((end-first)*stride)
            if len(raw) != (end-first)*stride:
                raise ValueError('Truncated source array')
            result[first:end] = np.frombuffer(raw, dtype=dtype).reshape((end-first, *shape[1:]))
            first = end
    return result


def load_allowed(dataset, device='cpu'):
    if dataset not in ('cifar', 'eurosat'):
        raise ForbiddenEvaluationData('No additional dataset allowed: '+str(dataset))
    if dataset == 'cifar':
        archive = ROOT/'.cache/keras/datasets/cifar-10-batches-py-target_archive'
        if file_sha256(archive) != ARCHIVE_SHA256:
            raise ValueError('CIFAR training archive hash changed')
        images, labels = [], []
        with tarfile.open(archive, 'r:gz') as source:
            for number in range(1, 6):
                member = f'cifar-10-batches-py/data_batch_{number}'
                with source.extractfile(member) as handle:
                    bank = pickle.load(handle, encoding='bytes')
                images.append(bank[b'data'].reshape(-1, 3, 32, 32))
                labels.append(np.asarray(bank[b'labels'], dtype=np.int64))
        images, labels = np.concatenate(images), np.concatenate(labels)
        directory = ROOT/'results/cifar_cnn'
    else:
        directory = ROOT/'.cache/eurosat/prepared'
    with np.load(directory/'split_indices.npz') as source:
        # Do not request source['test'].
        indices = {name: source[name] for name in ('train', 'validation', 'calibration')}
    ids = {'train': indices['train'], 'validation': indices['validation'],
           'fit': indices['calibration'][::2], 'check_calibration': indices['calibration'][1::2]}
    if sum(len(set(v.tolist())) for v in ids.values()) != len(set().union(*(set(v.tolist()) for v in ids.values()))):
        raise ValueError('Allowed split overlap')
    if len(ids['fit']) != 500 or len(ids['check_calibration']) != 500 or len(ids['validation']) != 1000:
        raise ValueError('Unexpected pilot partition')
    if dataset == 'eurosat':
        selected = sorted(set().union(*(set(v.tolist()) for v in ids.values())))
        images = npz_selected_rows(directory/'eurosat_nrgb.npz', 'images', selected)
        if int(images.max()) > np.iinfo(np.int16).max:
            raise ValueError('Allowed EuroSAT rows cannot be represented losslessly as int16')
        images = images.astype(np.int16)
        location = {row:i for i,row in enumerate(selected)}
        tensors = {k: torch.as_tensor(images[[location[int(i)] for i in rows]], device=device) for k,rows in ids.items()}
        labelled = sorted(set(ids['train'].tolist()) | set(ids['validation'].tolist()))
        labels = npz_selected_rows(directory/'eurosat_nrgb.npz', 'labels', labelled)
        location = {row:i for i,row in enumerate(labelled)}
        targets = {k: torch.as_tensor(labels[[location[int(i)] for i in ids[k]]], device=device) for k in ('train','validation')}
    else:
        tensors = {k:torch.as_tensor(images[v], device=device) for k,v in ids.items()}
        targets = {k:torch.as_tensor(labels[ids[k]], device=device) for k in ('train','validation')}
    stats = json.loads((directory/'data.json').read_text())['statistics']
    mean, std = [torch.tensor(stats[k], device=device).reshape(1,-1,1,1) for k in ('mean','std')]
    return tensors, targets, mean, std
