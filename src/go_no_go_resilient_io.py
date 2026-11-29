"""Operational retry for transient Windows sharing failures; no numerical edits."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch


def transient(exc):
    return isinstance(exc,PermissionError) and getattr(exc,'winerror',None) in (5,32,33)


def retry(operation, *, timeout=10., interval=.05, on_retry=lambda exc,attempt:None):
    started=time.monotonic();attempt=0
    while True:
        try:return operation()
        except PermissionError as exc:
            if not transient(exc) or time.monotonic()-started>=timeout:raise
            attempt+=1;on_retry(exc,attempt);time.sleep(interval)


@contextmanager
def sharing_retry(root,timeout=10.):
    """Restrict retries to the current pilot's outputs; all other errors propagate.

    Each numerical write is retried with identical source/destination/payload.
    Old registered modules, configs, checkpoints and GO rules are not changed.
    """
    root=Path(root).resolve();replace=Path.replace;write_text=Path.write_text
    def contained(path):return Path(path).resolve().is_relative_to(root)
    def note(path,exc,attempt):
        print(f'IO RETRY {attempt}: {path}: {exc}',file=sys.stderr,flush=True)
    def replacing(source,target):
        operation=lambda:replace(source,target)
        if not contained(source) or not contained(target):return operation()
        return retry(operation,timeout=timeout,on_retry=lambda e,n:note(target,e,n))
    def writing(path,*args,**kwargs):
        operation=lambda:write_text(path,*args,**kwargs)
        if not contained(path):return operation()
        return retry(operation,timeout=timeout,on_retry=lambda e,n:note(path,e,n))
    with patch.object(Path,'replace',replacing),patch.object(Path,'write_text',writing):yield
