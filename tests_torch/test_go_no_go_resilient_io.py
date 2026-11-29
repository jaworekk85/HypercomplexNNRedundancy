import ctypes
import os
from pathlib import Path
import threading
import time
from unittest.mock import patch

import pytest

from src.go_no_go_resilient_io import retry,sharing_retry


def win_error(code):
    exc=PermissionError('synthetic sharing violation');exc.winerror=code
    return exc


def test_retry_transient_errors_without_replacing_payload():
    attempts=[]
    def operation():
        attempts.append(1)
        if len(attempts)<3:raise win_error(32)
        return b'exact original payload'
    assert retry(operation,interval=.001)==b'exact original payload'
    assert len(attempts)==3


def test_persistent_or_unrelated_errors_propagate():
    with pytest.raises(PermissionError):retry(lambda:(_ for _ in ()).throw(win_error(5)),timeout=0)
    with pytest.raises(PermissionError):retry(lambda:(_ for _ in ()).throw(PermissionError('not a Windows sharing error')))
    with pytest.raises(ValueError):retry(lambda:(_ for _ in ()).throw(ValueError('scientific check failure')))


@pytest.mark.skipif(os.name!='nt',reason='Actual Windows file-sharing regression')
def test_atomic_replace_succeeds_after_windows_reader_releases_file(tmp_path):
    target=tmp_path/'state.json';target.write_text('old')
    source=tmp_path/'state.json.tmp';source.write_text('new')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_void_p]
    kernel.CreateFileW.restype=ctypes.c_void_p
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.CreateFileW(str(target),0x80000000,1,None,3,0,None)
    assert handle not in (None,ctypes.c_void_p(-1).value)
    closed=threading.Event()
    def release():
        time.sleep(.15);kernel.CloseHandle(handle);closed.set()
    thread=threading.Thread(target=release);thread.start()
    try:
        with sharing_retry(tmp_path,timeout=2):source.replace(target)
        assert target.read_text()=='new' and not source.exists()
    finally:
        thread.join()
        if not closed.is_set():kernel.CloseHandle(handle)


def test_retry_does_not_extend_to_other_studies(tmp_path):
    root=tmp_path/'pilot';root.mkdir();outside=tmp_path/'frozen.txt'
    calls=[]
    def denied(source,target):calls.append(1);raise win_error(5)
    with patch.object(Path,'replace',denied):
        with sharing_retry(root,timeout=2):
            with pytest.raises(PermissionError):outside.replace(tmp_path/'another.txt')
    assert len(calls)==1
