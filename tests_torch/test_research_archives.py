import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from scripts.archive_go_no_go import create,restore,verify


def fixture(out):
    phase='E1';paths=[]
    for i in range(2):
        folder=out/phase/'cifar'/f'seed_{2026+i}'/'f_500'/'S2_C_direct'/'budget_001'
        folder.mkdir(parents=True)
        weights=b'fixture checkpoint '+bytes([i]);logits=b'fixture logits '+bytes([i])
        (folder/'model.pt').write_bytes(weights);(folder/'validation_logits.pt').write_bytes(logits)
        row={'phase':phase,'run_id':folder.relative_to(out).as_posix(),'seed':2026+i,
            'checkpoint_sha256':hashlib.sha256(weights).hexdigest(),'logits_sha256':hashlib.sha256(logits).hexdigest()}
        path=folder/'result.json';path.write_bytes((json.dumps(row)+'\r\n').encode());paths.append(path)
    (out/'completion_audit_E1.json').write_text(json.dumps({'status':'passed','rows':2}))
    return paths


def test_archive_is_deterministic_lossless_and_restores_exact_bytes(tmp_path):
    source=tmp_path/'source';paths=fixture(source);before={p:p.read_bytes() for p in paths}
    manifest=create(source,'E1',expected_rows=2);archive=source/'E1_records.zip';first=archive.read_bytes()
    create(source,'E1',expected_rows=2);assert first==archive.read_bytes()
    restored=tmp_path/'restored';restore(archive,restored)
    for path,content in before.items():
        assert path.read_bytes()==content and (restored/path.relative_to(source)).read_bytes()==content
    assert not list(restored.rglob('*.pt'))
    assert verify(archive)==manifest


def test_archive_rejects_changed_model_and_incomplete_phase(tmp_path):
    paths=fixture(tmp_path);paths[0].with_name('model.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):create(tmp_path,'E1',expected_rows=2)
    (tmp_path/'completion_audit_E1.json').write_text(json.dumps({'status':'passed','rows':1}))
    with pytest.raises(ValueError,match='not completely audited'):create(tmp_path,'E1',expected_rows=2)


def test_verify_rejects_a_changed_csv(tmp_path):
    fixture(tmp_path);create(tmp_path,'E1',expected_rows=2)
    csv_path=tmp_path/'E1_COMPLETED.csv';csv_path.write_bytes(b'changed table')
    with pytest.raises(ValueError,match='CSV hash mismatch'):verify(tmp_path/'E1_records.zip',csv_path)


def test_restore_refuses_conflicts_and_unsafe_archive_entries(tmp_path):
    source=tmp_path/'source';paths=fixture(source);create(source,'E1',expected_rows=2)
    target=tmp_path/'target';conflict=target/paths[0].relative_to(source)
    conflict.parent.mkdir(parents=True);conflict.write_bytes(b'preserve me')
    with pytest.raises(ValueError,match='refusing overwrite'):restore(source/'E1_records.zip',target)
    assert conflict.read_bytes()==b'preserve me'
    malicious=tmp_path/'malicious.zip';payload=b'bad'
    manifest={'phase':'E1','files':{'../escape.json':hashlib.sha256(payload).hexdigest()}}
    with zipfile.ZipFile(malicious,'w') as z:
        z.writestr('__manifest__.json',json.dumps(manifest));z.writestr('../escape.json',payload)
    with pytest.raises(ValueError,match='Unsafe archive path'):verify(malicious)
