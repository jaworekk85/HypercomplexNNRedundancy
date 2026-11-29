"""Export closed phases as one CSV and a lossless, hash-verified metadata ZIP.

Raw local files and frozen numerical sources are never removed or changed.
Checkpoints/logits remain separate local assets, as they were before packaging.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import zipfile

ROOT=Path(__file__).resolve().parents[1]
EXPECTED={'E1':360,'E2':378,'E3':72}
COLUMNS=('phase','dataset','architecture','seed','fraction','selection','random_draw','method',
    'repair_recipe','budget','label_setting','validation_accuracy','validation_ce',
    'CHECK_reconstruction_error','projected_away_energy','real_parameters','wall_seconds','gpu_hours',
    'native_wall_seconds','reused_exact_condition','run_id','artifact_run_id','checkpoint_sha256','logits_sha256')


def digest(data):return hashlib.sha256(data).hexdigest()


def allowed(name,phase):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or p.suffix!='.json':return False
    return name.startswith((phase+'/','native/','E1_masks/','source_training_cost/')) or name=='completion_audit_'+phase+'.json'


def verify(path,csv_path=None):
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate archive paths')
        manifest=json.loads(archive.read('__manifest__.json'))
        if manifest['phase'] not in EXPECTED:raise ValueError('Unknown phase')
        if set(names)!=set(manifest['files'])|{'__manifest__.json'}:raise ValueError('Unregistered archive entries')
        for name,expected in manifest['files'].items():
            if not allowed(name,manifest['phase']):raise ValueError('Unsafe archive path: '+name)
            if digest(archive.read(name))!=expected:raise ValueError('Archive hash mismatch: '+name)
        if archive.testzip() is not None:raise ValueError('Archive CRC mismatch')
        if csv_path is not None and digest(Path(csv_path).read_bytes())!=manifest['csv_sha256']:
            raise ValueError('Completed CSV hash mismatch')
        return manifest


def create(out,phase,expected_rows=None):
    out=Path(out);expected_rows=EXPECTED[phase] if expected_rows is None else expected_rows
    audit_path=out/('completion_audit_'+phase+'.json')
    audit=json.loads(audit_path.read_text())
    if audit['status']!='passed' or audit['rows']!=expected_rows:raise ValueError('Phase is not completely audited')
    paths=sorted((out/phase).glob('*/seed_*/f_*/*/budget_*/result.json'))
    rows=[json.loads(p.read_text()) for p in paths]
    if len(rows)!=expected_rows or len({r['run_id'] for r in rows})!=expected_rows:raise ValueError('Missing/duplicate phase results')
    for row in rows:
        if row['phase']!=phase:raise ValueError('Phase mismatch')
        folder=out/row.get('artifact_run_id',row['run_id'])
        for name,key in [('model.pt','checkpoint_sha256'),('validation_logits.pt','logits_sha256')]:
            if digest((folder/name).read_bytes())!=row[key]:raise ValueError('Completed artifact changed: '+str(folder/name))
    extras=[audit_path]+sorted((out/'native').glob('*/seed_*/f_*/*/native.json'))
    if phase=='E1':extras+=sorted((out/'E1_masks').glob('*/seed_*/f_*/*.json'))
    else:extras+=sorted((out/'source_training_cost').glob('*/seed_*.json'))
    for path in extras:
        if path.name=='native.json' and digest(path.with_name('native.pt').read_bytes())!=json.loads(path.read_text())['sha256']:
            raise ValueError('Native checkpoint changed')
    payload={p.relative_to(out).as_posix():p.read_bytes() for p in paths+extras}
    table=io.StringIO(newline='');writer=csv.DictWriter(table,fieldnames=COLUMNS);writer.writeheader()
    for row in sorted(rows,key=lambda r:r['run_id']):writer.writerow({k:row.get(k) for k in COLUMNS})
    csv_bytes=table.getvalue().encode('utf-8')
    manifest={'format_version':1,'phase':phase,'rows':len(rows),'completion_audit':audit,
        'files':{name:digest(data) for name,data in sorted(payload.items())},
        'csv_sha256':digest(csv_bytes),'weights_and_logits_included':False,
        'note':'Exact original JSON bytes. Raw local paths are preserved. Shared native fit costs are counted once, not once per endpoint.'}
    archive_path=out/(phase+'_records.zip');temporary=archive_path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        content={**payload,'__manifest__.json':(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()}
        for name,data in sorted(content.items()):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16
            archive.writestr(info,data,compresslevel=9)
    if verify(temporary)!=manifest:raise AssertionError('Archive replay mismatch')
    for name,data in payload.items():
        if (out/name).read_bytes()!=data:raise ValueError('Source metadata changed while packaging: '+name)
    if archive_path.exists() and archive_path.read_bytes()!=temporary.read_bytes():
        raise ValueError('Existing closed archive differs; refusing overwrite')
    temporary.replace(archive_path)
    csv_path=out/(phase+'_COMPLETED.csv');csv_temp=csv_path.with_suffix('.csv.tmp');csv_temp.write_bytes(csv_bytes);csv_temp.replace(csv_path)
    verify(archive_path,csv_path)
    print(f'{phase}: {len(rows)} rows, {len(payload)} JSON records, {archive_path.stat().st_size/1024:.0f} KiB ZIP; all hashes verified.')
    return manifest


def restore(path,out):
    out=Path(out).resolve();manifest=verify(path)
    with zipfile.ZipFile(path) as archive:
        for name in manifest['files']:
            target=(out/name).resolve()
            if not target.is_relative_to(out):raise ValueError('Restoration would escape output directory')
            data=archive.read(name)
            if target.exists():
                if target.read_bytes()!=data:raise ValueError('Existing record differs; refusing overwrite: '+name)
            else:
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('create','verify','restore'))
    parser.add_argument('phase',choices=tuple(EXPECTED));args=parser.parse_args()
    out=ROOT/'results/go_no_go';path=out/(args.phase+'_records.zip')
    if args.action=='create':create(out,args.phase)
    elif args.action=='restore':restore(path,out);print('Restored exact metadata; checkpoints/data must be supplied separately.')
    else:manifest=verify(path,out/(args.phase+'_COMPLETED.csv'));print('Verified CSV and',len(manifest['files']),'records.')
