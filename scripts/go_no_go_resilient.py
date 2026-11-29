"""Resume frozen pilot phases using a registered operational Windows I/O adapter."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.go_no_go_resilient_io import sharing_retry

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/go_no_go'


def register_recovery():
    from scripts.go_no_go_e0 import CONFIG,register,read,write,now
    from scripts.go_no_go_followup import pin,check_row
    from src.data.cifar_cached import file_sha256
    config=read(ROOT/CONFIG);register(config);pin(config)
    sources=['scripts/go_no_go_resilient.py','src/go_no_go_resilient_io.py','tests_torch/test_go_no_go_resilient_io.py']
    definition={'source_hashes':{p:file_sha256(ROOT/p) for p in sources},
        'original_E0_protocol_sha256':file_sha256(OUT/'protocol.json'),
        'original_followup_protocol_sha256':file_sha256(OUT/'followup_protocol.json'),
        'operation':'Retry identical pilot-output Path.replace/write_text on transient WinError5/32/33, up to10seconds.',
        'numerical_sources_modified':False,'scientific_conditions_changed':False}
    path=OUT/'recovery_io_protocol.json'
    if path.exists() and read(path)!=definition:raise RuntimeError('Operational recovery registration changed')
    if not path.exists():write(path,definition)
    rows=[read(p) for phase in ('E0','E1','E2','E3') for p in (OUT/phase).glob('*/seed_*/f_*/*/budget_*/result.json')]
    for row in rows:check_row(OUT,row)
    natives=list((OUT/'E0').glob('*/seed_*/f_*/*/native.json'))
    for path in natives:
        if file_sha256(path.with_name('native.pt'))!=read(path)['sha256']:raise RuntimeError('Native checkpoint changed')
    write(OUT/'recovery_preflight.json',{'status':'passed','completed_results_verified':len(rows),
        'result_artifact_hashes':2*len(rows),'native_checkpoints_verified':len(natives),
        'frozen_E0_and_followup_definitions_verified':True,'utc':now()})
    return config


def phase_run(phase):
    from scripts.go_no_go_e0 import CONFIG,read,run
    if phase=='E0':run(read(ROOT/CONFIG))
    else:
        from scripts.go_no_go_followup import run as followup
        followup(phase)


def queue():
    from scripts.go_no_go_e0 import read,write,now
    register_recovery()
    def state(**fields):write(OUT/'night_queue_state.json',{'pid':os.getpid(),'operational_adapter':'resilient_io',**fields,'updated_utc':now()})
    try:
        for phase in ('E0','E1','E2','E3'):
            if (OUT/'STOP').exists():raise InterruptedError('User STOP')
            if (OUT/('completion_audit_'+phase+'.json')).exists():continue
            state(status='running',phase=phase)
            print('RESUME '+phase+' '+now(),flush=True)
            with (OUT/(phase+'_resilient.log')).open('a',encoding='utf-8') as stdout,(OUT/(phase+'_resilient.err')).open('a',encoding='utf-8') as stderr:
                command=[sys.executable,'-u','-B','-m','scripts.go_no_go_resilient','--phase',phase]
                result=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,
                    creationflags=0x08000000 if os.name=='nt' else 0)
            if result.returncode:raise RuntimeError(f'{phase} exited{result.returncode}; see {phase}_resilient.err')
            if not (OUT/('completion_audit_'+phase+'.json')).exists():raise RuntimeError('Missing audit for '+phase)
            print('COMPLETE '+phase+' '+now(),flush=True)
        state(status='completed',pending=['lower-priority label axis','lower-priority Track B'])
    except BaseException as exc:
        state(status='paused' if isinstance(exc,InterruptedError) else 'failed',exception=repr(exc));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare',action='store_true');modes.add_argument('--queue',action='store_true')
    modes.add_argument('--phase',choices=('E0','E1','E2','E3'))
    args=parser.parse_args()
    with sharing_retry(OUT):
        if args.prepare:register_recovery()
        elif args.queue:queue()
        else:phase_run(args.phase)
