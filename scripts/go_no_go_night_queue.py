"""Wait for audited E0, then execute the registered E1/E2/E3 overnight queue."""
import os
import subprocess
import sys
import time

from scripts.go_no_go_e0 import ROOT,CONFIG,read,write,now
from scripts.go_no_go_followup import pin,summarize
from src.go_no_go_reporting import analyze


def run():
    config=read(ROOT/CONFIG);out=ROOT/config['output'];pin(config)
    def state(**fields):write(out/'night_queue_state.json',{'pid':os.getpid(),**fields,'updated_utc':now()})
    try:
        while not (out/'completion_audit_E0.json').exists():
            if (out/'STOP').exists():raise InterruptedError('User STOP')
            active=read(out/'state.json')
            if active['status'] in ('failed','paused'):raise RuntimeError('E0 needs review: '+str(active))
            state(status='waiting',next_phase='E1',waiting_for='E0 completion audit')
            time.sleep(15)
        for phase in ('E1','E2','E3'):
            if (out/'STOP').exists():raise InterruptedError('User STOP')
            if (out/('completion_audit_'+phase+'.json')).exists():continue
            state(status='running',phase=phase)
            print('START '+phase+' '+now(),flush=True)
            with (out/(phase+'.log')).open('a',encoding='utf-8') as stdout,(out/(phase+'.err')).open('a',encoding='utf-8') as stderr:
                command=[sys.executable,'-u','-B','-m','scripts.go_no_go_followup','--phase',phase]
                result=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,
                                      creationflags=0x08000000 if os.name=='nt' else 0)
            if result.returncode:raise RuntimeError(f'{phase} exited with {result.returncode}; see {phase}.err and state.json')
            if not (out/('completion_audit_'+phase+'.json')).exists():raise RuntimeError(phase+' exited without a completion audit')
            print('COMPLETE '+phase+' '+now(),flush=True)
        rows,decision=summarize(config,'E0_E1_E2_E3_completed')
        analyze(rows,out,'S6' if decision['E1']['verdict']=='GO' else 'S1')
        state(status='completed',decisions=decision,pending=['lower-priority label axis','lower-priority Track B'])
        print('QUEUE COMPLETE '+now(),flush=True)
    except BaseException as exc:
        state(status='paused' if isinstance(exc,InterruptedError) else 'failed',exception=repr(exc));raise


if __name__=='__main__':run()
