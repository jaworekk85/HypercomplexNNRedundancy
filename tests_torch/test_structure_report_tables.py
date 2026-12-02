import pytest
from pathlib import Path

from src.structure_report_tables import paired_accuracy


def test_positive_counts_follow_requested_direction_and_exclude_ties():
    direct=[{'seed':str(i),'accuracy':a} for i,a in enumerate([.51,.40,.50])]
    projected=[{'seed':str(i),'accuracy':a} for i,a in enumerate([.50,.40,.52])]
    forward=paired_accuracy(direct,projected)
    reverse=paired_accuracy(projected,direct)
    assert forward['positive']==1 and reverse['positive']==1
    assert forward['difference']==pytest.approx(-1/3)
    assert reverse['difference']==pytest.approx(1/3)
    assert forward['left']==reverse['right']


def test_unrounded_small_positive_counts_and_incomplete_pairs():
    left=[{'seed':str(i),'accuracy':v} for i,v in enumerate([.500001,.6,.7])]
    right=[{'seed':str(i),'accuracy':v} for i,v in enumerate([.5,.6,.7])]
    assert paired_accuracy(left,right)['positive']==1
    with pytest.raises(ValueError):paired_accuracy(left[:2],right[:2])


def test_report_metadata_read_retries_transient_open_denials(tmp_path,monkeypatch):
    from scripts.report_structure_repair_diagnostics import report_read_retry
    path=tmp_path/'state.json';path.write_text('{"status":"running"}',encoding='utf-8')
    original=Path.open;attempts=[]
    def flaky(p,*args,**kwargs):
        attempts.append(p)
        if len(attempts)<3:raise PermissionError(13,'Temporary sharing denial',str(p))
        return original(p,*args,**kwargs)
    monkeypatch.setattr(Path,'open',flaky)
    with report_read_retry(tmp_path,timeout=1,interval=0):
        assert path.read_text(encoding='utf-8')=='{"status":"running"}'
    assert len(attempts)==3


def test_report_read_retry_is_bounded_and_excludes_other_studies_and_writes(tmp_path,monkeypatch):
    from scripts.report_structure_repair_diagnostics import report_read_retry
    study=tmp_path/'study';study.mkdir();attempts=[]
    def denied(p,*args,**kwargs):
        attempts.append(p);raise PermissionError(13,'Persistent denial',str(p))
    monkeypatch.setattr(Path,'open',denied)
    with report_read_retry(study,timeout=0,interval=0):
        for path,mode in [(study/'state.json','r'),(tmp_path/'other.json','r'),(study/'new.json','w')]:
            with pytest.raises(PermissionError):path.open(mode)
    assert len(attempts)==3
