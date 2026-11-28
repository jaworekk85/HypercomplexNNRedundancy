"""Verify citation subset and document the two added existing canonical sources."""
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def entries(text):
    result={}
    for chunk in re.split(r'(?=^@\w+\{)',text,flags=re.M):
        m=re.match(r'@\w+\{([^,]+),',chunk)
        if m:
            assert m[1] not in result
            result[m[1]]=chunk.strip()
    return result


def main():
    canonical=entries((ROOT/'references.bib').read_text(encoding='utf-8'))
    printed=entries((HERE/'references.bib').read_text(encoding='utf-8'))
    source=(HERE/'main.tex').read_text(encoding='utf-8')
    citations={k.strip() for group in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',source) for k in group.split(',')}
    assert citations==set(printed) and len(citations)==25
    for k,v in printed.items():
        expected=re.sub(r'^\s*note\s*=.*\n','',canonical[k],flags=re.M).strip()
        assert v==expected,k
    bill=canonical['BillCox2024LossSurfaces']
    raw=ROOT/'docs/literature/exports/2026-11-25/BillCox2024LossSurfaces.bib'
    rawtext=raw.read_text(encoding='utf-8-sig')
    for token in ['Exploring Quaternion Neural Network Loss Surfaces','2024','10.1007/s00006-024-01313-2']:
        assert token in bill and token in rawtext,token
    assert 'Bill' in rawtext and 'Cox' in rawtext
    liu=canonical['Liu2019RethinkingPruning']
    for token in ['Rethinking the Value of Network Pruning','Zhuang Liu','Mingjie Sun','Tinghui Zhou',
                  'Gao Huang','Trevor Darrell','International Conference on Learning Representations','2019','1810.05270']:
        assert token in liu,token
    record={'status':'passed','checked_date':'2026-11-28','citation_keys':sorted(citations),
        'all_printed_entries_equal_canonical_except_internal_notes':True,
        'canonical_sha256':sha(ROOT/'references.bib'),'printed_sha256':sha(HERE/'references.bib'),
        'added_existing_canonical_keys':['BillCox2024LossSurfaces','Liu2019RethinkingPruning'],
        'new_canonical_entries':0,'new_bibtex_downloads':0,
        'added_source_checks':[
            {'key':'BillCox2024LossSurfaces','primary_source':'https://doi.org/10.1007/s00006-024-01313-2',
             'archived_export':raw.relative_to(ROOT).as_posix(),'archived_export_sha256':sha(raw),
             'scope':'Existing publisher-deposited BibTeX and registry; article19, not a page range. Prior full-method scope retained in canonical note.'},
            {'key':'Liu2019RethinkingPruning','primary_source':'https://arxiv.org/abs/1810.05270',
             'scope':'Title, ordered authors and ICLR2019 comment verified against primary author record; existing manually curated canonical conference entry retained.',
             'publisher_bibtex_downloaded':False,
             'access_limit':'OpenReview forum returned browser verification; API record inaccessible through web renderer. No publisher export claimed.'}],
        'historical_verification':'paper/literature_verification.json',
        'prior_export_manifest':'docs/literature/exports/2026-11-25/sources.json',
        'contribution_scope':'docs/PAPER_CONTRIBUTION_2026-11-28.md',
        'source_sha256':sha(Path(__file__))}
    (HERE/'literature_verification_completed.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print('PASS:25printed entries match canonical; Bill/Cox export and Liu author metadata checked; no new entry/download.')


if __name__=='__main__':main()
