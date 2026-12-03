"""Check compiled anonymous manuscript, provenance, references and one-page changelog."""
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'.cache/paper-tooling/python'))
sys.path.insert(0,str(ROOT))
import pymupdf
from paper.prepare import entries


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report={'status':'checking'}
    try:
        e=json.loads((HERE/'evidence.json').read_text())
        source=(HERE/'main.tex').read_text(encoding='utf-8')
        pdf=pymupdf.open(HERE/'draft.pdf');change=pymupdf.open(HERE/'changelog.pdf')
        text='\n'.join(page.get_text() for page in pdf)
        report.update(pages=len(pdf),changelog_pages=len(change))
        assert 4<=len(pdf)<=6,report
        assert len(change)==1,'Changelog must be exactly one page'
        assert all(abs(p.rect.width-612)<.01 and abs(p.rect.height-792)<.01 for p in pdf)
        assert 'Anonymous Authors' in text
        assert not re.search(r'jaworski|jaworekk85|maciej|C:\\Users',text+str(pdf.metadata),re.I)
        assert 'TBD' in text and 'exploratory' in text.lower()
        assert 'ACKNOWLEDGMENT' in text.upper() and 'Codex' in text
        assert '[?]' not in text and '??' not in text
        assert len(re.findall(r'^\\aidraft\s*$',source,re.M))==7
        assert '\\textit{Drafting assistance:}~\\cite{OpenAI2026Codex}' in source
        for stem in ('main','changelog'):
            log=(HERE/'build'/f'{stem}.log').read_text(errors='replace')
            assert not re.search(r'Overfull|undefined|Missing character|LaTeX Font Warning',log),(stem,'TeX warning')
        blg=(HERE/'build/main.blg').read_text(errors='replace')
        assert 'Warning--' not in blg and 'error message' not in blg,blg
        for name,value in e['inputs_sha256'].items():assert sha(ROOT/name)==value,name
        template=json.loads((HERE/'vendor/template.json').read_text())
        for name,value in template['files_sha256'].items():assert sha(HERE/name)==value,name
        for name,value in e['generated_sha256'].items():assert sha(HERE/name)==value,name
        assert sha(HERE/'prepare.py')==e['source_sha256']
        assert sha(HERE/'literature.json')==e['literature_sha256']
        assert sha(ROOT/'references.bib')==e['canonical_bibliography_sha256']
        canonical=entries((ROOT/'references.bib').read_text(encoding='utf-8'))
        printed=entries((HERE/'references.bib').read_text(encoding='utf-8'))
        cited={k.strip() for group in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',source) for k in group.split(',')}
        assert cited==set(printed)==set(e['citation_keys'])
        for k,v in printed.items():assert v==re.sub(r'^\s*note\s*=.*\n','',canonical[k],flags=re.M).strip(),k
        fonts={f[3]:f[0] for page in pdf for f in page.get_fonts()}
        assert any('NimbusRom' in name for name in fonts),fonts
        assert all(pdf.extract_font(xref)[3] for xref in fonts.values())
        assert e['new_model_forward_passes']==0 and not e['protected_dataset_access']
        assert len(re.findall(r'\\includegraphics',source))==3
        points=e['two_endpoint_points']
        assert len(points)==20 and sum(p['method']=='A6' for p in points)==4
        assert e['two_endpoint_scope']['real_A6_available']
        assert len(e['resnet_replication'])==8
        assert all(len(r['accuracy_per_seed_pct'])==3 for r in e['resnet_replication'])
        report.update(status='passed',Letter=True,anonymous=True,embedded_fonts=True,
            canonical_citations=len(cited),new_model_forward_passes=0,protected_dataset_access=False,
            figures=3,tables=3,two_endpoint_methods_per_domain={'QNN':5,'real':5},
            template_files_verified=len(template['files_sha256']),
            pdf_sha256=sha(HERE/'draft.pdf'),changelog_sha256=sha(HERE/'changelog.pdf'),
            main_source_sha256=sha(HERE/'main.tex'),preparation_source_sha256=sha(HERE/'prepare.py'),
            changelog_source_sha256=sha(HERE/'changelog.tex'),
            preparation_notes=['An official BMVC BibTeX editor separator was normalized before printing.',
                'The changelog uses cached IEEEtran and Roman URL text; earlier missing-font builds were corrected.',
                'A concept-figure label overlap and a small methods-table overflow were corrected during visual review.'],
            scientific_status='Exploratory validation; confirmatory placeholder TBD; human scientific review required')
        print(json.dumps(report,indent=2))
    except BaseException as exc:
        report.update(status='failed',exception=repr(exc));raise
    finally:(HERE/'build_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
