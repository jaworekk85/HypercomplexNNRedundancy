"""Check the new manuscript's actual PDF, frozen E0 lineage and canonical citations."""
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'.cache/paper-tooling/python'))
sys.path.insert(0,str(ROOT))
import pymupdf
from paper.verify_references import entries


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    e=json.loads((HERE/'evidence.json').read_text());source=(HERE/'main.tex').read_text()
    doc=pymupdf.open(HERE/'draft.pdf');text='\n'.join(p.get_text() for p in doc)
    log=(HERE/'build/main.log').read_text(errors='replace')
    biblog=(HERE/'build/main.blg').read_text(errors='replace')
    report={'status':'checking','pages':len(doc),'pdf_sha256':sha(HERE/'draft.pdf')}
    try:
        assert len(doc)<=6,f'Draft exceeds six-page target: {len(doc)}'
        assert all(abs(p.rect.width-612)<.01 and abs(p.rect.height-792)<.01 for p in doc)
        assert not re.search(r'Overfull|undefined|Missing character|LaTeX Font Warning',log)
        assert 'Warning--' not in biblog and 'error message' not in biblog
        assert 'Anonymous Authors' in text and 'Fitting within the Hamilton Family' in text.replace('\n',' ')
        assert not re.search(r'jaworski|jaworekk85|maciej|C:\\Users',text+str(doc.metadata),re.I)
        assert '[?]' not in text and '??' not in text
        assert e['E0_rows']==378 and not e['test_inference'] and e['new_forward_passes']==0
        assert 'outside the completed evidence reported here' in text.replace('\n',' ')
        assert 'AI-assisted drafting' in text and 'Codex' in text
        assert len(re.findall(r'^\\aidraft\s*$',source,re.M))==7
        for p,h in e['sources_sha256'].items():assert sha(ROOT/p)==h,p
        for p,h in e['generated_sha256'].items():assert sha(HERE/p)==h,p
        canonical=entries((ROOT/'references.bib').read_text());printed=entries((HERE/'references.bib').read_text())
        cited={k.strip() for group in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',source) for k in group.split(',')}
        assert cited==set(printed)==set(e['citation_keys'])
        for k,v in printed.items():assert v==re.sub(r'^\s*note\s*=.*\n','',canonical[k],flags=re.M).strip(),k
        fonts={f[3]:f[0] for page in doc for f in page.get_fonts()}
        assert any('NimbusRom' in name for name in fonts),fonts
        assert all(doc.extract_font(xref)[3] for xref in fonts.values())
        assert len(re.findall(r'\\includegraphics',source))==2
        from src.compression.component_reassembly import hamilton_basis
        basis=hamilton_basis().numpy();target=np.diag([1.,0.,0.,0.]);covariance=np.diag([4.,1.,1.,1.])
        gram=np.einsum('aij,jk,bik->ab',basis,covariance,basis)
        rhs=np.einsum('ij,jk,aik->a',target,covariance,basis)
        weighted=np.linalg.solve(gram,rhs)
        frobenius=np.einsum('ij,aij->a',target,basis)/4
        np.testing.assert_allclose(weighted,[4/7,0,0,0],atol=1e-14)
        np.testing.assert_allclose(frobenius,[.25,0,0,0],atol=1e-14)
        report.update(status='passed',Letter=True,canonical_citations=len(cited),
            closed_E0_rows=378,source_hashes=len(e['sources_sha256']),generated_hashes=len(e['generated_sha256']),
            embedded_fonts=True,no_new_inference=True,weighted_projection_example_verified=True,
            scientific_status='E0-only draft; author review and pending studies required',
            preparation_notes=['Initial offline flag was unsupported; switched to only-cached.',
                'A missing TeX symbol font required one approved resource download; later builds use the local cache.',
                'An initial preview text print hit Windows console encoding; page rendering and PDF were unaffected.'])
        print(json.dumps(report,indent=2))
    except BaseException as exc:
        report.update(status='failed',exception=repr(exc));raise
    finally:(HERE/'build_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
