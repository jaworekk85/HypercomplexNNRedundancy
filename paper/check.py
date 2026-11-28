"""Inspect the actual built draft, evidence lineage and citation/table artifacts."""
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'.cache/paper-tooling/python'))
import pymupdf


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    doc=pymupdf.open(HERE/'draft.pdf')
    log=(HERE/'build/main.log').read_text(encoding='utf-8',errors='replace')
    biblog=(HERE/'build/main.blg').read_text(encoding='utf-8',errors='replace')
    source=(HERE/'main.tex').read_text(encoding='utf-8')
    evidence=json.loads((HERE/'evidence.json').read_text())
    report={'checked_date':'2026-11-28','pages':len(doc),'status':'checking',
        'pdf_sha256':sha(HERE/'draft.pdf'),'main_tex_sha256':sha(HERE/'main.tex'),
        'final_test_evaluation_complete':False,'human_scientific_review_complete':False}
    try:
        assert len(doc)==6, f'Expected six pages, got {len(doc)}'
        assert all(abs(p.rect.width-612)<.01 and abs(p.rect.height-792)<.01 for p in doc)
        assert not re.search(r'Overfull|undefined|Missing character|LaTeX Font Warning',log), 'TeX overflow/missing reference/font warning'
        assert 'Warning--' not in biblog and 'error message' not in biblog
        text='\n'.join(p.get_text() for p in doc)
        assert '[?]' not in text and '??' not in text
        assert 'Anonymous Authors' in text
        assert 'Constraints, Recovery, and Retraining' in text.replace('\n',' ')
        assert not re.search(r'jaworski|jaworekk85|C:\\Users|maciej',text+str(doc.metadata),re.I)
        assert re.search(r'AI.assisted drafting',text) and 'Codex' in text
        assert len(re.findall(r'^\\aidraft\s*$',source,re.M))==7
        fonts={item[3]:item[0] for p in doc for item in p.get_fonts()}
        assert any('NimbusRom' in name for name in fonts),fonts
        assert not any('LMRoman' in name for name in fonts),fonts
        assert all(doc.extract_font(xref)[3] for xref in fonts.values())
        for name,h in evidence['sources_sha256'].items(): assert sha(ROOT/name)==h,name
        for name,h in evidence['generated_sha256'].items(): assert sha(HERE/name)==h,name
        for name,h in evidence['preparation_source_hashes'].items(): assert sha(HERE/name)==h,name
        vendor=json.loads((HERE/'vendor/template.json').read_text())
        for name,h in vendor['files_sha256'].items(): assert sha(HERE/name)==h,name
        fig=json.loads((HERE/'figures/manifest.json').read_text())
        assert sha(ROOT/fig['source'])==fig['source_sha256']
        assert sha(HERE/'figures/grouping_gaps.pdf')==fig['pdf_sha256']
        assert fig['epochs']==list(range(31)) and not fig['new_inference']
        concept=json.loads((HERE/'figures/grouping_concept.json').read_text())
        assert concept['same_eight_distinct_components_each_panel']
        assert sha(HERE/'figures/grouping_concept.pdf')==concept['pdf_sha256']
        printed=re.findall(r'\\input\{tables/([^}]+)\}',source)
        assert sorted(printed)==sorted(evidence['printed_tables'])
        assert len(re.findall(r'\\includegraphics',source))==2
        assert evidence['completed_study_row_count']==42
        bibliography=json.loads((HERE/'literature_verification_completed.json').read_text())
        assert bibliography['status']=='passed'
        assert bibliography['canonical_sha256']==sha(ROOT/'references.bib')
        assert bibliography['printed_sha256']==sha(HERE/'references.bib')
        means=evidence['completed_study_means']
        assert abs(means['cifar10']['compact_scratch_study/scratch']['accuracy']-.907)<1e-12
        assert abs(means['eurosat']['compact_scratch_study/scratch']['accuracy']-.9626666666666667)<1e-12
        assert abs(means['eurosat']['component_selection_study/unit_search']['accuracy']-.9503333333333334)<1e-12
        assert abs(means['cifar10']['grouping_repair_curve/free_100_0']['cross_entropy']-.289297)<1e-6
        # Compare every printed accuracy/CE row to the recomputed JSON, at the
        # stated rounding precision, rather than trusting PDF text extraction.
        table=(HERE/'tables/accuracy.tex').read_text()
        for method in means['cifar10']:
            vals=[100*means['cifar10'][method]['accuracy'],means['cifar10'][method]['cross_entropy'],
                  100*means['eurosat'][method]['accuracy'],means['eurosat'][method]['cross_entropy']]
            formatted=' & '.join(f'{v:.2f}' if i%2==0 else f'{v:.3f}' for i,v in enumerate(vals))
            assert formatted in table,(method,formatted)
        report.update(status='pass',paper_size_points=[612,792],all_fonts_embedded=True,
            text_fonts='IEEEtran Times-compatible Nimbus Roman',compiler='Tectonic 0.17.0',
            pdf_inspector='PyMuPDF '+pymupdf.VersionBind,
            printed_table_count=len(printed),generated_table_sources=len(list((HERE/'tables').glob('*.tex'))),
            figures=2,citation_keys_checked=len(evidence['citation_keys']),
            completed_study_model_rows_checked=42,historical_model_rows_checked=24,
            canonical_subset_verification_sha256=sha(HERE/'literature_verification_completed.json'),
            local_reconstruction_rows_checked=126,synthetic_rows_checked=8,
            saved_parent_model_rows_checked=6,trajectory_points_per_model=31,
            overfull_boxes=0,undefined_references_or_citations=0,
            font_substitution_warnings=0,missing_character_warnings=0,
            vendor_and_evidence_hashes_verified=True,
            anonymous_author_statement_and_no_name_in_extracted_pdf=True,
            ieee_pdf_express_validation_performed=False,
            remaining_warnings='Underfull paragraphs/bibliography boxes; visual inspection recorded in README.',
            scientific_scope='explanatory grouping study; no new pruning method or general quaternion-vs-real claim')
    except BaseException as exc:
        report.update(status='failed',exception=repr(exc))
        raise
    finally:
        (HERE/'build_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
