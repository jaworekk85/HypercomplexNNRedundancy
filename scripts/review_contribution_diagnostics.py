"""Read-only review diagnostics from saved search traces/checkpoint shapes.

No forward pass, refit, optimization, new grouping proposal or test access.
"""
import hashlib
import json
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    inputs={}
    def register(p):inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    for name in ['paper/main.tex','paper/draft.pdf','paper/build_report.json',
                 'docs/PAPER_CONTRIBUTION_2026-11-28.md']:
        register(ROOT/name)
    selection=ROOT/'results/component_selection_study'
    config=read(ROOT/'configs/component_selection_study.json')
    search_stats=[]
    for ds in config['datasets']:
        total=mixed=starts=at_limit=0
        sites=[]
        files=sorted((selection/ds).glob('seed_*/block_*/search.json'))
        assert len(files)==6
        for p in files:
            register(p); r=read(p)
            block=int(p.parent.name.split('_')[1])
            width=8 if block==0 else 32
            assert block in config['blocks'][ds]
            for candidate in r['evaluations']:
                groups=candidate['groups']
                assert all(0<=s<4*width for q in groups for s in q)
                total+=1
                mixed+=int(any(len({s%width for s in q})>1 for q in groups))
            traces=r['searches']['component_search']['traces']
            assert len(traces)==3
            limited=sum(len(t['rounds'])==config['search']['rounds'] and t['rounds'][-1]['accepted'] for t in traces)
            starts+=len(traces);at_limit+=limited
            first=traces[0]['rounds'][0]
            sites.append({'seed':int(p.parents[1].name.split('_')[1]),'block':block,
                'evaluated_unique_assignments_shared_cache':r['unique_candidate_fits'],
                'component_starts':len(traces),'starts_with_accepted_last_budgeted_move':limited,
                'initial_energy_start_legal_moves_by_category':first['legal_moves'],
                'first_round_proposal_count':first['evaluated_proposals']})
        search_stats.append({'dataset':ds,'sites':sites,'all_cached_candidate_assignments':total,
            'cached_assignments_with_mixed_quartets':mixed,'component_starts':starts,
            'starts_with_accepted_last_budgeted_move':at_limit})
    shapes=[]
    for ds in config['datasets']:
        signatures=[];examples=[]
        for study in ['grouping_repair_curve','component_selection_study','compact_scratch_study']:
            base=ROOT/'results'/study
            summary=read(base/'summary.json');register(base/'summary.json')
            for row in summary['results']:
                if row['dataset']!=ds:continue
                folder=base/ds/f"seed_{row['seed']}"
                if study!='compact_scratch_study':folder=folder/'models'/row['case']
                path=folder/'epoch_000/model.pt'
                register(path)
                state=torch.load(path,map_location='cpu',weights_only=True)['model']
                signature={n:{'shape':list(v.shape),'dtype':str(v.dtype)} for n,v in state.items()}
                signatures.append(signature)
                examples.append({'study':study,'seed':row['seed'],'case':row.get('case','scratch')})
                del state
        assert len(signatures)==21 and all(s==signatures[0] for s in signatures)
        shapes.append({'dataset':ds,'initial_checkpoints':len(signatures),
            'state_keys_shapes_and_dtypes_identical':True,'rows':examples,
            'signature':signatures[0],
            'scope':'Shape check plus source inspection supports same compact parameterization; this is not empirical equality of learned functions.'})
    source_files=['scripts/review_contribution_diagnostics.py','src/compression/component_selection.py',
        'src/compression/resnet_reassembly.py','src/compression/eurosat_grouping.py',
        'src/trainable_map_repair.py','src/compact_scratch.py','configs/component_selection_study.json']
    result={'status':'passed','date':'2026-11-28','torch':torch.__version__,
        'scientific_training':False,'new_model_forward_passes':0,'official_test_evaluated':False,
        'search_diagnostics_post_hoc':search_stats,'initial_architecture_checks':shapes,
        'source_hashes':{p:sha(ROOT/p) for p in source_files},'input_hashes':inputs,
        'interpretation_limits':['An accepted move in the final budgeted round is not proof that another round would improve.',
            'Cached candidate counts combine policy caches at each site, not independent sources or an exhaustive space.',
            'Identical parameterization does not make finite-budget SGD paths identical or trained features equivalent.']}
    folder=ROOT/'results/paper_contribution_review_2026_11_28'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'search':[{k:v for k,v in r.items() if k!='sites'} for r in search_stats],
                      'architecture':[{k:v for k,v in r.items() if k not in ('signature','rows')} for r in shapes]},indent=2))


if __name__=='__main__':main()
