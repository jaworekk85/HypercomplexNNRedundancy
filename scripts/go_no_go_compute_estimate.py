"""Post-smoke resource estimate, without changing any scientific threshold."""
import statistics
from scripts.go_no_go_e0 import ROOT,CONFIG,read,write,now


def estimate():
    config=read(ROOT/CONFIG);out=ROOT/config['output']
    smoke=read(out/'smoke.json');rows=read(out/'summary.json')['rows']
    epochs=[e['epoch_seconds'] for r in rows for e in r['history']]
    epoch=statistics.mean(epochs)
    # Only EuroSAT/50% was timed. Width, resolution, training-set size and PHM
    # costs differ; conservative multipliers are planning assumptions, not timings.
    parts={
      'E0_all_378_rows':smoke['elapsed_seconds']*18*1.25,
      'E1_repair_180_epochs_upper_bound':180*epoch*1.5,
      'E1_selection_brute_force_reserve':6*3600,
      'E2_inherited_3168_epochs':3168*epoch*1.5,
      'E2_scratch_1692_epochs':1692*epoch*1.5,
      'E3_LR_rewind_720_epochs_upper_bound':720*epoch,
      'lower_priority_label_axis_504_epochs':504*epoch*1.5,
      'lower_priority_Track_B_1050_epochs_full_width_PHM_reserve':1050*epoch*4,
    }
    result={'created_utc':now(),'based_on':'registered 21-row EuroSAT seed2026 50% E0 smoke',
        'smoke_elapsed_seconds':smoke['elapsed_seconds'],'measured_mean_epoch_seconds':epoch,
        'estimated_total_gpu_seconds':sum(parts.values()),'allocated_wall_seconds_by_phase':parts,
        'E0_user_eta_minutes':[45,90],
        'uncertainty':'S6 brute-force selection and PHM are not timed. Reserves are explicit assumptions; update forecasts, never GO rules.',
        'stop_policy':'Stop for user review before exceeding about twice this initial total. Count actual work and preserve failed runs.',
        'includes_lower_priority_work':True,'scientific_thresholds_changed':False}
    path=out/'compute_estimate.json'
    if path.exists():raise RuntimeError('Initial post-smoke estimate already exists; preserve it')
    write(path,result)
    print('Estimated whole-pilot allocated time including reserves: %.1f hours'%(sum(parts.values())/3600))
    print('E0 estimate: %.0f minutes'%(parts['E0_all_378_rows']/60))


if __name__=='__main__':estimate()
