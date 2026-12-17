"""Check both evaluation cohorts against the immutable split before calibration."""
import json
from pathlib import Path
import numpy as np
from leom.data import read_manifest
from leom.evaluate import eval_starts
from leom.tasks import TASKS
from scripts.phase2 import cross_data
from scripts.phase3 import check_cross, digest_pairs


def pool_report(manifest, nominal, data):
    source, goal = set(data[0]), set(data[2])
    validation = set(manifest['val_ids'])
    used = source | goal | set(nominal[0])
    pool = validation - used
    if (not pool or not used <= validation or validation & set(manifest['train_ids'])
            or source & goal):
        raise ValueError("invalid shared calibration partition")
    return dict(split=manifest['split_sha256'], nominal=digest_pairs(nominal),
                cohort=digest_pairs(data), validation=len(validation),
                nominal_count=len(set(nominal[0])), source=len(source), goal=len(goal),
                remaining_cross=len(validation - (source | goal)),
                remaining_both=len(pool), calibration_episodes=sorted(pool))


def main():
    import stable_worldmodel as swm
    m = read_manifest('splits/pusht-v1.json', split_seed=0, dataset_id=TASKS['pusht']['dataset'])
    ds = swm.data.load_dataset(TASKS['pusht']['dataset'])
    geometry = json.loads(Path('results/phase1/geometry-folds.json').read_text())
    _, data = cross_data(ds, m, geometry, n=1000)
    check_cross(data)
    nominal = list(eval_starts(ds, 1000, 150, 0, manifest=m))
    archive = json.loads(Path('phase1/eval/adapted/pusht/episodes/hier_adapted_s0.json').read_text())
    assert nominal == [archive['episodes'],archive['starts']]
    report = pool_report(m, nominal, data)
    col = 'episode_idx' if 'episode_idx' in set(ds.column_names)|set(getattr(ds,'_schema_names',())) else 'ep_idx'
    ids, counts = np.unique(ds.get_col_data(col),return_counts=True)
    for name, select in [('calibration',report['calibration_episodes']), ('val',m['val_ids'])]:
        lengths = counts[np.isin(ids,select)]
        report[name+'_length_quantiles'] = np.quantile(lengths,[0,.25,.5,.75,1]).tolist()
        report[name+'_rows'] = int(lengths.sum())
    print(report)
    Path('phase3/pool.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
