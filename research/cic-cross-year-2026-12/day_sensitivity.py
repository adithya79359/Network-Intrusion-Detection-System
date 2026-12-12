"""Additional 2017-to-2018 capture-DATE-disjoint sensitivity (12 features).

Run only after rerun.py completes; it leaves the original file-held-out run intact.
"""
import datetime as dt
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits, threadpool_info
import experiment as ex
from rerun import BASE, SEEDS, day, sha, dump, hardware


def run():
    assert json.loads((BASE/'results/run.json').read_text())['status']=='complete'
    out=BASE/'day_results'
    out.mkdir(exist_ok=True)
    (out/'scores').mkdir(exist_ok=True)
    manifest=dict(status='running',started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  seeds=SEEDS,source='2017',target='2018',k=12,
                  grouping='capture date inferred from official capture filename/calendar',
                  code_sha256=sha(Path(__file__)),hardware=hardware(),pools=threadpool_info())
    dump(out/'run.json',manifest)
    data={}
    for yr in ['2017','2018']:
        frame=pd.read_parquet(BASE/'samples'/f'{yr}.parquet')
        frame['sample_id']=np.arange(len(frame))
        data[yr]=ex.clean(frame)
    source=data['2017'].copy()
    source['file']=source.group
    source['group']=source.group.map(day)
    target=data['2018'].loc[~data['2018'].hash.isin(source.hash)].copy()
    rows,splitrows=[],[]
    for seed in SEEDS:
        train,va,te=ex.split(source,seed)
        groups=[set(f.group) for f in [train,va,te]]
        assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        for part,frame in [('train',train),('validation',va),('internal',te)]:
            for (date,file),d in frame.groupby(['group','file']):
                splitrows.append(dict(seed=seed,partition=part,date=date,file=file,
                                      rows=len(d),attacks=int(d.label.sum())))
        for model in ex.MODEL_NAMES:
            print(f'date-disjoint 2017 {seed} {model}',flush=True)
            pipe=ex.model(model,seed)
            start=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                pipe.fit(train[ex.FEATURES].to_numpy(),train.label.to_numpy())
            fit_s=time.perf_counter()-start
            valp=pipe.predict_proba(va[ex.FEATURES].to_numpy())[:,1]
            threshold=ex.threshold(va.label,valp)
            for part,frame in [('validation',va),('internal',te),('external',target)]:
                p=pipe.predict_proba(frame[ex.FEATURES].to_numpy())[:,1]
                name=f'day_2017_{seed}_{model}_{part}.npz'
                np.savez_compressed(out/'scores'/name,sample_id=frame.sample_id.to_numpy(),
                                    y=frame.label.to_numpy(dtype='uint8'),p=p)
                for rule,tau in [('fixed',.5),('source_fpr_1pct',threshold)]:
                    rows.append(dict(seed=seed,model=model,k=12,source=2017,target=2018 if part=='external' else 2017,
                                     scenario=part,operating_point=rule,threshold=tau,n=len(frame),
                                     training_n=len(train),fit_s=fit_s,score_file=name,
                                     warning=' | '.join(str(w.message) for w in caught),
                                     **ex.metrics(frame.label,p,tau)))
            pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
        pd.DataFrame(splitrows).to_csv(out/'split_manifest.csv',index=False)
    manifest.update(status='complete',finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    fits=15,score_files=45,evaluations=len(rows))
    dump(out/'run.json',manifest)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
