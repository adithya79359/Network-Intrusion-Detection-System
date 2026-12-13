"""Primary capture-DATE-disjoint CIC cross-year experiment.

With --raw-root download inputs are resampled and verified. Otherwise read the
two saved pre-filter Parquet samples. All scores use sample row positions as IDs.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import re
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_info, threadpool_limits

import experiment as ex

BASE = Path(__file__).resolve().parent
SEEDS = [42, 43, 44, 45, 46]
YEARS = ['2017','2018']
REFERENCE = json.loads((BASE/'reference/metadata.json').read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path,obj):
    def safe(value):
        if isinstance(value,dict):
            return {key:safe(item) for key,item in value.items()}
        if isinstance(value,(list,tuple)):
            return [safe(item) for item in value]
        if isinstance(value,(float,np.floating)) and not np.isfinite(value):
            return str(value)
        return value
    path.write_text(json.dumps(safe(obj),indent=2,default=str,allow_nan=False),encoding='utf-8')


def hardware():
    info = dict(system=platform.platform(), logical_processors=os.cpu_count(),
                cpu=platform.processor(),python=sys.version)
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            info['cpu'] = winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
        size=ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(size)):
            info['installed_ram_bytes']=size.value*1024
        state=(ctypes.c_uint64*8)()
        state[0]=ctypes.sizeof(state)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            info['os_visible_ram_bytes']=state[1]
    return info


def day(group):
    name=group.replace('\\','/').split('/')[-1]
    date=re.search(r'(\d\d)-(\d\d)-(2018)',name)
    if date:
        d,m,y=date.groups()
        return f'{y}-{m}-{d}'
    return '2017-07-0'+str(['Monday','Tuesday','Wednesday','Thursday','Friday'].index(name.split('-')[0])+3)


def date_split(source, seed, year):
    """Split whole capture dates, then restore original file labels.

    2018 has one file per capture date. Preserve its previous lexical filename
    group order so the already date-disjoint allocation remains unchanged.
    2017 combines all same-day files and sorts capture dates chronologically,
    matching the independently executed 12-feature day sensitivity experiment.
    """
    grouped=source.copy()
    grouped['capture_file']=grouped.group
    dates=grouped.group.map(day)
    if year=='2018':
        files=sorted(grouped.group.unique())
        ordered_dates=[day(file) for file in files]
        assert len(ordered_dates)==len(set(ordered_dates)), '2018 no longer one file per date'
        order={date:f'{i:02d}_{date}' for i,date in enumerate(ordered_dates)}
        grouped['group']=dates.map(order)
    else:
        grouped['group']=dates
    frames=[frame.copy() for frame in ex.split(grouped,seed)]
    date_sets=[]
    for frame in frames:
        frame['group']=frame.pop('capture_file')
        date_sets.append(set(frame.group.map(day)))
    assert not(date_sets[0]&date_sets[1] or date_sets[0]&date_sets[2] or date_sets[1]&date_sets[2]), 'Capture date leakage'
    assert set.union(*date_sets)==set(dates), 'Lost capture dates'
    return frames


def load_samples(raw_root, dest):
    samples={}
    for year,folder,seed in [('2017','2017',101),('2018','sampled2018',202)]:
        path=BASE/'samples'/f'{year}.parquet'
        if raw_root:
            raw,audit=ex.load(raw_root/folder,30000,seed)
            for entry in audit:
                entry['file']=entry['file'].replace('/','\\')
            assert audit==REFERENCE['files'][year], f'{year} original file audit mismatch'
            raw['group']=raw.group.str.replace('/','\\',regex=False)
            raw=raw[ex.FEATURES+['label','group']].reset_index(drop=True)
            raw.to_parquet(path,index=False,compression='zstd')
        raw=pd.read_parquet(path).reset_index(drop=True)
        raw['sample_id']=np.arange(len(raw),dtype=np.int64)
        clean=ex.clean(raw)
        assert clean.attrs['cleaning_audit']==REFERENCE['cleaning'][year]
        raw['hash']=pd.util.hash_pandas_object(raw[ex.FEATURES].astype(float),index=False).to_numpy()
        conflict=raw.groupby('hash').label.transform('nunique').gt(1)
        assert int(conflict.sum())==clean.attrs['cleaning_audit']['conflicting_label_rows_removed']
        assert len(raw[ex.FEATURES].drop_duplicates())==raw.hash.nunique()
        notes=raw[['sample_id','group','label','hash']].copy()
        notes['day']=notes.group.map(day)
        notes['status']=np.select([conflict,raw.sample_id.isin(clean.sample_id)],['conflict','kept'],'duplicate')
        notes.to_parquet(dest/f'rows_{year}.parquet',index=False,compression='zstd')
        samples[year]=(clean,raw.loc[conflict].copy())
        print(f'{year}: {len(raw)} sampled / {len(clean)} retained / {conflict.sum()} conflicting',flush=True)
    return samples


def run(options):
    output=options.out.resolve()
    output.mkdir(parents=True,exist_ok=True)
    score_dir=output/'scores'
    score_dir.mkdir(exist_ok=True)
    samples_path=BASE/'samples'
    samples_path.mkdir(exist_ok=True)
    manifest=dict(started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),status='running',
                  seeds=SEEDS,cap_per_file=30000, sampling_seeds=[101,202],feature_counts=[6,12],
                  fixed_threshold=0.5,validation_fpr_limit=0.01,thread_limit=1,
                  hardware=hardware(),source_hashes={name:sha(BASE/name) for name in
                  ['rerun.py','experiment.py','download_data.py','sample_cic2018.py']},
                  protocol_version='date-disjoint-primary-v2',grouping='capture_date',
                  date_provenance='2017 weekday filename mapped to official July 3-7 calendar; 2018 date in filename',
                  group_order='2017 ISO capture-date order; 2018 original lexical filename order (one file per date)',
                  invocation=['python','rerun.py',*sys.argv[1:]], estimators={},
                  timing='100 single calls and 20 batches of 512 after warm-up, as in experiment.py',
                  inputs={p.name:sha(p) for p in (BASE/'inputs').glob('*.json')})
    assert sha(BASE/'experiment.py')==REFERENCE['experiment_sha256']
    for name in ex.MODEL_NAMES:
        pipe=ex.model(name,42)
        manifest['estimators'][name]={key:step.get_params(deep=False) for key,step in pipe.steps}
    manifest['estimator_seed_note']='random_state is set to the corresponding seed at fit time'
    dump(output/'run.json',manifest)
    packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    (output/'environment.txt').write_text(packages,encoding='utf-8')
    samples=load_samples(options.raw_root,output)
    manifest['sample_sha256']={f.name:sha(f) for f in samples_path.glob('*.parquet')}
    manifest['pools']=threadpool_info()
    assert all(p['num_threads']==1 for p in manifest['pools'])
    dump(output/'run.json',manifest)
    metrics,split_rows,model_rows=[],[],[]

    def evaluate(fitted,frame,ident,scenario,tau,timed=False):
        xx=frame[ident['features'].split(';')].to_numpy()
        y=frame.label.to_numpy()
        p=fitted.predict_proba(xx)[:,1]
        costs=ex.latency(fitted,xx) if timed else {}
        score_name=ident['fit_id']+'_'+scenario+'.npz'
        np.savez_compressed(score_dir/score_name,sample_id=frame.sample_id.to_numpy(),y=y.astype('uint8'),p=p)
        for rule,t in [('fixed',.5),('source_fpr_1pct',tau)]:
            metrics.append({**ident,'scenario':scenario,'target':ident['source'] if scenario in ('internal','validation') else ident['other'],
                            'operating_point':rule,'threshold':t,'score_file':score_name,'n':len(y),
                            'attack_prevalence':float(y.mean()),**ex.metrics(y,p,t),**costs})

    for seed in SEEDS:
        for src,tgt in [('2017','2018'),('2018','2017')]:
            source,source_conflicts=samples[src]
            target,target_conflicts=samples[tgt]
            train,va,te=date_split(source,seed,src)
            ext=target.loc[~target.hash.isin(source.hash)].copy()
            original=next((s for s in REFERENCE['splits'] if s['seed']==seed and s['source']==src),None)
            for part,frame in [('train',train),('validation',va),('internal_test',te),('external_test',ext)]:
                if original is not None and src=='2018':
                    assert dict(rows=len(frame),attacks=int(frame.label.sum()),groups=sorted(frame.group.unique()))==original[part]
                for group,d in frame.groupby('group'):
                    split_rows.append(dict(source=src,seed=seed,partition=part,file=group,
                                           date=day(group),rows=len(d),attacks=int(d.label.sum())))
            pd.DataFrame(split_rows).to_csv(output/'split_manifest.csv',index=False)
            # Matched evaluation-only sensitivity: freeze all source choices and
            # reintroduce every target conflict that passes the same overlap screen.
            add=target_conflicts.loc[~target_conflicts.hash.isin(source.hash)]
            inclusive=pd.concat([ext,add],ignore_index=True)
            # Matched refit: same source files, add original conflict records in
            # training files only. Keep validation data fixed. For a paired test
            # remove any newly introduced train overlap from BOTH predictions.
            extra=source_conflicts.loc[source_conflicts.group.isin(train.group.unique())]
            augmented=pd.concat([train,extra],ignore_index=True)
            assert set(augmented.group.map(day)).isdisjoint(va.group.map(day))
            assert set(augmented.group.map(day)).isdisjoint(te.group.map(day))
            matched=inclusive.loc[~inclusive.hash.isin(extra.hash)].copy()
            assert not va.hash.isin(augmented.hash).any() and not matched.hash.isin(augmented.hash).any()
            values=train[ex.FEATURES].to_numpy()
            scores=mutual_info_classif(SimpleImputer(strategy='median').fit_transform(values),train.label.to_numpy(),random_state=seed)
            rank=np.argsort(-scores,kind='stable')
            for arm,k in [('main',6),('main',12),('refit',12)]:
                tr=train if arm=='main' else augmented
                cols=ex.FEATURES if k==12 else [ex.FEATURES[i] for i in rank[:6]]
                for name in ex.MODEL_NAMES:
                    fid=f'{arm}_{src}_{seed}_{name}_{k}'
                    print(dt.datetime.now(dt.timezone.utc).isoformat(),fid,flush=True)
                    pipe=ex.model(name,seed)
                    start=time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        pipe.fit(tr[cols].to_numpy(),tr.label.to_numpy())
                    elapsed=time.perf_counter()-start
                    valp=pipe.predict_proba(va[cols].to_numpy())[:,1]
                    tau=ex.threshold(va.label,valp)
                    artifact={'model':pipe,'features':cols,'threshold':tau,'data_mode':'benchmark_csv',
                              'source':src,'model_name':name,'seed':seed,'k':k,'sklearn_version':ex.sklearn.__version__,
                              'artifact_version':2}
                    blob=pickle.dumps(artifact,protocol=5)
                    ident=dict(fit_id=fid,arm=arm,source=src,other=tgt,seed=seed,model=name,k=k,
                               features=';'.join(cols),serialized_kib=len(blob)/1024,fit_s=elapsed,
                               training_n=len(tr),training_attacks=int(tr.label.sum()),tau=tau)
                    model_rows.append({**ident,'warning':' | '.join(str(w.message) for w in caught),
                                       'model_sha256':hashlib.sha256(blob).hexdigest(),
                                       'train_conflict_rows_added':len(tr)-len(train),'target_conflicts_added':len(add),
                                       'target_conflicts_excluded':len(target_conflicts)-len(add),
                                       'matched_overlap_removed':len(inclusive)-len(matched)})
                    evaluate(pipe,va,ident,'validation',tau)
                    if arm=='main':
                        evaluate(pipe,te,ident,'internal',tau,True)
                        evaluate(pipe,ext,ident,'external',tau,True)
                        evaluate(pipe,inclusive,ident,'inclusive',tau)
                    if k==12:
                        evaluate(pipe,matched,ident,'matched',tau)
                    pd.DataFrame(metrics).to_csv(output/'metrics.csv',index=False)
                    pd.DataFrame(model_rows).to_csv(output/'fits.csv',index=False)
    manifest.update(status='complete',finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    fits=len(model_rows),evaluations=len(metrics),score_files=len(metrics)//2,
                    pools_at_completion=threadpool_info())
    dump(output/'run.json',manifest)
    print('Completed',len(model_rows),'fits and',len(metrics)//2,'score files',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw-root',type=Path)
    cli.add_argument('--out',type=Path,default=BASE/'results')
    with threadpool_limits(limits=1):
        run(cli.parse_args())
