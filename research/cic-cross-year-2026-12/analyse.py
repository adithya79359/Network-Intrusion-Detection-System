"""Audit every saved score and produce manuscript tables and scientific figures.

Run only after rerun.py reports status=complete. Metrics are independently
recalculated here without importing the training implementation. Target-optimal
thresholds are explicitly retrospective diagnostics, never deployment choices.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
METRICS = ['accuracy','precision','recall','f1','fpr','ap','roc_auc']
COSTS = ['serialized_kib','single_p50_ms','single_p95_ms','batch_flows_per_s','fit_s']
MODELS = ['LR','RF','HGB']


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def direct_metrics(y,p,cutoff):
    alert = p >= cutoff
    positive = y == 1
    tp = int(np.sum(alert & positive))
    fp = int(np.sum(alert & ~positive))
    fn = int(np.sum(~alert & positive))
    tn = int(np.sum(~alert & ~positive))
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tp+tn)/len(y),
                precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
                fpr=fp/(fp+tn),ap=average_precision_score(y,p),
                roc_auc=roc_auc_score(y,p))


def audit_source_cutoff(y,p,cutoff):
    false_positive,recall,thresholds=roc_curve(y,p,drop_intermediate=False)
    admissible=np.flatnonzero(false_positive<=.01)
    chosen=int(admissible[np.argmax(recall[admissible])])
    expected=float(thresholds[chosen]) if recall[chosen]>0 else float(np.nextafter(1.,2.))
    assert np.isclose(cutoff,expected,rtol=1e-13,atol=1e-15),(cutoff,expected)


def summarize(frame,groups,columns):
    result=frame.groupby(groups,sort=True)[columns].agg(['count','mean','std','min','max'])
    result.columns=['_'.join(c) for c in result.columns]
    return result.reset_index().rename(columns={f'{c}_std':f'{c}_sd' for c in columns})


def md_table(frame):
    def cell(value):
        if isinstance(value,(float,np.floating)):
            return f'{value:.4f}'
        return str(value).replace('|','/')
    rows=['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    rows.extend('| '+' | '.join(cell(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))
    return '\n'.join(rows)


def audit_splits(out,rows):
    split=pd.read_csv(out/'split_manifest.csv',dtype={'source':str,'date':str},float_precision='round_trip')
    overlap=[]
    frames={}
    for (src,seed),block in split.groupby(['source','seed']):
        clean=rows[src].loc[rows[src].status.eq('kept')]
        other='2018' if src=='2017' else '2017'
        parts={}
        for part in ['train','validation','internal_test']:
            manifest=block.loc[block.partition.eq(part)]
            data=clean.loc[clean.group.isin(manifest.file)]
            observed=data.groupby('group').agg(rows=('label','size'),attacks=('label','sum'))
            wanted=manifest.set_index('file')[['rows','attacks']].sort_index()
            pd.testing.assert_frame_equal(observed.sort_index(),wanted,check_names=False)
            assert data.label.nunique()==2
            parts[part]=data
        combined=np.concatenate([d.sample_id.to_numpy() for d in parts.values()])
        assert len(np.unique(combined))==len(combined)==len(clean)
        assert set(combined)==set(clean.sample_id)
        for left,right in itertools.combinations(parts,2):
            assert not set(parts[left].group)&set(parts[right].group)
            assert not set(parts[left]['hash'])&set(parts[right]['hash'])
            overlap.append(dict(source=src,seed=int(seed),partition_a=left,partition_b=right,
                                shared_dates=';'.join(sorted(set(parts[left].day)&set(parts[right].day))),
                                shared_date_count=len(set(parts[left].day)&set(parts[right].day))))
        target=rows[other]
        external=target.loc[target.status.eq('kept')&~target['hash'].isin(clean['hash'])]
        conflict=target.loc[target.status.eq('conflict')&~target['hash'].isin(clean['hash'])]
        inclusive=pd.concat([external,conflict])
        extra=rows[src].loc[rows[src].status.eq('conflict') & rows[src].group.isin(parts['train'].group)]
        matched=inclusive.loc[~inclusive['hash'].isin(extra['hash'])]
        assert not matched['hash'].isin(pd.concat([parts['train'],extra])['hash']).any()
        target_manifest=block.loc[block.partition.eq('external_test')].set_index('file')[['rows','attacks']]
        observed=external.groupby('group').agg(rows=('label','size'),attacks=('label','sum'))
        pd.testing.assert_frame_equal(observed.sort_index(),target_manifest.sort_index(),check_names=False)
        frames[(src,int(seed))]={'validation':parts['validation'],'internal':parts['internal_test'],
                                'external':external,'inclusive':inclusive,'matched':matched,
                                'train':parts['train'],'augmented':pd.concat([parts['train'],extra])}
    dates=pd.DataFrame(overlap)
    dates.to_csv(out/'date_overlap_audit.csv',index=False)
    return frames,dates


def audit_days(out,rows,main):
    """Audit the supplemental 2017 date-group run against the same row exports."""
    manifest=json.loads((out/'run.json').read_text(encoding='utf-8'))
    assert manifest['status']=='complete','Wait for the date sensitivity run to complete.'
    scores=pd.read_csv(out/'metrics.csv',dtype={'source':str,'target':str},float_precision='round_trip')
    split=pd.read_csv(out/'split_manifest.csv',dtype={'date':str})
    source=rows['2017'].loc[rows['2017'].status.eq('kept')]
    target=rows['2018'].loc[rows['2018'].status.eq('kept')&~rows['2018']['hash'].isin(source['hash'])]
    members={}
    allocations=[]
    for seed,block in split.groupby('seed'):
        parts={}
        for part in ['train','validation','internal']:
            table=block.loc[block.partition.eq(part)]
            selected=source.loc[source.day.isin(table.date)]
            observed=selected.groupby(['day','group']).agg(rows=('label','size'),attacks=('label','sum'))
            pd.testing.assert_frame_equal(observed.sort_index(),table.set_index(['date','file'])[['rows','attacks']].sort_index(),check_names=False)
            parts[part]=selected
            assert selected.label.nunique()==2
        assert sum(len(d) for d in parts.values())==len(source)
        for left,right in itertools.combinations(parts,2):
            assert not(set(parts[left].day)&set(parts[right].day))
            assert not(set(parts[left]['hash'])&set(parts[right]['hash']))
        allocations.append('|'.join(';'.join(sorted(parts[part].day.unique())) for part in ['train','validation','internal']))
        members[int(seed)]={**parts,'external':target}
    assert len(scores)==manifest['evaluations']==90
    assert scores.score_file.nunique()==manifest['score_files']==45
    assert set(scores.score_file)==set(p.name for p in (out/'scores').glob('*.npz'))
    hashes={}
    prediction_count=0
    for filename,block in scores.groupby('score_file'):
        assert len(block)==2
        first=block.iloc[0]
        path=out/'scores'/filename
        hashes[filename]=sha(path)
        with np.load(path,allow_pickle=False) as data:
            ids=data['sample_id'];y=data['y'];p=data['p']
        expected=members[int(first.seed)][first.scenario]
        np.testing.assert_array_equal(np.sort(ids),np.sort(expected.sample_id.to_numpy()))
        actual_year='2018' if first.scenario=='external' else '2017'
        assert first.target==actual_year
        np.testing.assert_array_equal(y,rows[actual_year].set_index('sample_id').loc[ids,'label'])
        assert len(ids)==len(y)==len(p)==first.n
        assert len(np.unique(ids))==len(ids)
        assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
        prediction_count+=len(p)
        for entry in block.itertuples(index=False):
            calculated=direct_metrics(y,p,entry.threshold)
            for name,value in calculated.items():
                assert np.isclose(getattr(entry,name),value,atol=1e-13,rtol=1e-11),(filename,name)
            if entry.scenario=='validation' and entry.operating_point=='source_fpr_1pct':
                assert calculated['fpr']<=.01+1e-14
                audit_source_cutoff(y,p,entry.threshold)
    summary=summarize(scores,['source','target','model','scenario','operating_point'],METRICS+['threshold'])
    summary.to_csv(out/'summary.csv',index=False)
    file_external=main.loc[main.arm.eq('main')&main.source.eq('2017')&main.k.eq(12)&main.scenario.eq('external')]
    day_external=scores.loc[scores.scenario.eq('external')]
    paired=file_external.merge(day_external,on=['source','target','model','seed','operating_point'],suffixes=('_file','_day'),validate='one_to_one')
    contrast=paired[['source','target','model','seed','operating_point']].copy()
    for name in METRICS:
        contrast[f'{name}_file']=paired[f'{name}_file']
        contrast[f'{name}_day']=paired[f'{name}_day']
        contrast[f'{name}_change']=paired[f'{name}_day']-paired[f'{name}_file']
    contrast.to_csv(out/'file_vs_day_paired.csv',index=False)
    paired_summary=summarize(contrast,['source','target','model','operating_point'],
        [f'{name}_{suffix}' for name in METRICS for suffix in ['file','day','change']])
    paired_summary.to_csv(out/'file_vs_day_summary.csv',index=False)
    audit=dict(status='passed',fits=manifest['fits'],score_files=len(hashes),metric_rows=len(scores),
               saved_score_records=prediction_count,all_scores_metrics_memberships_verified=True,
               actual_date_partitions_disjoint=True,distinct_date_allocations=len(set(allocations)),
               note='Five seeds need not yield five distinct date allocations; only five capture dates exist. The same seed number does not hold training composition fixed between grouping methods.')
    (out/'score_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return audit,paired_summary


def figure_curves(curves,out):
    palette=plt.get_cmap('tab10').colors
    for kind in ['pr','roc']:
        fig,axes=plt.subplots(2,3,figsize=(11.3,7.4),sharex=True,sharey=True)
        for row,src in enumerate(['2017','2018']):
            tgt='2018' if src=='2017' else '2017'
            for col,model in enumerate(MODELS):
                ax=axes[row,col]
                for index,seed in enumerate(sorted({key[2] for key in curves})):
                    info=curves[(src,model,seed)]
                    xx,yy=info[kind]
                    keep=np.unique(np.linspace(0,len(xx)-1,min(len(xx),4000),dtype=int))
                    ax.plot(xx[keep],yy[keep],lw=1.15,alpha=.85,color=palette[index],label=f'Seed {seed}')
                    marker=info[f'{kind}_fixed']
                    ax.plot(*marker,'o',ms=3,color=palette[index])
                if kind=='pr':
                    ax.axhline(info['prevalence'],color='black',ls=':',lw=1,label='Attack prevalence')
                else:
                    ax.plot([0,1],[0,1],color='black',ls=':',lw=1,label='Random ranking')
                ax.set_title(f'{src} to {tgt}: {model}',fontsize=11)
                ax.set(xlim=(0,1),ylim=(0,1))
                ax.grid(alpha=.2)
                if row==1:
                    ax.set_xlabel('Recall' if kind=='pr' else 'False-positive rate')
                if col==0:
                    ax.set_ylabel('Precision' if kind=='pr' else 'True-positive rate')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=6,fontsize=9)
        fig.suptitle(('Precision-recall' if kind=='pr' else 'ROC')+' curves: 12 features, clean external target',fontsize=13)
        fig.text(.5,.055,'Dots show the fixed 0.5 threshold. Each line uses all target scores; drawing vertices are thinned.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.08,1,.95))
        fig.savefig(out/f'{kind}_curves_12.png',dpi=220)
        fig.savefig(out/f'{kind}_curves_12.pdf')
        plt.close(fig)
        # Manuscript-sized exports, with live SVG text for editable publication art.
        with plt.rc_context({'font.family':'Times New Roman','font.size':9,
                             'svg.fonttype':'none','pdf.fonttype':42}):
            for src in ['2017','2018']:
                tgt='2018' if src=='2017' else '2017'
                fig,ax=plt.subplots(figsize=(4.3,3.0))
                for col,model in enumerate(MODELS):
                    for j,seed in enumerate(sorted({key[2] for key in curves})):
                        info=curves[(src,model,seed)]
                        xx,yy=info[kind]
                        keep=np.unique(np.linspace(0,len(xx)-1,min(len(xx),3000),dtype=int))
                        ax.plot(xx[keep],yy[keep],lw=.8,alpha=.5,color=palette[col],
                                label=model if j==0 else None)
                if kind=='pr':
                    ax.axhline(info['prevalence'],color='black',ls=':',lw=.8,label='Prevalence')
                else:
                    ax.plot([0,1],[0,1],color='black',ls=':',lw=.8,label='Random')
                ax.set(xlim=(0,1),ylim=(0,1),
                       xlabel='Recall' if kind=='pr' else 'False-positive rate',
                       ylabel='Precision' if kind=='pr' else 'True-positive rate')
                ax.set_title(f'{src} to {tgt}: five seeds, 12 features',fontsize=9)
                ax.grid(alpha=.18,lw=.5)
                ax.legend(loc='upper right' if kind=='pr' else 'lower right',fontsize=8,framealpha=.85)
                fig.tight_layout(pad=.45)
                for ext in ['svg','png','pdf']:
                    fig.savefig(out/f'{kind}_{src}_to_{tgt}_manuscript.{ext}',dpi=300)
                plt.close(fig)


def run(out):
    manifest=json.loads((out/'run.json').read_text(encoding='utf-8'))
    assert manifest['status']=='complete','Wait for training to finish; analysis must not contend with timing.'
    day_out=BASE/'day_results'
    assert json.loads((day_out/'run.json').read_text())['status']=='complete','Wait for date sensitivity training too.'
    expected_seeds=manifest['seeds']
    assert len(expected_seeds)>=5 and len(set(expected_seeds))==len(expected_seeds)
    metrics=pd.read_csv(out/'metrics.csv',dtype={'source':str,'target':str,'other':str},float_precision='round_trip')
    fits=pd.read_csv(out/'fits.csv',dtype={'source':str,'other':str},float_precision='round_trip')
    assert len(fits)==18*len(expected_seeds)==manifest['fits']
    assert len(metrics)==132*len(expected_seeds)==manifest['evaluations']
    assert not metrics.duplicated(['fit_id','scenario','operating_point']).any()
    rows={year:pd.read_parquet(out/f'rows_{year}.parquet') for year in ['2017','2018']}
    for year,records in rows.items():
        sample_path=BASE/'samples'/f'{year}.parquet'
        assert sha(sample_path)==manifest['sample_sha256'][sample_path.name]
        sample=pd.read_parquet(sample_path)
        assert len(sample)==len(records)
        np.testing.assert_array_equal(records.sample_id,np.arange(len(sample)))
        np.testing.assert_array_equal(records.label,sample.label)
        np.testing.assert_array_equal(records.group,sample.group)
        for group,part in records.groupby('group'):
            filename=group.replace('\\','/').split('/')[-1]
            if year=='2017':
                date='2017-07-0'+str(['Monday','Tuesday','Wednesday','Thursday','Friday'].index(filename.split('-')[0])+3)
            else:
                found=re.search(r'(\d{2})-(\d{2})-(2018)',filename)
                assert found,filename
                date=f'{found[3]}-{found[2]}-{found[1]}'
            assert part.day.eq(date).all()
        features=[c for c in sample.columns if c not in ['label','group']]
        expected_hash=pd.util.hash_pandas_object(sample[features].astype(float),index=False).to_numpy()
        np.testing.assert_array_equal(expected_hash,records['hash'])
        conflict=records.groupby('hash').label.transform('nunique').gt(1)
        assert conflict.equals(records.status.eq('conflict'))
        retained=records.loc[~conflict].drop_duplicates('hash').sample_id
        assert set(retained)==set(records.loc[records.status.eq('kept')].sample_id)
    frames,dates=audit_splits(out,rows)
    score_paths=sorted((out/'scores').glob('*.npz'))
    assert set(p.name for p in score_paths)==set(metrics.score_file)
    assert len(score_paths)==66*len(expected_seeds)==manifest['score_files']
    scores_hash={}
    diagnostics=[]
    curves={}
    total_predictions=0
    max_errors={c:0. for c in METRICS+['tn','fp','fn','tp']}
    for index,(score_name,table) in enumerate(metrics.groupby('score_file',sort=True)):
        first=table.iloc[0]
        assert len(table)==2 and set(table.operating_point)=={'fixed','source_fpr_1pct'}
        score_path=out/'scores'/score_name
        scores_hash[score_name]=sha(score_path)
        with np.load(score_path,allow_pickle=False) as data:
            ids=data['sample_id']; y=data['y']; p=data['p']
        assert ids.ndim==y.ndim==p.ndim==1
        assert len(ids)==len(y)==len(p)==int(first.n)
        assert len(np.unique(ids))==len(ids)
        assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
        expected=frames[(first.source,int(first.seed))][first.scenario]
        np.testing.assert_array_equal(np.sort(ids),np.sort(expected.sample_id.to_numpy()))
        np.testing.assert_array_equal(y,rows[first.target].set_index('sample_id').loc[ids,'label'].to_numpy())
        total_predictions+=len(ids)
        for entry in table.itertuples(index=False):
            assert np.isclose(entry.attack_prevalence,y.mean(),rtol=0,atol=1e-14)
            calc=direct_metrics(y,p,entry.threshold)
            for name,value in calc.items():
                error=abs(float(getattr(entry,name))-value)
                max_errors[name]=max(max_errors[name],error)
                assert np.isclose(getattr(entry,name),value,rtol=1e-11,atol=1e-13),(score_name,name,getattr(entry,name),value)
            if entry.scenario=='validation' and entry.operating_point=='source_fpr_1pct':
                assert calc['fpr']<=.01+1e-14
                audit_source_cutoff(y,p,entry.threshold)
        if first.arm=='main' and first.k==12 and first.scenario=='external':
            precision,recall,thresholds=precision_recall_curve(y,p)
            f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(precision),where=(precision+recall)>0)
            best=int(np.argmax(f1[:-1]))
            fpr,tpr,roc_thresholds=roc_curve(y,p,drop_intermediate=False)
            allowed=np.flatnonzero(fpr<=.01)
            optimum=int(allowed[np.argmax(tpr[allowed])])
            fixed=table.loc[table.operating_point.eq('fixed')].iloc[0]
            diagnostic=dict(source=first.source,target=first.target,seed=int(first.seed),model=first.model,
                            n=len(y),attack_prevalence=float(y.mean()),ap=float(first.ap),roc_auc=float(first.roc_auc),
                            fixed_recall=float(fixed.recall),fixed_f1=float(fixed.f1),fixed_fpr=float(fixed.fpr),
                            oracle_max_f1=float(f1[best]),oracle_max_f1_threshold=float(thresholds[best]),
                            oracle_recall_at_fpr_1pct=float(tpr[optimum]),oracle_fpr=float(fpr[optimum]),
                            oracle_threshold=float(roc_thresholds[optimum]) if np.isfinite(roc_thresholds[optimum]) else float(np.nextafter(1.,2.)),
                            reversed_ap=float(average_precision_score(y,1-p)))
            diagnostics.append(diagnostic)
            curves[(first.source,first.model,int(first.seed))]={'pr':(recall,precision),'roc':(fpr,tpr),
                'pr_fixed':(fixed.recall,fixed.precision),'roc_fixed':(fixed.fpr,fixed.recall),'prevalence':float(y.mean())}
        if index%30==0:
            print(f'Audited {index+1}/{len(score_paths)} score files',flush=True)

    # Reproduce every original evaluation. Timing is environment-dependent and
    # intentionally excluded; predictions, thresholds and feature choices are not.
    previous=pd.read_csv(BASE/'reference/metrics.csv',dtype={'source':str,'target':str},float_precision='round_trip')
    keys=['seed','source','target','scenario','model','k','operating_point']
    shared=metrics.loc[metrics.arm.eq('main') & metrics.seed.isin(previous.seed.unique()) & metrics.scenario.isin(['internal','external'])]
    paired=previous.merge(shared,on=keys,suffixes=('_old','_new'),validate='one_to_one')
    assert len(paired)==len(previous)
    assert (paired.features_old==paired.features_new).all()
    reproduction={}
    for name in METRICS+['tn','fp','fn','tp','threshold','n','attack_prevalence']:
        error=(paired[f'{name}_old']-paired[f'{name}_new']).abs().max()
        reproduction[name]=float(error)
        assert np.allclose(paired[f'{name}_old'],paired[f'{name}_new'],rtol=1e-10,atol=1e-12),(name,error)
    main=metrics.loc[metrics.arm.eq('main')]
    summary=summarize(main,['source','target','model','k','scenario','operating_point'],METRICS+['threshold','attack_prevalence'])
    summary.to_csv(out/'main_summary.csv',index=False)
    external=summary.loc[summary.scenario.eq('external')&summary.k.eq(12)].copy()
    external.to_csv(out/'external_12_summary.csv',index=False)
    cost=main.loc[main.scenario.eq('external')&main.operating_point.eq('fixed')]
    costs=summarize(cost,['source','target','model','k'],COSTS)
    costs.to_csv(out/'cost_summary.csv',index=False)
    cost_pairs=cost.loc[cost.k.eq(6)].merge(cost.loc[cost.k.eq(12)],on=['source','target','model','seed'],suffixes=('_6','_12'),validate='one_to_one')
    cost_changes=cost_pairs[['source','target','model','seed']].copy()
    for name in COSTS:
        cost_changes[f'{name}_6_minus_12']=cost_pairs[f'{name}_6']-cost_pairs[f'{name}_12']
        cost_changes[f'{name}_percent_change']=100*(cost_pairs[f'{name}_6']/cost_pairs[f'{name}_12']-1)
    cost_changes.to_csv(out/'cost_paired_changes.csv',index=False)

    # Separate target-composition and source-training effects. Both arms of the
    # source-refit contrast use exactly the same matched target row IDs.
    contrasts=[]
    for title,before,after in [
        ('restore_target_conflicts',main.loc[main.scenario.eq('external')&main.k.eq(12)],main.loc[main.scenario.eq('inclusive')&main.k.eq(12)]),
        ('restore_source_training_conflicts',main.loc[main.scenario.eq('matched')&main.k.eq(12)],metrics.loc[metrics.arm.eq('refit')&metrics.scenario.eq('matched')])]:
        p=before.merge(after,on=['source','target','model','seed','operating_point'],suffixes=('_before','_after'),validate='one_to_one')
        for entry in p.itertuples(index=False):
            result={key:getattr(entry,key) for key in ['source','target','model','seed','operating_point']}
            result.update(contrast=title,n_before=entry.n_before,n_after=entry.n_after)
            for name in METRICS+['attack_prevalence']:
                result[f'{name}_before']=getattr(entry,f'{name}_before')
                result[f'{name}_after']=getattr(entry,f'{name}_after')
                result[f'{name}_change']=result[f'{name}_after']-result[f'{name}_before']
            contrasts.append(result)
    sensitivity=pd.DataFrame(contrasts)
    sensitivity.to_csv(out/'sensitivity_paired.csv',index=False)
    sensitivity_summary=summarize(sensitivity,['contrast','source','target','model','operating_point'],
        [f'{name}_{suffix}' for name in METRICS+['attack_prevalence'] for suffix in ['before','after','change']])
    sensitivity_summary.to_csv(out/'sensitivity_summary.csv',index=False)
    diagnostic=pd.DataFrame(diagnostics)
    diagnostic.to_csv(out/'target_oracle_diagnostics.csv',index=False)
    diag_summary=summarize(diagnostic,['source','target','model'],['ap','roc_auc','oracle_max_f1','oracle_recall_at_fpr_1pct','reversed_ap'])
    diag_summary.to_csv(out/'target_oracle_summary.csv',index=False)
    day_audit,day_comparison=audit_days(day_out,rows,metrics)
    figure_curves(curves,out)
    audit={'status':'passed','completed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
           'analysis_code_sha256':sha(Path(__file__)),'seeds':expected_seeds,'fits':len(fits),'metric_rows':len(metrics),
           'score_files':len(score_paths),'saved_score_records':total_predictions,
           'all_score_memberships_labels_and_metrics_verified':True,'source_validation_fpr_cap_verified':True,
           'maximum_metric_errors':max_errors,'old_evaluations_reproduced':len(previous),
           'old_evaluation_maximum_errors':reproduction,
           'file_splits_disjoint':True,'day_splits_disjoint':bool(dates.shared_date_count.eq(0).all()),
           'source_seed_splits_with_any_date_overlap':int(dates.groupby(['source','seed']).shared_date_count.sum().gt(0).sum()),
           'day_sensitivity':day_audit,
           'fit_warnings':fits.loc[fits.warning.fillna('').ne(''),['fit_id','warning']].to_dict('records'),
           'warning':'Five seeds are repeated splits of the same sampled datasets, not independent population draws. SD is descriptive, not a confidence interval. Oracle target thresholds use test labels and are diagnostic only.'}
    (out/'score_sha256.json').write_text(json.dumps(scores_hash,indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf-8')

    report=['# Five-seed score and reproducibility audit','',
        f'All {len(score_paths)} full score files ({total_predictions:,} prediction records), {len(metrics)} metric rows and {len(fits)} model fits passed independent checks. The {len(previous)} original evaluations for seeds 42-44 were reproduced (excluding timings).','',
        '## External results with 12 features','',
        'Values below are means across five seeds. Accuracy, recall, F1 and FPR are proportions. Full tables include sample SD and range; five seeds are not five independent datasets.','',
        md_table(external[['source','model','operating_point','accuracy_mean','recall_mean','f1_mean','fpr_mean','ap_mean','roc_auc_mean']]),'',
        '## Score interpretation','',
        'AP must be compared with the attack prevalence (about 16.34% for the 2018 clean target; 14.88% for the 2017 clean target). AUC 0.5 is random ranking. A small recall at threshold 0.5 alone cannot establish failed ranking. Target-oracle values use target labels and quantify retrospective score separability only. They are not deployable operating points.','',
        md_table(diag_summary[['source','model','ap_mean','roc_auc_mean','oracle_max_f1_mean','oracle_recall_at_fpr_1pct_mean']]),'',
        '## Cost of six versus twelve features','',
        'Pipeline inference only: capture, flow extraction, CSV/parquet reading, scoring export and network transport are excluded. Single-flow medians/p95 derive from 100 calls; throughput from twenty batches of 512. Serialization covers the fitted pipeline and metadata.','',
        md_table(costs[['source','model','k','serialized_kib_mean','single_p50_ms_mean','single_p95_ms_mean','batch_flows_per_s_mean']]),'',
        '## Conflict sensitivity','',
        'The target-only contrast holds fitted models and thresholds fixed while restoring every conflicting target record passing the original cross-year vector screen. The source-refit contrast restores conflicting source training-file records, keeps source validation clean, and compares both models on the same target after screening newly introduced train overlap. Neither contrast is an unfiltered-population estimate: nonconflicting duplicates and cross-year overlap remain excluded.','',
        md_table(sensitivity_summary[['contrast','source','model','operating_point','recall_before_mean','recall_after_mean','ap_before_mean','ap_after_mean']]),'',
        '## Split verification','',
        f'Capture filenames are disjoint across train/validation/internal test. {audit["source_seed_splits_with_any_date_overlap"]} of ten source-seed allocations contain a date shared across partitions; therefore these results must not be called day-disjoint. See date_overlap_audit.csv and split_manifest.csv for exact dates and counts.','',
        f'The supplemental 2017-to-2018 experiment uses truly disjoint date groups, adding 15 fits and 45 complete score files. All supplementary scores, membership and metrics passed the same independent checks. Five seeds produce {day_audit["distinct_date_allocations"]} distinct date allocations. These grouping comparisons change training composition; paired seed numbers do not imply identical train data.','',
        md_table(day_comparison[['source','model','operating_point','recall_file_mean','recall_day_mean','ap_file_mean','ap_day_mean','roc_auc_file_mean','roc_auc_day_mean']]),'',
        '## Evidence files','',
        'analysis.json records all audit assertions; score_sha256.json hashes every NPZ. Each NPZ carries sample_id, y and p; sample_id is the zero-based row in samples/<year>.parquet. rows_<year>.parquet records cleaning status, original capture and date. main_summary.csv contains all feature budgets and both operating points; sensitivity_paired.csv and cost_paired_changes.csv preserve seed-level paired changes.','',
        '![Precision-recall curves](pr_curves_12.png)','',
        '![ROC curves](roc_curves_12.png)','']
    (out/'analysis_report.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results',type=Path,default=BASE/'results')
    with threadpool_limits(limits=1):
        run(cli.parse_args().results.resolve())
