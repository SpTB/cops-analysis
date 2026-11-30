"""Create figures, whole-trial bootstrap tables and a PDF for one human session.

Inputs are compact CSV/JSON files made by export_human_session_qc.m. This
script never opens or changes the raw MAT/EDF recording. Run with a Python
providing NumPy, pandas and Matplotlib; PDF rendering uses --pdf-python.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

COLORS={0.6:'#315b9c',0.7:'#13818a',0.8:'#559447',0.85:'#7f63a3',0.9:'#d39520',0.95:'#d0743b',1.0:'#ba4e4b'}
INK='#19384c';GRAY='#61727e';GRID='#dbe3e6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':GRID,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':11,'axes.titleweight':'semibold','axes.titlepad':10,'legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})


def boolean(s):
    if s.dtype==bool:return s
    text=s.astype(str).str.strip().str.lower()
    true=text.isin(['1','1.0','true']);false=text.isin(['0','0.0','false'])
    if not (true|false).all():raise ValueError('Unknown boolean selection flag')
    return true


def style(ax,xlabel=None,ylabel=None):
    ax.grid(True,alpha=.45,color=GRID,linewidth=.65);ax.set_axisbelow(True)
    if xlabel:ax.set_xlabel(xlabel)
    if ylabel:ax.set_ylabel(ylabel)


def save(fig,root,name):
    fig.savefig(root/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.16)
    fig.savefig(root/(name+'.svg'),bbox_inches='tight',pad_inches=.16)
    plt.close(fig)


def fmt(value,digits=2):
    return f'{float(value):.{digits}f}' if np.isfinite(float(value)) else 'NA'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir');parser.add_argument('--subject',default='Human subject');parser.add_argument('--session-label',default='');parser.add_argument('--analysis-date',default='');parser.add_argument('--timing-summary',type=Path);parser.add_argument('--bootstrap',type=int,default=1000);parser.add_argument('--seed',type=int,default=20261124);parser.add_argument('--pdf-python');parser.add_argument('--skip-pdf',action='store_true')
    args=parser.parse_args();root=Path(args.input_dir).resolve()
    qc=json.loads((root/'session_qc.json').read_text(encoding='utf-8-sig'))
    trials=pd.read_csv(root/'trials.csv');curves=pd.read_csv(root/'ccg_curves.csv');ct=pd.read_csv(root/'ccg_trials.csv');gaze=pd.read_csv(root/'representative_gaze.csv');validation=pd.read_csv(root/'validation.csv');groups=pd.read_csv(root/'condition_groups.csv')
    selected=trials[boolean(trials.selectedForCCG)].copy();assert len(selected)>0
    bootstrap,matrices,means,cis,checks=bootstrap_curves(ct,curves,groups,selected,args.bootstrap,args.seed)
    bootstrap.to_csv(root/'ccg_bootstrap.csv',index=False)
    ordered=groups.sort_values(['background','visibility'],ascending=[False,True])
    def group_style(row):
        ref=float(row.background)==-1
        color='#263c49' if ref else COLORS.get(round(float(row.visibility),6),'#61727e')
        n=int(row.nTrialsRequested);contrib=int(np.isfinite(matrices[('closest_2hz',int(row.groupIndex))].to_numpy(float)).any(axis=1).sum())
        label=f'No background (n={contrib})' if ref else f'{row.visibility:g} (n={contrib})'
        if contrib!=n:label+=f' / {n} requested'
        return color,'--' if ref else '-',label
    def ccg_panel(ax,variant,title,bands=True,legend=False):
        for row in ordered.itertuples():
            key=(variant,int(row.groupIndex));lags,y=means[key];lo,hi=cis[key]
            color,ls,label=group_style(row)
            if bands:ax.fill_between(lags,lo,hi,color=color,alpha=.09,linewidth=0)
            ax.plot(lags,y,color=color,linestyle=ls,label=label,linewidth=1.8 if row.background==-1 else 1.55)
        ax.axvline(0,color=GRAY,linewidth=.85,linestyle=':');ax.axhline(0,color=GRAY,linewidth=.6,alpha=.65)
        ax.set_xlim(-.5,1.5);ax.set_title(title,loc='left');style(ax,'Lag (s); positive = gaze follows target','2D vector correlation')
        if legend:ax.legend(ncol=3,fontsize=8.5,loc='upper right',title='Target visibility',title_fontsize=8.5)
    fig,axes=plt.subplots(2,1,figsize=(11.2,8.2),sharex=True,layout='constrained')
    ccg_panel(axes[0],'closest_2hz','A   Existing plotCCG2 estimator - 2-Hz gaze filter',True,True)
    ccg_panel(axes[1],'closest_unfiltered','B   Same trials and target-selection rule - unfiltered gaze',True,False)
    fig.suptitle(f'{args.subject} | {args.session_label} | Gaze-target vector CCG by target visibility',fontsize=15,fontweight='semibold')
    fig.supxlabel('Geometrically closer target selected once per trial; equal trial means. Shading: pointwise 95% whole-trial bootstrap intervals.',fontsize=8.5)
    save(fig,root,'ccg_coherence')
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.2),sharey=True,layout='constrained')
    ccg_panel(axes[0],'initial_left_2hz','A   Fixed initially-left target',False,False)
    ccg_panel(axes[1],'initial_right_2hz','B   Fixed initially-right target',False,False)
    axes[1].legend(ncol=2,fontsize=8,loc='upper right')
    fig.suptitle('Target-selection controls | fixed identities, 2-Hz gaze filter',fontsize=14,fontweight='semibold')
    fig.supxlabel('Initially left/right is canonicalized once per trial; it does not denote the current side of the display.',fontsize=8.3)
    save(fig,root,'ccg_fixed_target_controls')
    # Overview: all performance panels use only completed main trials.
    fig,axes=plt.subplots(2,2,figsize=(11.2,6.7),layout='constrained')
    labels=[('Clear' if r.background==-1 else f'{r.visibility:g}') for r in ordered.itertuples()]
    colors=[group_style(r)[0] for r in ordered.itertuples()]
    axes[0,0].bar(np.arange(len(ordered)),ordered.nTrialsRequested,color=colors,width=.64)
    axes[0,0].set_xticks(np.arange(len(ordered)),labels);style(axes[0,0],'Target visibility; Clear = no background','Main trials');axes[0,0].set_title('A   Condition coverage',loc='left')
    axes[0,1].plot(selected.trialIndex,100*selected.goValidFraction,'o-',color='#137b83',markersize=3,linewidth=1)
    axes[0,1].set_ylim(max(0,float(100*selected.goValidFraction.min())-.25),100.08);style(axes[0,1],'Saved trial index','Valid GO gaze (%)');axes[0,1].set_title('B   Either-eye sample support',loc='left')
    axes[1,0].plot(selected.trialIndex,selected.pointsEarned,'o-',color='#ad7334',markersize=3,linewidth=1);style(axes[1,0],'Saved trial index','Task points earned');axes[1,0].set_title('C   Per-trial reward',loc='left')
    distance='medianNearestTargetDistanceDeg'
    if distance in selected:
        for i,row in enumerate(ordered.itertuples()):
            subset=selected[(selected.background==row.background)&np.isclose(selected.visibility,row.visibility)]
            offset=np.linspace(-.12,.12,len(subset));axes[1,1].scatter(i+offset,subset[distance],s=18,color=group_style(row)[0],alpha=.75)
            axes[1,1].plot([i-.23,i+.23],[subset[distance].median()]*2,color=group_style(row)[0],linewidth=2.2)
        axes[1,1].set_xticks(np.arange(len(ordered)),labels);style(axes[1,1],'Target visibility; Clear = no background','Nearest-target distance (deg)');axes[1,1].set_title('D   Median per-trial geometric error',loc='left')
    else:
        axes[1,1].scatter(validation.targetXdeg,validation.targetYdeg,s=25,c=validation.rightRadialErrorDeg,cmap='viridis');style(axes[1,1],'Validation target X (deg)','Validation target Y (deg)')
    fig.suptitle(f'{args.subject} | {args.session_label} | Coverage and descriptive performance',fontsize=14,fontweight='semibold');save(fig,root,'qc_overview')
    # Clock figures distinguish saved estimates from realized flip intervals.
    fig,axes=plt.subplots(2,2,figsize=(11.2,6.7),layout='constrained')
    hist=qc.get('timingHistograms',{})
    if 'flipIntervalEdgesMs' in hist:
        edges=np.asarray(hist['flipIntervalEdgesMs']);counts=np.asarray(hist['flipIntervalCounts']);centers=(edges[:-1]+edges[1:])/2
        axes[0,0].bar(centers,counts,width=np.diff(edges)*.95,color='#187f87');axes[0,0].set_yscale('log');axes[0,0].set_xlim(0,min(60,edges[-1]));style(axes[0,0],'Recorded interval between flips (ms)','Intervals (log scale)')
        axes[0,0].axvline(1000/float(qc['savedRefreshRateHz']),color='#bd6d3c',linestyle='--',label=f'Saved {qc["savedRefreshRateHz"]:g}-Hz estimate')
        axes[0,0].axvline(1000*float(selected.recordedRefreshIntervalSec.median()),color=INK,linestyle=':',label='Recorded sync interval');axes[0,0].legend(fontsize=7.5);axes[0,0].text(.98,.64,'View: 0-60 ms; longer intervals\nremain visible in panel B',transform=axes[0,0].transAxes,ha='right',fontsize=7.5,color=GRAY)
    else:
        axes[0,0].plot(selected.trialIndex,1000*selected.medianFlipIntervalSec,'o',color='#187f87');style(axes[0,0],'Saved trial index','Median flip interval (ms)')
    axes[0,0].set_title('A   Realized display cadence',loc='left')
    axes[0,1].plot(selected.trialIndex,1000*selected.maxFlipIntervalSec,'o-',markersize=3,color='#bb633b');style(axes[0,1],'Saved trial index','Longest recorded flip interval (ms)');axes[0,1].set_title('B   Long display intervals',loc='left')
    axes[1,0].bar(selected.trialIndex,selected.missedRefreshes,color='#b6793c',width=.8);style(axes[1,0],'Saved trial index','Missed refresh slots (saved diagnostic)');axes[1,0].set_title('C   Cadence flags by trial',loc='left')
    if 'eyeIntervalEdgesMs' in hist:
        edges=np.asarray(hist['eyeIntervalEdgesMs']);counts=np.asarray(hist['eyeIntervalCounts']);axes[1,1].bar((edges[:-1]+edges[1:])/2,counts,width=np.diff(edges)*.95,color='#5269a0');axes[1,1].set_yscale('log');style(axes[1,1],'Native tracker sample interval (ms)','Intervals (log scale)');axes[1,1].set_xlim(0,6)
    else:axes[1,1].plot(selected.trialIndex,selected.samplingHz,'o',color='#5269a0');style(axes[1,1],'Saved trial index','Median native sampling rate (Hz)')
    axes[1,1].set_title('D   Native EyeLink timing',loc='left');fig.suptitle('Timing quality | keep observed clocks separate from metadata',fontsize=14,fontweight='semibold');save(fig,root,'timing_quality')
    ids=sorted(gaze.trialIndex.unique());fig,axes=plt.subplots(2,len(ids),figsize=(11.2,5.3),sharex=True,squeeze=False,layout='constrained')
    geometry=qc['geometry'];cx,cy=geometry['fixationCenterPx'];dpp=np.degrees(np.arctan((geometry['monitorWidthCm']/2)/geometry['viewingDistanceCm']))/(geometry['screenRect'][2]/2)
    for j,trial in enumerate(ids):
        data=gaze[(gaze.trialIndex==trial)&gaze.timeFromGoSec.between(0,6)]
        for i,axis in enumerate(('X','Y')):
            center=cx if axis=='X' else cy;ax=axes[i,j]
            ax.plot(data.timeFromGoSec,(data[f'target1{axis}px']-center)*dpp,color='#3678ad',label='Saved target 1',linewidth=1)
            ax.plot(data.timeFromGoSec,(data[f'target2{axis}px']-center)*dpp,color='#c86a46',label='Saved target 2',linewidth=1)
            ax.plot(data.timeFromGoSec,data[f'gaze{axis}deg'],color='#273b42',label='Native gaze',linewidth=.75,alpha=.9)
            style(ax,'Time from GO (s)' if i==1 else None,f'{axis} position (deg)');ax.set_xlim(0,6)
        axes[0,j].set_title(f'Trial {int(trial)} | visibility {data.visibility.iloc[0]:g}',loc='left')
    axes[0,0].legend(ncol=3,fontsize=7.8,loc='upper left');fig.suptitle('Raw native gaze and frame-mapped targets | first 6 seconds',fontsize=14,fontweight='semibold');save(fig,root,'representative_gaze')
    timing_path=args.timing_summary or (root/'timing_summary.json')
    timing=json.loads(timing_path.read_text(encoding='utf-8-sig')) if timing_path.is_file() else None
    content,metrics,peaks,descriptives=build_report_content(qc,trials,selected,validation,ordered,means,matrices,args,timing)
    peaks.to_csv(root/'ccg_descriptive_peaks.csv',index=False)
    descriptives.to_csv(root/'condition_descriptives.csv',index=False)
    metrics['curve_checks']=checks
    write_json(root/'report_content.json',content);write_json(root/'report_metrics.json',metrics)
    pdf_output=None
    if not args.skip_pdf:
        if not args.pdf_python:raise ValueError('--pdf-python is required unless --skip-pdf is set')
        import re
        label=re.sub(r'[^A-Za-z0-9_.-]+','_',args.subject+'_'+args.session_label).strip('_')
        pdf_output=root/f'{label}_qc_report.pdf'
        subprocess.run([args.pdf_python,str(Path(__file__).with_name('render_human_qc_pdf.py')),str(root/'report_content.json'),'--output',str(pdf_output)],check=True)
    input_names=['session_qc.json','trials.csv','ccg_curves.csv','ccg_trials.csv',
        'representative_gaze.csv','validation.csv','condition_groups.csv','provenance.json',
        'calibration_validation.csv']
    write_artifact_provenance(root,args,[root/name for name in input_names if (root/name).is_file()],
        timing_path if timing is not None else None,pdf_output,checks)
    print(json.dumps(plain({k:v for k,v in metrics.items() if k not in ('curve_checks','calibration_epochs')}),indent=2))


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,np.generic):return plain(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def write_json(path,value):
    path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def write_artifact_provenance(root,args,input_paths,timing_path=None,pdf_output=None,checks=()):
    """Finalize code/input provenance, then hash every final QC artifact.

    This runs after PDF generation so the manifest includes the finished PDF
    and generation_provenance.json. The manifest excludes only itself.
    """
    root=Path(root).resolve();source_root=Path(__file__).resolve().parent.parent
    code_paths=[Path(__file__).resolve(),Path(__file__).with_name('render_human_qc_pdf.py').resolve()]
    records=[]
    for path in dict.fromkeys(Path(path).resolve() for path in input_paths):
        records.append(dict(role='qc_input',name=path.name,path=str(path),bytes=path.stat().st_size,sha256=file_sha256(path)))
    if timing_path is not None:
        path=Path(timing_path).resolve()
        records.append(dict(role='timing_input',name=path.name,path=str(path),bytes=path.stat().st_size,sha256=file_sha256(path)))
    commit=None;dirty=None
    try:
        commit=subprocess.check_output(['git','-C',str(source_root),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(['git','-C',str(source_root),'status','--porcelain'],text=True,stderr=subprocess.DEVNULL).strip())
    except (OSError,subprocess.CalledProcessError):pass
    pdf_environment=None
    if pdf_output is not None:
        query='import json,sys,reportlab;print(json.dumps(dict(python=sys.version,reportlab=reportlab.Version)))'
        pdf_environment=json.loads(subprocess.check_output([str(args.pdf_python),'-c',query],text=True))
    generation=dict(schema='cops-human-report-generation-v1',date=args.analysis_date,
        numerical_python=sys.version,versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),
        pdf_environment=pdf_environment,source_root_at_computation=str(source_root),
        analysis_git_commit=commit,source_worktree_dirty=dirty,
        code_sha256={str(path.relative_to(source_root)).replace('\\','/'):file_sha256(path) for path in code_paths},
        inputs=records,cli=dict(input_dir=str(root),subject=args.subject,session_label=args.session_label,
            analysis_date=args.analysis_date,bootstrap=int(args.bootstrap),seed=int(args.seed),
            timing_summary=None if timing_path is None else str(Path(timing_path).resolve()),
            pdf_python=None if args.pdf_python is None else str(args.pdf_python),
            skip_pdf=bool(args.skip_pdf),pdf_output=None if pdf_output is None else str(Path(pdf_output).resolve())),
        checks=dict(plot_means_match_matlab=bool(checks) and all(check['trial_mean_matches_plotCCG2'] for check in checks),
            pdf_generated_this_run=pdf_output is not None,raw_recordings_opened_by_report_builder=False))
    write_json(root/'generation_provenance.json',generation)
    artifacts=[dict(name=path.name,bytes=path.stat().st_size,sha256=file_sha256(path))
        for path in sorted(root.iterdir(),key=lambda path:path.name) if path.is_file() and path.name!='report_manifest.json']
    write_json(root/'report_manifest.json',dict(schema='cops-human-report-artifacts-v1',analysis_commit=commit,files=artifacts))
    return generation


def mean_finite(values,axis=0):
    values=np.asarray(values,float);n=np.isfinite(values).sum(axis=axis)
    return np.divide(np.where(np.isfinite(values),values,0).sum(axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)


def bootstrap_curves(ct,curves,groups,selected,repetitions,seed):
    if repetitions<2:raise ValueError('At least two bootstrap resamples are required')
    if ct.duplicated(['variant','groupIndex','trialIndex','lagSec']).any():raise ValueError('Duplicate trial CCG values')
    records=[];matrices={};means={};cis={};checks=[]
    variants=set(curves.variant.dropna())|{'closest_2hz','closest_unfiltered','initial_left_2hz','initial_right_2hz'}
    for variant in sorted(variants):
        for g in groups.itertuples():
            ids=selected.loc[np.isclose(selected.background,g.background)&np.isclose(selected.visibility,g.visibility),'trialIndex'].sort_values().to_numpy(int)
            if len(ids)!=int(g.nTrialsRequested):raise ValueError('Condition count differs from selected session trials')
            actual=curves[(curves.variant==variant)&(curves.groupIndex==g.groupIndex)].sort_values('lagSec');lags=actual.lagSec.to_numpy(float)
            rows=ct[(ct.variant==variant)&(ct.groupIndex==g.groupIndex)]
            if not set(rows.trialIndex).issubset(set(ids)):raise ValueError('CCG trial does not belong to its condition')
            matrix=rows.pivot(index='trialIndex',columns='lagSec',values='ccg2D').reindex(index=ids,columns=lags)
            values=matrix.to_numpy(float);mean=mean_finite(values);support=np.isfinite(values).sum(axis=0)
            lo=np.full(len(lags),np.nan);hi=lo.copy();finite=np.zeros(len(lags),int)
            if len(lags) and len(ids):
                rng=np.random.default_rng(np.random.SeedSequence([seed,int(g.groupIndex)]))
                draws=rng.integers(len(ids),size=(repetitions,len(ids)));boot=mean_finite(values[draws],axis=1);finite=np.isfinite(boot).sum(axis=0)
                for k in np.flatnonzero((support>=2)&(finite>=2)):lo[k],hi[k]=np.quantile(boot[np.isfinite(boot[:,k]),k],[.025,.975])
            np.testing.assert_allclose(actual.ccg2D.to_numpy(float),mean,rtol=1e-8,atol=1e-10,equal_nan=True)
            used=int(np.isfinite(values).any(axis=1).sum());key=(variant,int(g.groupIndex));matrices[key]=matrix;means[key]=(lags,mean);cis[key]=(lo,hi)
            checks.append(dict(variant=variant,groupIndex=int(g.groupIndex),trial_mean_matches_plotCCG2=True,nTrials=used,nTrialsRequested=len(ids)))
            for i,lag in enumerate(lags):records.append(dict(variant=variant,groupIndex=int(g.groupIndex),background=g.background,visibility=g.visibility,lagSec=lag,mean=mean[i],lower95=lo[i],upper95=hi[i],nTrials=used,nTrialsRequested=len(ids),nTrialsAtLag=int(support[i]),nBootstrapFiniteAtLag=int(finite[i])))
    names=['variant','groupIndex','background','visibility','lagSec','mean','lower95','upper95','nTrials','nTrialsRequested','nTrialsAtLag','nBootstrapFiniteAtLag']
    result=pd.DataFrame(records,columns=names)
    if result.empty:
        for name in names:
            if name!='variant':result[name]=pd.Series(dtype=float)
    return result,matrices,means,cis,checks


def as_number(value):
    try:return float(value)
    except (TypeError,ValueError):return np.nan


def nfmt(value,digits=2):
    try:value=float(value)
    except (TypeError,ValueError):return 'not available'
    return f'{value:.{digits}f}' if np.isfinite(value) else 'not available'


def numeric(frame,name):
    return pd.to_numeric(frame[name],errors='coerce') if name in frame else pd.Series(np.nan,index=frame.index)


def build_report_content(qc,trials,selected,validation,groups,means,matrices,args,timing=None):
    from xml.sax.saxutils import escape
    if timing:
        a=qc.get('rawSourceSha256');b=timing.get('provenance',{}).get('rawSha256')
        if a and b and a.lower()!=b.lower():raise ValueError('Timing audit belongs to a different session')
        if timing.get('nSavedTrials',len(trials))!=len(trials) or timing.get('nCompletedMainTrials',len(selected))!=len(selected):raise ValueError('Timing audit trial scope differs')
    phases=trials.runPhase.astype(str).value_counts().to_dict();phase_text='; '.join(f'{n} {phase}' for phase,n in phases.items())
    geom=qc.get('geometry',{});rect=geom.get('screenRect',[])
    geometry=(f'{nfmt(rect[2]-rect[0],0)} x {nfmt(rect[3]-rect[1],0)} pixels; {nfmt(geom.get("monitorWidthCm"))} cm monitor width; {nfmt(geom.get("viewingDistanceCm"))} cm viewing distance.' if len(rect)==4 else 'Display geometry was not supplied.')
    target_nums=sorted(numeric(selected,'targetNum').dropna().unique());coherence=sorted(numeric(selected,'coherence').dropna().unique());visibility=sorted(numeric(selected,'visibility').dropna().unique())
    blocks=int(numeric(selected,'jointBlock').dropna().nunique());centers=len(selected[['rewardCenterXpx','rewardCenterYpx']].dropna().drop_duplicates()) if {'rewardCenterXpx','rewardCenterYpx'}.issubset(selected) else None
    valid=as_number(qc.get('native',{}).get('weightedFiniteFractionMain',np.nan))*100
    sampling=numeric(selected,'samplingHz').median();nominal=qc.get('savedRefreshRateHz',np.nan)
    def hz(value):return 1/value if np.isfinite(value) and value>0 else np.nan
    sync_hz=hz(numeric(selected,'recordedRefreshIntervalSec').median());observed=hz(numeric(selected,'medianFlipIntervalSec').median());missed=numeric(selected,'missedRefreshes').median()
    flags=selected.frameTimingPassed.astype(str).str.lower() if 'frameTimingPassed' in selected else pd.Series(dtype=str)
    known=flags.isin(['0','1','false','true','0.0','1.0']);failed=flags.isin(['0','false','0.0'])
    right=numeric(validation,'rightRadialErrorDeg').median();left=numeric(validation,'leftRadialErrorDeg').median()
    epochs=qc.get('calibrationEpochs',[]);epochs=[epochs] if isinstance(epochs,dict) else epochs
    window=qc.get('baseCCGOptions',{}).get('ccgWindowSec',[-.5,1.5]);peaks=[];descriptives=[]
    for row in groups.itertuples():
        lag,y=means[('closest_2hz',int(row.groupIndex))];ok=np.isfinite(y)&(lag>=max(0,window[0]))&(lag<=window[1]);indices=np.flatnonzero(ok)
        k=indices[np.argmax(y[ok])] if len(indices) else None;planned=lag[(lag>=max(0,window[0]))&(lag<=window[1])]
        boundary=bool(k is not None and len(planned) and (np.isclose(lag[k],planned[0],atol=1e-9) or np.isclose(lag[k],planned[-1],atol=1e-9)))
        used=int(np.isfinite(matrices[('closest_2hz',int(row.groupIndex))].to_numpy(float)).any(axis=1).sum())
        peaks.append(dict(groupIndex=int(row.groupIndex),background=row.background,visibility=row.visibility,nTrials=used,maxMeanCorrelation=None if k is None else y[k],lagAtDescriptiveMaxSec=None if k is None else lag[k],searchedPositiveLagUpperSec=window[1],peakAtLagBoundary=boundary))
        subset=selected[np.isclose(selected.background,row.background)&np.isclose(selected.visibility,row.visibility)]
        descriptives.append(dict(background=row.background,visibility=row.visibility,nTrials=len(subset),medianOfTrialMedianNearestTargetDistanceDeg=numeric(subset,'medianNearestTargetDistanceDeg').median(),medianPointsEarned=numeric(subset,'pointsEarned').median()))
    peaks=pd.DataFrame(peaks);descriptives=pd.DataFrame(descriptives)
    label=lambda r:('No background' if np.isclose(r.background,-1) else f'Background {r.background:g}')+f', visibility {r.visibility:g}'
    condition_table=[['Condition','Requested / finite CCG trials','Median distance (deg)','Descriptive maximum r']]
    for row in peaks.itertuples():
        request=int(groups[groups.groupIndex==row.groupIndex].nTrialsRequested.iloc[0]);d=descriptives[np.isclose(descriptives.background,row.background)&np.isclose(descriptives.visibility,row.visibility)].iloc[0]
        condition_table.append([label(row),f'{request} / {row.nTrials}',nfmt(d.medianOfTrialMedianNearestTargetDistanceDeg),nfmt(row.maxMeanCorrelation,3)+(' (boundary)' if row.peakAtLagBoundary else '')])
    peak_text=f'Table maxima search the entire planned positive-lag window [0, {window[1]:g}] s. They are descriptive, selection-conditioned quantities; no monotonic ordering or formal condition difference is assumed.'
    boundary=peaks[peaks.peakAtLagBoundary]
    if len(boundary):peak_text+=' Boundary maxima have unresolved timing: '+'; '.join(label(r) for r in boundary.itertuples())+'.'
    calibration_table=[['Calibration epoch','Main-trial coverage','Validation presentations','Median error R / L (deg)','Maximum error R / L (deg)']]
    for epoch in epochs:
        name=str(epoch.get('calibrationFile',epoch.get('epochId','not specified'))).replace('\\','/').split('/')[-1]
        coverage=f'{epoch.get("nMainTrials","not available")} main trials; indices {epoch.get("firstOriginalTrialIndex","?")}-{epoch.get("lastOriginalTrialIndex","?")}'
        calibration_table.append([name,coverage,epoch.get('validationPresentations','not available'),f'{nfmt(epoch.get("medianRightRadialErrorDeg"))} / {nfmt(epoch.get("medianLeftRadialErrorDeg"))}',f'{nfmt(epoch.get("maxRightRadialErrorDeg"))} / {nfmt(epoch.get("maxLeftRadialErrorDeg"))}'])
    validation_scope=qc.get('validationScope','Embedded calibration only; coverage of other epochs has not been established.')
    calibration_text=f'The embedded validation summary contains {len(validation)} presentations, with median radial error {nfmt(right)} / {nfmt(left)} deg (R / L). Scope: {escape(str(validation_scope))}. It is not an overall session accuracy estimate.'
    calibration_text+=(' Matched calibration epochs below show their actual main-trial coverage. Per-trial calibration snapshots retain mid-session changes; the final calibration is not retroactively applied to earlier trials.' if epochs else ' No matched epoch-validation table was supplied. Validation error is not task-tracking precision.')
    analog_min=numeric(selected,'analogMin').min();analog_max=numeric(selected,'analogMax').max()
    if np.isfinite(analog_min) and np.isfinite(analog_max):
        analog=(f'ADC summaries are flat at {nfmt(analog_min)} V, providing no usable pulse contrast.' if np.isclose(analog_min,analog_max,rtol=0,atol=1e-10) else f'ADC voltage summaries span {nfmt(analog_min)} to {nfmt(analog_max)} V. Variation alone does not verify physical onset or successful decoding.')
    else:analog='No usable ADC summary was supplied; independent physical-onset verification is not established by this report.'
    timing_paragraphs=[f'<b>Clock estimates.</b> Saved refresh metadata: {nfmt(nominal)} Hz; saved sync interval: {nfmt(sync_hz)} Hz; median recorded flip cadence: {nfmt(observed)} Hz. '+escape(str(qc.get('refreshRateSource','Interpret realized cadence from saved timestamps.'))),f'<b>Cadence diagnostic.</b> {int(failed.sum())} of {int(known.sum())} available selected-trial flags fail; median missed-refresh-slot count is {nfmt(missed,0)}. These are not lost target-step or photodiode bit-error counts. Nominal target update rate: {nfmt(qc.get("targetStepHz"))} Hz.',f'<b>Independent verification.</b> {analog} Native tracker cadence is {nfmt(sampling)} Hz and finite-sample support is {nfmt(valid)}%.']
    if timing:
        scope=timing.get('scopes',{}).get('completedMainGoOnly',{});target=timing.get('mainTargetTiming',{})
        if scope:timing_paragraphs.append(f'<b>Matched detailed audit.</b> GO-only adjacent flips: {scope.get("lateIntervals","not available")} late of {scope.get("intervals","not available")} ({nfmt(scope.get("lateIntervalPercent"))}%).')
        if target:
            q=target.get('intervalMsQuantiles',{});drift=target.get('finalScheduleDriftMsQuantiles',{})
            timing_paragraphs.append(f'<b>Target updates.</b> {target.get("skippedStepJumps","not available")} skipped-step jumps; {target.get("nonmonotonicSteps","not available")} non-monotonic steps. Median interior onset interval: {nfmt(q.get("median"))} ms; median final schedule drift: {nfmt(drift.get("median"))} ms; maximum positive drift: {nfmt(target.get("maximumPositiveScheduleDriftMs"))} ms. These are software-timestamp measurements.')
    else:timing_paragraphs.append('No matched detailed timing audit was supplied. This page uses only compact per-trial timing summaries.')
    points=numeric(selected,'pointsEarned').sum(min_count=1);step=qc.get('ccgLagStepSec',np.nan);step=as_number(np.nanmedian(step)) if isinstance(step,list) and len(step) else as_number(step)
    identity=args.subject+(f' | {args.session_label}' if args.session_label else '');date=f' | {args.analysis_date}' if args.analysis_date else ''
    overview=[f'This recording contains {len(trials)} saved trial records ({escape(phase_text)}). CCGs use {len(selected)} completed, scored main trials. Main-trial target counts: '+', '.join(f'{v:g}' for v in target_nums)+'.',f'Saved target visibility values: '+', '.join(f'{v:g}' for v in visibility)+'. Saved motion-coherence values: '+', '.join(f'{v:g}' for v in coherence)+'. No-background trials, when present, remain a separate reference.',f'Selected trials cover {blocks} recorded reward-block IDs'+(f' and {centers} distinct saved reward centers' if centers is not None else '')+'. Findings describe this session; trial-bootstrap intervals do not establish population effects.']
    practice=qc.get('separatePracticeFiles')
    if practice is not None:overview[0]+=f' QC metadata list {practice} separate practice files; these are not added to main-trial CCG counts.'
    methods=[['Item','Choice'],['Input',f'One recording; {len(selected)} completed, scored main trials with original indices retained.'],['Geometry',geometry],['Native gaze','Already calibrated pixels; tracker-to-PTB anchors; mean available eyes; appropriate per-trial calibration; no analog recalibration.'],['Displayed targets','Saved frameStep/flip_info mapping and explicit zero clock offsets, as recorded by the exporter.'],['Vector CCG','Existing plotCCG2/ccg; geometrically closer target once per trial. This is a selection-conditioned proxy, not an inferred state.'],['Preprocessing',qc.get('preprocessing','See exporter metadata for preprocessing settings.')],['Controls','Fixed initially-left/right targets and unfiltered sensitivity where exported; no-background reference kept separate.'],['Uncertainty',f'{args.bootstrap} whole-original-trial resamples per condition; seed {args.seed}; pointwise 95% intervals require at least two supported trials.'],['Timing limits',f'Lag spacing about {nfmt(1000*step,1)} ms. Filtered maxima are descriptive, not physiological latency estimates or condition tests.']]
    metric_cal={'value':len(epochs),'label':'matched calibration epochs'} if epochs else {'value':f'{nfmt(right)} / {nfmt(left)} deg','label':'embedded validation median R / L'}
    content=dict(title=f'{args.subject} | Session quality report',subtitle=identity+' | Recording quality, descriptive behavior and vector CCG'+date,footer=identity+' | Human session quality and vector CCG',metrics=[{'value':len(selected),'label':'completed main trials'},{'value':f'{nfmt(valid)}%','label':'finite native gaze samples'},{'value':f'{nfmt(sampling,0)} Hz','label':'native tracker cadence'},{'value':f'{nfmt(observed,1)} Hz','label':'typical recorded flip cadence'},metric_cal,{'value':blocks,'label':'observed reward-block IDs'}],overview=overview,overview_caption='Counts and performance are descriptive for this participant/session. Calibration and timing scopes remain separate.',pages=[
        dict(title='Clocks and recording quality',figure='timing_quality.png',figure_height=305,caption='Selected completed main trials; observed flips, native gaze clocks and saved estimates remain distinct.',paragraphs=timing_paragraphs),
        dict(title='Vector CCG across target visibility',figure='ccg_coherence.png',figure_height=350,caption='Positive lag means gaze follows target. Visibility colors and any dashed no-background reference describe separate conditions. Bands are pointwise trial-bootstrap intervals.',paragraphs=[peak_text,'The primary target is chosen from the same gaze recording. This conditional proxy requires fixed-target and unfiltered controls; overlapping confidence bands are not a formal condition test.']),
        dict(title='Fixed-target controls and condition support',figure='ccg_fixed_target_controls.png',figure_height=215,caption='Canonical initially-left/right identities persist within each trial; they do not necessarily remain on that side.',table=condition_table,column_widths=[170,100,110,119],paragraphs=['Distance is the median of per-trial median geometric distance to the nearer target. Geometric proximity does not identify attention. Boundary CCG maxima have unresolved timing.']),
        dict(title='Illustrative native gaze',figure='representative_gaze.png',figure_height=300,caption='Deterministic exporter-selected trials; first six seconds shown. Gaze is native and unfiltered; targets use saved frame logs.',paragraphs=[f'Total selected main-trial reward: {nfmt(points,0)} task points. This is a session-specific descriptive total.',f'Observed reward blocks: {blocks}. These coverage counts alone do not establish learning or adaptation.']),
        dict(title='Calibration coverage and validation',paragraphs=[calibration_text],table=calibration_table if epochs else None,column_widths=[145,90,64,100,100]),
        dict(title='Methods and reproducibility',table=methods,column_widths=[102,397],paragraphs=['Raw MAT/EDF recordings remain unchanged. This report reads compact derived tables and excludes participant feedback and free text.','session_qc.json/provenance.json record metadata and source hashes. trials.csv retains original trial indices; ccg_trials.csv contains trial-level curves; ccg_bootstrap.csv records intervals and support.'])])
    metrics=dict(subject=args.subject,session_label=args.session_label,analysis_date=args.analysis_date,main_trials=len(selected),phase_counts=phases,valid_native_percent=valid,typical_recorded_flip_cadence_hz=observed,saved_sync_interval_hz=sync_hz,saved_refresh_rate_hz=nominal,calibration_median_right_deg=right,calibration_median_left_deg=left,calibration_validation_scope=validation_scope,calibration_epochs=epochs,whole_trial_bootstrap=args.bootstrap,bootstrap_seed=args.seed,condition_counts=groups.to_dict('records'),detailed_timing_supplied=timing is not None,nPlots=5)
    return content,metrics,peaks,descriptives


if __name__=='__main__':main()
