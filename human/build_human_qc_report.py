"""Create figures, whole-trial bootstrap tables and a PDF for one human pilot.

Inputs are compact CSV/JSON files made by export_human_session_qc.m. This
script never opens or changes the raw MAT/EDF recording. Run with a Python
providing NumPy, pandas and Matplotlib; PDF rendering uses --pdf-python.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

COLORS={0.6:'#315b9c',0.7:'#13818a',0.8:'#559447',0.9:'#d39520',1.0:'#ba4e4b'}
INK='#19384c';GRAY='#61727e';GRID='#dbe3e6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':GRID,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':11,'axes.titleweight':'semibold','axes.titlepad':10,'legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})


def boolean(s):
    if s.dtype==bool:return s
    return s.astype(str).str.lower().isin(['1','true'])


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
    parser.add_argument('input_dir');parser.add_argument('--subject',default='t002');parser.add_argument('--bootstrap',type=int,default=1000);parser.add_argument('--seed',type=int,default=20261124);parser.add_argument('--pdf-python',required=True)
    args=parser.parse_args();root=Path(args.input_dir).resolve()
    qc=json.loads((root/'session_qc.json').read_text(encoding='utf-8-sig'))
    trials=pd.read_csv(root/'trials.csv');curves=pd.read_csv(root/'ccg_curves.csv');ct=pd.read_csv(root/'ccg_trials.csv');gaze=pd.read_csv(root/'representative_gaze.csv');validation=pd.read_csv(root/'validation.csv');groups=pd.read_csv(root/'condition_groups.csv')
    selected=trials[boolean(trials.selectedForCCG)].copy();assert len(selected)>0
    rng=np.random.default_rng(args.seed);rows=[];matrices={};means={};cis={};checks=[]
    for (variant,g),data in ct.groupby(['variant','groupIndex'],sort=True):
        matrix=data.pivot(index='trialIndex',columns='lagSec',values='ccg2D').sort_index(axis=1)
        values=matrix.to_numpy(float);lags=matrix.columns.to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            mean=np.nanmean(values,axis=0)
            draws=rng.integers(0,len(values),size=(args.bootstrap,len(values)))
            boot=np.nanmean(values[draws],axis=1)
            lo,hi=np.nanquantile(boot,[.025,.975],axis=0)
        actual=curves[(curves.variant==variant)&(curves.groupIndex==g)].sort_values('lagSec')
        assert len(actual)==len(lags)
        np.testing.assert_allclose(actual.lagSec,lags,atol=1e-10)
        np.testing.assert_allclose(actual.ccg2D,mean,atol=1e-10,equal_nan=True)
        checks.append({'variant':variant,'groupIndex':int(g),'trial_mean_matches_plotCCG2':True,'nTrials':len(values)})
        matrices[(variant,int(g))]=matrix;means[(variant,int(g))]=(lags,mean);cis[(variant,int(g))]=(lo,hi)
        meta=groups[groups.groupIndex==g].iloc[0]
        for i,lag in enumerate(lags):rows.append({'variant':variant,'groupIndex':int(g),'background':meta.background,'visibility':meta.visibility,'lagSec':lag,'mean':mean[i],'lower95':lo[i],'upper95':hi[i],'nTrials':len(values),'nTrialsAtLag':int(np.isfinite(values[:,i]).sum())})
    bootstrap=pd.DataFrame(rows);bootstrap.to_csv(root/'ccg_bootstrap.csv',index=False)
    ordered=groups.sort_values(['background','visibility'],ascending=[False,True])
    def group_style(row):
        ref=float(row.background)==-1
        color='#263c49' if ref else COLORS[round(float(row.visibility),1)]
        n=int(row.nTrialsRequested);contrib=len(matrices[('closest_2hz',int(row.groupIndex))])
        label=f'No background (n={contrib})' if ref else f'{row.visibility:.1f} (n={contrib})'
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
    fig.suptitle(f'{args.subject} | Gaze-target vector CCG by target visibility',fontsize=15,fontweight='semibold')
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
    labels=[('Clear' if r.background==-1 else f'{r.visibility:.1f}') for r in ordered.itertuples()]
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
    fig.suptitle(f'{args.subject} | Coverage and descriptive performance',fontsize=14,fontweight='semibold');save(fig,root,'qc_overview')
    # Clock figures distinguish saved estimates from realized flip intervals.
    fig,axes=plt.subplots(2,2,figsize=(11.2,6.7),layout='constrained')
    hist=qc.get('timingHistograms',{})
    if 'flipIntervalEdgesMs' in hist:
        edges=np.asarray(hist['flipIntervalEdgesMs']);counts=np.asarray(hist['flipIntervalCounts']);centers=(edges[:-1]+edges[1:])/2
        axes[0,0].bar(centers,counts,width=np.diff(edges)*.95,color='#187f87');axes[0,0].set_yscale('log');axes[0,0].set_xlim(0,min(60,edges[-1]));style(axes[0,0],'Recorded interval between flips (ms)','Intervals (log scale)')
        axes[0,0].axvline(1000/float(qc['savedRefreshRateHz']),color='#bd6d3c',linestyle='--',label='Saved 60-Hz estimate')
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
        axes[0,j].set_title(f'Trial {int(trial)} | visibility {data.visibility.iloc[0]:.1f}',loc='left')
    axes[0,0].legend(ncol=3,fontsize=7.8,loc='upper left');fig.suptitle('Raw native gaze and frame-mapped targets | first 6 seconds',fontsize=14,fontweight='semibold');save(fig,root,'representative_gaze')
    # Descriptive peak table; lag values are not physiological latency estimates.
    peaks=[]
    for row in ordered.itertuples():
        lags,y=means[('closest_2hz',int(row.groupIndex))];ok=np.isfinite(y)&(lags>=0)&(lags<=1)
        index=np.flatnonzero(ok)[np.argmax(y[ok])]
        peaks.append({'groupIndex':int(row.groupIndex),'background':row.background,'visibility':row.visibility,'nTrials':len(matrices[('closest_2hz',int(row.groupIndex))]),'maxMeanCorrelation_0to1s':y[index],'lagAtDescriptiveMaxSec':lags[index]})
    peaks=pd.DataFrame(peaks);peaks.to_csv(root/'ccg_descriptive_peaks.csv',index=False)
    nominal=qc['savedRefreshRateHz'];sync_hz=1/selected.recordedRefreshIntervalSec.median();observed=1/selected.medianFlipIntervalSec.median();valid=100*qc['native']['weightedFiniteFractionMain'];right=validation.rightRadialErrorDeg.median();left=validation.leftRadialErrorDeg.median();missed=selected.missedRefreshes.median();step=qc.get('ccgLagStepSec',float(np.median(np.diff(means[('closest_2hz',int(ordered.iloc[0].groupIndex))][0]))))
    if isinstance(step,list):step=float(np.median(step))
    low_support=int(curves.nTrialsAtLag.min());points=selected.pointsEarned.sum();block_count=selected.jointBlock.nunique()
    condition_table=[['Condition','Trials requested / used','Median distance (deg)','Descriptive maximum r']];descriptives=[]
    for row in ordered.itertuples():
        p=peaks[peaks.groupIndex==row.groupIndex].iloc[0];label='No background, 1.0' if row.background==-1 else f'Background, {row.visibility:.1f}'
        subset=selected[(selected.background==row.background)&np.isclose(selected.visibility,row.visibility)];dist=float(subset.medianNearestTargetDistanceDeg.median());point_median=float(subset.pointsEarned.median());condition_table.append([label,f'{int(row.nTrialsRequested)} / {int(p.nTrials)}',fmt(dist,2),fmt(p.maxMeanCorrelation_0to1s,3)]);descriptives.append({'background':row.background,'visibility':row.visibility,'nTrials':len(subset),'medianOfTrialMedianNearestTargetDistanceDeg':dist,'medianPointsEarned':point_median})
    descriptives=pd.DataFrame(descriptives);descriptives.to_csv(root/'condition_descriptives.csv',index=False)
    bg_desc=descriptives[descriptives.background==1].sort_values('visibility');low=bg_desc.iloc[0];high=bg_desc.iloc[-1];clear_desc=descriptives[descriptives.background==-1].iloc[0];bg_peaks=peaks[peaks.background==1];clear_peak=float(peaks[peaks.background==-1].maxMeanCorrelation_0to1s.iloc[0])
    geometric_text=f'Nearest-target distance is the median of per-trial medians. It is generally smaller at higher visibility ({low.medianOfTrialMedianNearestTargetDistanceDeg:.2f} deg at {low.visibility:.1f}; {high.medianOfTrialMedianNearestTargetDistanceDeg:.2f} deg at {high.visibility:.1f}), with {clear_desc.medianOfTrialMedianNearestTargetDistanceDeg:.2f} deg in no-background trials. This is descriptive within-subject evidence, not a formal condition comparison. '
    response_text=f'The no-background reference has a mean filtered maximum r = {clear_peak:.3f}. Background-present maxima range from {bg_peaks.maxMeanCorrelation_0to1s.min():.3f} to {bg_peaks.maxMeanCorrelation_0to1s.max():.3f}; the pilot does not show a simple monotonic ordering of CCG maxima across visibility. '
    methods_table=[['Item','Choice'],['Input',f'One physical recording; {len(selected)} completed scored main trials. Pre/practice excluded from CCG.'],['Geometry','1920 x 1080 pixels; 54 cm monitor width; 65 cm viewing distance. Position distances use the repository px2deg scale.'],['Native gaze','Already calibrated pixels; per-trial eye calibration; tracker-to-PTB anchors; mean of available eyes; no analog recalibration.'],['Displayed targets','Saved frameStep + flip_info mapping; frame and step clock offsets set to zero.'],['Vector CCG','Existing plotCCG2 / ccg implementations; 2D velocity dot-product normalized by vector powers.'],['Primary reference','Geometrically closer target chosen once per trial; a conditional proxy, not an inferred state.'],['Controls','Fixed initially-left and initially-right target; unfiltered gaze sensitivity; no-background trials kept separate.'],['Preprocessing','2-Hz zero-phase gaze filter in primary view; no blink interpolation or saccade removal; standard rectangular texture mask.'],['Aggregation','First gaze sample per target step; chunk demeaning; established minimum 0.1-s chunks; equal trial means.'],['Uncertainty',f'{args.bootstrap} whole-trial bootstrap resamples within each condition; seed {args.seed}; pointwise 95% intervals. One-session descriptive uncertainty.'],['Timing limit',f'Lag spacing about {1000*float(step):.1f} ms, on the target-step scale. Filtered maxima are not physiological response latencies.']]
    content={'title':f'{args.subject} | Human pilot report','subtitle':'Recording quality, descriptive behavior and vector CCG across target visibility | 24 November 2026','metrics':[{'value':len(selected),'label':'completed main trials'},{'value':f'{valid:.2f}%','label':'valid native gaze samples'},{'value':f'{selected.samplingHz.median():.0f} Hz','label':'native EyeLink cadence'},{'value':f'{observed:.1f} Hz','label':'typical recorded flip cadence'},{'value':f'{right:.2f} / {left:.2f} deg','label':'median validation error R / L'},{'value':block_count,'label':'observed reward block'}],
      'overview':[f'The recording contains {len(trials)} saved records: {len(selected)} completed scored main trials and one pretrial. Two practice files are separate. All main trials use two targets and one fixed reward location.',
      'The requested coherence comparison uses <b>target_visibility = 0.6-1.0</b>. The separately saved motion-coherence field is 1 throughout. No-background trials are a distinct reference, not another visibility level.',
      'Gaze support is high, while the flip logs contain timing irregularities. The following report keeps these quality dimensions separate and makes no population or learning-rate inference.'],
      'footer':f'{args.subject} | Human pilot quality and vector CCG | 2026-11-24','overview_caption':'Counts and performance are descriptive for one participant/session. Nearest-target distance is geometric proximity; it does not identify the attended target.',
      'pages':[
       {'title':'Clocks and recording quality','figure':'timing_quality.png','figure_height':330,'caption':'Cadence summaries use the saved timestamps. All panels summarize completed main trials. Gaze intervals retain the native tracker clock.',
        'paragraphs':[f'<b>What the saved {nominal:.0f}-Hz value means.</b> ex.setup.refreshRate is window metadata assigned by FrameRate(ex.setup.window). The current task implementation queries/caches a flip-interval estimate. The saved binary-sync interval corresponds to {sync_hz:.2f} Hz, and the median observed flip intervals correspond to {observed:.2f} Hz; longer intervals are shown above. This mismatch alone does not establish a display configuration error or its cause.',
        f'<b>Realized display cadence.</b> {int((~boolean(selected.frameTimingPassed)).sum())} of {len(selected)} main trials carry the saved cadence flag; median missed-refresh count is {missed:.0f}. Those flags count long flip intervals relative to their configured reference; they are not counts of dropped target steps or photodiode bit-decoding errors. Target updates are nominally 30 Hz; CCG target alignment uses the recorded frame logs.',
        '<b>Independent timing verification.</b> Recorded ADC channels are flat at -10 V, so they cannot verify physical display onset. Software/VBL timing remains available. Native gaze sampling is close to 500 Hz and has high finite-sample support.']},
       {'title':'Vector CCG across coherence / visibility','figure':'ccg_coherence.png','figure_height':365,'caption':'Positive lag means gaze follows target. Colors represent saved target visibility under background=1; the dashed line is the separate no-background reference. Bands are pointwise whole-trial bootstrap intervals.',
        'paragraphs':[response_text+'The calculation reuses plotCCG2, with equal trial aggregation and explicit settings recorded in session_qc.json. The primary target is selected once per trial by geometric gaze proximity. Selection uses the same recording, so the resulting curve is conditional on that rule.',
        f'The filtered and unfiltered views expose preprocessing sensitivity. The lag grid is approximately {1000*float(step):.1f} ms after actual-frame mapping and target-step collapse. Do not interpret a filtered CCG maximum as a physiological latency or use overlapping bands as a formal condition test.']},
       {'title':'Fixed-target controls and condition support','figure':'ccg_fixed_target_controls.png','figure_height':220,'caption':'These controls keep target identity fixed within each trial and avoid selecting the closer target from gaze. Canonical initially-left/right labels can differ from saved target 1/2 and need not remain on that side.',
        'table':condition_table,'column_widths':[170,105,110,114],
        'paragraphs':[geometric_text+'The maxima in the table are descriptive maxima of the mean filtered proxy curve over 0-1 s. They are not hypothesis tests, corrected effect estimates, or latency estimates. Inspect fixed-target controls and individual-trial variation alongside the selected-target overlay.']},
       {'title':'Illustrative traces and interpretation','figure':'representative_gaze.png','figure_height':290,'caption':'The first completed background-present trial at each endpoint visibility was chosen before examining CCG values. Gaze is unfiltered; targets use saved frame logs. Only the first six seconds are displayed.',
        'paragraphs':[f'Calibration validation contains {len(validation)} target presentations. Median radial error is {right:.2f} deg for the right eye and {left:.2f} deg for the left eye; maximum errors are {validation.rightRadialErrorDeg.max():.2f} and {validation.leftRadialErrorDeg.max():.2f} deg. These are validation errors, not estimates of tracking precision during the task.',
        f'Total main-trial reward is {points:,.0f} task points. Performance and reward-related spatial preference can be explored within this recording. All main trials are in one reward block, so this dataset contains no reward-location switch from which to estimate adaptation across blocks.',
        'Next recordings should prioritize reliable display cadence and a usable photodiode signal. Additional completed reward blocks and independent sessions would support stronger learning and model-validation questions.']},
       {'title':'Methods, files and reproducibility','table':methods_table,'column_widths':[102,397],
        'paragraphs':['The raw MAT/EDF files were opened read-only. Compact tables and figures contain derived summaries and two illustrative gaze traces; participant feedback and free text are excluded. The duplicate main-session EDF copies are recorded in provenance.',
        'Inputs and analysis source hashes are stored in provenance.json. trials.csv retains original trial indices and quality flags; ccg_trials.csv retains per-trial curves; ccg_bootstrap.csv contains the plotted intervals; ccg_descriptive_peaks.csv contains the table values. The native-adapter regression and before/after analog parity checks are recorded separately.']}
      ]}
    (root/'report_content.json').write_text(json.dumps(content,indent=2)+'\n',encoding='utf-8')
    metrics={'subject':args.subject,'main_trials':len(selected),'valid_native_percent':valid,'typical_recorded_flip_cadence_hz':observed,'saved_sync_interval_hz':sync_hz,'saved_refresh_rate_hz':nominal,'calibration_median_right_deg':right,'calibration_median_left_deg':left,'whole_trial_bootstrap':args.bootstrap,'bootstrap_seed':args.seed,'curve_checks':checks,'condition_counts':groups.to_dict('records'),'nPlots':5}
    (root/'report_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')
    renderer=Path(__file__).with_name('render_human_qc_pdf.py')
    subprocess.run([args.pdf_python,str(renderer),str(root/'report_content.json'),'--output',str(root/f'{args.subject}_pilot_qc_report.pdf')],check=True)
    print(json.dumps({key:value for key,value in metrics.items() if key!='curve_checks'},indent=2))


if __name__=='__main__':main()
