function out = compute_human_behavior_trial(ex, T, modelStep, canonical1SavedTargetId, probability, scoreMask)
%COMPUTE_HUMAN_BEHAVIOR_TRIAL Native-gaze descriptions, not model validation.
% probability columns are fixed initial-left, initial-right, nontracking.
% The existing saccade detector and bias projection helper are unchanged.
modelStep = double(modelStep(:)); scoreMask = logical(scoreMask(:));
assert(numel(unique(modelStep)) == numel(modelStep) && ...
    isequal(size(probability), [numel(modelStep) 3]) && ismember(canonical1SavedTargetId,[1 2]));
ex.exp.CoPs.analysis.targetStepTimingMode = 'frame';
ex.exp.CoPs.analysis.frameStepOffsetSec = 0;
ex.exp.CoPs.analysis.stepClockOffsetSec = 0;
ex.exp.CoPs.analysis.targetStimOnMode = 'matlab';
assert(strcmp(T.Eye.source,'eyelink'), 'Behavior export requires native pixel gaze.');
[x,y,time,absolute,valid] = reconstructEyePx(ex,T,true,struct('eyeSelection','mean'));
[x1,y1,x2,y2,step] = mapTargetsByStep(ex,T,time);
go = absolute >= T.times.stimOn & absolute <= T.TrialEnd;
x=x(go); y=y(go); time=time(go); valid=valid(go);
x1=x1(go); y1=y1(go); x2=x2(go); y2=y2(go); step=double(step(go));
if canonical1SavedTargetId == 2
    [x1,x2]=deal(x2,x1); [y1,y2]=deal(y2,y1);
end
assert(numel(time)>=2 && all(diff(time)>0), 'Native clock must increase.');
dt=median(diff(time));
assert(isfield(T,'targetRadiusPx') && isscalar(T.targetRadiusPx) && ...
    isfinite(T.targetRadiusPx) && T.targetRadiusPx>0, ...
    'compute_human_behavior_trial:TargetRadius','A positive saved targetRadiusPx is required.');
captureRadius=double(T.targetRadiusPx); entryRadius=2.5*captureRadius;
reward=double(getGaussianCenterPx(ex,T)); reward=reward(:)';
assert(numel(reward)==2 && all(isfinite(reward)), 'Original per-trial reward center is required.');
sr=double(ex.setup.screenRect); tex=double(ex.exp.CoPs.graph.texture_dims(1))*double(ex.exp.CoPs.graph.size_mult);
left=(sr(3)-tex)/2; top=(sr(4)-tex)/2;
gazeValid=logical(valid) & isfinite(x) & isfinite(y) & x>=left & x<=left+tex & y>=top & y<=top+tex;
[modeled,row]=ismember(step,modelStep); n=numel(time);
state=nan(n,1); scored=false(n,1); tied=false(n,1);
maximum=max(probability,[],2); tiedStep=sum(probability==maximum,2)>1;
stateStep=nan(numel(modelStep),1); [~,winner]=max(probability,[],2);
stateStep(scoreMask)=winner(scoreMask); stateStep(stateStep==3)=0;
stateStep(scoreMask & tiedStep)=0;
state(modeled)=stateStep(row(modeled)); scored(modeled)=scoreMask(row(modeled)); tied(modeled)=tiedStep(row(modeled)) & scored(modeled);
d1=hypot(x1-reward(1),y1-reward(2)); d2=hypot(x2-reward(1),y2-reward(2));
closer=zeros(n,1); closer(d1<d2)=1; closer(d2<d1)=2;
tracking=modeled & gazeValid & scored & ismember(state,[1 2]);
eligible=tracking & closer>0;
choseCloser=eligible & state==closer;
center=[(sr(1)+sr(3))/2 (sr(2)+sr(4))/2];
bias=computeTrackedBiasMetricsCoPs(x1,y1,x2,y2,x,y,state,eligible,reward,center,dt);
rewardBias=nan(n,1); screenBias=rewardBias; specificBias=rewardBias;
rewardBias(eligible)=px2deg(bias.trackedBiasPx,ex.setup);
screenBias(eligible)=px2deg(bias.trackedScreenCenterBiasPx,ex.setup);
specificBias(eligible)=px2deg(bias.trackedGaussSpecificBiasPx,ex.setup);

summary=struct('nNativeGoSamples',n,'nUnmodeledGoSamples',sum(~modeled), ...
    'nModeledSamples',sum(modeled),'nInvalidOrOutOfBounds',sum(modeled & ~gazeValid), ...
    'nModelMissing',sum(modeled & gazeValid & ~scored), ...
    'nMAPTiedMax',sum(modeled & gazeValid & scored & tied), ...
    'nMAPNonTracking',sum(modeled & gazeValid & scored & ~tied & state==0), ...
    'nRewardTieOrInvalid',sum(tracking & closer==0), ...
    'nTrackingEligible',sum(eligible),'nTrackCloser',sum(choseCloser), ...
    'nTrackFarther',sum(eligible & state~=closer), ...
    'trackCloserFraction',localFraction(sum(choseCloser),sum(eligible)), ...
    'meanRewardBiasDeg',localMean(rewardBias),'nRewardBias',sum(isfinite(rewardBias)), ...
    'meanScreenBiasDeg',localMean(screenBias),'nScreenBias',sum(isfinite(screenBias)), ...
    'meanSpecificBiasDeg',localMean(specificBias),'nSpecificBias',sum(isfinite(specificBias)), ...
    'nZeroRewardAxis',sum(eligible & ~isfinite(rewardBias)), ...
    'captureRadiusPx',captureRadius,'entryRadiusPx',entryRadius,'nativeMedianDtSec',dt, ...
    'rewardCenterXPx',reward(1),'rewardCenterYPx',reward(2));
assert(summary.nModeledSamples==summary.nInvalidOrOutOfBounds+summary.nModelMissing+ ...
    summary.nMAPTiedMax+summary.nMAPNonTracking+summary.nRewardTieOrInvalid+summary.nTrackingEligible);
rows=cell(numel(modelStep),1);
for j=1:numel(modelStep)
    take=modeled & row==j;
    rows{j}=struct('step',modelStep(j),'scoreMask',scoreMask(j),'state',stateStep(j), ...
        'tiedMAP',scoreMask(j) && tiedStep(j),'nNativeSamples',sum(take), ...
        'nValidNativeSamples',sum(take & gazeValid),'nTrackingEligible',sum(take & eligible), ...
        'nTrackCloser',sum(take & choseCloser), ...
        'meanRewardBiasDeg',localMean(rewardBias(take)), ...
        'meanScreenBiasDeg',localMean(screenBias(take)), ...
        'meanSpecificBiasDeg',localMean(specificBias(take)));
end

% Split finite native samples before smoothing: no blink/gap interpolation,
% off-texture bridging, or event inference from SM3 transitions.
detector=struct('speedThreshDegPerSec',30,'minAmpDeg',1,'minDurSec',.008, ...
    'maxDurSec',5,'smoothFrames',5,'minDurFrames',max(1,round(.008/dt)), ...
    'maxDurFrames',max(1,round(5/dt)));
detectorValid=modeled & gazeValid;
newRun=detectorValid & [true; ~detectorValid(1:end-1) | diff(time)>1.5*dt];
starts=find(newRun); events=repmat(localEventTemplate,0,1);
for k=1:numel(starts)
    a=starts(k); b=a;
    while b<n && detectorValid(b+1) && time(b+1)-time(b)<=1.5*dt, b=b+1; end
    if b-a+1<2, continue; end
    [s0,s1,speed]=detectTrackingSaccadesCoPs(x(a:b),y(a:b),dt,ex.setup,detector);
    smoothX=movmean(x(a:b),detector.smoothFrames,'omitnan');
    smoothY=movmean(y(a:b),detector.smoothFrames,'omitnan');
    for j=1:numel(s0)
        i0=a+double(s0(j))-1; i1=a+double(s1(j))-1;
        p0=[x(i0) y(i0)]; p1=[x(i1) y(i1)];
        onsetDistance=[hypot(x(i0)-x1(i0),y(i0)-y1(i0)),hypot(x(i0)-x2(i0),y(i0)-y2(i0))];
        landingDistance=[hypot(x(i1)-x1(i1),y(i1)-y1(i1)),hypot(x(i1)-x2(i1),y(i1)-y2(i1))];
        enters=onsetDistance>entryRadius & landingDistance<=entryRadius;
        event=localEventTemplate;
        event.eventNo=numel(events)+1; event.startTimeRelSec=time(i0); event.stopTimeRelSec=time(i1);
        event.startStep=step(i0); event.stopStep=step(i1);
        event.durationBetweenSamplesSec=time(i1)-time(i0); event.durationSampleSupportSec=(i1-i0+1)*dt;
        event.amplitudeDeg=px2deg(hypot(p1(1)-p0(1),p1(2)-p0(2)),ex.setup);
        event.detectorAmplitudeDeg=px2deg(hypot(smoothX(s1(j))-smoothX(s0(j)), ...
            smoothY(s1(j))-smoothY(s0(j))),ex.setup);
        event.peakSpeedDegPerSec=max(speed(s0(j):s1(j)));
        event.onsetState=state(i0); event.landingState=state(i1);
        event.onsetScoreMask=scored(i0); event.landingScoreMask=scored(i1);
        event.onsetMAPTie=tied(i0); event.landingMAPTie=tied(i1);
        event.startX=p0(1); event.startY=p0(2); event.landingX=p1(1); event.landingY=p1(2);
        event.landingDistanceLeftPx=landingDistance(1); event.landingDistanceRightPx=landingDistance(2);
        event.rewardDistanceLeftPx=d1(i1); event.rewardDistanceRightPx=d2(i1);
        event.enteredLeft=enters(1); event.enteredRight=enters(2); event.closerTargetAtLanding=closer(i1);
        event.entryRadiusPx=entryRadius;
        if ~all(isfinite([onsetDistance landingDistance]))
            event.status='invalid_target_geometry';
        elseif all(enters), event.status='both_entered';
        elseif ~any(enters), event.status='neither_entered';
        elseif closer(i1)==0, event.status='reward_tie_or_invalid';
        else
            event.status='target_entry'; event.enteredTarget=find(enters,1);
            event.choseCloser=double(event.enteredTarget==closer(i1));
        end
        event.status=string(event.status);
        events(end+1,1)=event; %#ok<AGROW>
    end
end
summary.nDetectorEvents=numel(events);
status=string({events.status}); selected=status=="target_entry";
summary.nTargetEntryEvents=sum(selected);
summary.nSaccadeCloser=sum([events(selected).choseCloser]==1);
summary.nSaccadeFarther=sum([events(selected).choseCloser]==0);
summary.nBothEntered=sum(status=="both_entered");
summary.nNeitherEntered=sum(status=="neither_entered");
summary.nSaccadeRewardTie=sum(status=="reward_tie_or_invalid");
summary.nInvalidTargetGeometry=sum(status=="invalid_target_geometry");
summary.saccadeCloserFraction=localFraction(summary.nSaccadeCloser,summary.nTargetEntryEvents);
out=struct('trial',summary,'steps',struct2table(vertcat(rows{:})), ...
    'saccades',struct2table(events),'detector',detector);
end

function value=localFraction(n,d)
if d>0, value=n/d; else, value=NaN; end
end
function value=localMean(values)
values=values(isfinite(values)); if isempty(values),value=NaN;else,value=mean(values);end
end
function event=localEventTemplate
event=struct('eventNo',NaN,'startTimeRelSec',NaN,'stopTimeRelSec',NaN, ...
    'startStep',NaN,'stopStep',NaN,'durationBetweenSamplesSec',NaN,'durationSampleSupportSec',NaN, ...
    'amplitudeDeg',NaN,'detectorAmplitudeDeg',NaN,'peakSpeedDegPerSec',NaN,'onsetState',NaN,'landingState',NaN, ...
    'onsetScoreMask',false,'landingScoreMask',false,'onsetMAPTie',false,'landingMAPTie',false, ...
    'startX',NaN,'startY',NaN,'landingX',NaN,'landingY',NaN, ...
    'landingDistanceLeftPx',NaN,'landingDistanceRightPx',NaN, ...
    'rewardDistanceLeftPx',NaN,'rewardDistanceRightPx',NaN, ...
    'enteredLeft',false,'enteredRight',false,'closerTargetAtLanding',NaN, ...
    'entryRadiusPx',NaN,'enteredTarget',NaN,'choseCloser',NaN,'status',"");
end
