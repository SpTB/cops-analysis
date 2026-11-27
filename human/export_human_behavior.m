function metadata = export_human_behavior(sourceFile, predictionFile, outputDir, inputFile)
%EXPORT_HUMAN_BEHAVIOR Export downstream descriptions from a frozen SM3 fit.
% No acquisition data, model input, model, or existing result is modified.
arguments
    sourceFile {mustBeTextScalar}
    predictionFile {mustBeTextScalar}
    outputDir {mustBeTextScalar}
    inputFile {mustBeTextScalar} = ""
end
sourceFile=localCanonical(sourceFile); predictionFile=localCanonical(predictionFile);
outputDir=localCanonical(outputDir); rawDir=fileparts(sourceFile);
assert(~strcmpi(outputDir,rawDir) && ~startsWith(lower(outputDir),[lower(rawDir) filesep]), ...
    'Behavior output must be outside the source data folder.');
if ~isfolder(outputDir),mkdir(outputDir);end
files={'behavior_trial_metrics.csv','behavior_step_metrics.csv','behavior_saccades.csv','behavior_metadata.json'};
assert(~any(cellfun(@(f)isfile(fullfile(outputDir,f)),files)), ...
    'export_human_behavior:FrozenOutput','Behavior outputs already exist; use a new directory.');
root=fileparts(fileparts(mfilename('fullpath')));oldPath=path;
cleanup=onCleanup(@()path(oldPath)); %#ok<NASGU>
addpath(root,fullfile(root,'helpers'),fullfile(root,'human'),'-begin');
loaded=load(sourceFile,'ex','pooledTrialMapping','poolingManifest');ex=loaded.ex;
p=load(predictionFile,'hmm');hmm=p.hmm;
for name={'trialIdx','step','tRelSec','fold','scoreMask'}
    value=hmm.(name{1});hmm.(name{1})=value(:);
end
for name={'pTLeft','pTRight','pNonTracking'}
    value=hmm.filtered.(name{1});hmm.filtered.(name{1})=value(:);
end
assert(logical(hmm.meta.heldOut),'Only held-out predictions may be described.');
assert(strcmp(localHash(sourceFile),hmm.meta.rawSourceSha256),'Source hash differs from frozen model.');
if strlength(string(inputFile))==0,inputFile=char(hmm.meta.inputExportPath);
else,inputFile=localCanonical(inputFile);end
assert(strcmp(localHash(inputFile),hmm.meta.inputExportSha256),'Frozen input hash differs.');
input=load(inputFile);ids=double(input.trialMeta.trialIdx(:));
fitConfig=fullfile(fileparts(predictionFile),'fit_config.json');
assert(strcmp(localHash(fitConfig),hmm.meta.fitConfigSha256),'Fit configuration hash differs.');
assert(numel(input.canonical1SavedTargetId)==numel(ids),'Canonical mapping is missing.');
assert(numel(hmm.trialIdx)==numel(input.step) && ...
    size(unique([double(hmm.trialIdx(:)) double(hmm.step(:))],'rows'),1)==numel(hmm.step), ...
    'Prediction keys are missing or duplicated.');
assert(isequal(sort(unique(double(hmm.trialIdx(:)))),sort(ids)),'Prediction trial set differs.');
assert(all(arrayfun(@(id)strcmp(ex.Trials(id).runPhase,'main'),ids)),'Only main trials may be described.');
sourceRecords=struct('path',sourceFile,'sha256',localHash(sourceFile));
if isfield(loaded,'poolingManifest')
    for i=1:numel(loaded.poolingManifest.sources)
        s=loaded.poolingManifest.sources(i);
        assert(strcmp(localHash(s.path),s.sha256),'An original pooled source hash differs.');
        sourceRecords(end+1)=struct('path',s.path,'sha256',s.sha256); %#ok<AGROW>
    end
end
trialRows=cell(numel(ids),1);stepRows=trialRows;eventRows=trialRows;
for i=1:numel(ids)
    id=ids(i);T=ex.Trials(id);take=find(double(hmm.trialIdx(:))==id);
    [found,order]=ismember(double(input.step(i,:))',double(hmm.step(take)));
    assert(all(found) && numel(take)==numel(order),'Model step grid differs.');take=take(order);
    assert(isequal(double(hmm.tRelSec(take)),double(input.tRelSec(i,:))'),'Model step times differ.');
    score=logical(hmm.scoreMask(take));assert(all(~score|logical(input.mask(i,:))'),'Prediction in a masked input.');
    probability=[double(hmm.filtered.pTLeft(take)),double(hmm.filtered.pTRight(take)),double(hmm.filtered.pNonTracking(take))];
    assert(all(isnan(probability(~score,:)),'all') && all(isfinite(probability(score,:)),'all') && ...
        all(abs(sum(probability(score,:),2)-1)<1e-9) && all(probability(score,:)>=0,'all') && ...
        all(probability(score,:)<=1,'all'),'Invalid held-out filtered probabilities.');
    assert(numel(unique(hmm.fold(take)))==1,'A trial crosses folds.');
    assert(double(T.background_noise_lvl)==double(input.trialMeta.backgroundNoiseLvl(i)) && ...
        double(T.target_visibility)==double(input.trialMeta.targetVisibility(i)), 'Trial conditions differ.');
    result=compute_human_behavior_trial(ex,T,input.step(i,:), ...
        double(input.canonical1SavedTargetId(i)),probability,score);
    if isfield(loaded,'pooledTrialMapping')
        m=loaded.pooledTrialMapping(id);
        assert(m.globalTrialIndex==id,'Pooled source mapping differs.');
        sessionIndex=m.sessionIndex;sessionLabel=string(m.sessionLabel);originalId=m.originalTrialIndex;
    else
        sessionIndex=1;[~,label]=fileparts(sourceFile);sessionLabel=string(label);originalId=id;
    end
    identity=table(id,sessionIndex,sessionLabel,originalId,double(hmm.fold(take(1))), ...
        double(T.background_noise_lvl),double(T.target_visibility),double(T.coherence), ...
        'VariableNames',{'trialIndex','sessionIndex','sessionLabel','originalTrialIndex', ...
        'fold','background','visibility','coherence'});
    trialRows{i}=[identity struct2table(result.trial)];
    stepRows{i}=[identity(ones(height(result.steps),1),:) result.steps];
    eventRows{i}=[identity(ones(height(result.saccades),1),:) result.saccades];
    fprintf('Behavior: trial %d, tracking samples %d, target-entry events %d/%d.\n', ...
        id,result.trial.nTrackingEligible,result.trial.nTargetEntryEvents,result.trial.nDetectorEvents);
end
trials=vertcat(trialRows{:});steps=vertcat(stepRows{:});saccades=vertcat(eventRows{:});
writetable(trials,fullfile(outputDir,files{1}));writetable(steps,fullfile(outputDir,files{2}));
writetable(saccades,fullfile(outputDir,files{3}));
codeFiles={'human/export_human_behavior.m','human/compute_human_behavior_trial.m', ...
    'helpers/reconstructEyePx.m','helpers/mapTargetsByStep.m','helpers/computeStepIndices.m', ...
    'helpers/detectTrackingSaccadesCoPs.m','helpers/computeTrackedBiasMetricsCoPs.m', ...
    'helpers/getGaussianCenterPx.m','helpers/px2deg.m'};
code=repmat(struct('path','','sha256',''),numel(codeFiles),1);
for i=1:numel(codeFiles),f=fullfile(root,codeFiles{i});code(i)=struct('path',f,'sha256',localHash(f));end
outputs=repmat(struct('path','','sha256',''),3,1);
for i=1:3,f=fullfile(outputDir,files{i});outputs(i)=struct('path',f,'sha256',localHash(f));end
metadata=struct('schema','cops-human-native-behavior-v1','heldOut',true,'estimate','filtered', ...
    'nTrials',height(trials),'nSteps',height(steps),'nDetectedSaccades',height(saccades), ...
    'sources',sourceRecords,'predictionFile',predictionFile,'predictionSha256',localHash(predictionFile), ...
    'inputFile',inputFile,'inputSha256',localHash(inputFile), ...
    'fitConfigFile',fitConfig,'fitConfigSha256',localHash(fitConfig),'code',code,'outputs',outputs, ...
    'methods',struct( ...
    'trackingSelection','Fraction choosing the current reward-nearer target among finite in-texture native GO samples with scored strict held-out filtered MAP L/R and distinct target-reward distances. N, tied MAP maxima, missing scores, and reward-distance ties are excluded and counted.', ...
    'stateTimeMapping','Logged frame steps; initial-left/right identity remains fixed through crossings. Samples outside modeled steps are excluded. No clocks are reset.', ...
    'nativeGaze','Original per-trial calibration, binocular NaN-omitting mean, no interpolation or low-pass filtering.', ...
    'saccadeDetection','Existing detectTrackingSaccadesCoPs: speed >=30 deg/s, smoothed-endpoint amplitude >=1 deg, duration 8 ms to5 s using sample-count support, five-native-sample smoothing. Raw and detector amplitudes are both exported. Finite in-texture modeled GO segments are split at NaNs/out-of-bounds/native clock gaps >1.5 median dt before detection.', ...
    'saccadeChoice','An event enters exactly one target zone: outside at onset and inside at landing, using each instantaneous target position. Zone radius is2.5 times the saved positive targetRadiusPx, applied once. Reward-nearer identity is evaluated at landing; both/neither entries and reward ties are excluded and counted. Physical events are independent of SM3 state; endpoint states/masks are annotations.', ...
    'trackingBias','Existing computeTrackedBiasMetricsCoPs on the same tracking-choice sample mask. Gaze minus current assigned target, projected toward per-trial reward, screen center, and the reward direction orthogonal to the screen-center direction; positive values point toward the named center. Units visual degrees. Undefined axes are NaN and counted. Within-state saccades remain included.', ...
    'aggregation','Trial-level fractions and trial-level mean bias; report groups average whole trials equally and bootstrap whole trials. Counts also permit exposure/event-weighted descriptive fractions.', ...
    'interpretation','Same-gaze-conditioned within-participant descriptions, not independent state validation, causal reward effects, or population inference. Coherence is reported separately from target visibility; do not invent a coherence trend when constant.'));
fid=fopen(fullfile(outputDir,files{4}),'w');assert(fid>=0);jsonCleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(metadata,'PrettyPrint',true));
end

function value=localCanonical(value)
value=char(java.io.File(char(value)).getCanonicalPath());
end
function hash=localHash(file)
fid=fopen(file,'rb');assert(fid>=0,'Cannot open file for hashing.');cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
md=java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid),data=fread(fid,1024*1024,'*uint8');if ~isempty(data),md.update(typecast(data,'int8'));end;end
hash=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
