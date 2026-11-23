% temp procedures

%% combine hmm pred with data
o.subject='ly'
ex=exDay('Jul29',o);
hmm=load('xx.mat')
%merge
[ex, report] = mergeCoPsHmmStruct(ex, hmm);
[ex, report] = mergeCoPsHmmStruct(ex, )

%...or just
ex=mergeCoPsHmmStruct('ka', 'aug11')

%% process and save
opts.trackingSource = 'hmmSmoothed'; % default..
opts.hmmHardThreshold = 0.9; % default..
out = processCoPsEye(ex, opts);

outDir = pwd
%outDir = fullfile(pwd, 'cops_analysis', 'example_data', 'ly_csv');
if ~isfolder(outDir)
    mkdir(outDir);
end

trialCsvPath = fullfile(outDir, 'ly_jul29_s1_hmm_trials.csv');
writetable(out.trialSummary, trialCsvPath);

fprintf('Saved %d trials to %s\n', ...
    height(out.trialSummary), trialCsvPath);

%for target selection regression:
chunkCsvPath = fullfile(outDir, 'ly_jul29_hmm_chunks.csv');
exportSelReg(ex, chunkCsvPath);

%optional..
writetable(out.tracking, ...
    fullfile(outDir, 'ka_hmm_tracking_intervals.csv'));

% writetable(out.rewardSwitch, ...
%     fullfile(outDir, 'ka_hmm_reward_switches.csv'));
% 
% writetable(out.iri, ...
%     fullfile(outDir, 'ka_hmm_iri.csv'));

%% simple
o=[];
o.model='sm3';
o.block='all';
o.exportSelReg=1;
o.exportPupilReg = true;     % default
o.overwrite=true
%o.hmmHardThreshold=.9; only relevant for 2-state (target) models
%o.outDir=
exportHMM('ly', 'Jul29', o);

%o=[];
%o.block='all'
%o.model='sm3'
ex=mergeCoPsHmmStruct('ly','Jul29', o)

o=[]
o.overwrite=true;
o.exportSelReg=true;
o.exportPupilReg=true;
o.exportTrackReg=true;

o.overwrite=true
o.model='sm3'
exportHMMbatch('jun02',[],o)
% o.model='sm'
% exportHMMbatch('jun02',[],o)
genDailyStimCorey()
