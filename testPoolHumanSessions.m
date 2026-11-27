function tests = testPoolHumanSessions
% Pooling must preserve trial observations/clocks and reject unsafe mixing.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
testCase.TestData.originalPath = path;
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'human'), '-begin');
end

function teardownOnce(testCase)
path(testCase.TestData.originalPath);
end

function setup(testCase)
workspace = fullfile(tempdir, ['cops-pool-test-' char(java.util.UUID.randomUUID)]);
mkdir(fullfile(workspace, 'raw'));
testCase.TestData.workspace = workspace;
end

function teardown(testCase)
workspace = char(java.io.File(testCase.TestData.workspace).getCanonicalPath());
safeParent = char(java.io.File(tempdir).getCanonicalPath());
assert(startsWith(lower(workspace), [lower(safeParent) filesep 'cops-pool-test-']));
if isfolder(workspace), rmdir(workspace, 's'); end
end

function testExactTrialMappingAndIndependentClocks(testCase)
[files, originals] = writeSources(testCase.TestData.workspace);
rawBytes = cellfun(@readBytes, files, 'UniformOutput', false);
out = fullfile(testCase.TestData.workspace, 'derived');
manifest = pool_human_sessions(files, out, {'early','late'});
pooled = load(fullfile(out, 'pooled_session.mat'));
verifyEqual(testCase, manifest.nMainTrials, 4);
verifyEqual(testCase, [pooled.pooledTrialMapping.globalTrialIndex], 1:4);
verifyEqual(testCase, [pooled.pooledTrialMapping.sessionIndex], [1 1 2 2]);
verifyEqual(testCase, [pooled.pooledTrialMapping.originalTrialIndex], [2 3 2 3]);
verifyEqual(testCase, pooled.ex.stim.seq, {'early2','early3','late2','late3'});
for i = 1:2
    source = originals{i};
    for j = 2:3
        T = pooled.ex.Trials((i-1)*2+j-1);
        fields = fieldnames(source.Trials(j));
        for f = 1:numel(fields)
            verifyTrue(testCase, isequaln(T.(fields{f}), source.Trials(j).(fields{f})), ...
                ['Changed source trial field: ' fields{f}]);
        end
    end
    verifyEqual(testCase, readBytes(files{i}), rawBytes{i});
end
verifyEqual(testCase, pooled.ex.Trials(1).TrialStart, 102);
verifyEqual(testCase, pooled.ex.Trials(3).TrialStart, 502);
verifyEqual(testCase, pooled.ex.Trials(3).eyeCal.native.savedAtPTB, 497);
verifyEqual(testCase, pooled.ex.Trials(3).gaussRewardCenterPx, [626 697]);
verifyEmpty(testCase, pooled.ex.Trials(1).payout);
verifyEqual(testCase, pooled.ex.Trials(3).payout, struct('points', 17));
verifyFalse(testCase, isfield(pooled.ex, 'eyeCal'));
verifyFalse(testCase, isfield(pooled.ex, 'Header'));
verifyFalse(testCase, isfield(pooled.ex.exp.CoPs.rew, 'gauss_center_coords'));
verifyEqual(testCase, sort(fieldnames(pooled.ex)), sort({'setup';'fix';'exp';'Trials';'stim'}));
verifyEqual(testCase, manifest.sources(1).emptyFieldsAdded, {'payout'});
mapping = readtable(fullfile(out, 'pooled_trial_mapping.csv'));
verifyEqual(testCase, mapping.globalTrialIndex, (1:4)');
verifyError(testCase, @() pool_human_sessions(files, out), 'pool_human_sessions:FrozenOutput');
end

function testRejectsIncompatibleDegreeGeometry(testCase)
[files, sources] = writeSources(testCase.TestData.workspace);
ex = sources{2}; ex.setup.viewingDistance = 80; save(files{2}, 'ex', '-v7');
verifyError(testCase, @() pool_human_sessions(files, ...
    fullfile(testCase.TestData.workspace, 'derived')), 'pool_human_sessions:IncompatibleGlobals');
end

function testExcludesIncompleteAndSingleTargetWithoutRenumberingSource(testCase)
[files, sources] = writeSources(testCase.TestData.workspace);
ex = sources{1}; ex.Trials(3).trialCompleted = false; ex.Trials(3).trialScored = false;
save(files{1}, 'ex', '-v7');
ex = sources{2}; ex.Trials(2).target_num = 1; save(files{2}, 'ex', '-v7');
before = cellfun(@readBytes, files, 'UniformOutput', false);
out = fullfile(testCase.TestData.workspace, 'selected');
manifest = pool_human_sessions(files, out, {'early','late'});
pooled = load(fullfile(out, 'pooled_session.mat'));
verifyEqual(testCase, manifest.nMainTrials, 2);
verifyEqual(testCase, [pooled.pooledTrialMapping.originalTrialIndex], [2 3]);
verifyEqual(testCase, [pooled.pooledTrialMapping.sessionIndex], [1 2]);
verifyEqual(testCase, pooled.ex.Trials(1).TrialStart, sources{1}.Trials(2).TrialStart);
verifyEqual(testCase, pooled.ex.Trials(2).TrialStart, sources{2}.Trials(3).TrialStart);
for i=1:2, verifyEqual(testCase, readBytes(files{i}), before{i}); end
[ids, audit] = select_human_sm3_trials(ex);
verifyEqual(testCase, ids, 3);
verifyEqual(testCase, audit.exclusionReason(2), "not a two-target trial");
end

function testRejectsMissingTrialCalibrationAndRewardFallback(testCase)
[files, sources] = writeSources(testCase.TestData.workspace);
ex = sources{2}; ex.Trials(2).eyeCal = struct; save(files{2}, 'ex', '-v7');
verifyError(testCase, @() pool_human_sessions(files, ...
    fullfile(testCase.TestData.workspace, 'no-calibration')), 'pool_human_sessions:TrialCalibration');
ex = sources{2}; ex.Trials(2).gaussRewardCenterNorm = []; save(files{2}, 'ex', '-v7');
verifyError(testCase, @() pool_human_sessions(files, ...
    fullfile(testCase.TestData.workspace, 'no-center')), 'pool_human_sessions:TrialRewardCenter');
end

function testSourceMetadataDoesNotPreventNativePooling(testCase)
[files, sources] = writeSources(testCase.TestData.workspace);
ex = sources{2}; ex.setup.refreshRate = 119.998;
ex.setup.adc.Channels = 0;
for j=1:numel(ex.Trials), ex.Trials(j).adcChannels=0; end
save(files{2}, 'ex', '-v7');
out = fullfile(testCase.TestData.workspace, 'native-metadata');
manifest = pool_human_sessions(files, out);
pooled = load(fullfile(out, 'pooled_session.mat'));
verifyEqual(testCase, manifest.sources(2).recordedRefreshRateHz, 119.998);
verifyEqual(testCase, manifest.sources(2).scheduledAdcChannels, 0);
verifyEqual(testCase, pooled.ex.Trials(3).adcChannels, 0);
verifyEqual(testCase, pooled.ex.Trials(1).adcChannels, [6 7]);
verifyFalse(testCase, isfield(pooled.ex.setup, 'refreshRate'));
verifyFalse(testCase, isfield(pooled.ex.setup.adc, 'Channels'));
end

function testRejectsDuplicatePathAndCopiedSource(testCase)
[files, ~] = writeSources(testCase.TestData.workspace);
verifyError(testCase, @() pool_human_sessions({files{1}, files{1}}, ...
    fullfile(testCase.TestData.workspace, 'duplicate-path')), 'pool_human_sessions:DuplicateSource');
copyfile(files{1}, files{2});
verifyError(testCase, @() pool_human_sessions(files, ...
    fullfile(testCase.TestData.workspace, 'duplicate-content')), 'pool_human_sessions:DuplicateContent');
end

function testRejectsUnreviewedAsymmetricTrialFields(testCase)
[files, sources] = writeSources(testCase.TestData.workspace);
ex = sources{2}; [ex.Trials.extraScientificTrace] = deal([1 2 3]); save(files{2}, 'ex', '-v7');
verifyError(testCase, @() pool_human_sessions(files, ...
    fullfile(testCase.TestData.workspace, 'unknown-schema')), 'pool_human_sessions:AsymmetricTrialFields');
end

function [files, originals] = writeSources(workspace)
files = {fullfile(workspace, 'raw', 'early.mat'), fullfile(workspace, 'raw', 'late.mat')};
originals = cell(1, 2);
for i = 1:2
    ex = fixture(100 + (i-1)*400, i);
    originals{i} = ex;
    save(files{i}, 'ex', '-v7');
end
end

function ex = fixture(base, session)
ex.setup = struct('screenRect', [0 0 1920 1080], 'monitorWidth', 54, ...
    'viewingDistance', 65, 'inputSampleRate', 500, 'refreshRate', 120, ...
    'horEyeSign', 1, 'adc', struct('Rate', 500, 'Channels', [6 7]));
ex.fix.PCtr = [960 540];
ex.exp.CoPs.graph = struct('texture_dims', [320 320], 'size_mult', 3.375);
ex.exp.CoPs.timing = struct('waitHz', 30, 'wait_secs', 1/30, 'prego_delay', .2, 'go_delay', .05);
ex.exp.CoPs.ctl = struct('target_num', 2, 'nsteps', 3);
ex.exp.CoPs.analysis = struct('goPulsePhysicalChannel', 6);
ex.exp.CoPs.rew.gauss_center_coords = session * [.1 .3];
ex.Header.participantNotes = 'This unrelated global field must not be pooled.';
ex.eyeCal.sessionFinalCalibrationMustNotBeUsed = true;
for j = 1:3
    T = struct('ID', [2026 11 23 15 session j], 'TrialStart', base+j, ...
        'TrialEnd', base+j+.2, 'times', struct('stimOn', base+j+.05), ...
        'nsteps', 3, 'flip_info', [base+j+.05; base+j+.083], ...
        'frameStep', [1 2 3], 'frameState', [1 1 1], ...
        'trialCompleted', true, 'trialScored', true, 'runPhase', 'main', 'adcChannels', [6 7], ...
        'background_noise_lvl', 1, 'target_visibility', .6+.1*j, ...
        'coherence', 1, 'target_num', 2, 'gaussRewardCenterNorm', session * [.1 .3], ...
        'gaussRewardCenterPx', [141 487] + (session-1)*[485 210]);
    T.Eye = struct('source', 'eyelink', 'units', 'pixels', ...
        'timebase', 'eyelink_seconds', 'n', 10, 't', 700+(0:9)/500, ...
        'v', repmat([100;200;5;102;202;6],1,10), 'ptbStart', base+j, 'trackerStart', 700);
    T.eyeCal = struct('native', struct('savedAtPTB', base-3), ...
        'correction', struct('enabled', false));
    T.targetPositions = repmat(struct('targ1', struct('pos_abs', [800 400]), ...
        'targ2', struct('pos_abs', [1000 500])), 1, 4);
    if j == 1, T.runPhase = 'tutorial'; end
    if session == 2, T.payout = struct('points', 17); end
    ex.Trials(j) = T;
end
if session == 1, ex.stim.seq = {'early1','early2','early3'};
else, ex.stim.seq = {'late1','late2','late3'}; end
end

function bytes = readBytes(file)
fid = fopen(file, 'rb'); assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
bytes = fread(fid, Inf, '*uint8');
end
