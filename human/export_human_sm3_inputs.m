function metadata = export_human_sm3_inputs(rawFile, outputDir)
%EXPORT_HUMAN_SM3_INPUTS Freeze standard SM3 step inputs from a human session.
% The full ex is retained in memory so exported trialMeta.trialIdx contains
% original saved trial indices. Only compact derived inputs are saved.
arguments
    rawFile {mustBeTextScalar}
    outputDir {mustBeTextScalar}
end
rawFile = char(java.io.File(char(rawFile)).getCanonicalPath());
outputDir = char(java.io.File(char(outputDir)).getCanonicalPath());
rawDir = fileparts(rawFile);
assert(~strcmpi(outputDir, rawDir) && ...
    ~startsWith(lower(outputDir), [lower(rawDir) filesep]), ...
    'export_human_sm3_inputs:RawOutput', 'Write model inputs outside raw data.');
if ~isfolder(outputDir), mkdir(outputDir); end
outPath = fullfile(outputDir, 'session_model_inputs.mat');
assert(~isfile(outPath), 'export_human_sm3_inputs:FrozenInput', ...
    'Model inputs already exist. Preserve the frozen input and use a new output directory.');
root = fileparts(fileparts(mfilename('fullpath')));
oldPath = path;
cleanup = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(root, fullfile(root, 'helpers'), fullfile(root, 'human'), '-begin');
loaded = load(rawFile, 'ex'); ex = loaded.ex; clear loaded
[ids, selectionAudit] = select_human_sm3_trials(ex);
selected = false(1, numel(ex.Trials)); selected(ids) = true;
observedHz = nan(size(selected));
for id = 1:numel(ex.Trials)
    T = ex.Trials(id);
    if ~selected(id), continue; end
    assert(logical(T.trialCompleted) && logical(T.trialScored), ...
        'Main trial %d is partial or unscored; define its treatment explicitly.', id);
    assert(strcmp(T.Eye.source, 'eyelink'), 'Expected native Eyelink input.');
    n = min(double(T.Eye.n), numel(T.Eye.t));
    t = double(T.Eye.t(1:n)); dt = diff(t(:));
    observedHz(id) = 1/median(dt);
    assert(all(dt > 0) && all(dt <= 1.5/observedHz(id)), ...
        'Tracker clock is irregular in trial %d; validate gap-aware preprocessing.', id);
end
assert(~isempty(ids), 'No main trials found.');
fs = inferFs(ex);
assert(all(abs(observedHz(selected)-fs) <= 0.01*fs), ...
    'export_human_sm3_inputs:SamplingMismatch', ...
    'Existing exporter uses inferFs=%g Hz; native sampling differs by more than 1%%.', fs);

% Analysis-only timing choices: no acquisition settings or raw file are changed.
analysisEx = ex;
% Keep original array indices while the established mainOnly exporter skips
% explicitly ineligible trials in this analysis-only, in-memory view.
for id = find(~selected), analysisEx.Trials(id).runPhase = 'analysis_excluded'; end
analysisEx.exp.CoPs.analysis.targetStepTimingMode = 'frame';
analysisEx.exp.CoPs.analysis.frameStepOffsetSec = 0;
analysisEx.exp.CoPs.analysis.stepClockOffsetSec = 0;
analysisEx.exp.CoPs.analysis.targetStimOnMode = 'matlab';
analysisEx.exp.CoPs.analysis.eyeSelection = 'mean';
opts = struct('timebase', 'step', 'modelType', 'two', ...
    'useEyeTime', true, 'onlyGoState', true, 'mainOnly', true, ...
    'includePreTrials', false, 'canonicalizeTargets', true, ...
    'gazeAgg', 'median', 'interpBlinkSec', 0.15, 'lowpassHz', 5, ...
    'inBoundsPadPx', 0, 'minFiniteFrac', 0, 'nSteps', NaN, ...
    'eyeSelection', 'mean');
exported = exportCoPsTwoTargetLqg(analysisEx, [], opts);
assert(isequal(double(exported.trialMeta.trialIdx(:)'), ids), ...
    'Original main trial indices were omitted or renumbered.');
assert(all(exported.trialMeta.targetNum == 2), 'This entry expects two-target main trials.');
assert(isequal(size(exported.mask), size(exported.step)), 'Input mask/step dimensions differ.');
canonical1SavedTargetId = nan(numel(ids), 1);
for row = 1:numel(ids)
    T = ex.Trials(ids(row));
    [~, ~, tRel, tAbs] = reconstructEyePx(analysisEx, T, true, opts);
    [tx, ty, tx2, ty2] = mapTargetsByStep(analysisEx, T, tRel);
    firstGo = find(tAbs >= T.times.stimOn & tAbs <= T.TrialEnd & ...
        isfinite(tx) & isfinite(ty) & isfinite(tx2) & isfinite(ty2), 1, 'first');
    assert(~isempty(firstGo), 'No target pair at GO in trial %d.', ids(row));
    canonical1SavedTargetId(row) = 1 + double(tx(firstGo) > tx2(firstGo) || ...
        (tx(firstGo) == tx2(firstGo) && ty(firstGo) > ty2(firstGo)));
    % The model canonicalizes from its first output target step; the CCG
    % canonicalizes from the first GO sample. They must agree for every trial.
    firstModel = find(all(isfinite(squeeze(exported.x1(row, :, :))), 2) & ...
        all(isfinite(squeeze(exported.x2(row, :, :))), 2), 1, 'first');
    originalStep = round(exported.step(row, firstModel));
    saved = T.targetPositions(originalStep);
    if canonical1SavedTargetId(row) == 1, expected = saved.targ1.pos_abs;
    else, expected = saved.targ2.pos_abs; end
    actual = reshape(exported.x1(row, firstModel, :), 1, 2);
    assert(max(abs(actual-double(expected(:)'))) < 1e-7, ...
        'Model/CCG canonical target identities disagree in original trial %d.', ids(row));
end
metadata = struct('schema', 'cops-human-sm3-inputs-v1', ...
    'rawSourcePath', rawFile, 'rawSourceSha256', localHash(rawFile), ...
    'nSavedTrials', numel(ex.Trials), 'nMainTrials', numel(ids), ...
    'selectionPolicy', 'Completed and scored main-phase trials with exactly two targets and a recorded native gaze stream; other attempts retained in QC.', ...
    'trialSelection', table2struct(selectionAudit), ...
    'originalTrialIndices', ids, 'preprocessing', opts, ...
    'targetStepTimingMode', 'frame', 'frameStepOffsetSec', 0, 'stepClockOffsetSec', 0, ...
    'ccgCanonicalIdentityVerified', true, 'canonical1SavedTargetId', canonical1SavedTargetId, ...
    'preprocessSamplingHz', fs, 'observedNativeMedianSamplingHz', median(observedHz(selected)), ...
    'maskedStepCount', nnz(~exported.mask), 'totalStepCount', numel(exported.mask), ...
    'maskRule', 'Use top-level arrays and mask, not complete-trial-only fit views.', ...
    'filterCaveat', ['Standard model preparation uses 5-Hz zero-phase gaze filtering ', ...
    'and up to 0.15-s blink interpolation before median step aggregation. ', ...
    'Filtered posterior is causal in these prepared observations, not in untouched raw gaze.'], ...
    'frameTimingCaveat', ['Target mapping uses logged PTB frame steps; this exporter ', ...
    'does not independently infer photodiode-verified display onset.']);
exported.humanSource = metadata;
exported.canonical1SavedTargetId = canonical1SavedTargetId;
save(outPath, '-struct', 'exported', '-v7');
metadata.inputExportPath = outPath;
metadata.inputExportSha256 = localHash(outPath);
files = {'human/export_human_sm3_inputs.m','human/select_human_sm3_trials.m','exportCoPsTwoTargetLqg.m', ...
    'helpers/reconstructEyePx.m','helpers/mapTargetsByStep.m','helpers/computeStepIndices.m', ...
    'helpers/inferFs.m'};
code = repmat(struct('path', '', 'sha256', ''), numel(files), 1);
for i = 1:numel(files)
    code(i) = struct('path', fullfile(root, files{i}), 'sha256', localHash(fullfile(root, files{i})));
end
metadata.code = code;
localJson(fullfile(outputDir, 'session_model_inputs_metadata.json'), metadata);
rows = table(ids(:), double(exported.trialMeta.backgroundNoiseLvl(:)), ...
    double(exported.trialMeta.targetVisibility(:)), double(exported.trialMeta.coherence(:)), ...
    canonical1SavedTargetId, sum(exported.mask, 2), sum(~exported.mask, 2), ...
    'VariableNames', {'trialIndex','background','visibility','coherence', ...
    'canonical1SavedTargetId','nObservedSteps','nMaskedSteps'});
writetable(rows, fullfile(outputDir, 'model_input_trials.csv'));
fprintf('Frozen SM3 input: %d original main trials, %d steps, %d masked positions.\n', ...
    numel(ids), size(exported.step, 2), nnz(~exported.mask));
end

function hash = localHash(file)
fid = fopen(file, 'rb'); assert(fid >= 0, 'Cannot open file for hashing.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
md = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    data = fread(fid, 1024*1024, '*uint8');
    if ~isempty(data), md.update(typecast(data, 'int8')); end
end
hash = lower(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2).', 1, []));
end

function localJson(file, value)
fid = fopen(file, 'w'); assert(fid >= 0, 'Cannot write metadata.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(value, 'PrettyPrint', true));
end
