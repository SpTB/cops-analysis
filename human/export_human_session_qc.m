function report = export_human_session_qc(inputFile, outputDir, calibrationFiles)
%EXPORT_HUMAN_SESSION_QC Export compact, reproducible human-session QC and CCGs.
%   report = export_human_session_qc(sessionMatFile, reportOutputDirectory)
% Raw files are opened read-only. No participant feedback or free text is
% exported. The output contains derived summaries and two illustrative gaze
% traces, not a copy of the full recording. No HMM or model fit is used.

arguments
    inputFile {mustBeTextScalar}
    outputDir {mustBeTextScalar}
    calibrationFiles = {}
end
inputFile = char(java.io.File(char(inputFile)).getCanonicalPath());
outputDir = char(java.io.File(char(outputDir)).getCanonicalPath());
rawDir = fileparts(inputFile);
assert(~strcmpi(outputDir, rawDir) && ...
    ~startsWith(lower(outputDir), [lower(rawDir) filesep]), ...
    'export_human_session_qc:RawOutput', 'Output must be outside the raw-data folder.');
assert(isfile(inputFile), 'Session MAT file does not exist.');
if ~isfolder(outputDir), mkdir(outputDir); end
analysisRoot = fileparts(fileparts(mfilename('fullpath')));
originalPath = path;
restorePath = onCleanup(@() path(originalPath)); %#ok<NASGU>
addpath(analysisRoot, fullfile(analysisRoot, 'helpers'), fullfile(analysisRoot, 'human'), '-begin');
loaded = load(inputFile, 'ex');
assert(isfield(loaded, 'ex') && isfield(loaded.ex, 'Trials'), ...
    'Input must contain ex.Trials.');
ex = loaded.ex;
clear loaded

% Configure a separate in-memory analysis view. The saved experiment and its
% scientific settings are never changed or written back to the input file.
analysisEx = ex;
analysisEx.exp.CoPs.analysis.targetStepTimingMode = 'frame';
analysisEx.exp.CoPs.analysis.stepClockOffsetSec = 0;
analysisEx.exp.CoPs.analysis.frameStepOffsetSec = 0;
analysisEx.exp.CoPs.analysis.targetStimOnMode = 'matlab';
analysisEx.exp.CoPs.analysis.eyeSelection = 'mean';

nTrials = numel(ex.Trials);
trialRows = cell(nTrials, 1);
rawPixelErrors = nan(nTrials, 1);
for i = 1:nTrials
    [trialRows{i}, rawPixelErrors(i)] = localTrialRow(analysisEx, i);
end
trials = struct2table(vertcat(trialRows{:}));
[selectedIds, selectionAudit] = select_human_sm3_trials(ex);
selected = false(nTrials, 1); selected(selectedIds) = true;
trials.selectedForCCG = selected;
trials.selectedForSm3 = selected;
trials.modelExclusionReason = selectionAudit.exclusionReason;
assert(any(selected), 'No completed and scored main trials were found.');
% Existing ccg preprocessing obtains its filter rate from inferFs (ADC rate).
% Validate that this is also the native tracker rate for this actual dataset;
% never silently reinterpret a tracker stream sampled at another frequency.
preprocessSamplingHz = inferFs(analysisEx);
nativeSource = false(nTrials, 1);
for i = 1:nTrials
    nativeSource(i) = isfield(ex.Trials(i).Eye, 'source') && ...
        strcmp(ex.Trials(i).Eye.source, 'eyelink');
end
assert(all(nativeSource(selected)), 'export_human_session_qc:MixedEyeSources', ...
    'This report entry expects native Eyelink data in every selected main trial.');
observedSamplingHz = trials.samplingHz(selected);
assert(all(isfinite(observedSamplingHz)) && ...
    all(abs(observedSamplingHz-preprocessSamplingHz) <= 0.01*preprocessSamplingHz), ...
    'export_human_session_qc:SamplingMismatch', ...
    ['Existing CCG preprocessing uses inferFs/setup.adc.Rate=%g Hz, but native ', ...
    'sampling differs by more than 1%%. Validate tracker-aware preprocessing ', ...
    'before proceeding; this exporter does not silently override either rate.'], preprocessSamplingHz);
assert(all(trials.gapCount(selected) == 0) && ...
    all(trials.nonpositiveTimestampIntervals(selected) == 0), ...
    'export_human_session_qc:IrregularTrackerClock', ...
    ['Selected native trials contain timestamp gaps or non-increasing samples. ', ...
    'Validate gap-aware filtering before applying the existing uniform-sample CCG.']);
writetable(trials, fullfile(outputDir, 'trials.csv'));

% Numeric trial vectors prevent named-group fallbacks and implicit controls.
trialGroups = {};
groupRows = cell(0, 1);
groupNumber = 0;
backgrounds = unique(trials.background(selected), 'sorted');
backgrounds = [backgrounds(backgrounds ~= -1); backgrounds(backgrounds == -1)];
for bg = backgrounds(:)'
    levels = unique(trials.visibility(selected & trials.background == bg), 'sorted');
    for visibility = levels(:)'
        groupNumber = groupNumber + 1;
        ids = find(selected & trials.background == bg & trials.visibility == visibility)';
        trialGroups{groupNumber, 1} = ids; %#ok<AGROW>
        if bg == -1
            label = sprintf('No background | visibility %.1f', visibility);
        else
            label = sprintf('Background %g | visibility %.1f', bg, visibility);
        end
        groupRows{groupNumber, 1} = struct('groupIndex', groupNumber, ...
            'groupLabel', string(label), 'background', bg, 'visibility', visibility, ...
            'nTrialsRequested', numel(ids)); %#ok<AGROW>
    end
end
groups = struct2table(vertcat(groupRows{:}));
assert(isequal(sort([trialGroups{:}]), find(selected)'), ...
    'Grouping unexpectedly omitted or duplicated a selected main trial.');
writetable(groups, fullfile(outputDir, 'condition_groups.csv'));

baseOptions = struct('onlyGoState', true, 'useEyeTime', true, ...
    'targetSource', 'targetPositions', 'ccgTimebase', 'step', ...
    'targetStepTimingMode', 'frame', 'stepClockOffsetSec', 0, ...
    'lowpassHz', 2, 'interpBlinkSec', 0, ...
    'removeSaccadesForCcg', false, 'saccadeInterp', false, ...
    'shuffleEyeAcrossTrials', false, 'shuffleEyeWithinTrials', false, ...
    'shuffleEyeCircularWithinTrials', false, 'shuffleSeed', [], ...
    'ccgWindowSec', [-0.5 1.5], 'plot', false, ...
    'aggregateMode', 'trial', 'demeanMode', 'chunk', ...
    'stepGazeSummary', 'first', 'minChunkSec', 0.1, 'maxChunkSec', [], ...
    'referenceTargetMode', 'trial', 'referenceTargetChoice', 'closer', ...
    'trackingSource', 'model-free', 'excludeBoundaryChunks', false, ...
    'stepAmpAboveMean', false, 'stepAmpMinPrctile', [], 'stepAmpMinDeg', [], ...
    'truncateTrialFromStep', 0, 'timeWindowSec', [], 'fromState', 'all', ...
    'refGroup', '');
variantNames = ["closest_2hz", "initial_left_2hz", ...
    "initial_right_2hz", "closest_unfiltered"];
targetChoices = ["closer", "target1", "target2", "closer"];
cutoffs = [2 2 2 0];
ccgVariants = repmat(struct('name', '', 'options', struct(), 'groups', []), 1, 4);
curveTables = {};
trialTables = {};
supportTables = {};
for v = 1:numel(variantNames)
    opts = baseOptions;
    opts.referenceTargetChoice = char(targetChoices(v));
    opts.lowpassHz = cutoffs(v);
    fprintf('Computing %s for %d selected main trials.\n', variantNames(v), nnz(selected));
    out = plotCCG2(analysisEx, trialGroups, opts);
    ccgVariants(v).name = char(variantNames(v));
    ccgVariants(v).options = opts;
    compactGroups = repmat(struct('groupIndex', NaN, 'lagSec', [], ...
        'trialIds', [], 'ccg2D', [], 'ccgX', [], 'ccgY', [], ...
        'nTrialsRequested', NaN, 'nTrialsContributing', NaN), height(groups), 1);
    for g = 1:height(groups)
        group = out.groups{g};
        episodes = out.episodes(double(out.episodes.group) == g, :);
        % plotCCG2 constructs matrix rows from the episode table; requested
        % groups alone do not prove that a trial contributed a CCG row.
        ids = unique(double(episodes.trial(:)'));
        lag = double(group.lagSec(:));
        assert(size(group.ccg2D, 1) == numel(ids) && ...
            size(group.ccg2D, 2) == numel(lag), 'CCG matrix row identity mismatch.');
        assert(isequal(double(group.trials(:)'), ids), 'Axis/vector trial IDs differ.');
        nLag = numel(lag);
        nRows = numel(ids);
        group = align_human_ccg_axes(group, nRows, lag);
        curveTables{end+1, 1} = table( ...
            repmat(variantNames(v), nLag, 1), repmat(g, nLag, 1), ...
            repmat(groups.groupLabel(g), nLag, 1), ...
            repmat(groups.background(g), nLag, 1), repmat(groups.visibility(g), nLag, 1), ...
            lag, group.aggregate2D(:), group.aggregateX(:), group.aggregateY(:), ...
            repmat(numel(trialGroups{g}), nLag, 1), repmat(nRows, nLag, 1), ...
            sum(isfinite(group.ccg2D), 1)', group.support2D(:), group.nChunks2D(:), ...
            'VariableNames', {'variant','groupIndex','groupLabel','background','visibility', ...
            'lagSec','ccg2D','ccgX','ccgY','nTrialsRequested','nTrialsContributing', ...
            'nTrialsAtLag','support2D','nChunks2D'}); %#ok<AGROW>
        trialTables{end+1, 1} = table( ...
            repmat(variantNames(v), nRows*nLag, 1), repmat(g, nRows*nLag, 1), ...
            reshape(repelem(ids(:), nLag), [], 1), repmat(lag, nRows, 1), ...
            reshape(group.ccg2D.', [], 1), reshape(group.ccgX.', [], 1), ...
            reshape(group.ccgY.', [], 1), ...
            'VariableNames', {'variant','groupIndex','trialIndex','lagSec','ccg2D','ccgX','ccgY'}); %#ok<AGROW>
        for j = 1:nRows
            E = episodes(double(episodes.trial) == ids(j), :);
            chosen = unique(double(E.referenceTargetId(isfinite(E.referenceTargetId))));
            chosenId = NaN;
            if numel(chosen) == 1, chosenId = chosen; end
            savedId = NaN;
            if isfinite(chosenId)
                canonical1 = trials.canonical1SavedTargetId(ids(j));
                if chosenId == 1, savedId = canonical1; else, savedId = 3-canonical1; end
            end
            supportTables{end+1, 1} = table(variantNames(v), g, ids(j), height(E), ...
                sum(double(E.nSteps)), chosenId, savedId, ...
                sum(isfinite(group.ccg2D(j, :))), ...
                'VariableNames', {'variant','groupIndex','trialIndex','nChunks', ...
                'episodePositionSamples','canonicalReferenceId','savedReferenceId','nFiniteLags'}); %#ok<AGROW>
        end
        compactGroups(g) = struct('groupIndex', g, 'lagSec', lag, 'trialIds', ids, ...
            'ccg2D', group.ccg2D, 'ccgX', group.ccgX, 'ccgY', group.ccgY, ...
            'nTrialsRequested', numel(trialGroups{g}), 'nTrialsContributing', nRows);
    end
    ccgVariants(v).groups = compactGroups;
    clear out
end
ccgCurves = vertcat(curveTables{:});
ccgTrials = vertcat(trialTables{:});
ccgTrialSupport = vertcat(supportTables{:});
writetable(ccgCurves, fullfile(outputDir, 'ccg_curves.csv'));
writetable(ccgTrials, fullfile(outputDir, 'ccg_trials.csv'));
writetable(ccgTrialSupport, fullfile(outputDir, 'ccg_trial_summary.csv'));

% Illustrative trials are chosen deterministically, before looking at their
% correlations: the first completed background=1 trial at each endpoint.
traceTables = {};
visible = trials.visibility(selected & trials.background == 1);
traceLevels = unique([min(visible), max(visible)]);
for visibility = traceLevels(:)'
    id = find(selected & trials.background == 1 & trials.visibility == visibility, 1, 'first');
    traceTables{end+1, 1} = localTraceTable(analysisEx, id); %#ok<AGROW>
end
representativeGaze = vertcat(traceTables{:});
writetable(representativeGaze, fullfile(outputDir, 'representative_gaze.csv'));
validation = localValidationTable(ex);
writetable(validation, fullfile(outputDir, 'validation.csv'));
[calibrationEpochs, calibrationValidation] = localCalibrationEpochs(ex, selected, ...
    inputFile, calibrationFiles);
writetable(calibrationValidation, fullfile(outputDir, 'calibration_validation.csv'));

report = struct();
report.schema = 'cops-human-session-qc-v1';
report.sessionSourcePath = inputFile;
report.rawSourceSha256 = localHash(inputFile);
report.nSavedTrials = height(trials);
report.nCompletedMainTrials = nnz(selected);
report.nMainAttempts = nnz(trials.runPhase == "main");
report.nCompletedMainAttempts = nnz(trials.runPhase == "main" & trials.completed & trials.scored);
report.nCompletedOneTargetMainTrials = nnz(trials.runPhase == "main" & trials.completed & trials.scored & trials.targetNum == 1);
report.nIncompleteMainAttempts = nnz(trials.runPhase == "main" & (~trials.completed | ~trials.scored));
report.modelSelectionPolicy = 'Completed and scored two-target main trials; one-target trials and incomplete attempts remain in the QC trial table.';
report.phaseCounts = localCounts(trials.runPhase);
report.conditionGroups = table2struct(groups);
report.coherenceValues = unique(trials.coherence(selected))';
report.geometry = struct('screenRect', double(ex.setup.screenRect), ...
    'monitorWidthCm', double(ex.setup.monitorWidth), ...
    'viewingDistanceCm', double(ex.setup.viewingDistance), ...
    'fixationCenterPx', double(ex.fix.PCtr), 'textureBoundsPx', localTextureBounds(ex));
report.targetStepHz = double(ex.exp.CoPs.timing.waitHz);
report.savedRefreshRateHz = localScalar(ex.setup, 'refreshRate', NaN);
report.ccgPreprocessSamplingHz = preprocessSamplingHz;
report.ccgPreprocessSamplingSource = ...
    'Existing inferFs/setup.adc.Rate, verified within 1% against every selected native trial';
report.observedNativeMedianSamplingHz = median(observedSamplingHz);
report.selectedNativeClockGapCount = sum(trials.gapCount(selected));
report.refreshRateSource = ['Saved setup.refreshRate uses the task FrameRate helper ', ...
    '(cached 1/GetFlipInterval); actual recorded flip/sync intervals are used for QC.'];
report.frameTiming = struct('nTrialsFlagged', sum(~trials.frameTimingPassed), ...
    'medianMissedRefreshes', median(trials.missedRefreshes, 'omitnan'), ...
    'nTailComplete', sum(trials.tailComplete), ...
    'timingSource', 'PTB frameStep/flip_info, not photodiode-verified display onset');
report.native = struct('eyeSelection', 'mean', 'usesPerTrialEyeCal', true, ...
    'rawPixelReconstructionMaxError', max(rawPixelErrors, [], 'omitnan'), ...
    'nEyeSamplesMain', sum(trials.nEyeSamples(selected)), ...
    'weightedFiniteFractionMain', sum(trials.validFraction(selected).*trials.nEyeSamples(selected)) / ...
    sum(trials.nEyeSamples(selected)));
report.rewardBlocks = unique(trials.jointBlock(selected))';
report.validationPresentations = height(validation);
report.validationScope = 'final embedded calibration only';
report.calibrationEpochs = calibrationEpochs;
report.calibrationPolicy = ['Per-trial recorded eyeCal is used for gaze reconstruction; ', ...
    'companion EyeCal files supply validation summaries only and never replace trial calibrations.'];
report.validationSummary = struct('nPresentations', height(validation), ...
    'medianRightRadialErrorDeg', median(validation.rightRadialErrorDeg, 'omitnan'), ...
    'medianLeftRadialErrorDeg', median(validation.leftRadialErrorDeg, 'omitnan'), ...
    'maxRightRadialErrorDeg', max(validation.rightRadialErrorDeg), ...
    'maxLeftRadialErrorDeg', max(validation.leftRadialErrorDeg));
report.analog = struct('channels', double(ex.Trials(1).adcChannels), ...
    'photodiodeRecordOption', logical(ex.setup.dependencies.photodiodeRecord), ...
    'adcRecorded', logical(ex.setup.dependencies.adcOn), ...
    'minimumVoltage', min(trials.analogMin), 'maximumVoltage', max(trials.analogMax), ...
    'allSamplesFlat', all(trials.analogMin == trials.analogMax) && ...
    all(trials.analogMin == trials.analogMin(1)));
report.timingHistograms = localTimingHistograms(ex, find(selected));
report.plannedMainTrials = sum(double(ex.exp.CoPs.ctl.jointBlockLengths));
report.separatePracticeFiles = numel(dir(fullfile(rawDir, 'practice*.mat')));
report.baseCCGOptions = baseOptions;
report.ccgVariants = variantNames;
report.ccgLagGridSec = ccgVariants(1).groups(1).lagSec';
report.ccgLagStepSec = median(diff(report.ccgLagGridSec));
report.targetSelection = ['Closest is chosen once per trial from mean gaze distance ', ...
    'after standard CCG preprocessing; it is a selection-conditioned geometric proxy, ', ...
    'not an inferred tracking state. Fixed target1/target2 are canonical initially-left/', ...
    'initially-right targets, not necessarily saved target indices.'];
report.preprocessing = ['Completed scored two-target main trials; GO time only; existing ', ...
    'rectangular texture mask; finite gaps retained; no saccade/boundary/amplitude ', ...
    'exclusions; 2-Hz zero-phase Butterworth gaze filter (and unfiltered proxy ', ...
    'sensitivity); first gaze sample per displayed target step; chunks below 0.1s ', ...
    'excluded by the established CCG routine; equal trial aggregation.'];
report.lagInterpretation = ['Positive lag means gaze follows target. The step CCG ', ...
    'uses a common median step-time lag grid after actual frame mapping. ', ...
    'A filtered CCG peak is descriptive and is not a physiological latency estimate.'];
report.illustrativeTrialIndices = unique(representativeGaze.trialIndex)';
localWriteJson(fullfile(outputDir, 'session_qc.json'), report);
provenance = localProvenance(rawDir, analysisRoot);
localWriteJson(fullfile(outputDir, 'provenance.json'), provenance);
save(fullfile(outputDir, 'compact_ccg.mat'), 'report', 'provenance', ...
    'trials', 'groups', 'ccgVariants', 'validation', '-v7');
fprintf('Export complete: %d completed main trials, %d CCG conditions.\n', ...
    nnz(selected), height(groups));
end

function [row, pixelError] = localTrialRow(ex, id)
T = ex.Trials(id);
[x, y, tRel, tAbs, valid] = reconstructEyePx(ex, T, true, struct('eyeSelection', 'mean'));
go = tAbs >= localScalar(T.times, 'stimOn', NaN) & tAbs <= localScalar(T, 'TrialEnd', NaN);
bounds = localTextureBounds(ex);
inside = valid & x >= bounds(1) & x <= bounds(3) & y >= bounds(2) & y <= bounds(4);
E = T.Eye;
n = min([double(E.n), size(E.v, 2), numel(E.t)]);
stamp = double(E.t(1:n));
dt = diff(stamp); dt = dt(isfinite(dt) & dt > 0);
sampleInterval = median(dt, 'omitnan');
[tx, ty, tx2, ty2] = mapTargetsByStep(ex, T, tRel);
nearestDistance = min([hypot(x-tx, y-ty), hypot(x-tx2, y-ty2)], [], 2, 'omitnan');
[rightX, rightY] = reconstructEyePx(ex, T, true, struct('eyeSelection', 'right'));
[leftX, leftY] = reconstructEyePx(ex, T, true, struct('eyeSelection', 'left'));
disagreement = hypot(rightX-leftX, rightY-leftY);
first = find(go & isfinite(tx) & isfinite(ty) & isfinite(tx2) & isfinite(ty2), 1, 'first');
canonical1 = NaN;
if ~isempty(first)
    canonical1 = 1 + double(tx(first) > tx2(first) || ...
        (tx(first) == tx2(first) && ty(first) > ty2(first)));
end
flip = double(T.flip_info(:, 1));
flipDt = diff(flip); flipDt = flipDt(isfinite(flipDt) & flipDt > 0);
A = T.Analog; av = double(A.v(:, 1:min(double(A.n), size(A.v, 2))));
center = double(T.gaussRewardCenterPx(:));
row = struct('trialIndex', id, 'runPhase', string(T.runPhase), ...
    'completed', logical(T.trialCompleted), 'scored', logical(T.trialScored), ...
    'selectedForCCG', false, 'targetNum', double(T.target_num), ...
    'background', double(T.background_noise_lvl), 'visibility', double(T.target_visibility), ...
    'coherence', double(T.coherence), 'jointBlock', double(T.jointBlockIdx), ...
    'blockTrial', double(T.jointBlockTrialIdx), 'pointsEarned', double(T.pointsEarned), ...
    'totalPoints', double(T.totalPoints), 'nEyeSamples', n, ...
    'samplingHz', 1/sampleInterval, 'goSamples', nnz(go), ...
    'validFraction', mean(valid), 'goValidFraction', nnz(go & valid)/max(1, nnz(go)), ...
    'goInsideTextureFraction', nnz(go & inside)/max(1, nnz(go)), ...
    'gapCount', nnz(dt > 1.5*sampleInterval), ...
    'nonpositiveTimestampIntervals', nnz(diff(stamp) <= 0), ...
    'recordedRefreshIntervalSec', double(T.sync.refreshIntervalSec), ...
    'medianFlipIntervalSec', median(flipDt, 'omitnan'), ...
    'missedRefreshes', double(T.syncTiming.missedRefreshes), ...
    'maxFlipIntervalSec', double(T.syncTiming.maxActiveIntervalSec), ...
    'frameTimingPassed', logical(T.syncTiming.frameTimingPassed), ...
    'tailComplete', logical(T.syncTiming.tailComplete), ...
    'analogMin', min(av(:)), 'analogMax', max(av(:)), ...
    'canonical1SavedTargetId', canonical1, ...
    'rewardCenterXpx', center(1), 'rewardCenterYpx', center(2), ...
    'medianNearestTargetDistanceDeg', median(px2deg(nearestDistance(go & valid), ex.setup), 'omitnan'), ...
    'medianBinocularDisagreementDeg', median(px2deg(disagreement(go), ex.setup), 'omitnan'));
pixelError = NaN;
if isfield(E, 'source') && strcmp(E.source, 'eyelink')
    calibration = ex.eyeCal;
    if isfield(T, 'eyeCal') && ~isempty(T.eyeCal), calibration = T.eyeCal; end
    corrected = isfield(calibration, 'correction') && calibration.correction.enabled;
    if ~corrected
        rawX = mean(double(E.v([1 4], 1:n)), 1, 'omitnan')';
        rawY = mean(double(E.v([2 5], 1:n)), 1, 'omitnan')';
        assert(isequal(isfinite(x(:)), isfinite(rawX)) && ...
            isequal(isfinite(y(:)), isfinite(rawY)), ...
            'export_human_session_qc:NativeMissingness', ...
            'Native missingness changed unexpectedly in original trial %d.', id);
        errors = abs([x(:)-rawX; y(:)-rawY]); errors = errors(isfinite(errors));
        % Aborted attempts can contain only missing tracker values. Their
        % reconstruction error is undefined, not evidence of changed pixels.
        if ~isempty(errors)
            pixelError = max(errors);
            assert(pixelError < 1e-6, 'export_human_session_qc:NativeMismatch', ...
                'Native pixels changed in original trial %d (max error %g px).', id, pixelError);
        end
    end
end
end

function T = localTraceTable(ex, id)
trial = ex.Trials(id);
[x, y, relativeTime, absoluteTime, valid] = reconstructEyePx(ex, trial, true, struct('eyeSelection', 'mean'));
[tx, ty, tx2, ty2, step] = mapTargetsByStep(ex, trial, relativeTime);
keep = absoluteTime >= trial.times.stimOn & absoluteTime <= trial.TrialEnd;
n = nnz(keep);
center = double(ex.fix.PCtr);
T = table(repmat(id, n, 1), repmat(double(trial.target_visibility), n, 1), ...
    repmat(double(trial.background_noise_lvl), n, 1), ...
    absoluteTime(keep)-trial.times.stimOn, x(keep), y(keep), ...
    px2deg(x(keep)-center(1), ex.setup), px2deg(y(keep)-center(2), ex.setup), ...
    valid(keep), tx(keep), ty(keep), tx2(keep), ty2(keep), step(keep), ...
    'VariableNames', {'trialIndex','visibility','background','timeFromGoSec', ...
    'gazeXpx','gazeYpx','gazeXdeg','gazeYdeg','valid','target1Xpx','target1Ypx', ...
    'target2Xpx','target2Ypx','step'});
end

function T = localValidationTable(ex)
names = {'presentationIndex','targetXdeg','targetYdeg', ...
    'rightRadialErrorDeg','leftRadialErrorDeg','rightSpreadXpx','rightSpreadYpx', ...
    'leftSpreadXpx','leftSpreadYpx'};
T = table('Size', [0 numel(names)], 'VariableTypes', repmat({'double'}, 1, numel(names)), ...
    'VariableNames', names);
if ~isfield(ex, 'eyeCal') || ~isfield(ex.eyeCal, 'validation') || ...
        ~isfield(ex.eyeCal.validation, 'summary'), return; end
S = ex.eyeCal.validation.summary;
rows = cell(numel(S), 1);
for i = 1:numel(S)
    target = double(S(i).targetDeg);
    err = double(S(i).radialErrorDeg);
    spread = double(S(i).spreadPx);
    rows{i} = table(i, target(1), target(2), err(1), err(2), ...
        spread(1,1), spread(1,2), spread(2,1), spread(2,2), ...
        'VariableNames', {'presentationIndex','targetXdeg','targetYdeg', ...
        'rightRadialErrorDeg','leftRadialErrorDeg','rightSpreadXpx','rightSpreadYpx', ...
        'leftSpreadXpx','leftSpreadYpx'});
end
if ~isempty(rows), T = vertcat(rows{:}); end
end

function [epochs, allValidation] = localCalibrationEpochs(ex, selected, inputFile, files)
% Validation evidence is associated with recorded calibration epochs only.
% It is never copied into ex or any per-trial calibration used by analysis.
if ischar(files), files = {files}; elseif isstring(files), files = cellstr(files); end
assert(iscell(files) && all(cellfun(@(f) ischar(f) || isstring(f), files)), ...
    'Calibration files must be an explicit text list.');
sources = struct('file', inputFile, 'sha256', localHash(inputFile), 'eyeCal', ex.eyeCal);
for i = 1:numel(files)
    file = char(java.io.File(char(files{i})).getCanonicalPath());
    assert(isfile(file), 'Companion EyeCal file is absent: %s', file);
    info = whos('-file', file);
    variables = intersect({'ex','eyeCal'}, {info.name});
    assert(~isempty(variables), 'No calibration variable in %s.', file);
    loaded = load(file, variables{:});
    if isfield(loaded, 'ex') && isfield(loaded.ex, 'eyeCal'), calibration = loaded.ex.eyeCal;
    elseif isfield(loaded, 'eyeCal'), calibration = loaded.eyeCal;
    else, error('export_human_session_qc:CalibrationSchema', 'No eyeCal in %s.', file); end
    assert(isfield(calibration, 'native'), 'Expected a native human calibration record.');
    native = calibration.native;
    if isfield(native, 'screenPixelCoords')
        expected = [0 0 double(ex.setup.screenRect(3:4)-ex.setup.screenRect(1:2))-1];
        assert(isequal(double(native.screenPixelCoords(:)'), expected), ...
            'Companion calibration display geometry differs from the session.');
    end
    if isfield(native, 'monitorWidthCm')
        assert(abs(double(native.monitorWidthCm)-double(ex.setup.monitorWidth)) < 1e-6, ...
            'Companion calibration monitor width differs from the session.');
    end
    if isfield(native, 'viewingDistanceCm')
        assert(abs(double(native.viewingDistanceCm)-double(ex.setup.viewingDistance)) < 1e-6, ...
            'Companion calibration viewing distance differs from the session.');
    end
    sources(end+1) = struct('file', file, 'sha256', localHash(file), 'eyeCal', calibration); %#ok<AGROW>
end
ids = find(selected);
stamp = nan(size(ids));
for i = 1:numel(ids)
    trial = ex.Trials(ids(i));
    if isfield(trial, 'eyeCal') && ~isempty(trial.eyeCal), calibration = trial.eyeCal;
    else, calibration = ex.eyeCal; end
    if isfield(calibration, 'native')
        stamp(i) = localScalar(calibration.native, 'savedAtPTB', NaN);
    end
end
levels = unique(stamp(isfinite(stamp)), 'stable');
epochRows = cell(numel(levels), 1); validationRows = {};
for epoch = 1:numel(levels)
    trialIds = ids(stamp == levels(epoch));
    matches = arrayfun(@(s) isfield(s.eyeCal, 'native') && ...
        abs(localScalar(s.eyeCal.native, 'savedAtPTB', NaN)-levels(epoch)) < 1e-6, sources);
    selectedSource = find(matches, 1, 'last');
    V = localValidationTable(struct()); file = ''; sourceHash = '';
    if ~isempty(selectedSource)
        source = sources(selectedSource); file = source.file; sourceHash = source.sha256;
        V = localValidationTable(struct('eyeCal', source.eyeCal));
    end
    summary = struct('epochId', epoch, 'calibrationSavedAtPTB', levels(epoch), ...
        'calibrationFile', file, 'sourceSha256', sourceHash, ...
        'rawSourceSha256', sources(1).sha256, 'firstOriginalTrialIndex', min(trialIds), ...
        'lastOriginalTrialIndex', max(trialIds), 'originalTrialIndices', trialIds, ...
        'nMainTrials', numel(trialIds), 'validationPresentations', height(V), ...
        'medianRightRadialErrorDeg', NaN, 'medianLeftRadialErrorDeg', NaN, ...
        'maxRightRadialErrorDeg', NaN, 'maxLeftRadialErrorDeg', NaN);
    if ~isempty(V)
        summary.medianRightRadialErrorDeg = median(V.rightRadialErrorDeg, 'omitnan');
        summary.medianLeftRadialErrorDeg = median(V.leftRadialErrorDeg, 'omitnan');
        summary.maxRightRadialErrorDeg = max(V.rightRadialErrorDeg);
        summary.maxLeftRadialErrorDeg = max(V.leftRadialErrorDeg);
        V.epochId = repmat(epoch, height(V), 1);
        V.calibrationSavedAtPTB = repmat(levels(epoch), height(V), 1);
        validationRows{end+1, 1} = V; %#ok<AGROW>
    end
    epochRows{epoch} = summary;
end
if isempty(epochRows), epochs = struct([]); else, epochs = vertcat(epochRows{:}); end
allValidation = localValidationTable(struct());
allValidation.epochId = zeros(0, 1); allValidation.calibrationSavedAtPTB = zeros(0, 1);
if ~isempty(validationRows), allValidation = vertcat(validationRows{:}); end
assert(sum([epochs.nMainTrials]) == numel(ids), ...
    'Every selected main trial needs a recorded native calibration epoch.');
end

function bounds = localTextureBounds(ex)
rect = double(ex.setup.screenRect);
dims = double(ex.exp.CoPs.graph.texture_dims);
scale = double(ex.exp.CoPs.graph.size_mult);
width = dims(2)*scale; height = dims(1)*scale;
cx = mean(rect([1 3])); cy = mean(rect([2 4]));
bounds = [cx-width/2, cy-height/2, cx+width/2, cy+height/2];
end

function value = localScalar(s, field, fallback)
value = fallback;
if isstruct(s) && isfield(s, field) && ~isempty(s.(field))
    x = s.(field);
    if isnumeric(x) || islogical(x), value = double(x(1)); end
end
end

function counts = localCounts(values)
levels = unique(string(values));
counts = repmat(struct('level', '', 'count', 0), numel(levels), 1);
for i = 1:numel(levels)
    counts(i) = struct('level', char(levels(i)), 'count', nnz(values == levels(i)));
end
end

function p = localProvenance(rawDir, analysisRoot)
raw = dir(rawDir); raw = raw(~[raw.isdir]);
files = repmat(struct('role', '', 'path', '', 'bytes', 0, 'sha256', ''), 0, 1);
for i = 1:numel(raw)
    [~, ~, ext] = fileparts(raw(i).name);
    if ~any(strcmpi(ext, {'.mat','.edf'})), continue; end
    file = fullfile(rawDir, raw(i).name);
    files(end+1, 1) = struct('role', 'raw_input', 'path', file, ...
        'bytes', raw(i).bytes, 'sha256', localHash(file)); %#ok<AGROW>
end
code = {'human/export_human_session_qc.m','human/select_human_sm3_trials.m', ...
    'human/align_human_ccg_axes.m','ccg.m','plotCCG2.m', ...
    'helpers/reconstructEyePx.m','helpers/mapTargetsByStep.m', ...
    'helpers/computeStepIndices.m','helpers/preprocessGazeForCcgCoPs.m','helpers/px2deg.m', ...
    'helpers/inferFs.m','helpers/refGroupTrialGroupsCoPs.m'};
for i = 1:numel(code)
    file = fullfile(analysisRoot, code{i}); info = dir(file);
    files(end+1, 1) = struct('role', 'analysis_code', 'path', file, ...
        'bytes', info.bytes, 'sha256', localHash(file)); %#ok<AGROW>
end
p = struct('schema', 'cops-human-session-provenance-v1', ...
    'matlabVersion', version, 'analysisRoot', analysisRoot, 'files', files, ...
    'rawDataPolicy', 'Read-only originals; no raw recording copied or modified.', ...
    'privacyPolicy', 'No participant feedback, header comments or free-text responses exported.');
end

function histogram = localTimingHistograms(ex, ids)
flipIntervals = cell(numel(ids), 1);
eyeIntervals = cell(numel(ids), 1);
for i = 1:numel(ids)
    T = ex.Trials(ids(i));
    stamp = double(T.flip_info(:, 1));
    phase = double(T.frameSyncPhase(:));
    n = min(numel(stamp), numel(phase));
    dt = diff(stamp(1:n));
    active = phase(1:n-1)>0 & phase(2:n)>0 & isfinite(dt) & dt>0;
    flipIntervals{i} = 1000*dt(active);
    nEye = min(double(T.Eye.n), numel(T.Eye.t));
    stampEye = double(T.Eye.t(1:nEye));
    dtEye = diff(stampEye(:));
    eyeIntervals{i} = 1000*dtEye(isfinite(dtEye) & dtEye>0);
end
flip = vertcat(flipIntervals{:});
eye = vertcat(eyeIntervals{:});
flipEdges = [0 4 6 7 8 9 10 12 16 17 18 20 25 34 50 75 100 125 200 500 1000];
eyeEdges = [0 1 1.5 2.5 3 4 5 10 50 1000];
histogram = struct('flipIntervalEdgesMs', flipEdges, ...
    'flipIntervalCounts', histcounts(flip, flipEdges), ...
    'eyeIntervalEdgesMs', eyeEdges, 'eyeIntervalCounts', histcounts(eye, eyeEdges), ...
    'nFlipIntervals', numel(flip), 'nEyeIntervals', numel(eye), ...
    'flipIntervalsOutsideBins', nnz(flip >= flipEdges(end)), ...
    'eyeIntervalsOutsideBins', nnz(eye >= eyeEdges(end)));
end

function hash = localHash(file)
fid = fopen(file, 'rb'); assert(fid >= 0, 'Cannot hash input.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
md = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    block = fread(fid, 1024*1024, '*uint8');
    if ~isempty(block), md.update(typecast(block, 'int8')); end
end
hash = lower(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2).', 1, []));
end

function localWriteJson(file, data)
fid = fopen(file, 'w'); assert(fid >= 0, 'Cannot create report JSON.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(data, 'PrettyPrint', true));
end
