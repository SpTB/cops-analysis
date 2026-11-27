function report = export_human_sm3_ccg(rawFile, predictionFile, outputDir, inputFile)
%EXPORT_HUMAN_SM3_CCG Attach verified held-out SM3 states and export real CCGs.
% Raw ex and frozen model inputs are never changed or saved. Filtered MAP
% states are primary; smoothed MAP states are a future-conditioned sensitivity.
% Optional inputFile relocates an identical frozen export without modifying
% the sidecar's historical path. Its recorded SHA-256 must still match.
arguments
    rawFile {mustBeTextScalar}
    predictionFile {mustBeTextScalar}
    outputDir {mustBeTextScalar}
    inputFile {mustBeTextScalar} = ""
end
rawFile = char(java.io.File(char(rawFile)).getCanonicalPath());
predictionFile = char(java.io.File(char(predictionFile)).getCanonicalPath());
outputDir = char(java.io.File(char(outputDir)).getCanonicalPath());
rawDir = fileparts(rawFile);
assert(~strcmpi(outputDir, rawDir) && ...
    ~startsWith(lower(outputDir), [lower(rawDir) filesep]), 'Output must be outside raw data.');
if ~isfolder(outputDir), mkdir(outputDir); end
assert(~isfile(fullfile(outputDir, 'ccg_curves.csv')), ...
    'export_human_sm3_ccg:FrozenOutput', 'CCG output already exists; use a new output directory.');
root = fileparts(fileparts(mfilename('fullpath')));
oldPath = path; cleanup = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(root, fullfile(root, 'helpers'), fullfile(root, 'human'), '-begin');
loaded = load(rawFile, 'ex'); ex = loaded.ex; clear loaded
loaded = load(predictionFile, 'hmm'); hmm = loaded.hmm; clear loaded
if strlength(string(inputFile)) == 0
    assert(isfield(hmm, 'meta') && isfield(hmm.meta, 'inputExportPath'), ...
        'Missing frozen model input path in sidecar provenance.');
    inputFile = char(hmm.meta.inputExportPath);
end
inputFile = char(java.io.File(char(inputFile)).getCanonicalPath());
[validationReport, modelInput] = localValidateSidecar(ex, rawFile, hmm, inputFile);
ids = double(modelInput.trialMeta.trialIdx(:)');
[analysisEx, mergeReport] = mergeCoPsHmmStruct(ex, hmm);
assert(mergeReport.nRowsIgnored == 0 && mergeReport.nTrialsMatched == numel(ids), ...
    'Validated prediction rows did not merge into every original main trial.');
analysisEx.exp.CoPs.analysis.targetStepTimingMode = 'frame';
analysisEx.exp.CoPs.analysis.frameStepOffsetSec = 0;
analysisEx.exp.CoPs.analysis.stepClockOffsetSec = 0;
analysisEx.exp.CoPs.analysis.targetStimOnMode = 'matlab';
analysisEx.exp.CoPs.analysis.eyeSelection = 'mean';

% Derive grouping from saved condition values, never CV condition numbers.
background = arrayfun(@(t) double(t.background_noise_lvl), ex.Trials);
visibility = arrayfun(@(t) double(t.target_visibility), ex.Trials);
trialGroups = {}; groupRows = {}; groupNumber = 0;
backgrounds = unique(background(ids), 'sorted');
backgrounds = [backgrounds(backgrounds ~= -1), backgrounds(backgrounds == -1)];
for bg = backgrounds(:)'
    levels = unique(visibility(ids(background(ids) == bg)), 'sorted');
    for vis = levels(:)'
        groupNumber = groupNumber + 1;
        selected = ids(background(ids) == bg & visibility(ids) == vis);
        trialGroups{groupNumber, 1} = selected; %#ok<AGROW>
        if bg == -1, label = sprintf('No background | visibility %.1f', vis);
        else, label = sprintf('Background %g | visibility %.1f', bg, vis); end
        groupRows{groupNumber, 1} = struct('groupIndex', groupNumber, ...
            'groupLabel', string(label), 'background', bg, 'visibility', vis, ...
            'nTrialsRequested', numel(selected)); %#ok<AGROW>
    end
end
groups = struct2table(vertcat(groupRows{:}));
assert(isequal(sort([trialGroups{:}]), sort(ids)), 'Condition grouping lost or duplicated trials.');
writetable(groups, fullfile(outputDir, 'condition_groups.csv'));

baseOptions = struct('onlyGoState', true, 'useEyeTime', true, ...
    'targetSource', 'targetPositions', 'ccgTimebase', 'step', ...
    'targetStepTimingMode', 'frame', 'stepClockOffsetSec', 0, ...
    'lowpassHz', 2, 'interpBlinkSec', 0, 'removeSaccadesForCcg', false, ...
    'saccadeInterp', false, 'shuffleEyeAcrossTrials', false, ...
    'shuffleEyeWithinTrials', false, 'shuffleEyeCircularWithinTrials', false, ...
    'ccgWindowSec', [-0.5 1.5], 'plot', false, 'aggregateMode', 'trial', ...
    'demeanMode', 'chunk', 'stepGazeSummary', 'first', 'minChunkSec', 0.1, ...
    'maxChunkSec', [], 'minTrackingSec', 0.1, 'trackingBridgeMaxSec', 0, ...
    'hmmHardThreshold', 0.9, 'referenceTargetMode', 'trial', ...
    'referenceTargetChoice', 'target1', 'excludeBoundaryChunks', false, ...
    'stepAmpAboveMean', false, 'stepAmpMinPrctile', [], 'stepAmpMinDeg', [], ...
    'truncateTrialFromStep', 0, 'timeWindowSec', [], 'fromState', 'all', 'refGroup', '');
variants = ["sm3_filtered", "sm3_smoothed"];
methods = ["filtered", "smoothed"];
sources = ["hmmFiltered", "hmmSmoothed"];
curves = {}; trialTables = {}; episodeTables = {}; occupancyRows = {}; runTables = {};
groupCoverageRows = {};
compact = repmat(struct('variant', '', 'options', struct(), 'groups', []), 1, 2);
for v = 1:2
    opts = baseOptions; opts.trackingSource = char(sources(v));
    fprintf('Computing %s with verified held-out three-state probabilities.\n', variants(v));
    out = plotCCG2(analysisEx, trialGroups, opts);
    compact(v).variant = char(variants(v)); compact(v).options = opts;
    compactGroups = cell(height(groups), 1);
    for g = 1:height(groups)
        G = out.groups{g};
        if isempty(out.episodes), E = table();
        else, E = out.episodes(double(out.episodes.group) == g, :); end
        if isempty(E), contributing = [];
        else, contributing = unique(double(E.trial(:)')); end
        lag = double(G.lagSec(:));
        if isempty(lag), lag = double(out.lagSec(:)); end
        nLag = numel(lag); nRows = numel(contributing);
        G = align_human_ccg_axes(G, nRows, lag);
        assert(size(G.ccg2D, 1) == nRows, 'CCG row identities differ from actual episodes.');
        if nRows > 0
            assert(size(G.ccg2D, 2) == nLag && isequal(double(G.trials(:)'), contributing), ...
                'CCG lag or trial identity mismatch.');
        end
        nAtLag = zeros(nLag, 1);
        if nRows > 0, nAtLag = sum(isfinite(G.ccg2D), 1)'; end
        curves{end+1, 1} = table(repmat(variants(v), nLag, 1), repmat(g, nLag, 1), ...
            repmat(groups.groupLabel(g), nLag, 1), repmat(groups.background(g), nLag, 1), ...
            repmat(groups.visibility(g), nLag, 1), lag, localColumn(G.aggregate2D, nLag), ...
            localColumn(G.aggregateX, nLag), localColumn(G.aggregateY, nLag), ...
            repmat(numel(trialGroups{g}), nLag, 1), repmat(nRows, nLag, 1), nAtLag, ...
            localColumn(G.support2D, nLag), localColumn(G.nChunks2D, nLag), ...
            'VariableNames', {'variant','groupIndex','groupLabel','background','visibility', ...
            'lagSec','ccg2D','ccgX','ccgY','nTrialsRequested','nTrialsContributing', ...
            'nTrialsAtLag','support2D','nChunks2D'}); %#ok<AGROW>
        trialTables{end+1, 1} = table(repmat(variants(v), nRows*nLag, 1), ...
            repmat(g, nRows*nLag, 1), reshape(repelem(contributing(:), nLag), [], 1), repmat(lag, nRows, 1), ...
            reshape(G.ccg2D.', [], 1), reshape(G.ccgX.', [], 1), reshape(G.ccgY.', [], 1), ...
            'VariableNames', {'variant','groupIndex','trialIndex','lagSec','ccg2D','ccgX','ccgY'}); %#ok<AGROW>
        groupCoverageRows{end+1, 1} = table(variants(v), g, numel(trialGroups{g}), nRows, ...
            'VariableNames', {'variant','groupIndex','nTrialsRequested','nTrialsContributing'}); %#ok<AGROW>
        for j = 1:height(E)
            step = double(E.step{j}); time = double(E.tRelSec{j});
            assert(ismember(double(E.referenceTargetId(j)), [1 2]), ...
                'Non-tracking or missing state entered a retained CCG chunk.');
            episodeTables{end+1, 1} = table(variants(v), g, double(E.trial(j)), ...
                double(E.chunkNo(j)), double(E.referenceTargetId(j)), double(E.nSteps(j)), ...
                double(E.chunkDurSec(j)), step(1), step(end), time(1), time(end), ...
                'VariableNames', {'variant','groupIndex','trialIndex','chunkNo', ...
                'canonicalReferenceId','nSteps','durationSec','startStep','endStep','startTimeSec','endTimeSec'}); %#ok<AGROW>
        end
        compactGroups{g} = struct('groupIndex', g, 'lagSec', lag, ...
            'trialIds', contributing, 'ccg2D', G.ccg2D, 'ccgX', G.ccgX, 'ccgY', G.ccgY);
    end
    compact(v).groups = compactGroups;
    for id = ids
        method = analysisEx.Trials(id).hmm.(char(methods(v)));
        modelSteps = double(modelInput.step(ids == id, :));
        nSteps = numel(modelSteps);
        assert(isequal(modelSteps(:), (1:nSteps)'), ...
            'Occupancy requires the complete contiguous frozen model step grid.');
        % Saved targetPositions may also contain an unused terminal position.
        % Count missing states only within the exported scientific step grid.
        [state, available, isThreeState] = assignHmmTrackingStateCoPs(method, modelSteps(:), 0.9);
        assert(available && isThreeState, 'SM3 trial lost three-state probability coverage.');
        score = isfinite(state); nPredicted = nnz(score);
        fold = unique(double(hmm.fold(double(hmm.trialIdx) == id)));
        nRetainedSteps = 0; nChunks = 0;
        if ~isempty(out.episodes)
            E = out.episodes(double(out.episodes.trial) == id, :);
            nChunks = height(E);
            if nChunks > 0, nRetainedSteps = numel(unique([E.step{:}])); end
        end
        occupancyRows{end+1, 1} = table(id, methods(v), background(id), visibility(id), fold, ...
            nSteps, nPredicted, nnz(state==1), nnz(state==2), nnz(state==0), nnz(~score), ...
            nnz(state==1)/max(1,nPredicted), nnz(state==2)/max(1,nPredicted), ...
            nnz(state==0)/max(1,nPredicted), nRetainedSteps, nChunks, ...
            'VariableNames', {'trialIndex','estimate','background','visibility','fold', ...
            'nSteps','nPredictedSteps','nLeft','nRight','nNonTracking','nMissing', ...
            'fracLeft','fracRight','fracNonTracking','nRetainedTargetSteps','nCCGChunks'}); %#ok<AGROW>
        runTables{end+1, 1} = localRunTable(id, methods(v), fold, state, ...
            analysisEx.Trials(id).hmm.tRelSec); %#ok<AGROW>
    end
    clear out
end
ccgCurves = vertcat(curves{:}); ccgTrials = vertcat(trialTables{:});
occupancy = vertcat(occupancyRows{:}); stateRuns = vertcat(runTables{:});
coverage = vertcat(groupCoverageRows{:});
writetable(ccgCurves, fullfile(outputDir, 'ccg_curves.csv'));
writetable(ccgTrials, fullfile(outputDir, 'ccg_trials.csv'));
writetable(occupancy, fullfile(outputDir, 'state_occupancy.csv'));
writetable(stateRuns, fullfile(outputDir, 'state_runs.csv'));
writetable(coverage, fullfile(outputDir, 'ccg_group_coverage.csv'));
if isempty(episodeTables), episodes = table(); else, episodes = vertcat(episodeTables{:}); end
writetable(episodes, fullfile(outputDir, 'ccg_episode_summary.csv'));
representativeStates = localRepresentativeTable(analysisEx, modelInput, hmm, ids);
writetable(representativeStates, fullfile(outputDir, 'representative_states.csv'));

report = struct('schema', 'cops-human-sm3-state-ccg-v1', ...
    'nMainTrials', numel(ids), 'originalTrialIndices', ids, ...
    'conditionGroups', table2struct(groups), 'groupCoverage', table2struct(coverage), ...
    'sidecarValidation', validationReport, 'mergeReport', mergeReport, ...
    'stateCoding', '-1=missing, 0=non-tracking or probability tie, 1=canonical TLeft, 2=canonical TRight', ...
    'stateRule', ['Strict three-state MAP from held-out posterior probabilities; ', ...
    'non-tracking and ties excluded; target runs shorter than 0.1 s removed; ', ...
    'no state bridging; no model-free/closest-target fallback.'], ...
    'primaryEstimate', 'filtered', 'sensitivityEstimate', 'smoothed', ...
    'baseCCGOptions', baseOptions, 'modelPreprocessing', modelInput.opts, ...
    'filteringCaveat', ['The SM3 model uses standard 5-Hz zero-phase gaze filtering ', ...
    'and 0.15-s blink interpolation; filtered posterior is causal in prepared observations, ', ...
    'not untouched raw gaze. CCG preprocessing separately uses 2 Hz and no interpolation.'], ...
    'stateRunTiming', ['state_runs.csv describes raw stepwise MAP runs before CCG regularization; ', ...
    'duration uses step-center times plus the median step interval. CCG episode summaries ', ...
    'give retained run durations after existing sample-level regularization.'], ...
    'lagCaveat', ['Positive lag means gaze follows target. Target identities use logged ', ...
    'frame steps; lag grid is step based. State-conditioned, filtered CCG peaks are ', ...
    'descriptive and do not independently estimate physiological latency.'], ...
    'modelMeta', hmm.meta);
report.sources = localSources(root, rawFile, predictionFile, inputFile);
localJson(fullfile(outputDir, 'sm3_ccg_summary.json'), report);
save(fullfile(outputDir, 'compact_sm3_ccg.mat'), 'report', 'groups', 'compact', ...
    'occupancy', 'stateRuns', 'coverage', '-v7');
fprintf('State CCG export complete for %d original main trials.\n', numel(ids));
end

function [report, input] = localValidateSidecar(ex, rawFile, hmm, inputFile)
required = {'trialIdx','step','tRelSec','fold','scoreMask','predictive','filtered','smoothed','meta'};
for i = 1:numel(required), assert(isfield(hmm, required{i}), 'Missing sidecar field %s.', required{i}); end
metaFields = {'rawSourceSha256','inputExportPath','inputExportSha256','heldOut'};
for i = 1:numel(metaFields), assert(isfield(hmm.meta, metaFields{i}), 'Missing provenance %s.', metaFields{i}); end
assert(isscalar(hmm.meta.heldOut) && logical(hmm.meta.heldOut), 'Held-out predictions are required.');
assert(strcmpi(localHash(rawFile), char(hmm.meta.rawSourceSha256)), 'Raw session hash differs from the fit source.');
assert(isfile(inputFile) && strcmpi(localHash(inputFile), char(hmm.meta.inputExportSha256)), ...
    'Frozen model input is absent or its hash changed.');
input = load(inputFile);
assert(isfield(input, 'humanSource') && ...
    strcmpi(char(input.humanSource.rawSourceSha256), char(hmm.meta.rawSourceSha256)), ...
    'Model input provenance does not match the raw session.');
ids = double(input.trialMeta.trialIdx(:));
expectedIds = select_human_sm3_trials(ex);
assert(isequal(ids(:)', expectedIds(:)'), 'Fit source omitted or renumbered original main trials.');
trial = double(hmm.trialIdx(:)); step = double(hmm.step(:));
n = numel(trial); assert(numel(step) == n && all(isfinite(trial)) && all(isfinite(step)), 'Invalid keys.');
assert(all(trial == round(trial)) && all(step == round(step)) && all(step >= 1), 'Noninteger original indices.');
keys = [trial, step]; assert(size(unique(keys, 'rows'), 1) == n, 'Duplicate original trial-step predictions.');
trialGrid = repmat(ids, 1, size(input.step, 2));
expectedKeys = [trialGrid(:), double(input.step(:))];
expectedKeys = expectedKeys(all(isfinite(expectedKeys), 2), :);
assert(isequal(sortrows(keys), sortrows(expectedKeys)), ...
    'Sidecar must preserve every exported original trial-step key, including masked rows.');
[matched, inputRow] = ismember(keys, [trialGrid(:), double(input.step(:))], 'rows');
assert(all(matched), 'Unknown prediction keys.');
score = double(hmm.scoreMask(:)); fold = double(hmm.fold(:));
assert(numel(score) == n && all(ismember(score, [0 1])), 'Invalid CV observation mask.');
score = logical(score);
mask = logical(input.mask(:)); assert(all(~score | mask(inputRow)), 'Predicted rows include masked model input.');
assert(numel(fold) == n && all(isfinite(fold)) && all(fold == round(fold)) && all(fold >= 1), 'Invalid folds.');
for id = ids(:)'
    assert(numel(unique(fold(trial == id))) == 1, 'A whole trial appears in multiple held-out folds.');
end
assert(isfield(hmm.meta, 'nFolds'), 'Sidecar must record its actual whole-trial fold count.');
nFolds = double(hmm.meta.nFolds);
assert(isscalar(nFolds) && isfinite(nFolds) && nFolds == round(nFolds) && nFolds >= 2, ...
    'At least two whole-trial CV folds are required.');
assert(isequal(unique(fold(:))', 1:nFolds), ...
    'Saved fold support differs from the recorded fold count.');
background = double(input.trialMeta.backgroundNoiseLvl(:));
visibility = double(input.trialMeta.targetVisibility(:));
conditions = unique([background, visibility], 'rows');
for c = 1:size(conditions, 1)
    conditionIds = ids(background == conditions(c, 1) & visibility == conditions(c, 2));
    conditionFolds = arrayfun(@(id) fold(find(trial == id, 1, 'first')), conditionIds);
    validate_human_cv_cells(conditionFolds, nFolds);
end
assert(numel(hmm.tRelSec) == n, 'Missing original step times.');
inputTime = double(input.tRelSec(:)); predictedTime = double(hmm.tRelSec(:));
finite = isfinite(inputTime(inputRow)) & isfinite(predictedTime);
assert(all(abs(inputTime(inputRow(finite))-predictedTime(finite)) < 1e-7), 'Original step times changed.');
methods = {'predictive','filtered','smoothed'};
fields = {'pTLeft','pTRight','pNonTracking','pCloser','hardTLeft','hardCloser'};
for m = 1:numel(methods)
    method = hmm.(methods{m});
    for f = 1:numel(fields)
        assert(isfield(method, fields{f}) && numel(method.(fields{f})) == n, ...
            'Missing or misaligned %s.%s.', methods{m}, fields{f});
        value = double(method.(fields{f})(:));
        assert(all(isnan(value(~score))), 'Masked predictions must remain NaN.');
    end
    probability = [double(method.pTLeft(:)), double(method.pTRight(:)), double(method.pNonTracking(:))];
    assert(all(all(isfinite(probability(score, :)))) && ...
        all(all(probability(score, :) >= -1e-7 & probability(score, :) <= 1+1e-7)) && ...
        all(abs(sum(probability(score, :), 2)-1) < 1e-5), 'Invalid three-state posterior probabilities.');
    map = nan(n, 1); map(score) = 0;
    map(score & probability(:,1)>probability(:,2) & probability(:,1)>probability(:,3)) = 1;
    map(score & probability(:,2)>probability(:,1) & probability(:,2)>probability(:,3)) = 2;
    assert(isequaln(map, double(method.hardTLeft(:))), 'Sidecar hard states do not use strict three-state MAP.');
end
% Repeat the first-GO canonical identity check before interpreting TLeft.
analysisEx = ex; analysisEx.exp.CoPs.analysis.targetStepTimingMode = 'frame';
analysisEx.exp.CoPs.analysis.stepClockOffsetSec = 0; analysisEx.exp.CoPs.analysis.frameStepOffsetSec = 0;
fs = inferFs(analysisEx);
for row = 1:numel(ids)
    T = ex.Trials(ids(row));
    stamp = double(T.Eye.t(1:double(T.Eye.n))); dt = diff(stamp(:)); measuredHz = 1/median(dt);
    assert(all(dt>0) && all(dt <= 1.5/measuredHz) && abs(measuredHz-fs) <= .01*fs, ...
        'Native sampling differs from the validated uniform-sample CCG rate.');
    [~, ~, time, absolute] = reconstructEyePx(analysisEx, T, true, struct('eyeSelection','mean'));
    [x, y, x2, y2] = mapTargetsByStep(analysisEx, T, time);
    first = find(absolute>=T.times.stimOn & absolute<=T.TrialEnd & ...
        isfinite(x)&isfinite(y)&isfinite(x2)&isfinite(y2), 1, 'first');
    assert(~isempty(first), 'No canonical target pair in an original main trial.');
    canonical = 1 + double(x(first)>x2(first) || (x(first)==x2(first) && y(first)>y2(first)));
    assert(canonical == input.canonical1SavedTargetId(row), 'Canonical target identity changed.');
end
report = struct('nModelRows', n, 'nPredictedRows', nnz(score), 'nMaskedRows', nnz(~score), ...
    'nOriginalTrials', numel(ids), 'nFolds', numel(unique(fold)), ...
    'keysUnique', true, 'sourceHashesVerified', true, 'probabilitiesVerified', true, ...
    'originalTimesVerified', true, 'canonicalIdentityVerified', true, 'samplingHz', fs);
end

function T = localRunTable(id, method, fold, state, time)
state = double(state(:)); time = double(time(:)); state(~isfinite(state)) = -1;
start = find([true; diff(state) ~= 0]); stop = [start(2:end)-1; numel(state)];
dt = median(diff(time(isfinite(time))), 'omitnan');
duration = max(0, time(stop)-time(start)+dt);
T = table(repmat(id, numel(start), 1), repmat(method, numel(start), 1), ...
    repmat(fold, numel(start), 1), state(start), start, stop, time(start), time(stop), ...
    duration, stop-start+1, 'VariableNames', {'trialIndex','estimate','fold','state', ...
    'startStep','endStep','startTimeSec','endTimeSec','durationSec','nSteps'});
end

function T = localRepresentativeTable(ex, input, hmm, ids)
bg = arrayfun(@(T) double(T.background_noise_lvl), ex.Trials);
vis = arrayfun(@(T) double(T.target_visibility), ex.Trials);
levels = vis(ids(bg(ids)==1)); levels = unique([min(levels), max(levels)]);
rows = {}; methods = {'filtered','smoothed'};
for level = levels
    id = ids(find(bg(ids)==1 & vis(ids)==level, 1, 'first'));
    modelRow = find(double(input.trialMeta.trialIdx) == id);
    select = find(double(hmm.trialIdx(:)) == id);
    allSteps = double(hmm.step(:));
    [steps, order] = sort(allSteps(select)); select = select(order); n = numel(select);
    gaze = squeeze(input.gaze(modelRow, steps, :));
    x1 = squeeze(input.x1(modelRow, steps, :)); x2 = squeeze(input.x2(modelRow, steps, :));
    for m = 1:numel(methods)
        P = hmm.(methods{m});
        time = double(hmm.tRelSec(:)); time = time(select);
        fold = double(hmm.fold(:)); fold = fold(select);
        score = logical(hmm.scoreMask(:)); score = score(select);
        left = double(P.pTLeft(:)); left = left(select);
        right = double(P.pTRight(:)); right = right(select);
        nontracking = double(P.pNonTracking(:)); nontracking = nontracking(select);
        state = double(P.hardTLeft(:)); state = state(select);
        rows{end+1, 1} = table(repmat(id,n,1), repmat(string(methods{m}),n,1), ...
            repmat(bg(id),n,1), repmat(vis(id),n,1), fold, steps, time, ...
            time-(ex.Trials(id).times.stimOn-ex.Trials(id).TrialStart), score, ...
            left, right, nontracking, state, gaze(:,1), gaze(:,2), x1(:,1), x1(:,2), x2(:,1), x2(:,2), ...
            'VariableNames', {'trialIndex','estimate','background','visibility','fold','step','timeSec', ...
            'timeFromGoSec','scoreMask','pTLeft','pTRight','pNonTracking','mapState', ...
            'modelGazeXpx','modelGazeYpx','targetLeftXpx','targetLeftYpx','targetRightXpx','targetRightYpx'}); %#ok<AGROW>
    end
end
T = vertcat(rows{:});
end

function values = localColumn(values, n)
values = double(values(:));
if isempty(values), values = nan(n, 1); end
assert(numel(values) == n, 'Unexpected CCG column length.');
end

function sources = localSources(root, raw, predictions, input)
files = {raw,predictions,input,fullfile(root,'human','export_human_sm3_ccg.m'), ...
    fullfile(root,'human','align_human_ccg_axes.m'), ...
    fullfile(root,'human','select_human_sm3_trials.m'), ...
    fullfile(root,'human','validate_human_cv_cells.m'), ...
    fullfile(root,'ccg.m'),fullfile(root,'plotCCG2.m'),fullfile(root,'mergeCoPsHmmStruct.m'), ...
    fullfile(root,'assignHmmTrackingStateCoPs.m'),fullfile(root,'helpers','reconstructEyePx.m'), ...
    fullfile(root,'helpers','computeStepIndices.m'),fullfile(root,'helpers','preprocessGazeForCcgCoPs.m')};
sources = repmat(struct('path','','sha256',''), numel(files), 1);
for i = 1:numel(files), sources(i) = struct('path',files{i},'sha256',localHash(files{i})); end
end

function hash = localHash(file)
fid = fopen(file, 'rb'); assert(fid>=0, 'Cannot hash source.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
md = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    data = fread(fid,1024*1024,'*uint8');
    if ~isempty(data), md.update(typecast(data,'int8')); end
end
hash = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end

function localJson(file, value)
fid = fopen(file,'w'); assert(fid>=0, 'Cannot write summary.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(value,'PrettyPrint',true));
end
