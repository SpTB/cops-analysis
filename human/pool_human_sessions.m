function manifest = pool_human_sessions(rawFiles, outputDir, sessionLabels)
%POOL_HUMAN_SESSIONS Build a main-trial-only, analysis-only pooled session.
% Global analysis IDs are ex.Trials array indices, never the original T.ID.
% Existing trial fields and clocks are copied unchanged. This derived MAT is
% not an acquisition file: it has no session-final calibration or reward-
% center fallback. Every trial must carry its own calibration/reward center.
% pool_human_sessions({raw1,raw2}, outputDir, {'1532','1617'})
arguments
    rawFiles cell
    outputDir {mustBeTextScalar}
    sessionLabels cell = {}
end
assert(numel(rawFiles) >= 2, 'pool_human_sessions:Sources', ...
    'Pooling requires at least two explicitly ordered source sessions.');
rawFiles = cellfun(@localCanonical, rawFiles(:), 'UniformOutput', false);
assert(numel(unique(lower(string(rawFiles)))) == numel(rawFiles), ...
    'pool_human_sessions:DuplicateSource', 'Do not pool a source file twice.');
if isempty(sessionLabels)
    sessionLabels = arrayfun(@(i) sprintf('session_%d', i), ...
        (1:numel(rawFiles))', 'UniformOutput', false);
end
assert(numel(sessionLabels) == numel(rawFiles) && ...
    numel(unique(string(sessionLabels))) == numel(sessionLabels), ...
    'pool_human_sessions:SessionLabels', 'Provide one unique label per source.');
sessionLabels = cellfun(@char, sessionLabels(:), 'UniformOutput', false);
outputDir = localCanonical(outputDir);
root = fileparts(fileparts(mfilename('fullpath')));
assert(~localWithin(outputDir, root), 'pool_human_sessions:RepositoryOutput', ...
    'Store pooled data outside the analysis Git working tree.');
for i = 1:numel(rawFiles)
    assert(~localWithin(outputDir, fileparts(rawFiles{i})), ...
        'pool_human_sessions:RawOutput', 'Store pooled data outside raw source folders.');
end
if ~isfolder(outputDir), mkdir(outputDir); end
names = {'pooled_session.mat','pooling_manifest.json','pooled_trial_mapping.csv'};
for i = 1:numel(names)
    assert(~isfile(fullfile(outputDir, names{i})), ...
        'pool_human_sessions:FrozenOutput', ...
        'A pooled output already exists; use a new output directory.');
end

sources = repmat(struct('sessionIndex', NaN, 'sessionLabel', '', ...
    'path', '', 'sha256', '', 'nSavedTrials', NaN, 'nMainTrials', NaN, ...
    'originalTrialIndices', [], 'emptyFieldsAdded', {{}}), numel(rawFiles), 1);
sessions = cell(size(rawFiles));
allFields = {};
for i = 1:numel(rawFiles)
    sourceHash = localHash(rawFiles{i});
    assert(~any(strcmp(sourceHash, {sources(1:i-1).sha256})), ...
        'pool_human_sessions:DuplicateContent', 'Do not pool identical source contents twice.');
    loaded = load(rawFiles{i}, 'ex');
    assert(isfield(loaded, 'ex') && isscalar(loaded.ex), ...
        'pool_human_sessions:MissingEx', 'Source must contain one ex struct.');
    source = loaded.ex;
    globals = localGlobals(source);
    if i == 1
        ex = globals;
    else
        assert(isequaln(ex, globals), 'pool_human_sessions:IncompatibleGlobals', ...
            ['Display/degree geometry, sampling, texture bounds, timing, ', ...
            'analysis settings, or fixation center differ across sources.']);
    end
    assert(isfield(source, 'Trials') && isstruct(source.Trials), ...
        'pool_human_sessions:MissingTrials', 'Source has no Trials struct array.');
    ids = find(arrayfun(@(T) isfield(T, 'runPhase') && ...
        strcmp(T.runPhase, 'main'), source.Trials));
    assert(~isempty(ids), 'pool_human_sessions:NoMainTrials', 'No main trials in source.');
    sessions{i} = reshape(source.Trials(ids), 1, []);
    for j = 1:numel(ids), localValidateTrial(sessions{i}(j), ex); end
    assert(isfield(source, 'stim') && isfield(source.stim, 'seq') && ...
        iscell(source.stim.seq) && numel(source.stim.seq) >= max(ids), ...
        'pool_human_sessions:StimulusMapping', ...
        'Source stimulus sequence must map every selected original trial.');
    sourceSeq{i} = reshape(source.stim.seq(ids), 1, []); %#ok<AGROW>
    sources(i) = struct('sessionIndex', i, 'sessionLabel', sessionLabels{i}, ...
        'path', rawFiles{i}, 'sha256', sourceHash, ...
        'nSavedTrials', numel(source.Trials), 'nMainTrials', numel(ids), ...
        'originalTrialIndices', ids(:)', 'emptyFieldsAdded', {{}});
    allFields = union(allFields, fieldnames(sessions{i}), 'stable');
end

% These two acquisition/accounting fields differ in the actual source schema;
% adding [] only harmonizes the MATLAB struct, without fabricating observations.
allowedEmpty = {'payout','eyelinkPretrialDiscarded'};
pooledTrialMapping = repmat(struct('globalTrialIndex', NaN, 'sessionIndex', NaN, ...
    'sessionLabel', '', 'originalTrialIndex', NaN, 'background', NaN, ...
    'visibility', NaN, 'coherence', NaN, 'calibrationSavedAtPTB', NaN, ...
    'sourceFile', '', 'sourceSha256', ''), sum([sources.nMainTrials]), 1);
k = 0;
for i = 1:numel(sessions)
    absent = setdiff(allFields, fieldnames(sessions{i}), 'stable');
    assert(all(ismember(absent, allowedEmpty)), ...
        'pool_human_sessions:AsymmetricTrialFields', ...
        'An unreviewed trial field is missing from a source; do not fabricate it.');
    sources(i).emptyFieldsAdded = absent;
    original = sessions{i};
    for f = 1:numel(absent), [sessions{i}.(absent{f})] = deal([]); end
    sessions{i} = orderfields(sessions{i}, allFields);
    % Check all source fields after harmonization, including NaNs/empty values.
    originalFields = fieldnames(original);
    for f = 1:numel(originalFields)
        assert(isequaln({sessions{i}.(originalFields{f})}, {original.(originalFields{f})}), ...
            'pool_human_sessions:TrialMutation', 'A copied trial field changed.');
    end
    for j = 1:numel(sessions{i})
        k = k + 1; T = sessions{i}(j);
        calibrationStamp = NaN;
        if isfield(T.eyeCal, 'native') && isfield(T.eyeCal.native, 'savedAtPTB')
            calibrationStamp = T.eyeCal.native.savedAtPTB;
        end
        pooledTrialMapping(k) = struct('globalTrialIndex', k, 'sessionIndex', i, ...
            'sessionLabel', sessionLabels{i}, ...
            'originalTrialIndex', sources(i).originalTrialIndices(j), ...
            'background', double(T.background_noise_lvl), ...
            'visibility', double(T.target_visibility), 'coherence', double(T.coherence), ...
            'calibrationSavedAtPTB', double(calibrationStamp), ...
            'sourceFile', rawFiles{i}, 'sourceSha256', sources(i).sha256);
    end
end
ex.Trials = [sessions{:}];
ex.stim.seq = [sourceSeq{:}];
assert(numel(ex.stim.seq) == numel(ex.Trials), 'Stimulus/trial mapping differs.');
manifest = struct('schema', 'cops-human-pooled-main-trials-v1', ...
    'analysisOnly', true, 'sourceOrder', 'explicit caller order; saved main-trial order within source', ...
    'globalTrialIdRule', 'one-based ex.Trials array index; original T.ID remains unchanged', ...
    'clockPolicy', 'Every per-trial native, PTB, display and ADC clock is unchanged; trials are never time-concatenated.', ...
    'calibrationPolicy', 'Each original T.eyeCal is required and unchanged; no global final calibration is copied.', ...
    'rewardCenterPolicy', 'Each original per-trial reward center is required and unchanged; no session-final fallback.', ...
    'globalFieldPolicy', 'Checked analysis geometry/timing/sampling whitelist only; no Header, participant notes, payout totals or final calibration.', ...
    'trialFieldPolicy', 'All original main-trial fields unchanged; only documented absent accounting/acquisition fields receive [].', ...
    'nMainTrials', numel(ex.Trials), 'sources', sources, ...
    'compatibilityGlobals', localGlobals(ex), 'trialMapping', pooledTrialMapping, ...
    'code', struct('path', [mfilename('fullpath') '.m'], 'sha256', localHash([mfilename('fullpath') '.m'])));
poolingManifest = manifest;
pooledPath = fullfile(outputDir, names{1});
save(pooledPath, 'ex', 'pooledTrialMapping', 'poolingManifest', '-v7');
% A final source rehash also guards accidental mutation/concurrent replacement.
for i = 1:numel(rawFiles)
    assert(strcmp(localHash(rawFiles{i}), sources(i).sha256), ...
        'pool_human_sessions:SourceChanged', 'A raw source changed while pooling.');
end
localWriteMapping(fullfile(outputDir, names{3}), pooledTrialMapping);
manifest.pooledSessionPath = pooledPath;
manifest.pooledSessionSha256 = localHash(pooledPath);
manifest.trialMappingPath = fullfile(outputDir, names{3});
manifest.trialMappingSha256 = localHash(manifest.trialMappingPath);
fid = fopen(fullfile(outputDir, names{2}), 'w'); assert(fid >= 0, 'Cannot write manifest.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(manifest, 'PrettyPrint', true));
fprintf('Pooled %d unchanged main trials from %d sources into %s.\n', ...
    numel(ex.Trials), numel(sources), pooledPath);
end

function globals = localGlobals(source)
% Keep only inputs consumed by the standard native-input and CCG pipeline.
globals.setup = localFields(source.setup, {'screenRect','monitorWidth', ...
    'viewingDistance','inputSampleRate','refreshRate','horEyeSign'});
globals.setup.adc = localFields(source.setup.adc, {'Rate','Channels'});
globals.fix = localFields(source.fix, {'PCtr'});
globals.exp.CoPs.graph = localFields(source.exp.CoPs.graph, {'texture_dims','size_mult'});
globals.exp.CoPs.timing = localFields(source.exp.CoPs.timing, ...
    {'waitHz','wait_secs','prego_delay','go_delay'});
globals.exp.CoPs.ctl = localFields(source.exp.CoPs.ctl, {'target_num','nsteps'});
globals.exp.CoPs.analysis = source.exp.CoPs.analysis;
globals.exp.CoPs.rew = struct; % getGaussianCenterPx reads this before trial override.
assert(globals.setup.adc.Rate == globals.setup.inputSampleRate && ...
    globals.exp.CoPs.ctl.target_num == 2, 'pool_human_sessions:Protocol', ...
    'Expected matched native sampling metadata and two-target protocol.');
end

function out = localFields(source, names)
assert(isstruct(source) && isscalar(source) && all(isfield(source, names)), ...
    'pool_human_sessions:RequiredGlobals', 'A required analysis global is missing.');
out = struct;
for j = 1:numel(names), out.(names{j}) = source.(names{j}); end
end

function localValidateTrial(T, globals)
required = {'Eye','eyeCal','TrialStart','TrialEnd','times','targetPositions', ...
    'nsteps','flip_info','frameStep','frameState','trialCompleted','trialScored', ...
    'background_noise_lvl','target_visibility','coherence','target_num', ...
    'gaussRewardCenterNorm','gaussRewardCenterPx'};
assert(all(isfield(T, required)), 'pool_human_sessions:RequiredTrialField', ...
    'A main trial is missing a required observation/calibration/timing/condition field.');
assert(logical(T.trialCompleted) && logical(T.trialScored), ...
    'pool_human_sessions:IncompleteMain', 'Explicit treatment is required for an incomplete main trial.');
assert(isstruct(T.eyeCal) && isscalar(T.eyeCal) && ~isempty(fieldnames(T.eyeCal)), ...
    'pool_human_sessions:TrialCalibration', 'Every trial requires its original calibration snapshot.');
assert(strcmp(T.Eye.source, 'eyelink') && strcmp(T.Eye.units, 'pixels') && ...
    strcmp(T.Eye.timebase, 'eyelink_seconds'), 'pool_human_sessions:NativeEye', ...
    'Only native EyeLink pixel trials with original tracker timestamps are supported.');
assert(T.target_num == 2 && T.nsteps == globals.exp.CoPs.ctl.nsteps, ...
    'pool_human_sessions:TrialProtocol', 'A main trial has incompatible target/step counts.');
assert(numel(T.gaussRewardCenterNorm) == 2 && all(isfinite(T.gaussRewardCenterNorm)) && ...
    numel(T.gaussRewardCenterPx) == 2 && all(isfinite(T.gaussRewardCenterPx)), ...
    'pool_human_sessions:TrialRewardCenter', 'Every trial requires finite original reward centers.');
end

function pathValue = localCanonical(pathValue)
pathValue = char(java.io.File(char(pathValue)).getCanonicalPath());
end

function tf = localWithin(child, parent)
tf = strcmpi(child, parent) || startsWith(lower(child), [lower(parent) filesep]);
end

function localWriteMapping(file, rows)
% Preserve exact scientific condition values for strict CSV/MAT joins.
fid = fopen(file, 'w'); assert(fid >= 0, 'Cannot write trial mapping.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, ['globalTrialIndex,sessionIndex,sessionLabel,originalTrialIndex,', ...
    'background,visibility,coherence,calibrationSavedAtPTB,sourceFile,sourceSha256\n']);
for i = 1:numel(rows)
    r = rows(i);
    fprintf(fid, '%d,%d,%s,%d,%.17g,%.17g,%.17g,%.17g,%s,%s\n', ...
        r.globalTrialIndex, r.sessionIndex, localQuote(r.sessionLabel), r.originalTrialIndex, ...
        r.background, r.visibility, r.coherence, r.calibrationSavedAtPTB, ...
        localQuote(r.sourceFile), localQuote(r.sourceSha256));
end
end

function quoted = localQuote(value)
quoted = ['"' strrep(char(value), '"', '""') '"'];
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
