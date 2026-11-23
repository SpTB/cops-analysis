function summary = exportBatchSMRepairs(manifestPath)
%EXPORTBATCHSMREPAIRS Repair listed caches in an already working MATLAB.
% The JSON manifest is an array with source, destination and kind fields.
% kind is modeling (SM), gaze (reward-learning gaze), or reward (compact ex).
% Existing compatible files are reused. Nothing is overwritten or fitted.

jobs = jsondecode(fileread(char(manifestPath)));
assert(isstruct(jobs) && ~isempty(jobs), 'CoPs:RepairManifest', ...
    'The manifest must contain at least one export job.');
assert(all(isfield(jobs, {'source', 'destination', 'kind'})), ...
    'CoPs:RepairManifest', 'Every job needs source, destination and kind.');

notebookDir = fileparts(mfilename('fullpath'));
analysisDir = fileparts(fileparts(notebookDir));
previousDir = pwd;
previousPath = path;
restoreEnvironment = onCleanup(@() localRestore(previousDir, previousPath)); %#ok<NASGU>
cd(analysisDir);
addpath(analysisDir, '-begin');
clear exportCoPsTwoTargetLqg exportCoPsRewardLearningEx
localPin(analysisDir, 'exportCoPsTwoTargetLqg');
localPin(analysisDir, 'exportCoPsRewardLearningEx');

summary = repmat(struct('source', '', 'destination', '', 'kind', '', ...
    'status', ''), numel(jobs), 1);
for index = 1:numel(jobs)
    job = jobs(index);
    source = char(job.source);
    destination = char(job.destination);
    kind = char(job.kind);
    assert(any(strcmp(kind, {'modeling', 'gaze', 'reward'})), ...
        'CoPs:RepairManifest', 'Unknown export kind: %s', kind);
    assert(localIsAbsolute(source) && localIsAbsolute(destination), ...
        'CoPs:RepairManifest', 'Source and destination paths must be absolute.');
    assert(isfile(source), 'CoPs:MissingSource', 'Source not found: %s', source);
    assert(~strcmpi(strrep(source, '\', '/'), strrep(destination, '\', '/')), ...
        'CoPs:RawOverwrite', 'An export must not overwrite its raw source.');
    folder = fileparts(destination);
    assert(~isempty(folder), 'CoPs:RepairManifest', ...
        'Destination must include its absolute folder.');
    if ~isfolder(folder), mkdir(folder); end
    summary(index).source = source;
    summary(index).destination = destination;
    summary(index).kind = kind;
    if isfile(destination)
        localValidate(destination, job);
        summary(index).status = 'reused';
    else
        pending = [tempname(folder) '.mat'];
        removePending = onCleanup(@() localRemovePending(pending));
        if strcmp(kind, 'reward')
            exportCoPsRewardLearningEx(source, pending);
        else
            mainOnly = strcmp(kind, 'modeling');
            includePre = mainOnly;
            if isfield(job, 'mainOnly'), mainOnly = logical(job.mainOnly); end
            if isfield(job, 'includePreTrials'), includePre = logical(job.includePreTrials); end
            opts = struct('timebase', 'step', 'modelType', 'mixed', ...
                'useEyeTime', true, 'onlyGoState', true, 'mainOnly', mainOnly, ...
                'includePreTrials', includePre, 'canonicalizeTargets', true, ...
                'minFiniteFrac', 0);
            exportCoPsTwoTargetLqg(source, pending, opts);
        end
        localValidate(pending, job);
        assert(~isfile(destination), 'CoPs:ConcurrentExport', ...
            'Destination appeared during export; refusing overwrite: %s', destination);
        [ok, message] = movefile(pending, destination);
        assert(ok, 'CoPs:RepairPublish', 'Could not publish export: %s', message);
        clear removePending
        summary(index).status = 'exported';
    end
    fprintf('SM cache repairs: %d/%d; %s; %s\n', ...
        index, numel(jobs), summary(index).status, destination);
end
fprintf(['Exports ready. No models were fitted. Restart the Python notebook kernel, ' ...
    'then rerun 3.2.batchSM. Existing successful fits will be skipped.\n']);
end


function localPin(folder, functionName)
expected = fullfile(folder, [functionName '.m']);
resolved = which(functionName);
assert(isfile(expected) && strcmpi(strrep(resolved, '\', '/'), ...
    strrep(expected, '\', '/')), 'CoPs:WrongExporter', ...
    'Expected %s but MATLAB resolves %s.', expected, resolved);
fprintf('Using local exporter: %s\n', resolved);
end


function localValidate(filename, job)
kind = char(job.kind);
if strcmp(kind, 'reward')
    data = load(filename, 'ex');
    assert(isfield(data, 'ex') && isstruct(data.ex), ...
        'CoPs:InvalidCompactEx', 'Compact export must contain ex.');
    ex = data.ex;
    assert(isfield(ex, 'Trials') && ~isempty(ex.Trials) && isstruct(ex.Trials) ...
        && all(isfield(ex.Trials, {'targetPositions', 'nsteps', 'target_num'})), ...
        'CoPs:InvalidCompactEx', 'Compact export is missing essential ex.Trials data.');
    assert(isfield(ex, 'setup') && isfield(ex.setup, 'screenRect') ...
        && numel(ex.setup.screenRect) == 4 && all(isfinite(ex.setup.screenRect(:))), ...
        'CoPs:InvalidCompactEx', 'Compact export is missing ex.setup.screenRect.');
    assert(isfield(ex, 'states') && isfield(ex.states, 'GO') ...
        && isscalar(ex.states.GO) && isfinite(ex.states.GO), ...
        'CoPs:InvalidCompactEx', 'Compact export is missing ex.states.GO.');
    assert(isfield(ex, 'exp') && isfield(ex.exp, 'CoPs') ...
        && isfield(ex.exp.CoPs, 'rew') && isfield(ex.exp.CoPs.rew, 'duration') ...
        && isscalar(ex.exp.CoPs.rew.duration) ...
        && isfinite(ex.exp.CoPs.rew.duration) && ex.exp.CoPs.rew.duration > 0, ...
        'CoPs:InvalidCompactEx', 'Compact export is missing a positive reward duration.');
    return
end

minimumSchema = 5;
if isfield(job, 'min_schema'), minimumSchema = max(5, double(job.min_schema)); end
data = load(filename, 'formatVersion', 'opts', 'trialMeta');
assert(isfield(data, 'formatVersion') && isscalar(data.formatVersion) ...
    && isfinite(data.formatVersion) && data.formatVersion >= minimumSchema, ...
    'CoPs:InvalidSchema', 'Export must have formatVersion >= %g.', minimumSchema);
assert(isfield(data, 'opts') && isstruct(data.opts) && isfield(data, 'trialMeta') ...
    && isstruct(data.trialMeta), 'CoPs:InvalidSchema', 'Export lacks opts/trialMeta.');
expectedMainOnly = strcmp(kind, 'modeling');
if isfield(job, 'mainOnly'), expectedMainOnly = logical(job.mainOnly); end
assert(isfield(data.opts, 'mainOnly') && isscalar(data.opts.mainOnly) ...
    && logical(data.opts.mainOnly) == expectedMainOnly, ...
    'CoPs:InvalidOptions', 'Export mainOnly option does not match the requested job.');
if strcmp(kind, 'modeling')
    expectedPre = true;
    if isfield(job, 'includePreTrials'), expectedPre = logical(job.includePreTrials); end
    assert(isfield(data.opts, 'includePreTrials') && isscalar(data.opts.includePreTrials) ...
        && logical(data.opts.includePreTrials) == expectedPre, ...
        'CoPs:InvalidOptions', 'Export includePreTrials does not match the requested job.');
end
variables = whos('-file', filename);
names = {variables.name};
required = {'x1', 'x2', 'gaze', 'mask', 'step', 'tRelSec'};
assert(all(ismember(required, names)), 'CoPs:InvalidArrays', ...
    'Export lacks required target/gaze/time arrays.');
x1 = variables(strcmp(names, 'x1'));
assert(numel(x1.size) == 3 && x1.size(3) == 2 && x1.size(1) > 0, ...
    'CoPs:InvalidArrays', 'x1 must contain trials x time x 2 positions.');
nTrials = x1.size(1);
for name = {'x2', 'gaze'}
    info = variables(strcmp(names, name{1}));
    assert(isequal(info.size, x1.size), 'CoPs:InvalidArrays', ...
        '%s dimensions do not match x1.', name{1});
end
for name = {'mask', 'step', 'tRelSec'}
    info = variables(strcmp(names, name{1}));
    assert(isequal(info.size, x1.size(1:2)), 'CoPs:InvalidArrays', ...
        '%s dimensions do not match trial/time dimensions.', name{1});
end
assert(isfield(data.trialMeta, 'trialIdx') && numel(data.trialMeta.trialIdx) == nTrials, ...
    'CoPs:InvalidTrialMetadata', 'trialIdx must have one entry per exported trial.');
if strcmp(kind, 'modeling')
    for name = {'jointBlockIdx', 'jointBlockTrialIdx'}
        key = name{1};
        assert(isfield(data.trialMeta, key), 'CoPs:MissingBlockMetadata', ...
            'Export lacks trialMeta.%s.', key);
        values = double(data.trialMeta.(key)(:));
        assert(numel(values) == nTrials && all(isfinite(values)) ...
            && all(values >= 1) && all(values == floor(values)), ...
            'CoPs:InvalidBlockMetadata', ...
            'trialMeta.%s must have one finite positive integer per trial.', key);
    end
end
end


function localRestore(previousDir, previousPath)
cd(previousDir);
path(previousPath);
end


function localRemovePending(filename)
if isfile(filename), delete(filename); end
end


function result = localIsAbsolute(filename)
result = startsWith(filename, filesep) ...
    || ~isempty(regexp(filename, '^[A-Za-z]:[\\/]', 'once'));
end
