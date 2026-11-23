function summary = exportKakiValueLearningHistories(dataRoot)
%EXPORTKAKIVALUELEARNINGHISTORIES Prepare the five fitted Kaki rewSwitches files.
% Run in an already working MATLAB:
%   addpath(fullfile(pwd, 'lqg-main', 'notebooks')); % from cops-analysis root
%   exportKakiValueLearningHistories;
%
% Only separate compact-ex and step-gaze caches are written. Raw recordings,
% SM3 predictions, and fitted models are never changed. Existing fresh,
% compatible caches are reused; stale/incompatible caches are not overwritten.
% The cache filenames and gaze options match rewlearn.py exactly.
%
% Optional dataRoot replaces V:\lsr-nienborg\data\CoPs, e.g. a UNC share.
% The default output is exports/rewlearn beside THIS helper, so use the helper
% from the main notebook folder used by the Python fitting pipeline.

if nargin < 1 || isempty(dataRoot)
    dataRoot = 'V:\lsr-nienborg\data\CoPs';
end
dataRoot = char(dataRoot);
notebookDir = fileparts(mfilename('fullpath'));
analysisDir = fileparts(fileparts(notebookDir));
cacheRoot = fullfile(notebookDir, 'exports', 'rewlearn');

dates = {'2026.09.30', '2026.10.07', '2026.10.14', ...
    '2026.10.21', '2026.10.29'};
files = { ...
    'ka_12.33.t367_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat', ...
    'ka_15.52.t357_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat', ...
    'ka_14.27.t359_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat', ...
    'ka_14.56.t371_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat', ...
    'ka_13.04.t368_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat'};
sources = cell(size(dates));
for index = 1:numel(dates)
    sources{index} = fullfile(dataRoot, 'kaki', dates{index}, ...
        'rewSwitches', files{index});
    assert(isfile(sources{index}), 'CoPs:MissingSource', ...
        'Source not accessible: %s. Pass the correct dataRoot if needed.', ...
        sources{index});
end

previousDir = pwd;
previousPath = path;
restoreEnvironment = onCleanup(@() localRestore(previousDir, previousPath)); %#ok<NASGU>
cd(analysisDir);
addpath(analysisDir, '-begin');
clear exportCoPsRewardLearningEx exportCoPsTwoTargetLqg
localPin(analysisDir, 'exportCoPsRewardLearningEx');
localPin(analysisDir, 'exportCoPsTwoTargetLqg');
if ~isfolder(cacheRoot), mkdir(cacheRoot); end

gazeOptions = struct('timebase', 'step', 'modelType', 'mixed', ...
    'useEyeTime', true, 'onlyGoState', true, 'mainOnly', false, ...
    'canonicalizeTargets', true, 'minFiniteFrac', 0);
summary = repmat(struct('date', '', 'kind', '', 'source', '', ...
    'destination', '', 'status', '', 'seconds', NaN), 10, 1);
started = tic;
job = 0;
for index = 1:numel(dates)
    source = sources{index};
    [~, stem] = fileparts(source);
    for kindCell = {'reward_ex', 'step'}
        job = job + 1;
        kind = kindCell{1};
        destination = fullfile(cacheRoot, ...
            sprintf('kaki_%s_%s_%s.mat', dates{index}, stem, kind));
        summary(job).date = dates{index};
        summary(job).kind = kind;
        summary(job).source = source;
        summary(job).destination = destination;
        jobStarted = tic;
        if isfile(destination)
            sourceInfo = dir(source);
            destinationInfo = dir(destination);
            assert(destinationInfo.datenum >= sourceInfo.datenum, ...
                'CoPs:StaleCache', ['Existing cache predates the raw source; ' ...
                'not overwriting it automatically: %s'], destination);
            localValidate(destination, kind, gazeOptions);
            summary(job).status = 'reused';
        else
            pending = [tempname(cacheRoot) '.mat'];
            removePending = onCleanup(@() localRemovePending(pending));
            fprintf('Kaki histories: %d/10; exporting %s %s\n', ...
                job, dates{index}, kind);
            if strcmp(kind, 'reward_ex')
                exportCoPsRewardLearningEx(source, pending);
            else
                % Includes both one- and two-target trials, backgrounds and
                % controls, without main/block/finite-fraction exclusions.
                exportCoPsTwoTargetLqg(source, pending, gazeOptions);
            end
            localValidate(pending, kind, gazeOptions);
            assert(~isfile(destination), 'CoPs:ConcurrentExport', ...
                'Destination appeared during export; refusing overwrite: %s', destination);
            [ok, message] = movefile(pending, destination);
            assert(ok, 'CoPs:ExportPublish', 'Could not publish cache: %s', message);
            clear removePending
            summary(job).status = 'exported';
        end
        summary(job).seconds = toc(jobStarted);
        fprintf('Kaki histories: %d/10; %s; %.1f s; %s\n', job, ...
            summary(job).status, summary(job).seconds, destination);
    end
end
fprintf(['Kaki learning-history caches ready in %.1f min. No models were fitted.\n' ...
    'Cache folder: %s\n' ...
    'Tell Codex when finished so the Kaki PH/DT background fits can resume.\n'], ...
    toc(started) / 60, cacheRoot);
end


function localValidate(filename, kind, expectedOptions)
if strcmp(kind, 'reward_ex')
    data = load(filename, 'ex');
    assert(isfield(data, 'ex') && isstruct(data.ex) ...
        && isfield(data.ex, 'Trials') && ~isempty(data.ex.Trials), ...
        'CoPs:InvalidCompactEx', 'Compact cache must contain nonempty ex.Trials.');
    ex = data.ex;
    assert(all(isfield(ex.Trials, {'targetPositions', 'nsteps', 'target_num'})), ...
        'CoPs:InvalidCompactEx', 'Compact cache lacks required trial fields.');
    assert(isfield(ex, 'setup') && isfield(ex.setup, 'screenRect') ...
        && numel(ex.setup.screenRect) == 4 && all(isfinite(ex.setup.screenRect(:))), ...
        'CoPs:InvalidCompactEx', 'Compact cache lacks a valid screen rectangle.');
    assert(isfield(ex, 'states') && isfield(ex.states, 'GO') ...
        && isscalar(ex.states.GO) && isfinite(ex.states.GO), ...
        'CoPs:InvalidCompactEx', 'Compact cache lacks the GO state.');
    assert(isfield(ex, 'exp') && isfield(ex.exp, 'CoPs') ...
        && isfield(ex.exp.CoPs, 'rew') && isfield(ex.exp.CoPs.rew, 'duration') ...
        && isscalar(ex.exp.CoPs.rew.duration) ...
        && isfinite(ex.exp.CoPs.rew.duration) && ex.exp.CoPs.rew.duration > 0, ...
        'CoPs:InvalidCompactEx', 'Compact cache lacks a positive reward duration.');
    return
end

data = load(filename, 'formatVersion', 'opts', 'trialMeta');
assert(isfield(data, 'formatVersion') && isscalar(data.formatVersion) ...
    && isfinite(data.formatVersion) && data.formatVersion >= 5, ...
    'CoPs:InvalidGazeCache', 'Step-gaze cache requires formatVersion >= 5.');
assert(isfield(data, 'opts') && isstruct(data.opts) ...
    && isfield(data, 'trialMeta') && isstruct(data.trialMeta), ...
    'CoPs:InvalidGazeCache', 'Step-gaze cache lacks options/trial metadata.');
names = fieldnames(expectedOptions);
for index = 1:numel(names)
    name = names{index};
    assert(isfield(data.opts, name) ...
        && isequal(data.opts.(name), expectedOptions.(name)), ...
        'CoPs:InvalidGazeOptions', 'Step-gaze cache has incompatible option %s.', name);
end
variables = whos('-file', filename);
names = {variables.name};
assert(all(ismember({'x1', 'x2', 'gaze', 'mask', 'step', 'tRelSec'}, names)), ...
    'CoPs:InvalidGazeCache', 'Step-gaze cache lacks required arrays.');
info = variables(strcmp(names, 'x1'));
shape = info.size;
assert(numel(shape) == 3 && shape(1) > 0 && shape(2) > 0 && shape(3) == 2, ...
    'CoPs:InvalidGazeCache', 'x1 must have nonempty trial x step x 2 dimensions.');
for name = {'x2', 'gaze'}
    info = variables(strcmp(names, name{1}));
    assert(isequal(info.size, shape), 'CoPs:InvalidGazeCache', ...
        '%s dimensions must match x1.', name{1});
end
for name = {'mask', 'step', 'tRelSec'}
    info = variables(strcmp(names, name{1}));
    assert(isequal(info.size, shape(1:2)), 'CoPs:InvalidGazeCache', ...
        '%s trial/step dimensions must match x1.', name{1});
end
assert(isfield(data.trialMeta, 'trialIdx') ...
    && numel(data.trialMeta.trialIdx) == shape(1), ...
    'CoPs:InvalidGazeCache', 'trialIdx must have one entry per exported trial.');
trials = double(data.trialMeta.trialIdx(:));
assert(all(isfinite(trials)) && all(trials >= 1) ...
    && all(trials == floor(trials)) && numel(unique(trials)) == numel(trials), ...
    'CoPs:InvalidGazeCache', 'Exported trial indices must be unique positive integers.');
end


function localPin(folder, functionName)
expected = fullfile(folder, [functionName '.m']);
resolved = which(functionName);
assert(isfile(expected) && strcmpi(strrep(resolved, '\', '/'), ...
    strrep(expected, '\', '/')), 'CoPs:WrongExporter', ...
    'Expected %s but MATLAB resolves %s.', expected, resolved);
fprintf('Using local exporter: %s\n', resolved);
end


function localRestore(previousDir, previousPath)
cd(previousDir);
path(previousPath);
end


function localRemovePending(filename)
if isfile(filename), delete(filename); end
end
