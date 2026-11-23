function exportLycheeOct29ValueHistories(dataRoot)
% Export complete learning history for the newly fitted Lychee Oct29 session.
% Raw data, SM3 predictions, and model fits are never modified.
if nargin < 1 || isempty(dataRoot)
    dataRoot = 'V:\lsr-nienborg\data\CoPs';
end
notebooks = fileparts(mfilename('fullpath'));
analysis = fileparts(fileparts(notebooks));
source = fullfile(char(dataRoot), 'lychee', '2026.10.29', 'rewSwitches', ...
    'ly_16.39.t370_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat');
assert(isfile(source), 'CoPs:MissingSource', 'Raw file not accessible: %s', source);
previousPath = path;
restorePath = onCleanup(@() path(previousPath)); %#ok<NASGU>
addpath(analysis, '-begin');
clear exportCoPsRewardLearningEx exportCoPsTwoTargetLqg
for name = {'exportCoPsRewardLearningEx', 'exportCoPsTwoTargetLqg'}
    assert(strcmpi(which(name{1}), fullfile(analysis, [name{1} '.m'])), ...
        'CoPs:WrongExporter', 'Unexpected MATLAB exporter: %s', which(name{1}));
end
cache = fullfile(notebooks, 'exports', 'rewlearn');
if ~isfolder(cache), mkdir(cache); end
[~, stem] = fileparts(source);
options = struct('timebase', 'step', 'modelType', 'mixed', ...
    'useEyeTime', true, 'onlyGoState', true, 'mainOnly', false, ...
    'canonicalizeTargets', true, 'minFiniteFrac', 0);
for kind = {'reward_ex', 'step'}
    suffix = kind{1};
    destination = fullfile(cache, ['lychee_2026.10.29_' stem '_' suffix '.mat']);
    if isfile(destination)
        srcInfo = dir(source); dstInfo = dir(destination);
        assert(dstInfo.datenum >= srcInfo.datenum, 'CoPs:StaleCache', ...
            'Existing cache predates raw data; refusing overwrite: %s', destination);
        validateCache(destination, suffix, options);
        fprintf('Reusing: %s\n', destination);
        continue
    end
    pending = [tempname(cache) '.mat'];
    cleanPending = onCleanup(@() removePending(pending));
    fprintf('Exporting %s history ...\n', suffix);
    if strcmp(suffix, 'reward_ex')
        exportCoPsRewardLearningEx(source, pending);
    else
        exportCoPsTwoTargetLqg(source, pending, options);
    end
    validateCache(pending, suffix, options);
    assert(~isfile(destination), 'CoPs:ConcurrentExport', ...
        'Another export created the destination; refusing overwrite.');
    [ok, message] = movefile(pending, destination);
    assert(ok, 'CoPs:PublishFailed', '%s', message);
    clear cleanPending
    fprintf('Saved: %s\n', destination);
end
fprintf('October 29 histories ready. No models were fitted. Tell Codex to finish the all-session bundle.\n');
end

function validateCache(filename, kind, options)
if strcmp(kind, 'reward_ex')
    saved = load(filename, 'ex');
    assert(isfield(saved, 'ex') && isfield(saved.ex, 'Trials') ...
        && ~isempty(saved.ex.Trials), 'CoPs:InvalidCache', 'Missing compact ex.Trials.');
else
    saved = load(filename, 'formatVersion', 'opts', 'trialMeta');
    assert(isfield(saved, 'formatVersion') && saved.formatVersion >= 5, ...
        'CoPs:InvalidCache', 'Step export requires formatVersion >=5.');
    assert(isfield(saved, 'trialMeta') && isfield(saved.trialMeta, 'trialIdx') ...
        && ~isempty(saved.trialMeta.trialIdx), 'CoPs:InvalidCache', 'Missing trial metadata.');
    names = fieldnames(options);
    for index = 1:numel(names)
        name = names{index};
        assert(isfield(saved.opts, name) && isequal(saved.opts.(name), options.(name)), ...
            'CoPs:InvalidCache', 'Incompatible gaze option: %s', name);
    end
end
end

function removePending(filename)
if isfile(filename), delete(filename); end
end
