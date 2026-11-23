function exportKakiValueHistoriesForCluster(dataRoot)
% Export complete histories for the audited Kaki seven-model cluster cohort.
% Run from the MAIN notebooks folder in an already-working MATLAB session.
% This creates derived reward/gaze caches only: raw files, SM3 predictions,
% existing caches, and fitted learning models are never overwritten or fitted.
if nargin < 1 || isempty(dataRoot)
    dataRoot = 'V:\lsr-nienborg\data\CoPs';
end
notebooks = fileparts(mfilename('fullpath'));
analysis = fileparts(fileparts(notebooks));
assert(isfile(fullfile(analysis, 'exportCoPsRewardLearningEx.m')), ...
    'CoPs:WrongHelperLocation', ...
    'Copy this helper to the main lqg-main/notebooks folder before running.');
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
% Explicit source identities are frozen by the 2026-11-05 open-range audit.
% New later files need a refreshed inventory and bundle, never silent mixing.
dates = {'2026.09.30', '2026.10.07', '2026.10.14', '2026.10.21', '2026.10.29'};
filenames = { ...
    'ka_12.33.t367_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat', ...
    'ka_15.52.t357_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat', ...
    'ka_14.27.t359_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat', ...
    'ka_14.56.t371_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat', ...
    'ka_13.04.t368_540-by-30Hz_steps_gs2.25_noiseMixNull-1-1-1-1-1.mat'};
options = struct('timebase', 'step', 'modelType', 'mixed', ...
    'useEyeTime', true, 'onlyGoState', true, 'mainOnly', false, ...
    'canonicalizeTargets', true, 'minFiniteFrac', 0);
for index = 1:numel(dates)
    date = dates{index};
    source = fullfile(char(dataRoot), 'kaki', date, 'rewSwitches', filenames{index});
    assert(isfile(source), 'CoPs:MissingSource', 'Raw file not accessible: %s', source);
    [~, stem] = fileparts(source);
    for kind = {'reward_ex', 'step'}
        suffix = kind{1};
        destination = fullfile(cache, ['kaki_' date '_' stem '_' suffix '.mat']);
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
        fprintf('Kaki %s: exporting %s history ...\n', date, suffix);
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
    fprintf('Kaki physical-session histories ready: %d/%d\n', index, numel(dates));
end
fprintf(['All five Kaki histories ready. No models were fitted.\n' ...
    'Tell Codex to finish the portable cluster input bundle.\n']);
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
