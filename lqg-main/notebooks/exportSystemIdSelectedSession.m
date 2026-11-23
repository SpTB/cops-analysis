function row = exportSystemIdSelectedSession(source, cache, nTargets)
% Export a selected target-count subset without modifying the raw session.
% Shared by July inventory exports and explicit SM3-matched export jobs.
if nargin < 3 || isempty(nTargets), nTargets = 2; end
validateattributes(nTargets, {'numeric'}, {'scalar', 'integer', '>=', 1, '<=', 2});
source = char(source); cache = char(cache);
notebookDir = fileparts(mfilename('fullpath'));
analysisRoot = fileparts(fileparts(notebookDir));
addpath(fileparts(analysisRoot), analysisRoot, fullfile(analysisRoot, 'helpers'), notebookDir);
sourceInfo = dir(source);
if numel(sourceInfo) ~= 1 || sourceInfo.isdir
    error('systemId:MissingRawSession', 'Raw source not found: %s', source);
end
exporterInfo = dir(fullfile(notebookDir, 'exportCoPsSystemId.m'));
if nTargets == 1, label = 'single_target'; else, label = 'two_target'; end
row = struct('source', source, 'raw_trials', NaN, 'single_target_trials', NaN, ...
    'selected_n_targets', nTargets, 'selected_target_trials', NaN, ...
    'exported_trials', NaN, 'trial_errors', NaN, 'status', '', 'cache', '', 'error', '');
loaded = load(source, 'ex');
ex = loaded.ex;
row.raw_trials = numel(ex.Trials);
selected = arrayfun(@(T)localTargetCount(T, nTargets), ex.Trials);
row.single_target_trials = sum(arrayfun(@(T)localTargetCount(T, 1), ex.Trials));
row.selected_target_trials = sum(selected);
if ~any(selected)
    row.exported_trials = 0; row.trial_errors = 0;
    row.status = ['no_' label '_trials'];
    return;
end
cacheDir = fileparts(cache);
if ~isfolder(cacheDir), mkdir(cacheDir); end
row.cache = cache;
% This intentionally retains the July helper's signature format, allowing
% validated native caches already produced there to be reused exactly.
signature = struct('source', source, 'source_bytes', sourceInfo.bytes, ...
    'source_datenum', sourceInfo.datenum, 'exporter_datenum', exporterInfo.datenum, ...
    'selection', [label '_only'], 'format', 1);
reuse = false;
if isfile(cache)
    prior = load(cache, 'manifest');
    try, reuse = isequaln(jsondecode(prior.manifest), signature); catch, end
end
if reuse
    out = load(cache, 'trials', 'failures');
    row.status = 'reused';
else
    % Empty irrelevant trajectories only in this local copy. The low-level
    % exporter preserves original trial numbers and original native clocks.
    for t = reshape(find(~selected), 1, [])
        ex.Trials(t).targetPositions = [];
    end
    pending = [tempname(cacheDir) '.mat'];
    cleanup = onCleanup(@()localDeletePending(pending));
    opts = struct('includePreTrials', true, 'eyeSelection', 'mean', ...
        'manifest', jsonencode(signature));
    out = exportCoPsSystemId(ex, pending, opts);
    [ok, message] = movefile(pending, cache, 'f');
    if ~ok, error('systemId:MoveCache', '%s', message); end
    clear cleanup;
    row.status = 'exported';
end
row.exported_trials = numel(out.trials);
row.trial_errors = numel(out.failures);
end

function tf = localTargetCount(T, nTargets)
tf = isfield(T, 'target_num') && isnumeric(T.target_num) && ...
    isscalar(T.target_num) && isfinite(T.target_num) && double(T.target_num) == nTargets;
end

function localDeletePending(path)
if isfile(path), delete(path); end
end
