function summary = exportSystemIdJulyLychee(dataRoot, outputRoot, nTargets)
% Export July 2026 Lychee trials for systemId analysis (one target by default).
% Run in an already working MATLAB when external batch startup fails.
% Original MAT files are only read. Trial numbers and native gaze clocks are
% preserved; no interpolation/filtering is performed. Non-selected
% trials are skipped using an in-memory copy, never by modifying raw files.

if nargin < 1 || isempty(dataRoot)
    dataRoot = getenv('COPS_DATA_ROOT');
    if isempty(dataRoot), dataRoot = 'V:\lsr-nienborg\data\CoPs'; end
end
if nargin < 3 || isempty(nTargets), nTargets = 1; end
validateattributes(nTargets, {'numeric'}, {'scalar', 'integer', '>=', 1, '<=', 2});
if nTargets == 1
    selectionLabel = 'single_target';
    defaultFolder = 'lychee_2026_07_single_target';
else
    selectionLabel = 'two_target';
    defaultFolder = 'lychee_2026_07_two_target_sm3';
end
if nargin < 2 || isempty(outputRoot)
    outputRoot = fullfile(getenv('USERPROFILE'), ...
        'OneDrive - National Institutes of Health', 'cops_project', 'output', ...
        'exp1', 'systemId', defaultFolder);
end
notebookDir = fileparts(mfilename('fullpath'));
analysisRoot = fileparts(fileparts(notebookDir));
addpath(fileparts(analysisRoot), analysisRoot, ...
    fullfile(analysisRoot, 'helpers'), notebookDir);
if ~isfolder(outputRoot), mkdir(outputRoot); end
days = dir(fullfile(dataRoot, 'lychee', '2026.07.*'));
days = days([days.isdir]);
[~, order] = sort({days.name}); days = days(order);
exporterInfo = dir(fullfile(notebookDir, 'exportCoPsSystemId.m'));
rows = cell(0, 1);
for d = 1:numel(days)
    folder = fullfile(days(d).folder, days(d).name, 'experimental');
    if ~isfolder(folder), continue; end
    files = dir(fullfile(folder, '*.mat'));
    names = {files.name};
    keep = ~startsWith(names, 'dailyLog') & ~contains(names, 'EyeCal') & ...
        ~contains(names, '_modelling_processed') & ~contains(names, 'hmm_predictions');
    files = files(keep);
    % All July source names have two-digit HH.MM creation-time prefixes.
    [~, order] = sort({files.name}); files = files(order);
    for s = 1:numel(files)
        source = fullfile(files(s).folder, files(s).name);
        row = struct('date', days(d).name, 'session', s, 'source', source, ...
            'raw_trials', NaN, 'single_target_trials', NaN, ...
            'selected_n_targets', nTargets, 'selected_target_trials', NaN, ...
            'exported_trials', NaN, 'trial_errors', NaN, ...
            'status', '', 'cache', '', 'error', '');
        try
            loaded = load(source, 'ex');
            ex = loaded.ex;
            row.raw_trials = numel(ex.Trials);
            selected = arrayfun(@(T)localTargetCount(T, nTargets), ex.Trials);
            row.single_target_trials = sum(arrayfun(@(T)localTargetCount(T, 1), ex.Trials));
            row.selected_target_trials = sum(selected);
            if ~any(selected)
                row.exported_trials = 0; row.trial_errors = 0;
                row.status = ['no_' selectionLabel '_trials'];
            else
                cacheDir = fullfile(outputRoot, 'raw_cache', 'lychee', days(d).name);
                if ~isfolder(cacheDir), mkdir(cacheDir); end
                [~, stem] = fileparts(files(s).name);
                cache = fullfile(cacheDir, [stem '_systemid_raw_' selectionLabel '.mat']);
                row.cache = cache;
                signature = struct('source', source, 'source_bytes', files(s).bytes, ...
                    'source_datenum', files(s).datenum, ...
                    'exporter_datenum', exporterInfo.datenum, ...
                    'selection', [selectionLabel '_only'], 'format', 1);
                reuse = false;
                if isfile(cache)
                    prior = load(cache, 'manifest');
                    try, reuse = isequaln(jsondecode(prior.manifest), signature); catch, end
                end
                if reuse
                    out = load(cache, 'trials', 'failures');
                    row.status = 'reused';
                else
                    % Empty only this local copy's irrelevant trajectories.
                    % exportCoPsSystemId retains original trial indexing.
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
        catch exception
            row.status = 'failed'; row.error = exception.message;
        end
        rows{end+1, 1} = row; %#ok<AGROW>
        fprintf('%s session %d: %s, %g/%g %d-target trials exported\n', ...
            row.date, row.session, row.status, row.exported_trials, row.selected_target_trials, nTargets);
        if ~isempty(row.error), fprintf('  %s\n', row.error); end
        clear loaded ex out;
    end
end
if isempty(rows), error('systemId:NoJulySessions', 'No July 2026 Lychee sessions found.'); end
summary = struct2table(vertcat(rows{:}));
writetable(summary, fullfile(outputRoot, 'export_summary.csv'));
save(fullfile(outputRoot, 'export_summary.mat'), 'summary', '-v7');
fprintf('Export manifest: %s\n', fullfile(outputRoot, 'export_summary.csv'));
fprintf('Exported %g %d-target trials; %d failed sessions.\n', ...
    sum(summary.exported_trials, 'omitnan'), nTargets, sum(strcmp(summary.status, 'failed')));
end

function tf = localTargetCount(T, nTargets)
tf = isfield(T, 'target_num') && isnumeric(T.target_num) && ...
    isscalar(T.target_num) && isfinite(T.target_num) && double(T.target_num) == nTargets;
end

function localDeletePending(path)
if isfile(path), delete(path); end
end
