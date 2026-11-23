function summary = exportSystemIdSm3Sessions(manifestPath, summaryPath)
% Export only raw sessions listed in an SM3-matched job manifest.
% Required CSV columns: date, session (original one-based block number),
% source (original raw MAT), cache (separate output MAT). n_targets defaults
% to two if omitted. This does not fit an SM3 model or modify original data.
manifestPath = char(manifestPath);
if nargin < 2 || isempty(summaryPath)
    [folder, stem] = fileparts(manifestPath);
    summaryPath = fullfile(folder, [stem '_export_summary.csv']);
end
% Do not infer whether the first row is a header: all payload columns in the
% generated CSV are quoted, and MATLAB otherwise sometimes imports the header
% as a data record with Var1/Var2/... names.
jobs = readtable(manifestPath, 'FileType', 'text', 'Delimiter', ',', ...
    'ReadVariableNames', true, 'NumHeaderLines', 0, ...
    'TextType', 'string', 'VariableNamingRule', 'preserve');
names = strtrim(erase(string(jobs.Properties.VariableNames), char(65279)));
jobs.Properties.VariableNames = cellstr(names);
required = {'date', 'session', 'source', 'cache'};
if ~all(ismember(required, jobs.Properties.VariableNames))
    error('systemId:ExportManifest', ...
        'Manifest must contain date, session, source and cache columns. Imported names: %s', ...
        strjoin(jobs.Properties.VariableNames, ', '));
end
if isempty(jobs), error('systemId:ExportManifest', 'No export jobs supplied'); end
if ~isnumeric(jobs.session), jobs.session = str2double(string(jobs.session)); end
if ~ismember('n_targets', jobs.Properties.VariableNames)
    jobs.n_targets = repmat(2, height(jobs), 1);
end
if ~isnumeric(jobs.n_targets), jobs.n_targets = str2double(string(jobs.n_targets)); end
if any(~isfinite(jobs.session) | jobs.session < 1 | jobs.session ~= round(jobs.session))
    error('systemId:ExportManifest', 'Session identifiers must be one-based positive integers');
end
rows = cell(height(jobs), 1);
for index = 1:height(jobs)
    row = struct('date', char(jobs.date(index)), 'session', double(jobs.session(index)), ...
        'source', char(jobs.source(index)), 'raw_trials', NaN, 'single_target_trials', NaN, ...
        'selected_n_targets', double(jobs.n_targets(index)), 'selected_target_trials', NaN, ...
        'exported_trials', NaN, 'trial_errors', NaN, 'status', 'failed', ...
        'cache', char(jobs.cache(index)), 'error', '');
    try
        exported = exportSystemIdSelectedSession(row.source, row.cache, row.selected_n_targets);
        fields = fieldnames(exported);
        for j = 1:numel(fields), row.(fields{j}) = exported.(fields{j}); end
    catch exception
        row.error = exception.message;
    end
    rows{index} = row;
    fprintf('Native SM3-matched exports: %d/%d; %s session %d: %s (%g trials)\n', ...
        index, height(jobs), row.date, row.session, row.status, row.exported_trials);
    if ~isempty(row.error), fprintf('  %s\n', row.error); end
    % Save after each source so long exports can be resumed after MATLAB exits.
    summary = struct2table(vertcat(rows{1:index}), 'AsArray', true);
    writetable(summary, summaryPath);
end
fprintf('Native export summary ready: %s\n', summaryPath);
end
