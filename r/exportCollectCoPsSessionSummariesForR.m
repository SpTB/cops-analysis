function exportCollectCoPsSessionSummariesForR(matPath, outDir)
% Export collectCoPsSessionSummaries outputs to CSV files that R can read.

if nargin < 2
    error('exportCollectCoPsSessionSummariesForR:InvalidInput', ...
        'Usage: exportCollectCoPsSessionSummariesForR(matPath, outDir)');
end

s = load(matPath);
if ~isfield(s, 'out')
    error('exportCollectCoPsSessionSummariesForR:MissingOut', ...
        'MAT file does not contain variable ''out''.');
end

out = s.out;
if ~isfolder(outDir)
    mkdir(outDir);
end

trialAgg = stackSummaryTables(out.trialAggregate);
poolSum = stackSummaryTables(out.pooledSummary);

writetable(trialAgg, fullfile(outDir, 'trialAgg.csv'));
writetable(poolSum, fullfile(outDir, 'poolSum.csv'));
end


function stacked = stackSummaryTables(summaryStruct)
statNames = {'mean', 'sd', 'se'};
pieces = cell(0, 1);
for i = 1:numel(statNames)
    statName = statNames{i};
    if ~isfield(summaryStruct, statName)
        continue
    end
    T = summaryStruct.(statName);
    if ~istable(T) || isempty(T)
        continue
    end
    T.stat = repmat(string(statName), height(T), 1);
    pieces{end+1, 1} = movevars(T, 'stat', 'After', width(T)); %#ok<AGROW>
end

if isempty(pieces)
    stacked = table('Size', [0 1], ...
        'VariableTypes', {'string'}, ...
        'VariableNames', {'stat'});
    return
end

stacked = vertcat(pieces{:});
stacked.stat = categorical(stacked.stat, statNames, 'Ordinal', false);
end
