function [ids, audit] = select_human_sm3_trials(ex)
%SELECT_HUMAN_SM3_TRIALS Explicit eligibility for the two-target human model.
% All source trials retain their original array indices. Incomplete attempts
% and one-target trials remain available to QC, never relabeled as tracking.
assert(isfield(ex, 'Trials') && isstruct(ex.Trials), 'Expected ex.Trials.');
n = numel(ex.Trials);
trialIndex = (1:n)'; runPhase = strings(n, 1);
completed = false(n, 1); scored = completed; targetNum = nan(n, 1);
reason = strings(n, 1);
for i = 1:n
    T = ex.Trials(i);
    if isfield(T, 'runPhase'), runPhase(i) = string(T.runPhase); end
    if isfield(T, 'trialCompleted'), completed(i) = logical(T.trialCompleted); end
    if isfield(T, 'trialScored'), scored(i) = logical(T.trialScored); end
    if isfield(T, 'target_num'), targetNum(i) = double(T.target_num); end
    if runPhase(i) ~= "main"
        reason(i) = "not main phase";
    elseif ~completed(i) || ~scored(i)
        reason(i) = "incomplete or unscored main attempt";
    elseif targetNum(i) ~= 2
        reason(i) = "not a two-target trial";
    elseif isfield(T, 'Eye') && isfield(T.Eye, 'source') && strcmp(T.Eye.source, 'eyelink') && ...
            (~isfield(T.Eye, 'n') || T.Eye.n < 2 || ~isfield(T.Eye, 'v') || isempty(T.Eye.v) || ...
             ~isfield(T.Eye, 't') || numel(T.Eye.t) < 2)
        reason(i) = "no native gaze samples";
    end
end
selectedForSm3 = reason == "";
ids = find(selectedForSm3)';
audit = table(trialIndex, runPhase, completed, scored, targetNum, ...
    selectedForSm3, reason, 'VariableNames', {'trialIndex','runPhase', ...
    'completed','scored','targetNum','selectedForSm3','exclusionReason'});
end
