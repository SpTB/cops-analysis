function outputPath = exportCoPsRewardLearningEx(sourcePath, outputPath)
%EXPORTCOPSREWARDLEARNINGEX Make a compact v7 MAT copy for Python loading.
%
% Raw reward-switch recordings may be MATLAB v7.3/HDF5 files several GB in
% size.  scipy.io.loadmat cannot read those files, while a generic HDF5
% decoder would also materialize large raw Eye arrays that the value-learning
% analysis never uses.  This exporter keeps only the fields consumed by
% rewlearn.py and saves them in classic MATLAB v7 format.

arguments
    sourcePath (1,:) char
    outputPath (1,:) char
end

loaded = load(sourcePath, 'ex');
if ~isfield(loaded, 'ex') || ~isfield(loaded.ex, 'Trials')
    error('exportCoPsRewardLearningEx:MissingEx', ...
        'Source file does not contain ex.Trials: %s', sourcePath);
end
source = loaded.ex;

trialFields = { ...
    'ID', 'TrialStart', 'TrialEnd', 'times', 'reward', 'scaledReward', ...
    'targetPositions', 'nsteps', 'flip_info', 'frameStep', 'frameState', ...
    'background_noise_lvl', 'target_visibility', 'target_num', 'runPhase', ...
    'rewardThreshold', 'reward_threshold', 'gaussRewardCenterPx', ...
    'gaussSigmaPx', 'gaussSigmaDeg', 'gauss_scalar', 'rewardRadiusPx', ...
    'mainRewardRadiusPx', 'rewardAccumulated', 'jointBlockIdx', ...
    'jointBlockTrialIdx'};

ex = struct();
ex.Trials = keepFields(source.Trials, trialFields);
ex.setup = keepFields(source.setup, {'screenRect'});
ex.states = keepFields(source.states, {'GO'});
ex.exp = struct('CoPs', struct());
ex.exp.CoPs.graph = keepFields(source.exp.CoPs.graph, ...
    {'texture_dims', 'size_mult'});
ex.exp.CoPs.rew = keepFields(source.exp.CoPs.rew, {'duration'});
ex.exp.CoPs.ctl = keepFields(source.exp.CoPs.ctl, ...
    {'reward_type', 'independent_accumulation'});

outputFolder = fileparts(outputPath);
if ~isempty(outputFolder) && ~isfolder(outputFolder)
    mkdir(outputFolder);
end
save(outputPath, 'ex', '-v7');
fprintf('Saved compact reward-learning ex: %s\n', outputPath);
end


function output = keepFields(input, requested)
present = intersect(requested, fieldnames(input), 'stable');
if isempty(present)
    output = struct();
else
    output = rmfield(input, setdiff(fieldnames(input), present));
end
end
