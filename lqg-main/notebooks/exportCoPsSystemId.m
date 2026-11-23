function out = exportCoPsSystemId(exOrPath, outputPath, opts)
% Raw, gap-preserving export for systemId.ipynb. No gaze filtering or filling.
% Uses standard calibrated eye reconstruction and target-step clock helpers.
% Coordinates: centered screen degrees, y positive downward. All times are
% relative to TrialStart. bounds = [xmin xmax ymin ymax] of stimulus texture.
% A missing gaze observation stays NaN; valid gaze outside the texture but
% within the screen is retained. No tracking/chunk selection is performed.

if nargin < 3, opts = struct(); end
if nargin < 2, outputPath = ''; end
opts = localDefault(opts, 'includePreTrials', true);
opts = localDefault(opts, 'eyeSelection', 'mean');
opts = localDefault(opts, 'trialFrom', NaN);
opts = localDefault(opts, 'trialTo', NaN);
opts = localDefault(opts, 'manifest', '');
if isstruct(exOrPath)
    ex = exOrPath;
    sourcePath = '';
else
    sourcePath = char(exOrPath);
    loaded = load(sourcePath, 'ex'); % MATLAB supports original v7.3 files.
    if ~isfield(loaded, 'ex'), error('systemId:MissingEx', 'No ex variable.'); end
    ex = loaded.ex;
end
if ~isfield(ex, 'Trials') || isempty(ex.Trials)
    error('systemId:MissingTrials', 'No ex.Trials.');
end
required = {'reconstructEyePx','mapTargetsByStep','computeStepIndices','px2deg', ...
    'inferFs','safeDeltaField','getfieldOrNaN','resolveCoPsWaitSecs'};
for k = 1:numel(required)
    if exist(required{k}, 'file') ~= 2
        error('systemId:MissingHelper', ...
            'Add the cops-analysis root and its helpers directory to MATLAB path: %s', required{k});
    end
end
screen = double(ex.setup.screenRect(:)');
origin = [mean(screen([1 3])), mean(screen([2 4]))];
dpp = double(px2deg(1, ex.setup));
if ~isfinite(dpp) || dpp <= 0
    error('systemId:BadGeometry', 'Cannot resolve visual-degrees calibration.');
end
boundsPx = localTextureBounds(ex);
rows = cell(0, 1);
failures = struct('trial', {}, 'error', {});
for j = 1:numel(ex.Trials)
    if isfinite(opts.trialFrom) && j < opts.trialFrom, continue; end
    if isfinite(opts.trialTo) && j > opts.trialTo, continue; end
    T = ex.Trials(j);
    if ~localTaskTrial(T, opts.includePreTrials), continue; end
    if ~isfield(T, 'targetPositions') || isempty(T.targetPositions), continue; end
    try
        startAbs = localScalar(T, 'TrialStart', NaN);
        stopAbs = localScalar(T, 'TrialEnd', NaN);
        if ~isfield(T, 'times') || ~isfield(T.times, 'stimOn')
            error('systemId:NoGoClock', 'Missing times.stimOn; refusing to infer GO interval.');
        end
        goAbs = localScalar(T.times, 'stimOn', NaN);
        if ~all(isfinite([startAbs stopAbs goAbs])) || stopAbs <= goAbs
            error('systemId:NoGoClock', 'Invalid trial/GO timestamps.');
        end
        [x, y, time, tAbs, valid, eyeInfo] = reconstructEyePx(ex, T, true, opts);
        keep = isfinite(time) & isfinite(tAbs) & tAbs >= goAbs & tAbs <= stopAbs;
        x = double(x(keep)); y = double(y(keep));
        time = double(time(keep)); valid = valid(keep);
        if numel(time) < 3, error('systemId:NoEyeData', 'No usable GO eye samples.'); end
        [time, order] = sort(time(:)); x = x(order); y = y(order); valid = valid(order);
        [time, uniqueIdx] = unique(time, 'last');
        x = x(uniqueIdx); y = y(uniqueIdx); valid = valid(uniqueIdx);
        % Bound only by screen: leaving stimulus is a real behavioral outcome.
        valid = valid & isfinite(x) & isfinite(y) & x >= screen(1) & x <= screen(3) ...
            & y >= screen(2) & y <= screen(4);
        gaze = ([x y] - origin) .* dpp;
        gaze(~valid, :) = NaN;
        [stepTime, tx, ty, ux, uy, timingSource] = localTargetEvents(ex, T, time);
        nTargets = localScalar(T, 'target_num', ...
            1 + any(isfinite(ux) & isfinite(uy)));
        if nTargets == 1
            ux(:) = NaN; uy(:) = NaN;
        elseif nTargets ~= 2
            error('systemId:TargetCount', 'Only one/two-target trials are supported.');
        end
        % Determine identity at the saved first sample, not each crossing.
        [first1, first2] = localSavedTargets(T, 1);
        swap = nTargets == 2 && all(isfinite([first1 first2])) && ...
            (first1(1) > first2(1) || ...
             (first1(1) == first2(1) && first1(2) > first2(2)));
        if swap
            temp = tx; tx = ux; ux = temp;
            temp = ty; ty = uy; uy = temp;
        end
        targets = NaN(numel(stepTime), 2, 2);
        targets(:,1,1) = (tx-origin(1)).*dpp;
        targets(:,1,2) = (ty-origin(2)).*dpp;
        targets(:,2,1) = (ux-origin(1)).*dpp;
        targets(:,2,2) = (uy-origin(2)).*dpp;
        centerPx = localRewardCenter(ex, T, boundsPx);
        rewardSigma = localScalar(T, 'gaussSigmaDeg', NaN);
        if ~isfinite(rewardSigma)
            rewardSigma = localScalar(T, 'gaussSigmaPx', NaN).*dpp;
        end
        if ~isfinite(rewardSigma) && isfield(ex.exp.CoPs, 'rew')
            R = ex.exp.CoPs.rew;
            rewardSigma = localScalar(R, 'gauss_sigmaDeg', NaN);
            if ~isfinite(rewardSigma)
                rewardSigma = localScalar(R, 'gauss_sigma', NaN).*dpp;
            end
        end
        visibility = localScalar(T, 'target_visibility', NaN);
        if ~isfinite(visibility), visibility = localScalar(T, 'coherence', NaN); end
        [rewardTimes, rewardClock] = localRewardTimes(T, startAbs, stopAbs);
        row = struct('trial', j, 'time', time(:), 'gaze', gaze, 'valid', valid(:), ...
            'step_time', stepTime(:), 'targets', targets, 'n_targets', nTargets, ...
            'reward_center', (centerPx-origin).*dpp, 'reward_sigma', rewardSigma, ...
            'reward_times', rewardTimes(:), 'reward_clock', rewardClock, ...
            'coherence', visibility, 'motion_coherence', localScalar(T, 'coherence', NaN), ...
            'bg', localScalar(T, 'background_noise_lvl', NaN), ...
            'bounds', (boundsPx-[origin(1) origin(1) origin(2) origin(2)]).*dpp, ...
            'timing_source', timingSource, 'eye_timing_source', eyeInfo.timing.modeUsed, ...
            'target_order_swapped', swap, 'joint_block', localScalar(T, 'jointBlockIdx', NaN), ...
            'go_start', goAbs-startAbs, 'go_end', stopAbs-startAbs);
        rows{end+1,1} = row; %#ok<AGROW>
    catch exception
        failures(end+1) = struct('trial', j, 'error', exception.message); %#ok<AGROW>
    end
end
out = struct('format', 'CoPsSystemIdRaw', 'formatVersion', 1, ...
    'trials', {rows}, 'failures', failures, 'source_path', sourcePath, ...
    'manifest', opts.manifest, 'units', 'centered_display_degrees_y_down', ...
    'interpolation', 'none', 'gaze_filter', 'none');
if ~isempty(outputPath), save(outputPath, '-struct', 'out', '-v7'); end
fprintf('System-ID raw export: %d trials; %d trial errors.\n', numel(rows), numel(failures));
end


function [times, x1, y1, x2, y2, source] = localTargetEvents(ex, T, eyeTime)
% Frame onsets are exact when recorded; older trials have sample-quantized
% helper-reconstructed target timing, explicitly labeled for latency audits.
query = eyeTime(:);
source = 'reconstructed_clock_eye_sample_quantized';
useFrames = isfield(T, 'frameStep') && ~isempty(T.frameStep) && ...
    isfield(T, 'flip_info') && ~isempty(T.flip_info);
settings = {T};
if isfield(ex.exp.CoPs, 'analysis'), settings = {ex.exp.CoPs.analysis, T}; end
for s = 1:numel(settings)
    A = settings{s};
    names = {'useFrameStepTiming','useActualStepTiming','useFlipStepTiming'};
    for k = 1:numel(names)
        if isfield(A, names{k}) && ~isempty(A.(names{k}))
            useFrames = useFrames && logical(A.(names{k})(1));
            break
        end
    end
    modes = {'targetStepTimingMode','stepTimingMode','frameStepTimingMode'};
    for k = 1:numel(modes)
        if isfield(A, modes{k}) && ~isempty(A.(modes{k}))
            mode = lower(char(string(A.(modes{k}))));
            if ismember(mode, {'ideal','nominal','analytic','estimated','analog','matlab','legacy','old'})
                useFrames = false;
            end
            break
        end
    end
end
if useFrames
    n = min(numel(T.frameStep), size(T.flip_info, 1));
    frameTime = double(T.flip_info(1:n, 1)) - double(T.TrialStart);
    frameStep = double(T.frameStep(1:n));
    offset = 0;
    if isfield(ex.exp.CoPs, 'analysis')
        A = ex.exp.CoPs.analysis;
        offset = localFirstScalar(A, {'frameStepOffsetSec','frameStepTimingOffsetSec', ...
            'actualStepOffsetSec','flipStepOffsetSec'}, offset);
    end
    offset = localFirstScalar(T, {'frameStepOffsetSec','frameStepTimingOffsetSec', ...
        'actualStepOffsetSec','flipStepOffsetSec'}, offset);
    frameTime = frameTime + offset;
    good = isfinite(frameTime) & isfinite(frameStep(:)) & frameStep(:) >= 1;
    frameTime = frameTime(good);
    frameTime = frameTime(frameTime >= eyeTime(1) & frameTime <= eyeTime(end));
    if ~isempty(frameTime)
        query = unique([eyeTime(1); frameTime(:)]);
        source = 'frameStep_flip_info';
    end
end
[x1, y1, x2, y2, step] = mapTargetsByStep(ex, T, query);
changed = [true; diff(step(:)) ~= 0];
times = query(changed); x1 = x1(changed); y1 = y1(changed);
x2 = x2(changed); y2 = y2(changed);
end


function bounds = localTextureBounds(ex)
screen = double(ex.setup.screenRect);
G = ex.exp.CoPs.graph;
if ~isfield(G, 'texture_dims') || ~isfield(G, 'size_mult')
    error('systemId:MissingTextureGeometry', 'Missing graph texture_dims or size_mult.');
end
dims = double(G.texture_dims(:));
if numel(dims) == 1, dims(2) = dims(1); end
width = dims(2).*double(G.size_mult(1)); height = dims(1).*double(G.size_mult(1));
center = [mean(screen([1 3])), mean(screen([2 4]))];
bounds = [center(1)-width/2 center(1)+width/2 center(2)-height/2 center(2)+height/2];
end


function center = localRewardCenter(ex, T, bounds)
% Trial-specific raw map-local coordinates have precedence. Never silently
% replace missing trial metadata by a session-final center in switched data.
center = [NaN NaN];
if isfield(T, 'gaussRewardCenterPx') && numel(T.gaussRewardCenterPx) >= 2
    center = double(T.gaussRewardCenterPx(1:2));
    center = center(:)' + [bounds(1) bounds(3)];
elseif isfield(T, 'gaussRewardCenterNorm') && numel(T.gaussRewardCenterNorm) >= 2
    dims = [bounds(2)-bounds(1) bounds(4)-bounds(3)];
    normalized = double(T.gaussRewardCenterNorm(1:2));
    center = [bounds(1) bounds(3)] + round(normalized(:)'.*(dims-1)) + 1;
end
end


function [times, clock] = localRewardTimes(T, startAbs, stopAbs)
times = zeros(0,1); clock = 'none';
if ~isfield(T, 'times') || ~isfield(T.times, 'reward'), return; end
raw = double(T.times.reward(:)); raw = raw(isfinite(raw));
if isempty(raw), return; end
duration = stopAbs-startAbs;
scoreAbs = mean(raw >= startAbs-1 & raw <= stopAbs+1);
scoreRel = mean(raw >= -1 & raw <= duration+1);
if scoreAbs >= scoreRel && scoreAbs >= 0.5
    times = raw-startAbs; clock = 'absolute_ptb';
elseif scoreRel > scoreAbs && scoreRel >= 0.5
    times = raw; clock = 'trial_relative';
else
    error('systemId:RewardClock', 'Cannot resolve release timestamp clock.');
end
times = unique(times(times >= 0 & times <= duration));
end


function [first, second] = localSavedTargets(T, index)
first = [NaN NaN]; second = [NaN NaN];
P = T.targetPositions(index);
if isfield(P, 'targ1') && isfield(P.targ1, 'pos_abs') && numel(P.targ1.pos_abs) >= 2
    first = double(P.targ1.pos_abs(1:2)); first = first(:)';
end
if isfield(P, 'targ2') && isfield(P.targ2, 'pos_abs') && numel(P.targ2.pos_abs) >= 2
    second = double(P.targ2.pos_abs(1:2)); second = second(:)';
end
end


function tf = localTaskTrial(T, includePre)
tf = true;
if isfield(T, 'isFixationTrial') && logical(T.isFixationTrial), tf = false; end
if isfield(T, 'isTutorialTrial') && logical(T.isTutorialTrial), tf = false; end
if isfield(T, 'runPhase') && ~isempty(T.runPhase)
    phase = lower(char(string(T.runPhase)));
    tf = tf && (strcmp(phase, 'main') || (includePre && strcmp(phase, 'pre')));
end
end


function S = localDefault(S, name, value)
if ~isfield(S, name), S.(name) = value; end
end


function value = localScalar(S, name, fallback)
value = fallback;
if isstruct(S) && isfield(S, name) && isnumeric(S.(name)) && ~isempty(S.(name))
    value = double(S.(name)(1));
end
end


function value = localFirstScalar(S, names, fallback)
value = fallback;
for k = 1:numel(names)
    candidate = localScalar(S, names{k}, NaN);
    if isfinite(candidate), value = candidate; return; end
end
end
