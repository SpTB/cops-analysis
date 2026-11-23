function out = plotTraj(ex, trialNo, axisName, opts)
% plotTraj  Plot gaze and target trajectories for one or more trials.
%
%   plotTraj(ex, 10)
%   plotTraj(ex, 10, 'x')
%   plotTraj(ex, 10, 'y')
%   plotTraj(ex, 10, 'x_only')
%   plotTraj(ex, 10, 'y_only')
%   plotTraj(ex, 10, '2d_only')
%   plotTraj(ex, 10, 'xy_only')
%   plotTraj(ex, 10, 'xy')
%   plotTraj(ex, 10, 'all')
%   plotTraj(ex, [71 72], 'xy_only', struct('rewVar', true))
%
% Inputs
%   ex       : experiment struct containing ex.Trials
%   trialNo  : trial number(s) in ex.Trials; multiple trials form columns
%   axisName : 'x', 'y', 'x_only', 'y_only', '2d_only', 'xy_only', 'xy', or 'all' (default).
%   opts     : optional struct with fields:
%       .onlyGoState   (default true)
%       .useEyeTime    (default false)
%       .showRew       (default false) mark the gaze locations at recorded
%                      reward-release times with green points in 2-D
%       .rewMarker     (default 'circle') reward-release marker in 2-D:
%                      'circle' or 'x'
%       .rewAlpha      (default 0.4) reward-release marker opacity in 2-D,
%                      from 0 (transparent) to 1 (opaque)
%       .rewSize       (default 20) reward-release marker area in 2-D,
%                      in points squared
%       .rewLoc        (default '') reward-location overlay: horizontal
%                      line in 1-D and green + with dashed 1-SD Gaussian
%                      circle in 2-D; line style may be '', 'dashed',
%                      'dotted', or 'solid'
%       .rewReleases   (default '') reward-release lines on time-series
%                      panels: '', 'dashed', 'dotted', or 'solid'
%       .rewVar        (default false) add reward-point accumulation and
%                      threshold beneath layouts containing time-series panels
%       .lowpassHz     (default 5) zero-phase low-pass cutoff for gaze
%       .interpBlinkSec (default 0.15) linearly interpolate short missing
%                       gaze gaps after masking samples outside the texture
%       .newFigure     (default true)
%       .gazeColor     (default [194 181 155]/255, hex #c2b59b)
%       .target1Color  (default [0 0.45 0.74])
%       .target2Color  (default [0.85 0.33 0.10])
%       .lineWidth     (default 1.25)
%       .ccg           (default true) add velocity cross-correlograms
%                       below x and y panels
%       .ccgWindowSec  (default [-0.05 5]) lag window for CCG display
%       .truncateTrialFromStep (default 0) if >0, keep only samples from
%                      steps >= this value before plotting / CCG
%
% Output
%   A struct array with one entry per requested trial:
%   out.trialTable : sample-level table used for plotting
%   out.trialNo    : plotted trial number
%   out.axisName   : plotted mode
%   out.rewardVariable : reward accumulation trace and threshold
%   out.rewardReleasePositions : gaze coordinates at reward releases
%   out.timeLimits : displayed time range, cropped at last target movement
%
% Time-series panels stop at the last displayed target-position change.
% Matching rows share y limits and labels; time axes align within each trial.

if nargin < 2 || isempty(trialNo)
    error('plotTraj:MissingTrialNo', 'trialNo is required.');
end
if nargin < 3 || isempty(axisName)
    axisName = 'all';
end
if isstruct(axisName)
    opts = axisName;
    axisName = 'all';
elseif nargin < 4 || isempty(opts)
    opts = struct();
end

axisName = validatestring(char(string(axisName)), {'x', 'y', 'x_only', 'y_only', '2d_only', 'xy_only', 'xy', 'all'});

defaults = struct( ...
    'onlyGoState', true, ...
    'useEyeTime', true, ...
    'showRew', false, ...
    'rewMarker', 'circle', ...
    'rewAlpha', 0.4, ...
    'rewSize', 20, ...
    'rewLoc', '', ...
    'rewReleases', '', ...
    'rewVar', false, ...
    'lowpassHz', 5, ...
    'interpBlinkSec', 0.15, ...
    'newFigure', true, ...
    'gazeColor', [194 181 155]/255, ...
    'target1Color', [0 0.45 0.74], ...
    'target2Color', [0.85 0.33 0.10], ...
    'lineWidth', 1.25, ...
    'ccg', true, ...
    'ccgWindowSec', [-0.05 5], ...
    'truncateTrialFromStep', 0);
defaultFields = fieldnames(defaults);
for i = 1:numel(defaultFields)
    field = defaultFields{i};
    if ~isfield(opts, field)
        opts.(field) = defaults.(field);
    end
end
rewardReleaseLineStyle = localRewardReleaseLineStyle(opts.rewReleases);
[rewardPointMarker, rewardPointFilled] = localRewardPointMarker(opts.rewMarker);
if ~(isnumeric(opts.rewAlpha) && isreal(opts.rewAlpha) && isscalar(opts.rewAlpha) && ...
        isfinite(opts.rewAlpha) && opts.rewAlpha >= 0 && opts.rewAlpha <= 1)
    error('plotTraj:BadRewAlpha', ...
        'opts.rewAlpha must be a finite numeric scalar from 0 to 1.');
end
if ~(isnumeric(opts.rewSize) && isreal(opts.rewSize) && isscalar(opts.rewSize) && ...
        isfinite(opts.rewSize) && opts.rewSize > 0)
    error('plotTraj:BadRewSize', ...
        'opts.rewSize must be a finite positive numeric scalar.');
end
[rewardLocationLineStyle, showRewardRegion2D] = ...
    localRewardLocationLineStyle(opts.rewLoc);
validLogical = islogical(opts.rewVar) && isscalar(opts.rewVar);
validNumericFlag = isnumeric(opts.rewVar) && isscalar(opts.rewVar) && ...
    isfinite(double(opts.rewVar)) && ismember(double(opts.rewVar), [0 1]);
if ~(validLogical || validNumericFlag)
    error('plotTraj:BadRewVar', 'opts.rewVar must be a logical scalar.');
end
opts.rewVar = logical(opts.rewVar);

if ~isfield(ex, 'Trials') || isempty(ex.Trials)
    error('plotTraj:NoTrials', 'Input ex has no trials in ex.Trials.');
end

if ~(isnumeric(trialNo) && isreal(trialNo) && isvector(trialNo))
    error('plotTraj:BadTrialNo', 'trialNo must contain valid integer indices into ex.Trials.');
end
trialNo = double(trialNo(:)');
if any(~isfinite(trialNo) | trialNo < 1 | trialNo > numel(ex.Trials) | trialNo ~= round(trialNo))
    error('plotTraj:BadTrialNo', 'trialNo must contain valid integer indices into ex.Trials.');
end

trialData = cell(1, numel(trialNo));
trialOutput = cell(1, numel(trialNo));
for k = 1:numel(trialNo)
    [trialOutput{k}, trialData{k}] = localPrepareTrial(ex, trialNo(k), axisName, opts);
end
localPlotTrials(trialData, trialNo, axisName, opts, ...
    rewardReleaseLineStyle, rewardLocationLineStyle, showRewardRegion2D, ...
    rewardPointMarker, rewardPointFilled);
out = [trialOutput{:}];
end


function [out, data] = localPrepareTrial(ex, trialNo, axisName, opts)
T = ex.Trials(trialNo);
rewardReleaseTimesRel = localRewardReleaseTimesRel(T);
[xPx, yPx, tRel, tAbs, valid] = reconstructEyePx(ex, T, opts.useEyeTime, opts);
[targetX, targetY, target2X, target2Y, stepIdx] = mapTargetsByStep(ex, T, tRel);
rewardVariable = localRewardVariable(ex, T, tRel, tAbs, rewardReleaseTimesRel);

goMask = true(size(tRel));
if opts.onlyGoState && isfield(T, 'times') && isfield(T.times, 'stimOn') && isfield(T, 'TrialEnd')
    goMask = tAbs >= T.times.stimOn & tAbs <= T.TrialEnd;
end

xPx = xPx(goMask);
yPx = yPx(goMask);
tRel = tRel(goMask);
tAbs = tAbs(goMask);
valid = valid(goMask);
targetX = targetX(goMask);
targetY = targetY(goMask);
target2X = target2X(goMask);
target2Y = target2Y(goMask);
stepIdx = stepIdx(goMask);

truncateFromStep = double(localFirstScalar(opts.truncateTrialFromStep));
if isfinite(truncateFromStep) && truncateFromStep > 0
    keepMask = isfinite(stepIdx) & stepIdx >= truncateFromStep;
    xPx = xPx(keepMask);
    yPx = yPx(keepMask);
    tRel = tRel(keepMask);
    tAbs = tAbs(keepMask);
    valid = valid(keepMask);
    targetX = targetX(keepMask);
    targetY = targetY(keepMask);
    target2X = target2X(keepMask);
    target2Y = target2Y(keepMask);
    stepIdx = stepIdx(keepMask);
end

[texBounds, textureMask] = localTextureBounds(ex.setup.screenRect, ex.exp.CoPs.graph);
insideTexture = xPx >= texBounds.xMin & xPx <= texBounds.xMax & ...
    yPx >= texBounds.yMin & yPx <= texBounds.yMax;
xPx(~insideTexture) = NaN;
yPx(~insideTexture) = NaN;
valid = valid & insideTexture;

interpBlinkSec = localFirstScalar(opts.interpBlinkSec);
if isfinite(interpBlinkSec) && interpBlinkSec > 0
    dtSec = 1 / inferFs(ex);
    maxGapSamples = max(1, round(interpBlinkSec / dtSec));
    xPx = localInterpShortNaNGaps(xPx, maxGapSamples);
    yPx = localInterpShortNaNGaps(yPx, maxGapSamples);
end

if isfinite(localFirstScalar(opts.lowpassHz)) && localFirstScalar(opts.lowpassHz) > 0
    dtSec = 1 / inferFs(ex);
    xPx = localZeroPhaseLowpassTrace(xPx, valid, dtSec, localFirstScalar(opts.lowpassHz));
    yPx = localZeroPhaseLowpassTrace(yPx, valid, dtSec, localFirstScalar(opts.lowpassHz));
end

plotTable = table(tRel(:), tAbs(:), xPx(:), yPx(:), valid(:), stepIdx(:), ...
    targetX(:), targetY(:), target2X(:), target2Y(:), ...
    'VariableNames', {'tRelSec','tAbsSec','xPx','yPx','valid','step','targetX','targetY','target2X','target2Y'});

[plotData, textureMaskDeg] = localPlotDataInDeg(ex, plotTable, textureMask);
[rewardReleaseXDeg, rewardReleaseYDeg] = ...
    localRewardReleasePositions2D(plotData, rewardReleaseTimesRel);

hasTarget2 = any(isfinite(target2X) & isfinite(target2Y));
if ismember(axisName, {'x_only', 'y_only', '2d_only', 'xy_only'})
    ccgX = localConvertCcgRow([]);
    ccgY = localConvertCcgRow([]);
else
    [ccgX, ccgY] = localComputeVelocityCcg(plotTable, ex, opts);
end

out = struct();
out.trialTable = plotTable;
out.trialNo = trialNo;
out.axisName = axisName;
out.ccg = struct('x', ccgX, 'y', ccgY);
out.rewardVariable = rewardVariable;
out.rewardReleasePositions = struct( ...
    'xDeg', rewardReleaseXDeg, 'yDeg', rewardReleaseYDeg);
data = struct('plot', plotData, 'texture', textureMaskDeg, ...
    'hasTarget2', hasTarget2, 'ccg', out.ccg, ...
    'rewardVariable', rewardVariable, 'rewardTimes', rewardReleaseTimesRel, ...
    'rewardX', rewardReleaseXDeg, 'rewardY', rewardReleaseYDeg, ...
    'rewardPeak', localRewardPeakInDeg(ex, T), ...
    'rewardSigma', localRewardSigmaDeg(ex, T), ...
    'timeLimits', localMovementTimeLimits(plotData));
out.timeLimits = data.timeLimits;
end


function limits = localMovementTimeLimits(data)
% mapTargetsByStep holds the last position until TrialEnd. Stop at the
% final displayed position change, considering both coordinates and targets.
time = double(data.tRelSec(:));
finiteTime = time(isfinite(time));
limits = [0 1];
if isempty(finiteTime)
    return
end
limits = [min(finiteTime), max(finiteTime)];
positions = [data.targetXDeg(:), data.targetYDeg(:), ...
    data.target2XDeg(:), data.target2YDeg(:)];
previous = positions(1:end-1, :);
current = positions(2:end, :);
changed = any(isfinite(previous) & isfinite(current) & ...
    abs(current - previous) > 1e-10, 2);
lastChange = find(changed & isfinite(time(2:end)), 1, 'last');
if ~isempty(lastChange) && time(lastChange + 1) > limits(1)
    limits(2) = time(lastChange + 1);
end
if limits(2) <= limits(1)
    limits = limits + [-0.5 0.5];
end
end


function localPlotTrials(trials, trialNos, mode, opts, releaseStyle, locationStyle, ...
        showRegion, rewardMarker, rewardFilled)
nTrials = numel(trials);
% Each entry is {kind, grid row, column, row span, column span, trial index}.
% Two grid rows per regular panel keep accumulation panels half-height.
panels = cell(0, 6);
if nTrials == 1 && strcmp(mode, 'all')
    nColumns = 3;
    panels = {'x', 1, 1, 2, 1, 1; 'y', 1, 2, 2, 1, 1; ...
        'plane', 1, 3, 2, 1, 1};
    nextRow = 3;
    if opts.ccg
        panels(end+1, :) = {'ccgx', nextRow, 1, 2, 1, 1};
        panels(end+1, :) = {'ccgy', nextRow, 2, 2, 1, 1};
        nextRow = nextRow + 2;
    end
    if opts.rewVar
        panels(end+1, :) = {'reward', nextRow, 1, 1, 3, 1};
        nextRow = nextRow + 1;
    end
    nRows = nextRow - 1;
elseif nTrials == 1 && strcmp(mode, 'xy_only') && ~opts.rewVar
    nColumns = 2;
    nRows = 2;
    panels = {'x', 1, 1, 2, 1, 1; 'y', 1, 2, 2, 1, 1};
else
    nColumns = nTrials;
    switch mode
        case {'x', 'x_only'}
            kinds = {'x'};
        case {'y', 'y_only'}
            kinds = {'y'};
        case {'xy', '2d_only'}
            kinds = {'plane'};
        otherwise
            kinds = {'x', 'y'};
            if strcmp(mode, 'all')
                kinds{end+1} = 'plane';
            end
    end
    if opts.ccg && ismember(mode, {'x', 'y', 'all'})
        if ismember(mode, {'x', 'all'})
            kinds{end+1} = 'ccgx';
        end
        if ismember(mode, {'y', 'all'})
            kinds{end+1} = 'ccgy';
        end
    end
    if opts.rewVar && ~ismember(mode, {'xy', '2d_only'})
        kinds{end+1} = 'reward';
    end
    for col = 1:nTrials
        nextRow = 1;
        for r = 1:numel(kinds)
            height = 2;
            if strcmp(kinds{r}, 'reward')
                height = 1;
            end
            panels(end+1, :) = {kinds{r}, nextRow, col, height, 1, col}; %#ok<AGROW>
            nextRow = nextRow + height;
        end
    end
    nRows = nextRow - 1;
end

if opts.newFigure
    figure;
end
layout = tiledlayout(nRows, nColumns, 'Padding', 'compact', 'TileSpacing', 'compact');
axesList = gobjects(size(panels, 1), 1);
isTime = false(size(axesList));
isTrajectory = false(size(axesList));
for p = 1:size(panels, 1)
    kind = panels{p, 1};
    row = panels{p, 2};
    col = panels{p, 3};
    trialIdx = panels{p, 6};
    data = trials{trialIdx};
    d = data.plot;
    ax = nexttile(layout, (row - 1) * nColumns + col, [panels{p, 4}, panels{p, 5}]);
    axesList(p) = ax;
    switch kind
        case {'x', 'y'}
            if strcmp(kind, 'x')
                gaze = d.xDeg; target1 = d.targetXDeg; target2 = d.target2XDeg;
                coordinate = 1;
                label = 'X Position (deg)';
            else
                gaze = d.yDeg; target1 = d.targetYDeg; target2 = d.target2YDeg;
                coordinate = 2;
                label = 'Y Position (deg)';
            end
            visible = d.tRelSec >= data.timeLimits(1) & d.tRelSec <= data.timeLimits(2);
            localPlotAxis(d.tRelSec(visible), gaze(visible), target1(visible), ...
                target2(visible), data.hasTarget2, label, opts);
            legend(ax, 'off');
            if ~isempty(locationStyle)
                localPlotRewardAxis(data.rewardPeak(coordinate), locationStyle);
            end
            isTime(p) = true;
            isTrajectory(p) = true;
        case 'plane'
            localPlotPlane(d.xDeg, d.yDeg, d.targetXDeg, d.targetYDeg, ...
                d.target2XDeg, d.target2YDeg, data.hasTarget2, data.texture, opts);
            legend(ax, 'off');
            if showRegion
                localPlotRewardRegion2D(data.rewardPeak, data.rewardSigma);
            end
            if opts.showRew
                localPlotRewardPoints2D(data.rewardX, data.rewardY, ...
                    rewardMarker, rewardFilled, opts.rewSize, opts.rewAlpha);
            end
            xlabel(ax, 'X Position (deg)');
            ylabel(ax, 'Y Position (deg)');
            isTrajectory(p) = true;
        case {'ccgx', 'ccgy'}
            if strcmp(kind, 'ccgx')
                ccg = data.ccg.x;
                label = 'X velocity correlation';
            else
                ccg = data.ccg.y;
                label = 'Y velocity correlation';
            end
            localPlotCcg(ccg.lagSec, ccg.xcorr, '');
            ylabel(ax, label);
        case 'reward'
            localPlotRewardVariable(data.rewardVariable, data.timeLimits, ...
                data.rewardTimes, '', opts);
            title(ax, '');
            isTime(p) = true;
    end
    if isTime(p)
        % Filter event lines and accumulation to the visible movement interval.
        localPlotRewardReleases(data.timeLimits, data.rewardTimes, releaseStyle);
        xlim(ax, data.timeLimits);
        xlabel(ax, '');
    end
    if nTrials > 1
        if col > 1
            ylabel(ax, '');
            ax.YTickLabel = [];
        end
        if row == 1
            title(ax, sprintf('Trial %d', trialNos(trialIdx)), 'Interpreter', 'none');
        end
    elseif strcmp(mode, 'all') || (strcmp(mode, 'xy_only') && ~opts.rewVar)
        if ismember(kind, {'x', 'y'})
            title(ax, upper(kind));
            if strcmp(kind, 'x')
                ylabel(ax, 'Position (deg)');
            else
                ylabel(ax, '');
                ax.YTickLabel = [];
            end
        elseif strcmp(kind, 'plane')
            title(ax, 'XY');
        end
    end
end

% Align time axes within a trial, while preserving each trial's final frame.
for k = 1:nTrials
    indices = find(isTime & cell2mat(panels(:, 6)) == k);
    if ~isempty(indices)
        linkaxes(axesList(indices), 'x');
        xlim(axesList(indices(1)), trials{k}.timeLimits);
        for p = indices(:)'
            coversColumn = cell2mat(panels(indices, 3)) <= panels{p, 3} & ...
                cell2mat(panels(indices, 3)) + cell2mat(panels(indices, 5)) > panels{p, 3};
            laterTime = indices(cell2mat(panels(indices, 2)) > panels{p, 2} & ...
                coversColumn);
            if ~isempty(laterTime)
                axesList(p).XTickLabel = [];
            end
        end
    end
end

% Match scales across comparable rows; x limits stay specific to each trial.
kinds = unique(panels(:, 1), 'stable');
for k = 1:numel(kinds)
    indices = find(strcmp(panels(:, 1), kinds{k}));
    if numel(indices) > 1
        localShareYLimits(axesList(indices));
        if ismember(kinds{k}, {'ccgx', 'ccgy'})
            linkaxes(axesList(indices), 'x');
        end
    end
end
if nTrials == 1 && (strcmp(mode, 'all') || (strcmp(mode, 'xy_only') && ~opts.rewVar))
    indices = ismember(panels(:, 1), {'x', 'y'});
    localShareYLimits(axesList(indices));
end

if all(isTime)
    xlabel(layout, 'Trial Time (s)');
else
    for p = find(isTime(:))'
        sameColumn = cell2mat(panels(:, 3)) == panels{p, 3};
        below = cell2mat(panels(:, 2)) > panels{p, 2};
        if panels{p, 3} == 1 && ~any(isTime & sameColumn & below)
            xlabel(axesList(p), 'Trial Time (s)');
        end
    end
end
% Repeated lag and spatial labels are shown once per row of trial columns.
if nTrials > 1
    for p = 1:size(panels, 1)
        if panels{p, 3} > 1 && ~isTime(p)
            xlabel(axesList(p), '');
        end
    end
end

% One legend covers all trajectory panels, including trials with two targets.
indices = find(isTrajectory);
if ~isempty(indices)
    legendIdx = indices(1);
    for p = indices(:)'
        if trials{panels{p, 6}}.hasTarget2
            legendIdx = p;
            break
        end
    end
    if trials{panels{legendIdx, 6}}.hasTarget2
        labels = {'Target 1', 'Target 2', 'Gaze'};
    else
        labels = {'Target 1', 'Gaze'};
    end
    lg = legend(axesList(legendIdx), labels);
    lg.Orientation = 'horizontal';
    lg.Layout.Tile = 'north';
end
if nTrials == 1
    title(layout, sprintf('Trial %d Trajectories', trialNos(1)), 'Interpreter', 'none');
else
    title(layout, 'Trial trajectories', 'Interpreter', 'none');
end
end


function localShareYLimits(axesHandles)
if numel(axesHandles) < 2
    return
end
limits = vertcat(axesHandles.YLim);
limits = [min(limits(:, 1)), max(limits(:, 2))];
ylim(axesHandles(1), limits);
for k = 2:numel(axesHandles)
    ylim(axesHandles(k), limits);
end
% Retain this link independently of the per-trial x-axis links.
yLink = linkprop(axesHandles, 'YLim');
setappdata(axesHandles(1), 'plotTrajYLink', yLink);
end

function [plotData, textureMaskDeg] = localPlotDataInDeg(ex, plotTable, textureMaskPx)
[x0, y0] = localReferenceCenterPx(ex);
plotData = struct();
plotData.tRelSec = plotTable.tRelSec;
plotData.xDeg = px2deg(plotTable.xPx - x0, ex.setup);
plotData.yDeg = px2deg(plotTable.yPx - y0, ex.setup);
plotData.targetXDeg = px2deg(plotTable.targetX - x0, ex.setup);
plotData.targetYDeg = px2deg(plotTable.targetY - y0, ex.setup);
plotData.target2XDeg = px2deg(plotTable.target2X - x0, ex.setup);
plotData.target2YDeg = px2deg(plotTable.target2Y - y0, ex.setup);
textureMaskDeg = struct( ...
    'xMin', px2deg(textureMaskPx.xMin - x0, ex.setup), ...
    'xMax', px2deg(textureMaskPx.xMax - x0, ex.setup), ...
    'yMin', px2deg(textureMaskPx.yMin - y0, ex.setup), ...
    'yMax', px2deg(textureMaskPx.yMax - y0, ex.setup));
end


function [releaseXDeg, releaseYDeg] = localRewardReleasePositions2D(plotData, rewardTimesRel)
releaseXDeg = NaN(0, 1);
releaseYDeg = NaN(0, 1);
if isempty(rewardTimesRel)
    return
end

tSec = double(plotData.tRelSec(:));
xDeg = double(plotData.xDeg(:));
yDeg = double(plotData.yDeg(:));
n = min([numel(tSec), numel(xDeg), numel(yDeg)]);
tSec = tSec(1:n);
xDeg = xDeg(1:n);
yDeg = yDeg(1:n);
valid = isfinite(tSec) & isfinite(xDeg) & isfinite(yDeg);
if ~any(valid)
    return
end

tValid = tSec(valid);
xValid = xDeg(valid);
yValid = yDeg(valid);
rewardTimesRel = double(rewardTimesRel(:));
rewardTimesRel = rewardTimesRel(isfinite(rewardTimesRel) & ...
    rewardTimesRel >= min(tValid) & rewardTimesRel <= max(tValid));
releaseXDeg = NaN(numel(rewardTimesRel), 1);
releaseYDeg = NaN(numel(rewardTimesRel), 1);
for i = 1:numel(rewardTimesRel)
    [~, sampleIdx] = min(abs(tValid - rewardTimesRel(i)));
    releaseXDeg(i) = xValid(sampleIdx);
    releaseYDeg(i) = yValid(sampleIdx);
end
end


function peakDeg = localRewardPeakInDeg(ex, T)
peakDeg = [NaN, NaN];
peakPx = getGaussianCenterPx(ex, T);
if numel(peakPx) < 2 || any(~isfinite(peakPx(1:2)))
    return
end
[x0, y0] = localReferenceCenterPx(ex);
peakDeg = [px2deg(peakPx(1) - x0, ex.setup), px2deg(peakPx(2) - y0, ex.setup)];
end


function [x0, y0] = localReferenceCenterPx(ex)
if isfield(ex, 'fix') && isfield(ex.fix, 'PCtr') && numel(ex.fix.PCtr) >= 2 && all(isfinite(ex.fix.PCtr(1:2)))
    x0 = double(ex.fix.PCtr(1));
    y0 = double(ex.fix.PCtr(2));
    return
end
if isfield(ex, 'setup') && isfield(ex.setup, 'screenRect') && numel(ex.setup.screenRect) >= 4
    rect = double(ex.setup.screenRect);
    x0 = mean(rect([1 3]));
    y0 = mean(rect([2 4]));
    return
end
x0 = 0;
y0 = 0;
end


function localPlotAxis(tSec, gazePos, target1Pos, target2Pos, hasTarget2, yLabelText, opts)
plot(tSec, target1Pos, 'Color', opts.target1Color, 'LineWidth', opts.lineWidth);
hold on
if hasTarget2
    plot(tSec, target2Pos, '-', 'Color', opts.target2Color, 'LineWidth', opts.lineWidth);
end
plot(tSec, gazePos, 'Color', opts.gazeColor, 'LineWidth', opts.lineWidth);
ylabel(yLabelText);
if hasTarget2
    legend({'Target 1', 'Target 2', 'Gaze'}, 'Location', 'best');
else
    legend({'Target', 'Gaze'}, 'Location', 'best');
end
box off
end


function localPlotPlane(gazeX, gazeY, target1X, target1Y, target2X, target2Y, hasTarget2, textureMask, opts)
plot(target1X, target1Y, 'Color', opts.target1Color, 'LineWidth', opts.lineWidth);
hold on
if hasTarget2
    plot(target2X, target2Y, '--', 'Color', opts.target2Color, 'LineWidth', opts.lineWidth);
end
plot(gazeX, gazeY, 'Color', opts.gazeColor, 'LineWidth', opts.lineWidth);
xlim([textureMask.xMin, textureMask.xMax]);
ylim([textureMask.yMin, textureMask.yMax]);
axis square
set(gca, 'YDir', 'reverse');
if hasTarget2
    legend({'Target 1', 'Target 2', 'Gaze'}, 'Location', 'best');
else
    legend({'Target', 'Gaze'}, 'Location', 'best');
end
box off
end


function localPlotRewardRegion2D(peakDeg, sigmaDeg)
if numel(peakDeg) < 2 || any(~isfinite(peakDeg(1:2)))
    return
end
rewardGreen = [0 0.6 0.2];
if isfinite(sigmaDeg) && sigmaDeg > 0
    theta = linspace(0, 2*pi, 241);
    plot(peakDeg(1) + sigmaDeg .* cos(theta), ...
        peakDeg(2) + sigmaDeg .* sin(theta), '--', ...
        'Color', rewardGreen, ...
        'LineWidth', 1.25, ...
        'HandleVisibility', 'off');
end
plot(peakDeg(1), peakDeg(2), '+', ...
    'Color', rewardGreen, ...
    'LineWidth', 2, ...
    'MarkerSize', 10, ...
    'HandleVisibility', 'off');
end


function localPlotRewardPoints2D(releaseXDeg, releaseYDeg, marker, filled, markerSize, markerAlpha)
releaseXDeg = double(releaseXDeg(:));
releaseYDeg = double(releaseYDeg(:));
n = min(numel(releaseXDeg), numel(releaseYDeg));
releaseXDeg = releaseXDeg(1:n);
releaseYDeg = releaseYDeg(1:n);
valid = isfinite(releaseXDeg) & isfinite(releaseYDeg);
if ~any(valid)
    return
end
rewardGreen = [0 0.7 0.25];
if filled
    scatter(releaseXDeg(valid), releaseYDeg(valid), markerSize, rewardGreen, marker, ...
        'filled', ...
        'MarkerFaceAlpha', markerAlpha, ...
        'MarkerEdgeAlpha', markerAlpha, ...
        'LineWidth', 0.75, ...
        'HandleVisibility', 'off');
else
    scatter(releaseXDeg(valid), releaseYDeg(valid), markerSize, rewardGreen, marker, ...
        'MarkerEdgeAlpha', markerAlpha, ...
        'LineWidth', 0.9, ...
        'HandleVisibility', 'off');
end
end


function sigmaDeg = localRewardSigmaDeg(ex, T)
sigmaDeg = NaN;
if isfield(T, 'gaussSigmaDeg')
    sigmaDeg = localFirstScalar(T.gaussSigmaDeg);
    if isfinite(sigmaDeg) && sigmaDeg > 0
        return
    end
end
if isfield(T, 'gaussSigmaPx')
    sigmaPx = localFirstScalar(T.gaussSigmaPx);
    if isfinite(sigmaPx) && sigmaPx > 0
        sigmaDeg = px2deg(sigmaPx, ex.setup);
        return
    end
end

if ~isfield(ex, 'exp') || ~isfield(ex.exp, 'CoPs') || ~isfield(ex.exp.CoPs, 'rew')
    return
end
rew = ex.exp.CoPs.rew;
if isfield(rew, 'gauss_sigmaDeg')
    sigmaDeg = localFirstScalar(rew.gauss_sigmaDeg);
    if isfinite(sigmaDeg) && sigmaDeg > 0
        return
    end
end
if isfield(rew, 'gauss_sigmaPx')
    sigmaPx = localFirstScalar(rew.gauss_sigmaPx);
    if isfinite(sigmaPx) && sigmaPx > 0
        sigmaDeg = px2deg(sigmaPx, ex.setup);
        return
    end
end
if ~isfield(rew, 'gauss_sigma')
    return
end

sigmaValue = localFirstScalar(rew.gauss_sigma);
if ~isfinite(sigmaValue) || sigmaValue <= 0
    return
end
sigmaUnits = 'px';
if isfield(rew, 'gauss_sigmaUnits') && ~isempty(rew.gauss_sigmaUnits)
    if ischar(rew.gauss_sigmaUnits)
        sigmaUnits = lower(strtrim(rew.gauss_sigmaUnits));
    else
        sigmaUnits = lower(strtrim(char(string(rew.gauss_sigmaUnits(1)))));
    end
end
if ismember(sigmaUnits, {'deg', 'degree', 'degrees'})
    sigmaDeg = sigmaValue;
else
    sigmaDeg = px2deg(sigmaValue, ex.setup);
end
end


function localPlotRewardAxis(rewardDeg, lineStyle)
if ~isfinite(rewardDeg)
    return
end
yline(rewardDeg, lineStyle, ...
    'Color', [0 0.6 0.2], ...
    'LineWidth', 1.25, ...
    'HandleVisibility', 'off');
end


function rewardVariable = localRewardVariable(ex, T, tRel, tAbs, rewardReleaseTimesRel)
rewardVariable = struct( ...
    'timeSec', NaN(0, 1), ...
    'accumulatedPoints', NaN(0, 1), ...
    'threshold', localRewardThreshold(ex, T), ...
    'seriesLabels', {{}}, ...
    'source', 'unavailable');

increments = [];
useIndependent = false;
if isfield(ex, 'exp') && isfield(ex.exp, 'CoPs') && isfield(ex.exp.CoPs, 'ctl') && ...
        isfield(ex.exp.CoPs.ctl, 'independent_accumulation') && ...
        ~isempty(ex.exp.CoPs.ctl.independent_accumulation)
    useIndependent = logical(ex.exp.CoPs.ctl.independent_accumulation(1));
end
if useIndependent && isfield(T, 'scaledRewardPerTarget') && ~isempty(T.scaledRewardPerTarget)
    increments = double(T.scaledRewardPerTarget);
    rewardVariable.source = 'scaledRewardPerTarget';
elseif isfield(T, 'scaledReward') && ~isempty(T.scaledReward)
    increments = double(T.scaledReward(:));
    rewardVariable.source = 'scaledReward';
end
if isempty(increments)
    return
end
if isvector(increments)
    increments = increments(:);
end

tRel = double(tRel(:));
tAbs = double(tAbs(:));
nTime = min(numel(tRel), numel(tAbs));
tRel = tRel(1:nTime);
tAbs = tAbs(1:nTime);

goMask = isfinite(tRel);
stimOnAbs = NaN;
trialEndAbs = NaN;
if isfield(T, 'times') && isfield(T.times, 'stimOn')
    stimOnAbs = localFirstScalar(T.times.stimOn);
end
if isfield(T, 'TrialEnd')
    trialEndAbs = localFirstScalar(T.TrialEnd);
end
if isfinite(stimOnAbs) && isfinite(trialEndAbs)
    goMask = goMask & isfinite(tAbs) & tAbs >= stimOnAbs & tAbs <= trialEndAbs;
end
goTimeSec = tRel(goMask);
n = size(increments, 1);
if n < 1 || isempty(goTimeSec)
    return
end

% scaledReward is recorded by the online display/reward loop, whereas Eye
% samples come from the typically faster ADC stream. Distribute the saved
% reward samples across the complete GO interval instead of pairing them
% one-for-one with the first eye samples.
if numel(goTimeSec) == 1
    rewardTimeSec = repmat(goTimeSec, n, 1);
else
    rewardTimeSec = interp1( ...
        (1:numel(goTimeSec))', goTimeSec, ...
        linspace(1, numel(goTimeSec), n)', 'linear');
end

rewardReleaseTimesRel = sort(rewardReleaseTimesRel(:));
rewardReleaseTimesRel = rewardReleaseTimesRel( ...
    rewardReleaseTimesRel >= rewardTimeSec(1) & rewardReleaseTimesRel <= rewardTimeSec(end));

releaseIndices = localThresholdReleaseIndices( ...
    increments, rewardVariable.threshold, numel(rewardReleaseTimesRel));
if numel(releaseIndices) == numel(rewardReleaseTimesRel) && ~isempty(releaseIndices)
    rewardTimeSec = localAnchorRewardTimes( ...
        rewardTimeSec, releaseIndices, rewardReleaseTimesRel);
else
    releaseIndices = zeros(numel(rewardReleaseTimesRel), 1);
    for i = 1:numel(rewardReleaseTimesRel)
        [~, releaseIndices(i)] = min(abs(rewardTimeSec - rewardReleaseTimesRel(i)));
    end
end

releaseAtSample = false(n, 1);
releaseAtSample(releaseIndices) = true;

nSeries = size(increments, 2);
accumulatedPoints = zeros(n, nSeries);
runningPoints = zeros(1, nSeries);
for i = 1:n
    increment = increments(i, :);
    increment(~isfinite(increment)) = 0;
    runningPoints = runningPoints + increment;
    accumulatedPoints(i, :) = runningPoints;

    if releaseAtSample(i)
        if nSeries == 1
            runningPoints = 0;
        else
            resetSeries = false(1, nSeries);
            if isfinite(rewardVariable.threshold)
                resetSeries = runningPoints > rewardVariable.threshold;
            end
            if ~any(resetSeries)
                [~, maxSeries] = max(runningPoints);
                resetSeries(maxSeries) = true;
            end
            runningPoints(resetSeries) = 0;
        end
    end
end

rewardVariable.timeSec = rewardTimeSec;
rewardVariable.accumulatedPoints = accumulatedPoints;
if nSeries == 1
    rewardVariable.seriesLabels = {'Accumulated points'};
else
    rewardVariable.seriesLabels = arrayfun( ...
        @(i) sprintf('Target %d accumulation', i), 1:nSeries, 'UniformOutput', false);
end
end


function releaseIndices = localThresholdReleaseIndices(increments, threshold, nRelease)
releaseIndices = NaN(0, 1);
if nRelease < 1 || ~isfinite(threshold) || threshold <= 0 || isempty(increments)
    return
end

increments = double(increments);
increments(~isfinite(increments)) = 0;
n = size(increments, 1);
nSeries = size(increments, 2);
runningPoints = zeros(1, nSeries);
nextRelease = 1;

for i = 1:n
    runningPoints = runningPoints + increments(i, :);
    crossed = runningPoints > threshold;
    if any(crossed)
        releaseIndices(nextRelease, 1) = i; %#ok<AGROW>
        runningPoints(crossed) = 0;
        nextRelease = nextRelease + 1;
        if nextRelease > nRelease
            break
        end
    end
end

if numel(releaseIndices) ~= nRelease
    releaseIndices = NaN(0, 1);
end
end


function rewardTimeSec = localAnchorRewardTimes(rewardTimeSec, releaseIndices, releaseTimes)
n = numel(rewardTimeSec);
if n < 2 || isempty(releaseIndices)
    return
end

anchorIdx = [1; releaseIndices(:); n];
anchorTime = [rewardTimeSec(1); releaseTimes(:); rewardTimeSec(end)];
if any(diff(anchorIdx) <= 0) || any(diff(anchorTime) < 0)
    return
end
rewardTimeSec = interp1(anchorIdx, anchorTime, (1:n)', 'linear');
end


function threshold = localRewardThreshold(ex, T)
threshold = NaN;
trialFieldNames = {'rewardThreshold', 'reward_threshold'};
for i = 1:numel(trialFieldNames)
    fieldName = trialFieldNames{i};
    if isfield(T, fieldName)
        threshold = localFirstScalar(T.(fieldName));
        if isfinite(threshold)
            return
        end
    end
end

if isfield(ex, 'exp') && isfield(ex.exp, 'CoPs') && isfield(ex.exp.CoPs, 'rew') && ...
        isfield(ex.exp.CoPs.rew, 'threshold')
    threshold = localFirstScalar(ex.exp.CoPs.rew.threshold);
end
end


function localPlotRewardVariable(rewardVariable, plotTimeSec, ...
        rewardReleaseTimesRel, rewardReleaseLineStyle, opts)
plotTimeSec = double(plotTimeSec(:));
plotTimeSec = plotTimeSec(isfinite(plotTimeSec));
if isempty(plotTimeSec)
    axis off
    return
end

xLimits = [min(plotTimeSec), max(plotTimeSec)];
if xLimits(1) == xLimits(2)
    xLimits = xLimits + [-0.5, 0.5];
end

hold on
rewardTimeSec = rewardVariable.timeSec;
accumulatedPoints = rewardVariable.accumulatedPoints;
keep = rewardTimeSec >= xLimits(1) & rewardTimeSec <= xLimits(2);
if any(keep)
    nSeries = size(accumulatedPoints, 2);
    rewardColors = repmat([0 0.6 0.2], max(1, nSeries), 1);
    for i = 1:nSeries
        stairs(rewardTimeSec(keep), accumulatedPoints(keep, i), ...
            'Color', rewardColors(i, :), ...
            'LineWidth', opts.lineWidth, ...
            'DisplayName', rewardVariable.seriesLabels{i});
    end
    if nSeries > 1
        legend('Location', 'best');
    end
else
    text(mean(xLimits), 0.5, 'Reward variable unavailable in plotted interval', ...
        'HorizontalAlignment', 'center', ...
        'Units', 'data');
end

if isfinite(rewardVariable.threshold)
    yline(rewardVariable.threshold, '--', 'Threshold', ...
        'Color', [0.4 0.4 0.4], ...
        'LineWidth', 1.25, ...
        'HandleVisibility', 'off');
end
localPlotRewardReleases(plotTimeSec, rewardReleaseTimesRel, rewardReleaseLineStyle);
xlim(xLimits);
xlabel('Trial Time (s)');
ylabel('Accumulated points');
title('Reward accumulation', 'Interpreter', 'none');
box off
end


function [lineStyle, showRewardRegion2D] = localRewardLocationLineStyle(value)
lineStyle = localNamedLineStyle(value, 'rewLoc', 'BadRewLoc');
showRewardRegion2D = ~isempty(lineStyle);
end


function lineStyle = localRewardReleaseLineStyle(value)
lineStyle = localNamedLineStyle(value, 'rewReleases', 'BadRewReleases');
end


function [marker, filled] = localRewardPointMarker(value)
if ~(ischar(value) || (isstring(value) && isscalar(value)))
    error('plotTraj:BadRewMarker', ...
        'opts.rewMarker must be ''circle'' or ''x''.');
end
switch lower(strtrim(char(value)))
    case 'circle'
        marker = 'o';
        filled = true;
    case 'x'
        marker = 'x';
        filled = false;
    otherwise
        error('plotTraj:BadRewMarker', ...
            'opts.rewMarker must be ''circle'' or ''x''.');
end
end


function lineStyle = localNamedLineStyle(value, optionName, errorName)
if isempty(value)
    lineStyle = '';
    return
end
if ~(ischar(value) || (isstring(value) && isscalar(value)))
    error(['plotTraj:' errorName], ...
        'opts.%s must be '''', ''dashed'', ''dotted'', or ''solid''.', optionName);
end
styleName = lower(strtrim(char(value)));
switch styleName
    case ''
        lineStyle = '';
    case 'dashed'
        lineStyle = '--';
    case 'dotted'
        lineStyle = ':';
    case 'solid'
        lineStyle = '-';
    otherwise
        error(['plotTraj:' errorName], ...
            'opts.%s must be '''', ''dashed'', ''dotted'', or ''solid''.', optionName);
end
end


function rewardTimesRel = localRewardReleaseTimesRel(T)
rewardTimesRel = NaN(0, 1);
if ~isfield(T, 'times') || ~isfield(T.times, 'reward') || isempty(T.times.reward)
    return
end

rewardTimesRel = double(T.times.reward(:));
rewardTimesRel = rewardTimesRel(isfinite(rewardTimesRel));
if isfield(T, 'TrialStart') && ~isempty(T.TrialStart) && isfinite(double(T.TrialStart(1)))
    rewardTimesRel = rewardTimesRel - double(T.TrialStart(1));
end
end


function localPlotRewardReleases(tSec, rewardTimesRel, lineStyle)
if isempty(lineStyle) || isempty(rewardTimesRel)
    return
end

tSec = double(tSec(:));
tSec = tSec(isfinite(tSec));
if isempty(tSec)
    return
end

inPlotRange = rewardTimesRel >= min(tSec) & rewardTimesRel <= max(tSec);
rewardTimesRel = rewardTimesRel(inPlotRange);
for i = 1:numel(rewardTimesRel)
    xline(rewardTimesRel(i), lineStyle, ...
        'Color', [0 0.6 0.2], ...
        'LineWidth', 1.25, ...
        'HandleVisibility', 'off');
end
end


function localPlotCcg(lagSec, xc, titleText)
plot(lagSec, xc, 'k', 'LineWidth', 1.25);
hold on
xline(0, ':');
xlabel('Lag (s)');
ylabel('xcorr');
title(titleText, 'Interpreter', 'none');
box off
end


function value = localFirstScalar(x)
value = NaN;
if isempty(x)
    return
end
if isscalar(x) && isfinite(double(x))
    value = double(x);
else
    value = double(x(1));
end
end


function [outX, outY] = localComputeVelocityCcg(plotTable, ex, opts)
dtSec = 1 / inferFs(ex);
[outX, outY] = computeVelocityCcgRowsCoPs( ...
    plotTable.xPx, plotTable.yPx, plotTable.targetX, plotTable.targetY, ...
    plotTable.step, plotTable.tRelSec, true(size(plotTable.step)), dtSec, opts.ccgWindowSec);
outX = localConvertCcgRow(outX);
outY = localConvertCcgRow(outY);
end


function out = localConvertCcgRow(row)
out = struct('lagSec', NaN(0,1), 'lags', NaN(0,1), 'xcorr', NaN(0,1));
if isempty(row)
    return
end
out.lagSec = row.lagSec;
out.lags = row.lagSamples;
out.xcorr = row.corr;
end


function y = localZeroPhaseLowpassTrace(x, valid, dtSec, cutoffHz)
x = x(:);
valid = logical(valid(:)) & isfinite(x);
y = x;
if ~isfinite(cutoffHz) || cutoffHz <= 0 || ~isfinite(dtSec) || dtSec <= 0
    return
end

fs = 1 / dtSec;
nyq = fs / 2;
normCutoff = cutoffHz / nyq;
if ~isfinite(normCutoff) || normCutoff <= 0 || normCutoff >= 1
    return
end

[b, a] = butter(2, normCutoff, 'low');
idx = find(valid);
if isempty(idx)
    return
end

runBreak = [true; diff(idx) > 1];
runStarts = find(runBreak);
runEnds = [runStarts(2:end) - 1; numel(idx)];
for i = 1:numel(runStarts)
    ii = idx(runStarts(i):runEnds(i));
    if numel(ii) < 7
        continue
    end
    y(ii) = filtfilt(b, a, x(ii));
end
end


function x = localInterpShortNaNGaps(x, maxGapSamples)
x = x(:);
if isempty(x) || maxGapSamples < 1
    return
end

nanMask = ~isfinite(x);
if ~any(nanMask)
    return
end

d = diff([false; nanMask; false]);
gapStarts = find(d == 1);
gapEnds = find(d == -1) - 1;
for i = 1:numel(gapStarts)
    g0 = gapStarts(i);
    g1 = gapEnds(i);
    gapLen = g1 - g0 + 1;
    if gapLen > maxGapSamples || g0 <= 1 || g1 >= numel(x)
        continue
    end
    if ~isfinite(x(g0 - 1)) || ~isfinite(x(g1 + 1))
        continue
    end
    fillVals = linspace(x(g0 - 1), x(g1 + 1), gapLen + 2);
    x(g0:g1) = fillVals(2:end-1);
end
end


function [bounds, mask] = localTextureBounds(screenRect, graph)
texDimPx = graph.texture_dims(1) * graph.size_mult;
xShift = (screenRect(3) - texDimPx) / 2;
yShift = (screenRect(4) - texDimPx) / 2;
bounds = struct( ...
    'xMin', xShift, ...
    'xMax', xShift + texDimPx, ...
    'yMin', yShift, ...
    'yMax', yShift + texDimPx);
mask = bounds;
end
