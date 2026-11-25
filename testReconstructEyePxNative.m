function tests = testReconstructEyePxNative
% Native pixels/clocks must never pass through analog calibration again.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
testCase.TestData.originalPath = path;
root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root, 'helpers'), '-begin');
clear reconstructEyePx
end

function teardownOnce(testCase)
path(testCase.TestData.originalPath);
clear reconstructEyePx
end

function testNative500HzPixelsIgnoreAnalogMetadata(testCase)
[ex, trial] = nativeFixture;
expectedX = mean(trial.Eye.v([1 4], :), 1)';
expectedY = mean(trial.Eye.v([2 5], :), 1)';
for useEyeTime = [false true]
    [x, y, time, absolute, valid, info] = reconstructEyePx(ex, trial, useEyeTime);
    verifyEqual(testCase, x, expectedX, 'AbsTol', 1e-12);
    verifyEqual(testCase, y, expectedY, 'AbsTol', 1e-12);
    verifySize(testCase, x, [500 1]);
    verifyEqual(testCase, absolute, 10 + (0:499)' / 500, 'AbsTol', 1e-10);
    verifyEqual(testCase, time, absolute - trial.TrialStart, 'AbsTol', 1e-12);
    verifyTrue(testCase, all(valid));
    verifyEqual(testCase, info.timing.modeUsed, 'eyelink');
    verifyEqual(testCase, info.timing.source, 'tracker_seconds');
end
end

function testTrialCalibrationAppliedOnceWithoutChangingRawSamples(testCase)
[ex, trial] = nativeFixture;
ex.eyeCal.correction = correction(true, 100 * ones(2), 9 * ones(2));
trial.eyeCal.correction = correction(true, [900 500; 902 502], [2 3; 4 5]);
raw = trial.Eye.v;
right = (raw(1:2, :) - [900; 500]) .* [2; 3] + [960; 540];
left = (raw(4:5, :) - [902; 502]) .* [4; 5] + [960; 540];
expected = (right + left) / 2;
for call = 1:2
    [x, y] = reconstructEyePx(ex, trial, true);
    verifyEqual(testCase, [x y], expected', 'AbsTol', 1e-12);
end
verifyEqual(testCase, trial.Eye.v, raw);
end

function testDisabledTrialCorrectionOverridesLaterSessionFit(testCase)
[ex, trial] = nativeFixture;
ex.eyeCal.correction = correction(true, zeros(2), 2 * ones(2));
trial.eyeCal.correction.enabled = false;
[x, y] = reconstructEyePx(ex, trial, true, struct('eyeSelection', 'right'));
verifyEqual(testCase, [x y], trial.Eye.v(1:2, :)', 'AbsTol', 1e-12);
end

function testSessionCorrectionUsedWhenTrialSnapshotAbsent(testCase)
[ex, trial] = nativeFixture;
ex.eyeCal.correction = correction(true, [900 500; 902 502], ones(2));
[x, y] = reconstructEyePx(ex, trial, true, struct('eyeSelection', 'left'));
expected = trial.Eye.v(4:5, :) - [902; 502] + [960; 540];
verifyEqual(testCase, [x y], expected', 'AbsTol', 1e-12);
end

function testNativeGapsAndNaNsRemainAtOriginalTimes(testCase)
[ex, trial] = nativeFixture;
trial.Eye.t(251:end) = trial.Eye.t(251:end) + .012;
trial.Eye.v([1 2 4 5], 200:205) = NaN;
trial.Eye.v([1 2], 300) = NaN;
trial.Eye.v(:, 501:510) = 777;
trial.Eye.t(501:510) = 999;
[x, y, time, absolute, valid] = reconstructEyePx(ex, trial, false);
verifySize(testCase, x, [500 1]);
verifyEqual(testCase, absolute, trial.Eye.ptbStart + ...
    trial.Eye.t(1:500)' - trial.Eye.trackerStart, 'AbsTol', 1e-12);
verifyEqual(testCase, diff(time([250 251])), .014, 'AbsTol', 1e-10);
verifyTrue(testCase, all(isnan(x(200:205)) & isnan(y(200:205))));
verifyFalse(testCase, any(valid(200:205)));
verifyEqual(testCase, [x(300) y(300)], trial.Eye.v(4:5, 300)', 'AbsTol', 1e-12);
verifyTrue(testCase, valid(300));
end

function testNativeZeroCountDoesNotExposePreallocatedSamples(testCase)
[ex, trial] = nativeFixture;
trial.Eye.n = 0;
[x, y, time, absolute, valid] = reconstructEyePx(ex, trial, true);
verifyEmpty(testCase, x);
verifyEmpty(testCase, y);
verifyEmpty(testCase, time);
verifyEmpty(testCase, absolute);
verifyEmpty(testCase, valid);
end

function testAnalogCoordinatesAndClockRetainLegacyValues(testCase)
[ex, trial] = analogFixture;
% A trial snapshot must not silently change the established analog branch.
trial.eyeCal = struct('RX0', 1e6, 'RY0', 1e6, 'RXGain', 1e6, 'RYGain', 1e6);
[x, y, time, absolute, valid] = reconstructEyePx(ex, trial, false, ...
    struct('eyeSelection', 'right'));
verifyEqual(testCase, x, [90.5; 88.5; NaN; 84.5]);
verifyEqual(testCase, y, [207.5; 210.5; 213.5; 216.5]);
verifyEqual(testCase, time, [0; .002; .004; .006], 'AbsTol', 1e-12);
verifyEqual(testCase, absolute, 20 + time, 'AbsTol', 1e-12);
verifyEqual(testCase, valid, [true; true; false; true]);
end

function testAnalogRecordedTimeAlignmentRetainsLegacyAnchor(testCase)
[ex, trial] = analogFixture;
trial.Eye.t = 50 + (0:3) / 500;
trial.TrialStartDatapixx = 50;
opts = struct('eyeSelection', 'right', 'eyeTimeAlignmentMode', 'datapixxStart');
[~, ~, time, absolute, ~, info] = reconstructEyePx(ex, trial, true, opts);
verifyEqual(testCase, time, [0; .002; .004; .006], 'AbsTol', 1e-10);
verifyEqual(testCase, absolute, 20 + time, 'AbsTol', 1e-10);
verifyEqual(testCase, info.timing.modeUsed, 'datapixxStart');
end

function [ex, trial] = nativeFixture
% Native human recordings use six rows (R x/y/pupil, L x/y/pupil) at 500Hz.
index = 0:499;
ex.setup = struct('horEyeSign', -1, 'adc', struct('Rate', 2000));
ex.fix.PCtr = [12345 -6789];
ex.eyeCal = struct('RX0', 70, 'RY0', -20, 'RXGain', 8, 'RYGain', 9, ...
    'LXPos', [], 'Delta', struct('cnt', 1, 'RX0', 99, 'RY0', 88));
trial = struct('TrialStart', 9.99);
trial.Eye = struct('source', 'eyelink', 'n', 500, ...
    'v', [900 + sin(index/17); 500 + cos(index/19); ones(1, 500); ...
          902 + sin(index/17); 502 + cos(index/19); ones(1, 500)], ...
    't', 100 + index / 500, 'trackerStart', 100, 'ptbStart', 10);
end

function out = correction(enabled, offset, gain)
out = struct('enabled', enabled, 'offsetPx', offset, 'gain', gain, ...
    'centerPx', [960 540]);
end

function [ex, trial] = analogFixture
ex.setup = struct('horEyeSign', -1, 'adc', struct('Rate', 500));
ex.fix.PCtr = [100 200];
ex.eyeCal = struct('RX0', 3, 'RY0', -1, 'RXGain', 2, 'RYGain', 3, ...
    'LXPos', [], 'Delta', struct('cnt', 1, 'RX0', .75, 'RY0', .5));
trial = struct('TrialStart', 20, 'TrialEnd', 20.006);
trial.Eye = struct('v', [1 2 NaN 4; 2 3 4 5; ones(1, 4)], 'n', 4);
end
