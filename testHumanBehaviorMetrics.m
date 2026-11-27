function tests=testHumanBehaviorMetrics
tests=functiontests(localfunctions);
end
function setupOnce(testCase)
testCase.TestData.path=path;root=fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'helpers'),fullfile(root,'human'),'-begin');
end
function teardownOnce(testCase)
path(testCase.TestData.path);
end
function testStrictMapDenominatorsAndFixedIdentityAfterCrossing(testCase)
[ex,T]=fixture;
T.targetPositions(6).targ1.pos_abs=[1300 540];
T.targetPositions(6).targ2.pos_abs=[500 540];
p=[.9 .05 .05;.05 .9 .05;.05 .05 .9;.5 .5 0;NaN NaN NaN;.9 .05 .05];
o=compute_human_behavior_trial(ex,T,1:6,1,p,[true true true true false true]);
verifyEqual(testCase,o.trial.nTrackCloser,o.steps.nNativeSamples(1));
verifyEqual(testCase,o.trial.nTrackFarther,sum(o.steps.nNativeSamples([2 6])));
verifyEqual(testCase,o.trial.nMAPNonTracking,o.steps.nNativeSamples(3));
verifyEqual(testCase,o.trial.nMAPTiedMax,o.steps.nNativeSamples(4));
verifyEqual(testCase,o.trial.nModelMissing,o.steps.nNativeSamples(5));
verifyEqual(testCase,o.steps.nTrackCloser(6),0); % do not re-canonicalize crossing targets
verifyEqual(testCase,o.trial.entryRadiusPx,2.5*T.targetRadiusPx);
end
function testTargetEntrySaccadeDoesNotRequireSM3Tracking(testCase)
[ex,T]=fixture;T=setGaze(T,entryTrace);
p=repmat([.01 .01 .98],6,1);
o=compute_human_behavior_trial(ex,T,1:6,1,p,true(6,1));
verifyEqual(testCase,o.trial.nTrackingEligible,0);
verifyEqual(testCase,o.trial.nDetectorEvents,1);
verifyEqual(testCase,o.trial.nTargetEntryEvents,1);
verifyEqual(testCase,o.trial.saccadeCloserFraction,1);
verifyEqual(testCase,o.saccades.landingState,0);
verifyEqual(testCase,o.saccades.enteredTarget,1);
verifyGreaterThanOrEqual(testCase,o.saccades.durationSampleSupportSec,.008);
verifyGreaterThanOrEqual(testCase,o.saccades.detectorAmplitudeDeg,1);
end
function testNativeNaNsAndClockGapsCannotCreateSaccades(testCase)
for gapType=1:2
    [ex,T]=fixture;x=900*ones(300,1);x(101:end)=500;
    if gapType==1,x(81:100)=NaN;
    else,x(81:end)=500;T.Eye.t(81:end)=T.Eye.t(81:end)+.05;T.TrialEnd=T.TrialEnd+.05;end
    T=setGaze(T,x);o=compute_human_behavior_trial(ex,T,1:6,1,repmat([.9 .05 .05],6,1),true(6,1));
    verifyEqual(testCase,o.trial.nDetectorEvents,0);
end
end
function testRewardTiesAndUndefinedProjectionExcluded(testCase)
[ex,T]=fixture;reward=getGaussianCenterPx(ex,T);
for j=1:6
    T.targetPositions(j).targ1.pos_abs=reward;
    T.targetPositions(j).targ2.pos_abs=[1300 540];
end
o=compute_human_behavior_trial(ex,T,1:6,1,repmat([.9 .05 .05],6,1),true(6,1));
verifyEqual(testCase,o.trial.nZeroRewardAxis,o.trial.nTrackingEligible);
verifyTrue(testCase,isnan(o.trial.meanRewardBiasDeg));
for j=1:6,T.targetPositions(j).targ2.pos_abs=reward;end
o=compute_human_behavior_trial(ex,T,1:6,1,repmat([.9 .05 .05],6,1),true(6,1));
verifyEqual(testCase,o.trial.nTrackingEligible,0);
verifyEqual(testCase,o.trial.nRewardTieOrInvalid,o.trial.nModeledSamples);
verifyTrue(testCase,isnan(o.trial.trackCloserFraction));
end
function testProjectionMatchesExistingHelperAndCanonicalSwap(testCase)
[ex,T]=fixture;T=setGaze(T,520*ones(300,1));
o=compute_human_behavior_trial(ex,T,1:6,1,repmat([.9 .05 .05],6,1),true(6,1));
reward=getGaussianCenterPx(ex,T);v=reward-[500 540];expected=px2deg(dot([20 0],v/norm(v)),ex.setup);
verifyEqual(testCase,o.trial.meanRewardBiasDeg,expected,'AbsTol',1e-10);
% Swapping saved target IDs and the supplied canonical mapping preserves metrics.
for j=1:6,[T.targetPositions(j).targ1,T.targetPositions(j).targ2]=deal(T.targetPositions(j).targ2,T.targetPositions(j).targ1);end
swapped=compute_human_behavior_trial(ex,T,1:6,2,repmat([.9 .05 .05],6,1),true(6,1));
verifyEqual(testCase,swapped.trial,o.trial);
end
function [ex,T]=fixture
ex.setup=struct('screenRect',[0 0 1920 1080],'monitorWidth',54,'viewingDistance',65,'adc',struct('Rate',500));
ex.exp.CoPs.graph=struct('texture_dims',[320 320],'size_mult',3.375);
ex.exp.CoPs.timing=struct('wait_secs',.1,'waitHz',10);ex.exp.CoPs.rew=struct;
T=struct('TrialStart',100,'TrialEnd',100+.598,'times',struct('stimOn',100), ...
    'nsteps',6,'flip_info',100+(0:5)'*.1,'frameStep',(1:6)', ...
    'gaussRewardCenterNorm',[0 .5],'targetRadiusPx',40);
T.targetPositions=repmat(struct('targ1',struct('pos_abs',[500 540]), ...
    'targ2',struct('pos_abs',[1300 540])),1,6);
T.eyeCal.correction.enabled=false;
T.Eye=struct('n',300,'source','eyelink','t',700+(0:299)/500,'ptbStart',100,'trackerStart',700);
T=setGaze(T,900*ones(300,1));
end
function T=setGaze(T,x)
T.Eye.v=[x(:)';540*ones(1,numel(x));5*ones(1,numel(x));x(:)';540*ones(1,numel(x));5*ones(1,numel(x))];
end
function x=entryTrace
x=900*ones(300,1);x(81:100)=linspace(900,500,20);x(101:end)=500;
end
