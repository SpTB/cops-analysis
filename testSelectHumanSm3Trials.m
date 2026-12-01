function tests = testSelectHumanSm3Trials
tests = functiontests(localfunctions);
end

function testEmptyNativeStreamIsQcOnlyWithOriginalIds(testCase)
original = path;
cleanup = onCleanup(@() path(original)); %#ok<NASGU>
addpath(fullfile(fileparts(mfilename('fullpath')),'human'));
eye = struct('source','eyelink','n',2,'v',ones(6,2),'t',[1 1.002]);
trial = struct('runPhase','main','trialCompleted',true,'trialScored',true, ...
    'target_num',2,'Eye',eye);
ex.Trials = repmat(trial,1,4);
for id=2:4
    ex.Trials(id).Eye.n=0;
    ex.Trials(id).Eye.v=zeros(6,0);
    ex.Trials(id).Eye.t=[];
end
ex.Trials(3).target_num=1;
ex.Trials(4).trialCompleted=false;
[ids,audit]=select_human_sm3_trials(ex);
verifyEqual(testCase,ids,1);
verifyEqual(testCase,audit.trialIndex,(1:4)');
verifyEqual(testCase,audit.exclusionReason(2),"no native gaze samples");
verifyEqual(testCase,audit.exclusionReason(3),"not a two-target trial");
verifyEqual(testCase,audit.exclusionReason(4),"incomplete or unscored main attempt");
verifyTrue(testCase,audit.completed(2) && audit.scored(2));
end
