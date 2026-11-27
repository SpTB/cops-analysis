function tests = testHumanCcgExport
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
testCase.TestData.originalPath=path;
addpath(fullfile(fileparts(mfilename('fullpath')),'human'));
end

function teardownOnce(testCase)
path(testCase.TestData.originalPath);
end

function testAbsentAxisRemainsMissingAndVectorRowsKeepIdentity(testCase)
G=struct('ccgX',[],'ccgY',[.1 .2 .3],'aggregateX',[],'aggregateY',[.1 .2 .3]);
G=align_human_ccg_axes(G,1,[-1;0;1]);
verifySize(testCase,G.ccgX,[1 3]);
verifyTrue(testCase,all(isnan(G.ccgX)));
verifyTrue(testCase,all(isnan(G.aggregateX)));
verifyEqual(testCase,G.ccgY,[.1 .2 .3]);
end

function testUnexpectedAxisRowsCannotBeAssignedToOtherTrials(testCase)
G=struct('ccgX',zeros(2,3),'ccgY',zeros(1,3),'aggregateX',zeros(1,3),'aggregateY',zeros(1,3));
verifyError(testCase,@()align_human_ccg_axes(G,1,[-1;0;1]),'align_human_ccg_axes:Shape');
end

function testSingleTrialLongTableUsesColumnIds(testCase)
% A scalar repelem input otherwise produces a row vector in MATLAB, which
% broke actual exports when a short recording supplied one trial in a cell.
ids=7;lag=(-2:2)';nLag=numel(lag);
rows=table(reshape(repelem(ids(:),nLag),[],1),repmat(lag,numel(ids),1), ...
    'VariableNames',{'trialIndex','lagSec'});
verifyEqual(testCase,rows.trialIndex,repmat(7,5,1));
verifyEqual(testCase,rows.lagSec,lag);
end

function testSparseFiveFoldConditionRetainsEveryTrainingCell(testCase)
counts=validate_human_cv_cells([1 3 5],5);
verifyEqual(testCase,counts,[1 0 1 0 1]);
verifyError(testCase,@()validate_human_cv_cells([1 1],5),'validate_human_cv_cells:Training');
verifyError(testCase,@()validate_human_cv_cells([1 1 1 2 3],5),'validate_human_cv_cells:Balance');
end
