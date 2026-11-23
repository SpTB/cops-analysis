function analysisRoot = setup_cops_analysis(includeLegacy)
%SETUP_COPS_ANALYSIS Add this independent analysis checkout to this session.
%   setup_cops_analysis(true) also enables optional legacy inspection scripts.
%   No global MATLAB path is saved and no acquisition repository is added.
if nargin < 1
    includeLegacy = false;
end
analysisRoot = fileparts(mfilename('fullpath'));
addpath(analysisRoot);
addpath(fullfile(analysisRoot, 'helpers'));
addpath(fullfile(analysisRoot, 'lqg-main', 'notebooks'));
if includeLegacy
    addpath(fullfile(analysisRoot, 'legacy', 'matlab'));
end
fprintf('CoPs analysis: %s\n', analysisRoot);
end
