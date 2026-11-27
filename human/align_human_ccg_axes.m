function group = align_human_ccg_axes(group, nRows, lag)
%ALIGN_HUMAN_CCG_AXES Export absent scalar-axis estimates as missing values.
% The vector CCG can have support while an individual axis has no estimable
% correlation. Preserve that absence as NaN rather than changing its rows.
nLag = numel(lag);
for name = {'ccgX','ccgY'}
    key = name{1}; value = group.(key);
    if isempty(value), value = nan(nRows, nLag); end
    assert(isequal(size(value), [nRows nLag]), ...
        'align_human_ccg_axes:Shape', '%s is %s; expected %d-by-%d.', ...
        key, mat2str(size(value)), nRows, nLag);
    group.(key) = value;
end
for name = {'aggregateX','aggregateY'}
    key = name{1}; value = group.(key);
    if isempty(value), value = nan(nLag, 1); end
    assert(numel(value) == nLag, 'align_human_ccg_axes:Aggregate', ...
        '%s has %d lags; expected %d.', key, numel(value), nLag);
    group.(key) = value;
end
end
