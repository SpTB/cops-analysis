opts = struct( ...
    'targetOverlay', 0, ...
    'coh', 1, ...                 % target visibility: 0–1 or 0–100
    'coh2', 1, ...                % target texture: full=1, mix=.5, etc.
    'posT1', [.2 .5], ...         % normalized [x y]
    'posT2', [.8 .5], ...
    'targetSize', 2, ...
    'T1Brightness', 1.7, ...
    'T2Brightness', 1.7, ...% 'radius', 5, ...
    'backgroundBrightness', 0.8, ...
    'background', 0);             % 0 = scrambled/noise background

plot_single('desert4', opts);
exportgraphics(gcf, [local_dir,'basic/nat_text.pdf'], 'ContentType', 'vector')

exportgraphics(gcf, [local_dir,'basic/control_stims.pdf'], 'ContentType', 'vector')
exportgraphics(gcf, [local_dir,'basic/exp_stims.pdf'], 'ContentType', 'vector')

radius=13
ax = gca;
height = size(ax.Children.CData, 1);
width  = size(ax.Children.CData, 2);
r = radius * opts.targetSize;

toPixel = @(p) [ ...
    width/2  + (2*p(1)-1)*(width/2-r), ...
    height/2 + (2*p(2)-1)*(height/2-r)];

hold on
viscircles(toPixel(opts.posT1), r, 'Color', 'r', 'LineWidth', 1);
viscircles(toPixel(opts.posT2), r, 'Color', 'r', 'LineWidth', 1);
hold off