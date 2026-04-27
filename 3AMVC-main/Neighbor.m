function [res_neighbor,time_neighbor,label_neighbor,object,theta,class] = Neighbor(X0,Y,options)
% NEIGHBOR 运行 BIC-LR-HBNC 锚点选择并可选计算聚类评价。
% 功能简介：
% 该函数是当前项目中单视图锚点选择的统一入口。现已将原
% Pre_HBNC/Impro_HBNC 流程替换为 BIC_LR_HBNC，但保持输出接口不变，
% 使后续锚图学习、baseline view 选择、对齐与加权融合模块继续沿用原逻辑。
%
% 输入参数说明：
%   X0      : n x d 单视图数据矩阵。
%   Y       : n x 1 标签向量，仅在 computeClusterMetric=true 时用于评价。
%   options : 可选结构体。除 computeClusterMetric 外，其余 BIC-LR-HBNC
%             参数会透传给 BIC_LR_HBNC。
%
% 输出参数说明：
%   res_neighbor   : 1 x 8 聚类评价指标；若不计算评价则为空。
%   time_neighbor  : 单视图锚点选择与可选评价耗时。
%   label_neighbor : n x 1 叶簇标签。
%   object         : m x 1 叶簇内平方误差，用于视图质量评估。
%   theta          : m x d 锚点矩阵。
%   class          : 标量，锚点数。
%
% See also BIC_LR_HBNC, algo_qp, aligned

if nargin < 3 || isempty(options)
    options = struct();
end
if ~isstruct(options)
    error('options 必须是结构体。');
end
if ~isfield(options, 'computeClusterMetric') || isempty(options.computeClusterMetric)
    options.computeClusterMetric = true;
end

tic
[label,object,theta,~,class] = BIC_LR_HBNC(X0, options);

label_neighbor = label;
if options.computeClusterMetric
    res_neighbor = Clustering8Measure(label_neighbor, Y);
else
    res_neighbor = [];
end
time_neighbor = toc;

end
