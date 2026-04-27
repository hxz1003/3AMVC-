function [label, object, theta, num_class, class, splitInfo] = BIC_LR_HBNC(X0, options)
% BIC_LR_HBNC 使用 BIC 修正似然比检验执行自适应锚点选择。
% 功能简介：
% 该函数用 BIC-LR 二叉递归划分替换原 HBNC 的 Otsu 式分裂准则。每个叶
% 节点输出一个锚点，锚点质量仍沿用 3AMVC 的簇内平方误差，因此下游
% baseline view 选择、锚图学习、跨视图对齐和加权融合逻辑无需改变。
%
% 输入参数说明：
%   X0      : n x d 数值矩阵，表示单个视图的数据。
%   options : 可选结构体，支持字段：
%             - bicPenalty 或 lambda：BIC 惩罚系数，默认 1；
%             - minNodeSize：候选子节点最小样本数，默认 6；
%             - epsilon：数值稳定常数，默认 1e-8；
%             - kmeansMaxIter：粗二分方向的最大迭代次数，默认 10；
%             - maxDepth：二叉树最大深度，默认 Inf；
%             - scoreThreshold：接受分裂的最小 BIC-LR 得分，默认 0；
%             - verbose：是否输出分裂日志，默认 false。
%
% 输出参数说明：
%   label     : n x 1 聚类标签，取值为 1,...,class。
%   object    : class x 1，每个叶簇的簇内平方误差。
%   theta     : class x d，每个叶簇的质心锚点。
%   num_class : class x 1，每个叶簇的样本数。
%   class     : 标量，最终叶簇数，也即锚点数。
%   splitInfo : 结构体，记录 BIC-LR 配置与已接受的分裂。
%
% 维度说明：
%   若 X0 为 n x d，theta 与原 HBNC 保持一致，为 m x d，其中 m=class。
%
% 注意事项：
% 1. 该实现不引入 EM、高斯混合模型或 n x n 相似度矩阵。
% 2. 粗二分方向采用确定性二类 k-means 初始化，避免额外随机性。
% 3. 锚点质量 object 仍为簇内平方误差，可直接用于原 3AMVC 的视图质量评估。
%
% See also Neighbor, Pre_HBNC, Impro_HBNC

if nargin < 2 || isempty(options)
    options = struct();
end

X0 = validate_bic_lr_input(X0);
[n, ~] = size(X0);
options = normalize_bic_lr_options(options, n);

leafSet = {(1:n)'};
depthSet = 0;
splitHistory = create_empty_split_history();
historyCount = 0;
splitFlag = true;

while splitFlag
    splitFlag = false;
    newLeafSet = {};
    newDepthSet = [];

    for i = 1:numel(leafSet)
        nodeIndex = leafSet{i};
        currentDepth = depthSet(i);
        [acceptSplit, leftIndex, rightIndex, bestScore, bestK] = ...
            evaluate_bic_lr_split(X0, nodeIndex, options, currentDepth);

        if acceptSplit
            newLeafSet{end + 1, 1} = leftIndex; %#ok<AGROW>
            newLeafSet{end + 1, 1} = rightIndex; %#ok<AGROW>
            newDepthSet(end + 1, 1) = currentDepth + 1; %#ok<AGROW>
            newDepthSet(end + 1, 1) = currentDepth + 1; %#ok<AGROW>
            splitFlag = true;

            historyCount = historyCount + 1;
            splitHistory(historyCount, 1) = struct( ...
                'depth', currentDepth, ...
                'parentSize', numel(nodeIndex), ...
                'leftSize', numel(leftIndex), ...
                'rightSize', numel(rightIndex), ...
                'bestK', bestK, ...
                'bestScore', bestScore);

            if options.verbose
                fprintf('BIC-LR-HBNC 分裂：depth=%d | n=%d | left=%d | right=%d | score=%.6f\n', ...
                    currentDepth, numel(nodeIndex), numel(leftIndex), numel(rightIndex), bestScore);
            end
        else
            newLeafSet{end + 1, 1} = nodeIndex; %#ok<AGROW>
            newDepthSet(end + 1, 1) = currentDepth; %#ok<AGROW>
        end
    end

    leafSet = newLeafSet;
    depthSet = newDepthSet;
end

[label, object, theta, num_class] = build_leaf_outputs(X0, leafSet);
class = numel(leafSet);

splitInfo = struct();
splitInfo.module = 'BIC_LR_HBNC';
splitInfo.bicPenalty = options.bicPenalty;
splitInfo.minNodeSize = options.minNodeSize;
splitInfo.epsilon = options.epsilon;
splitInfo.kmeansMaxIter = options.kmeansMaxIter;
splitInfo.maxDepth = options.maxDepth;
splitInfo.scoreThreshold = options.scoreThreshold;
splitInfo.leafNum = class;
splitInfo.splitHistory = splitHistory;
end


function X0 = validate_bic_lr_input(X0)
% VALIDATE_BIC_LR_INPUT 检查 BIC-LR-HBNC 的数据输入。

if nargin < 1 || isempty(X0)
    error('X0 必须是非空数值矩阵。');
end
if ~(isnumeric(X0) || islogical(X0)) || ~ismatrix(X0)
    error('X0 必须是二维数值矩阵。');
end
if size(X0, 1) < 1 || size(X0, 2) < 1
    error('X0 的样本数和特征维度都必须大于 0。');
end
if any(~isfinite(X0(:)))
    error('X0 中包含 NaN 或 Inf，请先检查输入数据。');
end

X0 = double(X0);
end


function options = normalize_bic_lr_options(options, sampleNum)
% NORMALIZE_BIC_LR_OPTIONS 设置默认参数并校验合法性。

if ~isstruct(options)
    error('options 必须是结构体。');
end
if isfield(options, 'lambda') && ~isfield(options, 'bicPenalty')
    options.bicPenalty = options.lambda;
end

options = ensure_option(options, 'bicPenalty', 1);
options = ensure_option(options, 'minNodeSize', default_min_node_size(sampleNum));
options = ensure_option(options, 'epsilon', 1e-8);
options = ensure_option(options, 'kmeansMaxIter', 10);
options = ensure_option(options, 'maxDepth', Inf);
options = ensure_option(options, 'scoreThreshold', 0);
options = ensure_option(options, 'verbose', false);

validate_positive_scalar(options.bicPenalty, 'options.bicPenalty');
validate_positive_scalar(options.epsilon, 'options.epsilon');
validate_integer_at_least(options.minNodeSize, 2, 'options.minNodeSize');
validate_integer_at_least(options.kmeansMaxIter, 1, 'options.kmeansMaxIter');
validate_nonnegative_depth(options.maxDepth, 'options.maxDepth');
if ~isscalar(options.scoreThreshold) || ~isnumeric(options.scoreThreshold) || ~isfinite(options.scoreThreshold)
    error('options.scoreThreshold 必须是有限数值标量。');
end
if ~(islogical(options.verbose) || (isnumeric(options.verbose) && isscalar(options.verbose)))
    error('options.verbose 必须是逻辑值或数值标量。');
end
options.verbose = logical(options.verbose);
end


function value = default_min_node_size(sampleNum)
% DEFAULT_MIN_NODE_SIZE 给出兼顾原 HBNC 小簇保护的默认叶节点下限。

if sampleNum < 12
    value = 2;
else
    value = 6;
end
end


function structValue = ensure_option(structValue, fieldName, defaultValue)
% ENSURE_OPTION 为缺失或空字段设置默认值。

if ~isfield(structValue, fieldName) || isempty(structValue.(fieldName))
    structValue.(fieldName) = defaultValue;
end
end


function validate_positive_scalar(value, fieldName)
% VALIDATE_POSITIVE_SCALAR 校验正标量。

if ~isscalar(value) || ~isnumeric(value) || ~isfinite(value) || value <= 0
    error('%s 必须是有限正数。', fieldName);
end
end


function validate_integer_at_least(value, minValue, fieldName)
% VALIDATE_INTEGER_AT_LEAST 校验有下界的整数。

if ~isscalar(value) || ~isnumeric(value) || ~isfinite(value) || ...
        value ~= floor(value) || value < minValue
    error('%s 必须是大于等于 %d 的整数。', fieldName, minValue);
end
end


function validate_nonnegative_depth(value, fieldName)
% VALIDATE_NONNEGATIVE_DEPTH 校验最大递归深度。

if ~isscalar(value) || ~isnumeric(value) || value < 0 || ...
        (~isinf(value) && (~isfinite(value) || value ~= floor(value)))
    error('%s 必须是非负整数或 Inf。', fieldName);
end
end


function splitHistory = create_empty_split_history()
% CREATE_EMPTY_SPLIT_HISTORY 创建分裂记录空结构体。

splitHistory = struct( ...
    'depth', {}, ...
    'parentSize', {}, ...
    'leftSize', {}, ...
    'rightSize', {}, ...
    'bestK', {}, ...
    'bestScore', {});
end


function [acceptSplit, leftIndex, rightIndex, bestScore, bestK] = ...
    evaluate_bic_lr_split(X0, nodeIndex, options, currentDepth)
% EVALUATE_BIC_LR_SPLIT 评估单个节点是否应被 BIC-LR 接受分裂。

acceptSplit = false;
leftIndex = [];
rightIndex = [];
bestScore = -Inf;
bestK = NaN;

nodeSize = numel(nodeIndex);
if nodeSize < 2 * options.minNodeSize || currentDepth >= options.maxDepth
    return;
end

Xnode = X0(nodeIndex, :);
direction = compute_projection_direction(Xnode, options);
if isempty(direction)
    return;
end

projection = Xnode * direction;
[~, order] = sort(projection, 'ascend');
sortedX = Xnode(order, :);
sortedIndex = nodeIndex(order);

[bestScore, bestK] = scan_bic_lr_scores(sortedX, options);
if bestScore > options.scoreThreshold && ...
        bestK >= options.minNodeSize && nodeSize - bestK >= options.minNodeSize
    acceptSplit = true;
    leftIndex = sortedIndex(1:bestK);
    rightIndex = sortedIndex(bestK + 1:end);
end
end


function direction = compute_projection_direction(Xnode, options)
% COMPUTE_PROJECTION_DIRECTION 通过确定性二类 k-means 得到投影方向。

[nodeSize, ~] = size(Xnode);
nodeCenter = mean(Xnode, 1);
distanceToCenter = sum((Xnode - nodeCenter).^2, 2);
[~, firstIndex] = max(distanceToCenter);
distanceToFirst = sum((Xnode - Xnode(firstIndex, :)).^2, 2);
[maxDistance, secondIndex] = max(distanceToFirst);

if maxDistance <= options.epsilon
    direction = [];
    return;
end

centers = [Xnode(firstIndex, :); Xnode(secondIndex, :)];
label = zeros(nodeSize, 1);
for iter = 1:options.kmeansMaxIter
    distance1 = sum((Xnode - centers(1, :)).^2, 2);
    distance2 = sum((Xnode - centers(2, :)).^2, 2);
    newLabel = ones(nodeSize, 1);
    newLabel(distance2 < distance1) = 2;

    if ~any(newLabel == 1) || ~any(newLabel == 2)
        break;
    end
    if isequal(newLabel, label)
        break;
    end

    label = newLabel;
    centers(1, :) = mean(Xnode(label == 1, :), 1);
    centers(2, :) = mean(Xnode(label == 2, :), 1);
end

if any(label == 1) && any(label == 2)
    centers(1, :) = mean(Xnode(label == 1, :), 1);
    centers(2, :) = mean(Xnode(label == 2, :), 1);
end

directionVector = centers(1, :) - centers(2, :);
directionNorm = norm(directionVector);
if ~isfinite(directionNorm) || directionNorm <= options.epsilon
    direction = [];
else
    direction = directionVector(:) / (directionNorm + options.epsilon);
end
end


function [bestScore, bestK] = scan_bic_lr_scores(sortedX, options)
% SCAN_BIC_LR_SCORES 沿一维投影排序扫描所有有效二分点。

[nodeSize, featureDim] = size(sortedX);
validStart = options.minNodeSize;
validEnd = nodeSize - options.minNodeSize;
bestScore = -Inf;
bestK = NaN;

if validStart > validEnd
    return;
end

rowSquaredNorm = sum(sortedX.^2, 2);
prefixSum = cumsum(sortedX, 1);
prefixSquaredNorm = cumsum(rowSquaredNorm);
totalSum = prefixSum(end, :);
totalSquaredNorm = prefixSquaredNorm(end);

W0 = totalSquaredNorm - sum(totalSum.^2) / nodeSize;
W0 = max(W0, 0);
sigma0 = max(W0 / (nodeSize * featureDim), options.epsilon);
ell0 = -nodeSize * featureDim / 2 * (log(2 * pi * sigma0) + 1);
penalty = options.bicPenalty * (featureDim + 1) * log(nodeSize);

for k = validStart:validEnd
    n1 = k;
    n2 = nodeSize - k;
    sum1 = prefixSum(k, :);
    sum2 = totalSum - sum1;
    squaredNorm1 = prefixSquaredNorm(k);
    squaredNorm2 = totalSquaredNorm - squaredNorm1;

    W1 = squaredNorm1 - sum(sum1.^2) / n1;
    W2 = squaredNorm2 - sum(sum2.^2) / n2;
    W12 = max(W1, 0) + max(W2, 0);
    sigma12 = max(W12 / (nodeSize * featureDim), options.epsilon);

    pi1 = max(n1 / nodeSize, options.epsilon);
    pi2 = max(n2 / nodeSize, options.epsilon);
    ell1 = n1 * log(pi1) + n2 * log(pi2) - ...
        nodeSize * featureDim / 2 * (log(2 * pi * sigma12) + 1);
    score = 2 * (ell1 - ell0) - penalty;

    if isfinite(score) && score > bestScore
        bestScore = score;
        bestK = k;
    end
end
end


function [label, object, theta, num_class] = build_leaf_outputs(X0, leafSet)
% BUILD_LEAF_OUTPUTS 将最终叶节点转换为原 HBNC 兼容输出。

[sampleNum, featureDim] = size(X0);
classNum = numel(leafSet);
label = zeros(sampleNum, 1);
object = zeros(classNum, 1);
theta = zeros(classNum, featureDim);
num_class = zeros(classNum, 1);

for i = 1:classNum
    nodeIndex = leafSet{i}(:);
    if isempty(nodeIndex)
        error('BIC-LR-HBNC 产生了空叶节点，请检查分裂逻辑。');
    end

    label(nodeIndex) = i;
    num_class(i) = numel(nodeIndex);
    theta(i, :) = mean(X0(nodeIndex, :), 1);
    residual = X0(nodeIndex, :) - theta(i, :);
    object(i) = sum(sum(residual.^2, 2));
end

if any(label == 0)
    error('BIC-LR-HBNC 标签生成失败：存在未分配样本。');
end
if any(~isfinite(theta(:))) || any(~isfinite(object(:)))
    error('BIC-LR-HBNC 输出包含 NaN 或 Inf，请检查输入数据。');
end
end
