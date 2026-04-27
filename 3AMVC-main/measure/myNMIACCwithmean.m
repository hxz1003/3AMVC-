function [resmax, resstd] = myNMIACCwithmean(U, Y, numclass, evalOptions)
% MYNMIACCWITHMEAN 对聚类结果做多次重复评价并返回均值与标准差。
% 功能简介：
% 默认重复 50 次 litekmeans，每次使用 3 次内部随机初始化，并支持在
% parfor 环境下并行执行这些相互独立的重复实验。
%
% 输入参数说明：
%   U          : n x r 聚类嵌入矩阵。
%   Y          : n x 1 真实标签向量。
%   numclass   : 聚类类别数。
%   evalOptions: 可选结构体，支持字段：
%                - numRuns
%                - kmeansMaxIter
%                - kmeansReplicates
%                - useParallel
%                - baseSeed
%
% 输出参数说明：
%   resmax : 1 x 8 指标均值。
%   resstd : 1 x 8 指标标准差。

if nargin < 4 || isempty(evalOptions)
    evalOptions = struct();
end
evalOptions = normalize_eval_options(evalOptions);

rowNorm = sqrt(sum(U.^2, 2));
rowNorm = max(rowNorm, eps);
U_normalized = U ./ rowNorm;
result = zeros(evalOptions.numRuns, 8);
useParallel = should_use_parallel(evalOptions.useParallel, evalOptions.numRuns);
kmeansMaxIter = evalOptions.kmeansMaxIter;
kmeansReplicates = evalOptions.kmeansReplicates;
numRuns = evalOptions.numRuns;

if isempty(evalOptions.baseSeed)
    stream = RandStream.getGlobalStream;
    reset(stream);
    seedList = [];
else
    seedList = evalOptions.baseSeed + (0:evalOptions.numRuns - 1);
end

if useParallel
    parfor iter = 1:numRuns
        if ~isempty(seedList)
            rng(seedList(iter), 'twister');
        end
        indx = litekmeans(U_normalized, numclass, 'MaxIter', kmeansMaxIter, ...
            'Replicates', kmeansReplicates);
        result(iter, :) = Clustering8Measure(Y, indx(:));
    end
else
    for iter = 1:numRuns
        if ~isempty(seedList)
            rng(seedList(iter), 'twister');
        end
        indx = litekmeans(U_normalized, numclass, 'MaxIter', kmeansMaxIter, ...
            'Replicates', kmeansReplicates);
        result(iter, :) = Clustering8Measure(Y, indx(:));
    end
end

resmax = mean(result, 1);
resstd = std(result, 1);
end


function evalOptions = normalize_eval_options(evalOptions)
% NORMALIZE_EVAL_OPTIONS 规范化评价阶段配置。

if ~isstruct(evalOptions)
    error('evalOptions 必须是结构体。');
end

evalOptions = ensure_option(evalOptions, 'numRuns', 50);
evalOptions = ensure_option(evalOptions, 'kmeansMaxIter', 100);
evalOptions = ensure_option(evalOptions, 'kmeansReplicates', 3);
evalOptions = ensure_option(evalOptions, 'useParallel', 'auto');
evalOptions = ensure_option(evalOptions, 'baseSeed', []);

validate_positive_integer(evalOptions.numRuns, 'evalOptions.numRuns');
validate_positive_integer(evalOptions.kmeansMaxIter, 'evalOptions.kmeansMaxIter');
validate_positive_integer(evalOptions.kmeansReplicates, 'evalOptions.kmeansReplicates');
if ~(isempty(evalOptions.baseSeed) || ...
        (isscalar(evalOptions.baseSeed) && isnumeric(evalOptions.baseSeed) && ...
        isfinite(evalOptions.baseSeed) && evalOptions.baseSeed == floor(evalOptions.baseSeed)))
    error('evalOptions.baseSeed 必须为空或有限整数。');
end
end


function structValue = ensure_option(structValue, fieldName, defaultValue)
% ENSURE_OPTION 为缺失字段设置默认值。

if ~isfield(structValue, fieldName) || isempty(structValue.(fieldName))
    structValue.(fieldName) = defaultValue;
end
end


function validate_positive_integer(value, fieldName)
% VALIDATE_POSITIVE_INTEGER 校验正整数配置项。

if ~isscalar(value) || ~isnumeric(value) || ~isfinite(value) || value < 1 || value ~= floor(value)
    error('%s 必须是正整数。', fieldName);
end
end


function useParallel = should_use_parallel(useParallelOption, numRuns)
% SHOULD_USE_PARALLEL 判断评价阶段是否启用并行。

if ischar(useParallelOption) || (isstring(useParallelOption) && isscalar(useParallelOption))
    useParallelText = lower(char(useParallelOption));
    if strcmp(useParallelText, 'auto')
        useParallel = numRuns > 1;
    elseif strcmp(useParallelText, 'on')
        useParallel = true;
    elseif strcmp(useParallelText, 'off')
        useParallel = false;
    else
        error('evalOptions.useParallel 必须为 ''auto''、''on''、''off'' 或逻辑值。');
    end
else
    useParallel = logical(useParallelOption);
end
end
