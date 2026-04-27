function [searchRecords, searchTable, comboTable, bestResult, datasetInfo, searchConfig] = ...
    run_bic_lr_hbnc_grid_search(datasetFile, searchOptions)
% RUN_BIC_LR_HBNC_GRID_SEARCH 执行 BIC-LR-HBNC 与加权融合联合网格搜索。
% 功能简介：
% 该函数加载单个多视图数据集，按 BIC-LR-HBNC 参数重新选择锚点并计算
% 视图质量分数，再在对应锚点结果上搜索 beta、lambda、rho 和 tauS。
% 后续锚图学习、baseline view 选择、对齐和质量-对齐加权融合均沿用
% 当前 3AMVC 代码库的实现。
%
% 输入参数说明：
%   datasetFile   : 字符向量或字符串标量，dataset 目录下的 .mat 文件名。
%   searchOptions : 可选结构体，支持字段：
%                   - betaList, lambdaList, rhoList, tauSList
%                   - bicPenaltyList, minNodeSizeList, kmeansMaxIterList
%                   - epsilonValue, repeatNum, baseSeed
%                   - labelFieldCandidates
%                   - evaluationOptions
%                   - autoTransposeViews
%                   - saveResult, resultFilePath
%
% 输出参数说明：
%   searchRecords : 每次搜索的详细结果结构体数组。
%   searchTable   : searchRecords 对应结果表。
%   comboTable    : 每组参数组合的汇总表。
%   bestResult    : ACC 最优的结果结构体。
%   datasetInfo   : 数据集与内存级适配信息。
%   searchConfig  : 本次搜索配置。
%
% 维度说明：
%   X 为 v x 1 cell，每个视图在进入算法前统一为 n x d_v；
%   Y 为 n x 1 标签向量。
%
% 注意事项：
% 1. 若某个视图是 d x n 且标签长度为 n，autoTransposeViews=true 时会在
%    内存中转置，不修改原 .mat 文件。
% 2. qualityScores 与 targetView 对 BIC-LR-HBNC 参数敏感，因此会按每组
%    BIC 参数重新预计算；在同一组 BIC 参数下复用给所有融合参数组合。
%
% See also BIC_LR_HBNC, Neighbor, algo_qp, aligned, myNMIACCwithmean

if nargin < 2 || isempty(searchOptions)
    searchOptions = struct();
end
searchOptions = normalize_search_options(searchOptions);

projectRoot = fileparts(mfilename('fullpath'));
datasetDir = fullfile(projectRoot, 'dataset');
addpath(genpath(projectRoot));

validate_top_level_inputs(datasetFile, searchOptions);
[X, Y, datasetInfo] = load_multiview_dataset(datasetDir, datasetFile, searchOptions);

k = datasetInfo.classNum;
viewNum = datasetInfo.viewNum;
metricNames = {'ACC', 'NMI', 'Purity', 'Fscore', 'Precision', 'Recall', 'AR', 'Entropy'};
comboCount = numel(searchOptions.bicPenaltyList) * numel(searchOptions.minNodeSizeList) * ...
    numel(searchOptions.kmeansMaxIterList) * numel(searchOptions.betaList) * ...
    numel(searchOptions.lambdaList) * numel(searchOptions.rhoList) * ...
    numel(searchOptions.tauSList);
totalSearchNum = comboCount * searchOptions.repeatNum;

fprintf('开始 BIC-LR-HBNC 网格搜索：数据集=%s | 标签字段=%s\n', ...
    datasetInfo.datasetFile, datasetInfo.labelField);
fprintf('样本数=%d | 视图数=%d | 类别数=%d | 视图方向处理=%s\n', ...
    datasetInfo.sampleNum, datasetInfo.viewNum, datasetInfo.classNum, ...
    datasetInfo.orientationSummary);
fprintf('融合网格：beta=%s | lambda=%s | rho=%s | tauS=%s\n', ...
    mat2str(searchOptions.betaList), mat2str(searchOptions.lambdaList), ...
    mat2str(searchOptions.rhoList), mat2str(searchOptions.tauSList));
fprintf('BIC-LR-HBNC 网格：bicPenalty=%s | minNodeSize=%s | kmeansMaxIter=%s\n', ...
    mat2str(searchOptions.bicPenaltyList), mat2str(searchOptions.minNodeSizeList), ...
    mat2str(searchOptions.kmeansMaxIterList));
fprintf('repeatNum=%d | baseSeed=%d | 总搜索次数=%d\n', ...
    searchOptions.repeatNum, searchOptions.baseSeed, totalSearchNum);

searchConfig = build_search_config(datasetInfo, searchOptions, totalSearchNum, comboCount);
searchRecords(totalSearchNum, 1) = create_empty_record(metricNames, viewNum);
bestResult = create_empty_record(metricNames, viewNum);
bestResult.ACC = -inf;
comboSummary = repmat(create_empty_combo_summary(viewNum), comboCount, 1);

searchIdx = 0;
comboIdx = 0;

for ibic = 1:numel(searchOptions.bicPenaltyList)
    bicPenalty = searchOptions.bicPenaltyList(ibic);
    for imn = 1:numel(searchOptions.minNodeSizeList)
        minNodeSize = searchOptions.minNodeSizeList(imn);
        for ikm = 1:numel(searchOptions.kmeansMaxIterList)
            kmeansMaxIter = searchOptions.kmeansMaxIterList(ikm);
            neighborOptions = struct( ...
                'computeClusterMetric', false, ...
                'bicPenalty', bicPenalty, ...
                'minNodeSize', minNodeSize, ...
                'kmeansMaxIter', kmeansMaxIter);

            [thetaAll, qualityScores, neighborTime] = precompute_neighbor_statistics(X, Y, neighborOptions);
            [~, targetView] = min(qualityScores);
            baseFusionOptions = struct();
            baseFusionOptions.mode = 'quality_alignment_weighted';
            baseFusionOptions.qualityScores = qualityScores;
            baseFusionOptions.epsilon = searchOptions.epsilonValue;

            fprintf(['BIC 预计算完成：bicPenalty=%g | minNodeSize=%d | kmeansMaxIter=%d | ' ...
                'targetView=%d | 质量分数=%s | 单视图耗时=%s\n'], ...
                bicPenalty, minNodeSize, kmeansMaxIter, targetView, ...
                vector_to_text(qualityScores), vector_to_text(neighborTime));

            for ib = 1:numel(searchOptions.betaList)
                beta = searchOptions.betaList(ib);
                for il = 1:numel(searchOptions.lambdaList)
                    lambda = searchOptions.lambdaList(il);
                    for irho = 1:numel(searchOptions.rhoList)
                        rho = searchOptions.rhoList(irho);
                        for its = 1:numel(searchOptions.tauSList)
                            tauS = searchOptions.tauSList(its);
                            comboIdx = comboIdx + 1;
                            comboACC = nan(searchOptions.repeatNum, 1);
                            comboTime = nan(searchOptions.repeatNum, 1);
                            comboWeights = nan(searchOptions.repeatNum, viewNum);
                            comboAlignmentErrors = nan(searchOptions.repeatNum, viewNum);

                            for ir = 1:searchOptions.repeatNum
                                currentSeed = searchOptions.baseSeed + ir - 1;
                                rng(currentSeed, 'twister');
                                tic;

                                iterNum = NaN;
                                obj = [];
                                metricMean = nan(1, numel(metricNames));
                                metricStd = nan(1, numel(metricNames));
                                fusionInfo = create_empty_fusion_info(viewNum, rho, tauS, searchOptions.epsilonValue);
                                status = 'success';
                                errorMessage = '';

                                try
                                    fusionOptions = baseFusionOptions;
                                    fusionOptions.rho = rho;
                                    fusionOptions.tauS = tauS;

                                    [U, ~, ~, iterNum, obj, fusionInfo] = algo_qp(X, Y, thetaAll, ...
                                        beta, lambda, targetView, fusionOptions);
                                    currentEvalOptions = searchOptions.evaluationOptions;
                                    currentEvalOptions.baseSeed = currentSeed;
                                    [metricMean, metricStd] = myNMIACCwithmean(U, Y, k, currentEvalOptions);
                                    metricMean = normalize_metric_vector(metricMean, numel(metricNames), ...
                                        'metricMean', false);
                                    metricStd = normalize_metric_vector(metricStd, numel(metricNames), ...
                                        'metricStd', true);

                                    if isempty(obj) || any(~isfinite(obj))
                                        error('当前参数组合产生了非法目标函数值，请检查 beta、lambda、rho 或 tauS。');
                                    end
                                    if any(~isfinite(metricMean))
                                        error('当前参数组合产生了非法评价指标，请检查算法输出是否稳定。');
                                    end
                                catch ME
                                    status = 'failed';
                                    errorMessage = ME.message;
                                end

                                elapsedTime = toc;
                                searchIdx = searchIdx + 1;
                                searchRecords(searchIdx) = build_search_record(datasetInfo, metricNames, viewNum, ...
                                    bicPenalty, minNodeSize, kmeansMaxIter, beta, lambda, rho, tauS, ...
                                    searchOptions.epsilonValue, ir, currentSeed, targetView, iterNum, obj, ...
                                    sum(neighborTime(isfinite(neighborTime))), elapsedTime, qualityScores, ...
                                    fusionInfo.alignmentErrors, fusionInfo.jointScores, fusionInfo.weights, ...
                                    metricMean, metricStd, status, errorMessage);

                                comboACC(ir, 1) = metricMean(1);
                                comboTime(ir, 1) = elapsedTime;
                                comboWeights(ir, :) = fusionInfo.weights(:)';
                                comboAlignmentErrors(ir, :) = fusionInfo.alignmentErrors(:)';

                                if strcmp(status, 'success')
                                    fprintf(['搜索 %4d/%4d | bicPenalty=%-5g | minNode=%-3d | kmIter=%-3d | ' ...
                                        'beta=%-8g | lambda=%-8g | rho=%.2f | tauS=%-6g | ' ...
                                        'repeat=%d/%d | seed=%d | ACC=%.6f | Time=%.2fs\n'], ...
                                        searchIdx, totalSearchNum, bicPenalty, minNodeSize, kmeansMaxIter, ...
                                        beta, lambda, rho, tauS, ir, searchOptions.repeatNum, ...
                                        currentSeed, metricMean(1), elapsedTime);

                                    if metricMean(1) > bestResult.ACC || ...
                                            (abs(metricMean(1) - bestResult.ACC) <= eps && elapsedTime < bestResult.elapsedTime)
                                        bestResult = searchRecords(searchIdx);
                                    end
                                else
                                    fprintf(['搜索 %4d/%4d | bicPenalty=%-5g | minNode=%-3d | kmIter=%-3d | ' ...
                                        'beta=%-8g | lambda=%-8g | rho=%.2f | tauS=%-6g | ' ...
                                        'repeat=%d/%d | seed=%d | 失败 | Time=%.2fs | 错误=%s\n'], ...
                                        searchIdx, totalSearchNum, bicPenalty, minNodeSize, kmeansMaxIter, ...
                                        beta, lambda, rho, tauS, ir, searchOptions.repeatNum, ...
                                        currentSeed, elapsedTime, errorMessage);
                                end
                            end

                            comboSummary(comboIdx) = build_combo_summary(comboSummary(comboIdx), ...
                                bicPenalty, minNodeSize, kmeansMaxIter, beta, lambda, rho, tauS, ...
                                comboACC, comboTime, comboWeights, comboAlignmentErrors);

                            fprintf(['组合汇总 %3d/%3d | bicPenalty=%-5g | minNode=%-3d | kmIter=%-3d | ' ...
                                'beta=%-8g | lambda=%-8g | rho=%.2f | tauS=%-6g | ' ...
                                '最佳ACC=%.6f | 平均ACC=%.6f | 平均耗时=%.2fs\n'], ...
                                comboIdx, comboCount, bicPenalty, minNodeSize, kmeansMaxIter, ...
                                beta, lambda, rho, tauS, comboSummary(comboIdx).bestACC, ...
                                comboSummary(comboIdx).meanACC, comboSummary(comboIdx).meanTime);
                        end
                    end
                end
            end
        end
    end
end

searchRecords = searchRecords(1:searchIdx);
comboSummary = comboSummary(1:comboIdx);
searchTable = struct2table(searchRecords, 'AsArray', true);
comboTable = struct2table(comboSummary, 'AsArray', true);

if searchOptions.saveResult
    save_search_result(searchOptions.resultFilePath, datasetInfo, searchConfig, ...
        searchRecords, comboSummary, bestResult, searchTable, comboTable);
    fprintf('完整搜索结果已保存至：%s\n', searchOptions.resultFilePath);
end

if isfinite(bestResult.ACC)
    fprintf(['\n最优参数组合：bicPenalty=%g | minNodeSize=%d | kmeansMaxIter=%d | ' ...
        'beta=%g | lambda=%g | rho=%.2f | tauS=%g | ACC=%.6f | NMI=%.6f | seed=%d\n'], ...
        bestResult.bicPenalty, bestResult.minNodeSize, bestResult.kmeansMaxIter, ...
        bestResult.beta, bestResult.lambda, bestResult.rho, bestResult.tauS, ...
        bestResult.ACC, bestResult.NMI, bestResult.seed);
else
    warning('所有参数组合均搜索失败，请检查数据集、随机种子或搜索网格范围。');
end
end


function values = normalize_metric_vector(values, expectedLength, fieldName, allowScalarStd)
% NORMALIZE_METRIC_VECTOR 规范化评价指标向量长度。

if isempty(values)
    values = nan(1, expectedLength);
    return;
end

values = values(:)';
if numel(values) == expectedLength
    return;
end
if allowScalarStd && isscalar(values)
    values = zeros(1, expectedLength);
    return;
end

error('%s 的长度应为 %d，当前长度为 %d。', fieldName, expectedLength, numel(values));
end


function searchOptions = normalize_search_options(searchOptions)
% NORMALIZE_SEARCH_OPTIONS 规范化搜索配置。

if ~isstruct(searchOptions)
    error('searchOptions 必须是结构体。');
end

searchOptions = ensure_option(searchOptions, 'betaList', [10, 100, 1000]);
searchOptions = ensure_option(searchOptions, 'lambdaList', [1e3, 1e4, 1e5]);
searchOptions = ensure_option(searchOptions, 'rhoList', [0.25, 0.50, 0.75]);
searchOptions = ensure_option(searchOptions, 'tauSList', [0.1, 1, 10]);
searchOptions = ensure_option(searchOptions, 'bicPenaltyList', [0.1, 1, 10]);
searchOptions = ensure_option(searchOptions, 'minNodeSizeList', [5, 20, 50]);
searchOptions = ensure_option(searchOptions, 'kmeansMaxIterList', 10);
searchOptions = ensure_option(searchOptions, 'epsilonValue', 1e-8);
searchOptions = ensure_option(searchOptions, 'repeatNum', 1);
searchOptions = ensure_option(searchOptions, 'baseSeed', 1);
searchOptions = ensure_option(searchOptions, 'labelFieldCandidates', {'Y', 'y', 'gnd', 'gt', 'truth', 'label', 'labels'});
searchOptions = ensure_option(searchOptions, 'evaluationOptions', struct( ...
    'numRuns', 10, ...
    'kmeansMaxIter', 100, ...
    'kmeansReplicates', 3, ...
    'useParallel', 'auto'));
searchOptions = ensure_option(searchOptions, 'autoTransposeViews', true);
searchOptions = ensure_option(searchOptions, 'saveResult', true);
searchOptions = ensure_option(searchOptions, 'resultFilePath', '');

searchOptions.betaList = double(searchOptions.betaList(:)');
searchOptions.lambdaList = double(searchOptions.lambdaList(:)');
searchOptions.rhoList = double(searchOptions.rhoList(:)');
searchOptions.tauSList = double(searchOptions.tauSList(:)');
searchOptions.bicPenaltyList = double(searchOptions.bicPenaltyList(:)');
searchOptions.minNodeSizeList = double(searchOptions.minNodeSizeList(:)');
searchOptions.kmeansMaxIterList = double(searchOptions.kmeansMaxIterList(:)');
searchOptions.autoTransposeViews = logical(searchOptions.autoTransposeViews);
searchOptions.saveResult = logical(searchOptions.saveResult);
end


function structValue = ensure_option(structValue, fieldName, defaultValue)
% ENSURE_OPTION 为缺失字段设置默认值。

if ~isfield(structValue, fieldName) || isempty(structValue.(fieldName))
    structValue.(fieldName) = defaultValue;
end
end


function validate_top_level_inputs(datasetFile, searchOptions)
% VALIDATE_TOP_LEVEL_INPUTS 校验入口参数。

if ~(ischar(datasetFile) || (isstring(datasetFile) && isscalar(datasetFile)))
    error('datasetFile 必须是字符向量或字符串标量。');
end
validate_positive_vector(searchOptions.betaList, 'betaList');
validate_positive_vector(searchOptions.lambdaList, 'lambdaList');
validate_positive_vector(searchOptions.tauSList, 'tauSList');
validate_positive_vector(searchOptions.bicPenaltyList, 'bicPenaltyList');
validate_bounded_vector(searchOptions.rhoList, 0, 1, 'rhoList');
validate_integer_vector(searchOptions.minNodeSizeList, 2, 'minNodeSizeList');
validate_integer_vector(searchOptions.kmeansMaxIterList, 1, 'kmeansMaxIterList');
validate_positive_scalar(searchOptions.epsilonValue, 'epsilonValue');
validate_integer_scalar(searchOptions.repeatNum, 1, 'repeatNum');
validate_integer_scalar(searchOptions.baseSeed, -Inf, 'baseSeed');
if ~iscell(searchOptions.labelFieldCandidates) || isempty(searchOptions.labelFieldCandidates)
    error('labelFieldCandidates 必须是非空 cell 数组。');
end
if ~isstruct(searchOptions.evaluationOptions)
    error('evaluationOptions 必须是结构体。');
end
if ~(ischar(searchOptions.resultFilePath) || ...
        (isstring(searchOptions.resultFilePath) && isscalar(searchOptions.resultFilePath)))
    error('resultFilePath 必须是字符向量或字符串标量。');
end
end


function validate_positive_vector(values, fieldName)
% VALIDATE_POSITIVE_VECTOR 校验正数向量。

if isempty(values) || ~isnumeric(values) || any(~isfinite(values)) || any(values <= 0)
    error('%s 必须是非空正数向量。', fieldName);
end
end


function validate_bounded_vector(values, lowerBound, upperBound, fieldName)
% VALIDATE_BOUNDED_VECTOR 校验有界数值向量。

if isempty(values) || ~isnumeric(values) || any(~isfinite(values)) || ...
        any(values < lowerBound) || any(values > upperBound)
    error('%s 必须是位于 [%g, %g] 的非空数值向量。', fieldName, lowerBound, upperBound);
end
end


function validate_integer_vector(values, minValue, fieldName)
% VALIDATE_INTEGER_VECTOR 校验整数向量。

if isempty(values) || ~isnumeric(values) || any(~isfinite(values)) || ...
        any(values < minValue) || any(values ~= floor(values))
    error('%s 必须是大于等于 %d 的非空整数向量。', fieldName, minValue);
end
end


function validate_positive_scalar(value, fieldName)
% VALIDATE_POSITIVE_SCALAR 校验正标量。

if ~isscalar(value) || ~isnumeric(value) || ~isfinite(value) || value <= 0
    error('%s 必须是有限正数。', fieldName);
end
end


function validate_integer_scalar(value, minValue, fieldName)
% VALIDATE_INTEGER_SCALAR 校验整数标量。

if ~isscalar(value) || ~isnumeric(value) || ~isfinite(value) || ...
        value ~= floor(value) || value < minValue
    error('%s 必须是大于等于 %g 的整数。', fieldName, minValue);
end
end


function [X, Y, datasetInfo] = load_multiview_dataset(datasetDir, datasetFile, searchOptions)
% LOAD_MULTIVIEW_DATASET 加载并校验多视图数据集。

datasetPath = fullfile(datasetDir, char(string(datasetFile)));
if exist(datasetPath, 'file') ~= 2
    error('未找到数据集文件：%s。请确认 datasetFile 是否正确。', datasetPath);
end

datasetStruct = load(datasetPath);
if ~isfield(datasetStruct, 'X')
    error('数据集 %s 中缺少变量 X，无法继续运行。', datasetFile);
end

X = datasetStruct.X;
if ~iscell(X) || isempty(X)
    error('数据集 %s 中的 X 必须是非空 cell 数组。', datasetFile);
end
X = X(:);

labelField = resolve_label_field(datasetStruct, searchOptions.labelFieldCandidates, datasetFile, X);
Y = double(datasetStruct.(labelField)(:));
[X, orientationSummary] = maybe_transpose_views(X, Y, datasetFile, searchOptions.autoTransposeViews);
[X, Y] = validate_multiview_data(X, Y, datasetFile);

datasetInfo = struct();
datasetInfo.datasetFile = char(string(datasetFile));
datasetInfo.datasetPath = datasetPath;
datasetInfo.labelField = labelField;
datasetInfo.sampleNum = numel(Y);
datasetInfo.viewNum = numel(X);
datasetInfo.classNum = numel(unique(Y));
datasetInfo.orientationSummary = orientationSummary;
end


function labelField = resolve_label_field(datasetStruct, labelFieldCandidates, datasetFile, X)
% RESOLVE_LABEL_FIELD 自动解析标签字段名。

for i = 1:numel(labelFieldCandidates)
    candidate = labelFieldCandidates{i};
    if isfield(datasetStruct, candidate)
        value = datasetStruct.(candidate);
        if isnumeric(value) && isvector(value) && ~isempty(value)
            labelField = candidate;
            return;
        end
    end
end

fieldList = fieldnames(datasetStruct);
sampleNumCandidates = unique([size(X{1}, 1), size(X{1}, 2)]);
for i = 1:numel(fieldList)
    currentField = fieldList{i};
    if strcmp(currentField, 'X')
        continue;
    end
    value = datasetStruct.(currentField);
    if isnumeric(value) && isvector(value) && ~isempty(value) && ...
            any(numel(value) == sampleNumCandidates)
        labelField = currentField;
        return;
    end
end

error(['数据集 %s 中未找到可识别的标签字段。', ...
    '请检查变量名，或将字段名加入 labelFieldCandidates。'], datasetFile);
end


function [X, summaryText] = maybe_transpose_views(X, Y, datasetFile, autoTransposeViews)
% MAYBE_TRANSPOSE_VIEWS 将 d x n 视图在内存中转为 n x d。

sampleNum = numel(Y);
summaryParts = cell(numel(X), 1);
summaryCount = 0;

for iv = 1:numel(X)
    Xi = X{iv};
    if isempty(Xi) || ~(isnumeric(Xi) || islogical(Xi)) || ~ismatrix(Xi)
        error('数据集 %s 的第 %d 个视图必须是非空二维数值矩阵。', datasetFile, iv);
    end

    if size(Xi, 1) == sampleNum
        X{iv} = Xi;
    elseif autoTransposeViews && size(Xi, 2) == sampleNum
        X{iv} = Xi';
        summaryCount = summaryCount + 1;
        summaryParts{summaryCount} = sprintf('X{%d}: %dx%d -> %dx%d', ...
            iv, size(Xi, 1), size(Xi, 2), size(X{iv}, 1), size(X{iv}, 2));
    else
        error(['数据集 %s 的第 %d 个视图样本方向无法匹配标签长度：', ...
            'size=[%d,%d], numel(Y)=%d。'], ...
            datasetFile, iv, size(Xi, 1), size(Xi, 2), sampleNum);
    end
end

if summaryCount == 0
    summaryText = '未触发视图方向修正';
else
    summaryText = strjoin(summaryParts(1:summaryCount), '；');
end
end


function [X, Y] = validate_multiview_data(X, Y, datasetFile)
% VALIDATE_MULTIVIEW_DATA 对多视图数据执行基本输入检查。

if isempty(Y) || ~isnumeric(Y) || ~isvector(Y)
    error('数据集 %s 中的标签必须是非空数值向量。', datasetFile);
end
if any(~isfinite(Y))
    error('数据集 %s 中的标签包含 NaN 或 Inf，请先检查数据。', datasetFile);
end

sampleNum = numel(Y);
for iv = 1:numel(X)
    Xi = X{iv};
    if isempty(Xi) || ~(isnumeric(Xi) || islogical(Xi))
        error('数据集 %s 的第 %d 个视图必须是非空数值矩阵。', datasetFile, iv);
    end
    if size(Xi, 1) ~= sampleNum
        error('数据集 %s 的第 %d 个视图样本数与标签长度不一致。', datasetFile, iv);
    end
    if any(~isfinite(Xi(:)))
        error('数据集 %s 的第 %d 个视图包含 NaN 或 Inf，请先检查数据。', datasetFile, iv);
    end
    X{iv} = double(Xi);
end

if numel(unique(Y)) < 2
    error('数据集 %s 的标签类别数小于 2，无法进行聚类评价。', datasetFile);
end
end


function [thetaAll, qualityScores, neighborTime] = precompute_neighbor_statistics(X, Y, neighborOptions)
% PRECOMPUTE_NEIGHBOR_STATISTICS 预计算指定 BIC 参数下的锚点与质量分数。

viewNum = numel(X);
thetaAll = cell(viewNum, 1);
qualityScores = nan(viewNum, 1);
neighborTime = nan(viewNum, 1);

for iv = 1:viewNum
    [~, timeNeighbor, ~, object, theta] = Neighbor(X{iv}, Y, neighborOptions);
    thetaAll{iv, 1} = theta;
    qualityScores(iv, 1) = sum(object);
    neighborTime(iv, 1) = timeNeighbor;
end
end


function fusionInfo = create_empty_fusion_info(viewNum, rho, tauS, epsilonValue)
% CREATE_EMPTY_FUSION_INFO 创建融合信息占位结构体。

fusionInfo = struct();
fusionInfo.mode = 'quality_alignment_weighted';
fusionInfo.targetView = NaN;
fusionInfo.qualityScores = nan(viewNum, 1);
fusionInfo.alignmentErrors = nan(viewNum, 1);
fusionInfo.normalizedQualityScores = nan(viewNum, 1);
fusionInfo.normalizedAlignmentErrors = nan(viewNum, 1);
fusionInfo.jointScores = nan(viewNum, 1);
fusionInfo.weights = nan(viewNum, 1);
fusionInfo.rho = rho;
fusionInfo.tauS = tauS;
fusionInfo.epsilon = epsilonValue;
end


function searchConfig = build_search_config(datasetInfo, searchOptions, totalSearchNum, comboCount)
% BUILD_SEARCH_CONFIG 组织搜索配置。

searchConfig = struct();
searchConfig.datasetFile = datasetInfo.datasetFile;
searchConfig.datasetPath = datasetInfo.datasetPath;
searchConfig.labelField = datasetInfo.labelField;
searchConfig.sampleNum = datasetInfo.sampleNum;
searchConfig.viewNum = datasetInfo.viewNum;
searchConfig.classNum = datasetInfo.classNum;
searchConfig.orientationSummary = datasetInfo.orientationSummary;
searchConfig.betaList = searchOptions.betaList;
searchConfig.lambdaList = searchOptions.lambdaList;
searchConfig.rhoList = searchOptions.rhoList;
searchConfig.tauSList = searchOptions.tauSList;
searchConfig.bicPenaltyList = searchOptions.bicPenaltyList;
searchConfig.minNodeSizeList = searchOptions.minNodeSizeList;
searchConfig.kmeansMaxIterList = searchOptions.kmeansMaxIterList;
searchConfig.epsilonValue = searchOptions.epsilonValue;
searchConfig.repeatNum = searchOptions.repeatNum;
searchConfig.baseSeed = searchOptions.baseSeed;
searchConfig.evaluationOptions = searchOptions.evaluationOptions;
searchConfig.autoTransposeViews = searchOptions.autoTransposeViews;
searchConfig.totalSearchNum = totalSearchNum;
searchConfig.comboCount = comboCount;
searchConfig.generatedAt = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
searchConfig.neighborPrecomputeMode = 'per BIC-LR-HBNC parameter combination';
end


function record = create_empty_record(metricNames, viewNum)
% CREATE_EMPTY_RECORD 创建单次搜索结果结构体模板。

record = struct( ...
    'datasetFile', '', ...
    'labelField', '', ...
    'sampleNum', NaN, ...
    'viewNum', viewNum, ...
    'classNum', NaN, ...
    'orientationSummary', '', ...
    'bicPenalty', NaN, ...
    'minNodeSize', NaN, ...
    'kmeansMaxIter', NaN, ...
    'beta', NaN, ...
    'lambda', NaN, ...
    'rho', NaN, ...
    'tauS', NaN, ...
    'epsilonValue', NaN, ...
    'repeatId', NaN, ...
    'seed', NaN, ...
    'targetView', NaN, ...
    'iterNum', NaN, ...
    'finalObj', NaN, ...
    'neighborTime', NaN, ...
    'elapsedTime', NaN, ...
    'status', '', ...
    'errorMessage', '', ...
    'qualityScores', nan(1, viewNum), ...
    'qualityScoresText', '', ...
    'alignmentErrors', nan(1, viewNum), ...
    'alignmentErrorsText', '', ...
    'jointScores', nan(1, viewNum), ...
    'jointScoresText', '', ...
    'viewWeights', nan(1, viewNum), ...
    'viewWeightsText', '');

for i = 1:numel(metricNames)
    record.(metricNames{i}) = NaN;
    record.([metricNames{i}, 'Std']) = NaN;
end
for iv = 1:viewNum
    record.(sprintf('quality_v%d', iv)) = NaN;
    record.(sprintf('align_v%d', iv)) = NaN;
    record.(sprintf('score_v%d', iv)) = NaN;
    record.(sprintf('weight_v%d', iv)) = NaN;
end
end


function record = build_search_record(datasetInfo, metricNames, viewNum, bicPenalty, minNodeSize, ...
    kmeansMaxIter, beta, lambda, rho, tauS, epsilonValue, repeatId, seed, targetView, ...
    iterNum, obj, neighborTime, elapsedTime, qualityScores, alignmentErrors, jointScores, ...
    viewWeights, metricMean, metricStd, status, errorMessage)
% BUILD_SEARCH_RECORD 组织单次搜索结果。

record = create_empty_record(metricNames, viewNum);
record.datasetFile = datasetInfo.datasetFile;
record.labelField = datasetInfo.labelField;
record.sampleNum = datasetInfo.sampleNum;
record.classNum = datasetInfo.classNum;
record.orientationSummary = datasetInfo.orientationSummary;
record.bicPenalty = bicPenalty;
record.minNodeSize = minNodeSize;
record.kmeansMaxIter = kmeansMaxIter;
record.beta = beta;
record.lambda = lambda;
record.rho = rho;
record.tauS = tauS;
record.epsilonValue = epsilonValue;
record.repeatId = repeatId;
record.seed = seed;
record.targetView = targetView;
record.iterNum = iterNum;
if isempty(obj)
    record.finalObj = NaN;
else
    record.finalObj = obj(end);
end
record.neighborTime = neighborTime;
record.elapsedTime = elapsedTime;
record.status = status;
record.errorMessage = errorMessage;
record.qualityScores = qualityScores(:)';
record.qualityScoresText = vector_to_text(qualityScores);
record.alignmentErrors = alignmentErrors(:)';
record.alignmentErrorsText = vector_to_text(alignmentErrors);
record.jointScores = jointScores(:)';
record.jointScoresText = vector_to_text(jointScores);
record.viewWeights = viewWeights(:)';
record.viewWeightsText = vector_to_text(viewWeights);

for i = 1:numel(metricNames)
    record.(metricNames{i}) = metricMean(i);
    record.([metricNames{i}, 'Std']) = metricStd(i);
end
for iv = 1:viewNum
    record.(sprintf('quality_v%d', iv)) = qualityScores(iv);
    record.(sprintf('align_v%d', iv)) = alignmentErrors(iv);
    record.(sprintf('score_v%d', iv)) = jointScores(iv);
    record.(sprintf('weight_v%d', iv)) = viewWeights(iv);
end
end


function combo = create_empty_combo_summary(viewNum)
% CREATE_EMPTY_COMBO_SUMMARY 创建参数组合汇总模板。

combo = struct( ...
    'bicPenalty', NaN, ...
    'minNodeSize', NaN, ...
    'kmeansMaxIter', NaN, ...
    'beta', NaN, ...
    'lambda', NaN, ...
    'rho', NaN, ...
    'tauS', NaN, ...
    'bestACC', NaN, ...
    'meanACC', NaN, ...
    'stdACC', NaN, ...
    'bestTime', NaN, ...
    'meanTime', NaN, ...
    'meanAlignmentErrors', nan(1, viewNum), ...
    'meanAlignmentErrorsText', '', ...
    'meanWeights', nan(1, viewNum), ...
    'meanWeightsText', '');

for iv = 1:viewNum
    combo.(sprintf('mean_align_v%d', iv)) = NaN;
    combo.(sprintf('mean_weight_v%d', iv)) = NaN;
end
end


function combo = build_combo_summary(combo, bicPenalty, minNodeSize, kmeansMaxIter, ...
    beta, lambda, rho, tauS, comboACC, comboTime, comboWeights, comboAlignmentErrors)
% BUILD_COMBO_SUMMARY 组织参数组合汇总结果。

[bestACC, meanACC, stdACC] = compute_valid_statistics(comboACC, 'max');
[bestTime, meanTime] = compute_time_statistics(comboTime);
meanWeights = compute_mean_vector(comboWeights);
meanAlignmentErrors = compute_mean_vector(comboAlignmentErrors);

combo.bicPenalty = bicPenalty;
combo.minNodeSize = minNodeSize;
combo.kmeansMaxIter = kmeansMaxIter;
combo.beta = beta;
combo.lambda = lambda;
combo.rho = rho;
combo.tauS = tauS;
combo.bestACC = bestACC;
combo.meanACC = meanACC;
combo.stdACC = stdACC;
combo.bestTime = bestTime;
combo.meanTime = meanTime;
combo.meanAlignmentErrors = meanAlignmentErrors;
combo.meanAlignmentErrorsText = vector_to_text(meanAlignmentErrors);
combo.meanWeights = meanWeights;
combo.meanWeightsText = vector_to_text(meanWeights);
for iv = 1:numel(meanWeights)
    combo.(sprintf('mean_align_v%d', iv)) = meanAlignmentErrors(iv);
    combo.(sprintf('mean_weight_v%d', iv)) = meanWeights(iv);
end
end


function [bestValue, meanValue, stdValue] = compute_valid_statistics(values, mode)
% COMPUTE_VALID_STATISTICS 仅基于有限值计算统计量。

validValues = values(isfinite(values));
if isempty(validValues)
    bestValue = NaN;
    meanValue = NaN;
    stdValue = NaN;
    return;
end

if strcmp(mode, 'max')
    bestValue = max(validValues);
elseif strcmp(mode, 'min')
    bestValue = min(validValues);
else
    error('mode 必须为 ''max'' 或 ''min''。');
end
meanValue = mean(validValues);
stdValue = std(validValues, 1);
end


function [bestTime, meanTime] = compute_time_statistics(values)
% COMPUTE_TIME_STATISTICS 计算有限时间值的最小值和均值。

[bestTime, meanTime] = compute_valid_statistics(values, 'min');
end


function meanVector = compute_mean_vector(values)
% COMPUTE_MEAN_VECTOR 对每列有限值求均值。

if isempty(values)
    meanVector = [];
    return;
end

meanVector = nan(1, size(values, 2));
for iv = 1:size(values, 2)
    currentValues = values(:, iv);
    currentValues = currentValues(isfinite(currentValues));
    if ~isempty(currentValues)
        meanVector(iv) = mean(currentValues);
    end
end
end


function save_search_result(resultFilePath, datasetInfo, searchConfig, searchRecords, ...
    comboSummary, bestResult, searchTable, comboTable)
% SAVE_SEARCH_RESULT 保存搜索结果。

resultFilePath = char(string(resultFilePath));
resultDir = fileparts(resultFilePath);
if ~isempty(resultDir) && exist(resultDir, 'dir') ~= 7
    mkdir(resultDir);
end
save(resultFilePath, 'datasetInfo', 'searchConfig', 'searchRecords', ...
    'comboSummary', 'bestResult', 'searchTable', 'comboTable', '-v7.3');
end


function text = vector_to_text(values)
% VECTOR_TO_TEXT 将向量格式化为日志字符串。

if isempty(values) || all(~isfinite(values(:)))
    text = '[NaN]';
    return;
end

parts = cell(numel(values), 1);
for i = 1:numel(values)
    if isfinite(values(i))
        parts{i} = sprintf('v%d=%.6f', i, values(i));
    else
        parts{i} = sprintf('v%d=NaN', i);
    end
end
text = strjoin(parts, ', ');
end
