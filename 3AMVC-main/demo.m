%% DEMO 当前四超参数联合加权版本的运行示例
% 功能简介：
% 本脚本演示当前项目中 3.Y Quality-and-Alignment Aware Weighted Fusion
% 的基本运行方式。默认在 dataset/MFeat_2Views.mat 上运行，并显式给出
% 四个超参数 beta、lambda、rho、tauS 的配置入口。
%
% 输入参数说明：
% 本脚本无函数输入。请直接修改“用户可配置参数”区域中的数据集名、四个
% 超参数候选集、随机种子以及评价配置。
%
% 输出参数说明：
% 运行结束后，工作区将生成：
%   demoRecords - 每次运行的详细结果结构体数组
%   demoTable   - demoRecords 对应结果表
%   bestResult  - ACC 最优结果结构体
%   datasetInfo - 当前数据集信息结构体
%
% 维度说明：
% X 为 v x 1 或 1 x v 的 cell，每个视图为 n x d_v；
% Y 为 n x 1 标签向量。
%
% 注意事项：
% 1. 本脚本默认采用当前加权模式 quality_alignment_weighted。
% 2. Neighbor 结果与四个超参数无关，因此只会预计算一次。
% 3. 为兼顾速度与稳定性，demo 默认将聚类评价重复次数设为 10；若需更稳定
%    的统计结果，可增大 evaluationOptions.numRuns。
%
% See also algo_qp, aligned, Neighbor, myNMIACCwithmean

clear;
clc;
warning off;

%% 用户可配置参数
datasetFile = 'Caltech256.mat';
labelFieldCandidates = {'Y', 'y', 'gt', 'truth', 'label', 'labels'};

% 四个超参数：beta、lambda、rho、tauS
betaList = 80;
lambdaList = 1e4;
rhoList = 0.70;
tauSList = 1.0;

epsilonValue = 1e-8;
repeatNum = 1;
baseSeed = 1;
evaluationOptions = struct( ...
    'numRuns', 10, ...
    'kmeansMaxIter', 100, ...
    'kmeansReplicates', 3, ...
    'useParallel', 'auto');

%% 环境初始化
projectRoot = fileparts(mfilename('fullpath'));
datasetDir = fullfile(projectRoot, 'dataset');
addpath(genpath(projectRoot));

validate_demo_config(datasetFile, betaList, lambdaList, rhoList, tauSList, ...
    epsilonValue, repeatNum, baseSeed, labelFieldCandidates, evaluationOptions);
[X, Y, datasetInfo] = load_multiview_dataset(datasetDir, datasetFile, labelFieldCandidates);
k = datasetInfo.classNum;
viewNum = datasetInfo.viewNum;
metricNames = {'ACC', 'NMI', 'Purity', 'Fscore', 'Precision', 'Recall', 'AR', 'Entropy'};
totalRunNum = numel(betaList) * numel(lambdaList) * numel(rhoList) * numel(tauSList) * repeatNum;

fprintf('开始运行加权 demo：数据集=%s | 标签字段=%s | 样本数=%d | 视图数=%d | 类别数=%d\n', ...
    datasetInfo.datasetFile, datasetInfo.labelField, datasetInfo.sampleNum, ...
    datasetInfo.viewNum, datasetInfo.classNum);
fprintf('超参数网格：beta=%s | lambda=%s | rho=%s | tauS=%s | repeatNum=%d | baseSeed=%d\n', ...
    mat2str(betaList), mat2str(lambdaList), mat2str(rhoList), mat2str(tauSList), ...
    repeatNum, baseSeed);

[thetaAll, qualityScores, neighborTime] = precompute_neighbor_statistics(X, Y);
[~, targetView] = min(qualityScores);
baseFusionOptions = struct();
baseFusionOptions.mode = 'quality_alignment_weighted';
baseFusionOptions.qualityScores = qualityScores;
baseFusionOptions.epsilon = epsilonValue;

fprintf('Neighbor 预计算完成：targetView=%d | 质量分数=%s | 单视图耗时=%s\n', ...
    targetView, vector_to_text(qualityScores), vector_to_text(neighborTime));

demoRecords(totalRunNum, 1) = create_empty_demo_record(metricNames, viewNum);
bestResult = create_empty_demo_record(metricNames, viewNum);
bestResult.ACC = -inf;
runIdx = 0;

for ib = 1:numel(betaList)
    beta = betaList(ib);
    for il = 1:numel(lambdaList)
        lambda = lambdaList(il);
        for irho = 1:numel(rhoList)
            rho = rhoList(irho);
            for its = 1:numel(tauSList)
                tauS = tauSList(its);
                comboACC = nan(repeatNum, 1);
                comboTime = nan(repeatNum, 1);

                for ir = 1:repeatNum
                    currentSeed = baseSeed + ir - 1;
                    rng(currentSeed, 'twister');
                    tic;

                    status = 'success';
                    errorMessage = '';
                    iterNum = NaN;
                    obj = [];
                    metricMean = nan(1, numel(metricNames));
                    metricStd = nan(1, numel(metricNames));
                    fusionInfo = create_empty_fusion_info(viewNum, rho, tauS, epsilonValue);

                    try
                        fusionOptions = baseFusionOptions;
                        fusionOptions.rho = rho;
                        fusionOptions.tauS = tauS;

                        [U, ~, ~, iterNum, obj, fusionInfo] = algo_qp(X, Y, thetaAll, ...
                            beta, lambda, targetView, fusionOptions);

                        currentEvalOptions = evaluationOptions;
                        currentEvalOptions.baseSeed = currentSeed;
                        [metricMean, metricStd] = myNMIACCwithmean(U, Y, k, currentEvalOptions);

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
                    runIdx = runIdx + 1;
                    demoRecords(runIdx) = build_demo_record(datasetInfo, metricNames, viewNum, ...
                        beta, lambda, rho, tauS, epsilonValue, ir, currentSeed, targetView, ...
                        iterNum, obj, sum(neighborTime(isfinite(neighborTime))), elapsedTime, ...
                        qualityScores, fusionInfo.alignmentErrors, fusionInfo.jointScores, ...
                        fusionInfo.weights, metricMean, metricStd, status, errorMessage);

                    comboACC(ir) = metricMean(1);
                    comboTime(ir) = elapsedTime;

                    if strcmp(status, 'success')
                        fprintf(['运行 %3d/%3d | beta=%-8g | lambda=%-8g | rho=%.3f | tauS=%-6g | ' ...
                            'repeat=%d/%d | seed=%d | ACC=%.6f | Time=%.2fs\n'], ...
                            runIdx, totalRunNum, beta, lambda, rho, tauS, ir, repeatNum, ...
                            currentSeed, metricMean(1), elapsedTime);
                        fprintf('  质量分数: %s\n', vector_to_text(qualityScores));
                        fprintf('  对齐残差: %s\n', vector_to_text(fusionInfo.alignmentErrors));
                        fprintf('  联合得分: %s\n', vector_to_text(fusionInfo.jointScores));
                        fprintf('  视图权重: %s\n', vector_to_text(fusionInfo.weights));

                        if metricMean(1) > bestResult.ACC || ...
                                (abs(metricMean(1) - bestResult.ACC) <= eps && elapsedTime < bestResult.elapsedTime)
                            bestResult = demoRecords(runIdx);
                        end
                    else
                        fprintf(['运行 %3d/%3d | beta=%-8g | lambda=%-8g | rho=%.3f | tauS=%-6g | ' ...
                            'repeat=%d/%d | seed=%d | 失败 | Time=%.2fs | 错误=%s\n'], ...
                            runIdx, totalRunNum, beta, lambda, rho, tauS, ir, repeatNum, ...
                            currentSeed, elapsedTime, errorMessage);
                    end
                end

                fprintf(['组合汇总 | beta=%-8g | lambda=%-8g | rho=%.3f | tauS=%-6g | ' ...
                    '最佳ACC=%.6f | 平均ACC=%.6f | 平均耗时=%.2fs\n'], ...
                    beta, lambda, rho, tauS, max(comboACC), mean(comboACC), mean(comboTime));
            end
        end
    end
end

demoTable = struct2table(demoRecords, 'AsArray', true);

if isfinite(bestResult.ACC)
    fprintf(['\n最优结果：beta=%g | lambda=%g | rho=%.3f | tauS=%g | ' ...
        'ACC=%.6f | NMI=%.6f | Time=%.2fs | seed=%d\n'], ...
        bestResult.beta, bestResult.lambda, bestResult.rho, bestResult.tauS, ...
        bestResult.ACC, bestResult.NMI, bestResult.elapsedTime, bestResult.seed);
    fprintf('对应视图质量分数：%s\n', bestResult.qualityScoresText);
    fprintf('对应对齐残差：%s\n', bestResult.alignmentErrorsText);
    fprintf('对应联合得分：%s\n', bestResult.jointScoresText);
    fprintf('对应视图权重：%s\n', bestResult.viewWeightsText);
    fprintf(['其余指标：Purity=%.6f | Fscore=%.6f | Precision=%.6f | ' ...
        'Recall=%.6f | AR=%.6f | Entropy=%.6f\n'], ...
        bestResult.Purity, bestResult.Fscore, bestResult.Precision, ...
        bestResult.Recall, bestResult.AR, bestResult.Entropy);
else
    warning('demo 中所有参数组合均运行失败，请检查超参数范围或数据集内容。');
end


function validate_demo_config(datasetFile, betaList, lambdaList, rhoList, tauSList, ...
    epsilonValue, repeatNum, baseSeed, labelFieldCandidates, evaluationOptions)
% VALIDATE_DEMO_CONFIG 校验 demo 配置。

if ~(ischar(datasetFile) || (isstring(datasetFile) && isscalar(datasetFile)))
    error('datasetFile 必须是字符向量或字符串标量。');
end
if isempty(betaList) || ~isnumeric(betaList) || any(~isfinite(betaList)) || any(betaList <= 0)
    error('betaList 必须是非空正数向量。');
end
if isempty(lambdaList) || ~isnumeric(lambdaList) || any(~isfinite(lambdaList)) || any(lambdaList <= 0)
    error('lambdaList 必须是非空正数向量。');
end
if isempty(rhoList) || ~isnumeric(rhoList) || any(~isfinite(rhoList)) || any(rhoList < 0) || any(rhoList > 1)
    error('rhoList 必须是位于 [0, 1] 的非空数值向量。');
end
if isempty(tauSList) || ~isnumeric(tauSList) || any(~isfinite(tauSList)) || any(tauSList <= 0)
    error('tauSList 必须是非空正数向量。');
end
if ~isscalar(epsilonValue) || ~isnumeric(epsilonValue) || ~isfinite(epsilonValue) || epsilonValue <= 0
    error('epsilonValue 必须是有限正数。');
end
if ~isscalar(repeatNum) || repeatNum < 1 || repeatNum ~= floor(repeatNum)
    error('repeatNum 必须是大于等于 1 的整数。');
end
if ~isscalar(baseSeed) || ~isnumeric(baseSeed) || ~isfinite(baseSeed) || baseSeed ~= floor(baseSeed)
    error('baseSeed 必须是有限整数。');
end
if ~iscell(labelFieldCandidates) || isempty(labelFieldCandidates)
    error('labelFieldCandidates 必须是非空 cell 数组。');
end
if ~isstruct(evaluationOptions)
    error('evaluationOptions 必须是结构体。');
end
end


function [X, Y, datasetInfo] = load_multiview_dataset(datasetDir, datasetFile, labelFieldCandidates)
% LOAD_MULTIVIEW_DATASET 加载并校验多视图数据集。

datasetPath = fullfile(datasetDir, datasetFile);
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

labelField = resolve_label_field(datasetStruct, labelFieldCandidates, datasetFile);
Y = double(datasetStruct.(labelField)(:));

[X, Y] = validate_multiview_data(X, Y, datasetFile);

datasetInfo = struct();
datasetInfo.datasetFile = datasetFile;
datasetInfo.datasetPath = datasetPath;
datasetInfo.labelField = labelField;
datasetInfo.sampleNum = numel(Y);
datasetInfo.viewNum = numel(X);
datasetInfo.classNum = numel(unique(Y));
end


function labelField = resolve_label_field(datasetStruct, labelFieldCandidates, datasetFile)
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
if isfield(datasetStruct, 'X') && iscell(datasetStruct.X) && ~isempty(datasetStruct.X)
    sampleNum = size(datasetStruct.X{1}, 1);
    for i = 1:numel(fieldList)
        currentField = fieldList{i};
        if strcmp(currentField, 'X')
            continue;
        end
        value = datasetStruct.(currentField);
        if isnumeric(value) && isvector(value) && numel(value) == sampleNum && ~isempty(value)
            labelField = currentField;
            return;
        end
    end
end

error(['数据集 %s 中未找到可识别的标签字段。', ...
    '请检查变量名，或将字段名加入 labelFieldCandidates。'], datasetFile);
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
    if isempty(Xi)
        error('数据集 %s 的第 %d 个视图为空。', datasetFile, iv);
    end
    if ~(isnumeric(Xi) || islogical(Xi))
        error('数据集 %s 的第 %d 个视图必须是数值矩阵。', datasetFile, iv);
    end
    if size(Xi, 1) ~= sampleNum
        error(['数据集 %s 的第 %d 个视图样本数与标签长度不一致：', ...
            'size(X{%d},1)=%d, numel(Y)=%d。'], ...
            datasetFile, iv, iv, size(Xi, 1), sampleNum);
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


function [thetaAll, qualityScores, neighborTime] = precompute_neighbor_statistics(X, Y)
% PRECOMPUTE_NEIGHBOR_STATISTICS 预计算与四超参数无关的邻域结果。

viewNum = numel(X);
thetaAll = cell(viewNum, 1);
qualityScores = nan(viewNum, 1);
neighborTime = nan(viewNum, 1);
neighborOptions = struct('computeClusterMetric', false);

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


function record = create_empty_demo_record(metricNames, viewNum)
% CREATE_EMPTY_DEMO_RECORD 创建单次 demo 结果模板。

record = struct( ...
    'datasetFile', '', ...
    'labelField', '', ...
    'sampleNum', NaN, ...
    'viewNum', viewNum, ...
    'classNum', NaN, ...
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


function record = build_demo_record(datasetInfo, metricNames, viewNum, beta, lambda, rho, tauS, ...
    epsilonValue, repeatId, seed, targetView, iterNum, obj, neighborTime, elapsedTime, ...
    qualityScores, alignmentErrors, jointScores, viewWeights, metricMean, metricStd, ...
    status, errorMessage)
% BUILD_DEMO_RECORD 组织单次 demo 结果。

record = create_empty_demo_record(metricNames, viewNum);
record.datasetFile = datasetInfo.datasetFile;
record.labelField = datasetInfo.labelField;
record.sampleNum = datasetInfo.sampleNum;
record.classNum = datasetInfo.classNum;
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
