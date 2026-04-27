   %% GRID_SEARCH_CALTECH101_ALL 对 BIC-LR-HBNC + 四超参数联合加权执行网格搜索
% 功能简介：
% 默认对 dataset/Caltech101-all.mat 数据集搜索 BIC-LR-HBNC 的锚点选择参数
% 以及 beta、lambda、rho 和 tauS，并以 ACC 最大作为最优参数组合选择标准。
% 脚本保留当前仓库中已经完成的批量投影和并行评价等加速路径，同时支持在
% 不修改 .mat 文件本体的前提下，对新接入数据做内存级适配。
%
% 输入参数说明：
% 本脚本无函数输入。可直接修改“用户可配置参数”区域中的 BIC-LR-HBNC
% 搜索网格、融合搜索网格、随机种子和 adjustmentOptions；也可在命令行预先
% 定义同名变量后再运行脚本，以覆盖默认值。
%
% 输出参数说明：
% 运行结束后，工作区将生成：
%   searchRecords - 每一次参数搜索的详细结果结构体数组
%   searchTable   - searchRecords 对应的结果表
%   comboTable    - 参数组合汇总结果表
%   bestResult    - ACC 最优的搜索结果结构体
%   datasetInfo   - 当前数据集及内存级调整信息结构体
%   searchConfig  - 当前搜索配置结构体
%
% 维度说明：
% X 为 v x 1 或 1 x v 的 cell，每个视图为 n x d_v；
% Y 为 n x 1 标签向量。
%
% 注意事项：
% 1. 本脚本默认使用 BIC_LR_HBNC 替换原 HBNC，并启用当前加权模式
%    quality_alignment_weighted。
% 2. Neighbor 结果与四个融合超参数无关，但与 BIC-LR-HBNC 参数有关，因此
%    会按每组 BIC-LR-HBNC 参数预计算一次并在对应融合组合中复用。
% 3. Caltech101-all 含 6 个视图、102 个标签（包含 BACKGROUND_Google），默认保留
%    全部标签；若需在内存中移除背景类，可将 adjustmentOptions.removeBackgroundClass
%    改为 true。
% 4. 为了支持整夜运行，本脚本默认在当前目录持续保存检查点和最终结果到一个 .mat 文件。
%
% See also algo_qp, aligned, Neighbor, myNMIACCwithmean

clearvars -except datasetFile betaList lambdaList rhoList tauSList ...
    bicPenaltyList minNodeSizeList kmeansMaxIterList epsilonValue ...
    repeatNum baseSeed labelFieldCandidates adjustmentOptions evaluationOptions ...
    resultFilePath saveCheckpointEveryCombo
clc;
warning off;

%% 环境初始化
scriptFullPath = mfilename('fullpath');
if isempty(scriptFullPath)
    projectRoot = pwd;
else
    projectRoot = fileparts(scriptFullPath);
end
datasetDir = fullfile(projectRoot, 'dataset');
addpath(genpath(projectRoot));

%% 用户可配置参数
if ~exist('datasetFile', 'var') || isempty(datasetFile)
    datasetFile = 'Caltech101-all.mat';
end
if ~exist('betaList', 'var') || isempty(betaList)
    % Caltech101-all 默认使用数量级粗搜索，便于先定位有效参数区域。
    betaList = [10, 100, 1000];
end
if ~exist('lambdaList', 'var') || isempty(lambdaList)
    lambdaList = [1e3, 1e4, 1e5];
end
if ~exist('rhoList', 'var') || isempty(rhoList)
    rhoList = [0.25, 0.50, 0.75];
end
if ~exist('tauSList', 'var') || isempty(tauSList)
    tauSList = [0.1, 1, 10];
end
if ~exist('bicPenaltyList', 'var') || isempty(bicPenaltyList)
    bicPenaltyList = [0.1, 1, 10];
end
if ~exist('minNodeSizeList', 'var') || isempty(minNodeSizeList)
    minNodeSizeList = [10, 50, 100];
end
if ~exist('kmeansMaxIterList', 'var') || isempty(kmeansMaxIterList)
    kmeansMaxIterList = 10;
end
if ~exist('epsilonValue', 'var') || isempty(epsilonValue)
    epsilonValue = 1e-8;
end
if ~exist('repeatNum', 'var') || isempty(repeatNum)
    repeatNum = 1;
end
if ~exist('baseSeed', 'var') || isempty(baseSeed)
    baseSeed = 1;
end
if ~exist('labelFieldCandidates', 'var') || isempty(labelFieldCandidates)
    labelFieldCandidates = {'Y', 'y', 'gnd', 'gt', 'truth', 'label', 'labels'};
end
if ~exist('adjustmentOptions', 'var') || isempty(adjustmentOptions)
    adjustmentOptions = struct();
end
if ~exist('evaluationOptions', 'var') || isempty(evaluationOptions)
    evaluationOptions = struct( ...
        'numRuns', 8, ...
        'kmeansMaxIter', 100, ...
        'kmeansReplicates', 1, ...
        'useParallel', 'auto');
end
if ~exist('saveCheckpointEveryCombo', 'var') || isempty(saveCheckpointEveryCombo)
    saveCheckpointEveryCombo = true;
end
if ~exist('resultFilePath', 'var') || isempty(resultFilePath)
    timestampText = datestr(now, 'yyyymmdd_HHMMSS');
    safeDatasetName = sanitize_name_for_filename(datasetFile);
    resultFilePath = fullfile(projectRoot, ...
        sprintf('grid_search_%s_bic_lr_hbnc_results_%s.mat', safeDatasetName, timestampText));
end

adjustmentOptions = normalize_adjustment_options(adjustmentOptions);
validate_search_config(datasetFile, betaList, lambdaList, rhoList, tauSList, ...
    bicPenaltyList, minNodeSizeList, kmeansMaxIterList, epsilonValue, repeatNum, ...
    baseSeed, labelFieldCandidates, adjustmentOptions, evaluationOptions, resultFilePath, ...
    saveCheckpointEveryCombo);
[X, Y, datasetInfo] = load_multiview_dataset_with_adjustment(datasetDir, datasetFile, ...
    labelFieldCandidates, adjustmentOptions);
k = datasetInfo.classNum;
viewNum = datasetInfo.viewNum;
metricNames = {'ACC', 'NMI', 'Purity', 'Fscore', 'Precision', 'Recall', 'AR', 'Entropy'};
comboCount = numel(bicPenaltyList) * numel(minNodeSizeList) * ...
    numel(kmeansMaxIterList) * numel(betaList) * numel(lambdaList) * ...
    numel(rhoList) * numel(tauSList);
totalSearchNum = comboCount * repeatNum;

fprintf('开始网格搜索：数据集=%s | 数据集别名=%s | 标签字段=%s\n', ...
    datasetInfo.datasetFile, datasetInfo.datasetName, datasetInfo.labelField);
fprintf('原始样本数=%d | 原始类别数=%d | 调整后样本数=%d | 调整后视图数=%d | 调整后类别数=%d\n', ...
    datasetInfo.originalSampleNum, datasetInfo.originalClassNum, datasetInfo.sampleNum, ...
    datasetInfo.viewNum, datasetInfo.classNum);
fprintf('内存级数据调整：%s\n', datasetInfo.adjustmentSummary);
fprintf('搜索网格：beta=%s | lambda=%s | rho=%s | tauS=%s | repeatNum=%d | baseSeed=%d\n', ...
    mat2str(betaList), mat2str(lambdaList), mat2str(rhoList), ...
    mat2str(tauSList), repeatNum, baseSeed);
fprintf('BIC-LR-HBNC 网格：bicPenalty=%s | minNodeSize=%s | kmeansMaxIter=%s\n', ...
    mat2str(bicPenaltyList), mat2str(minNodeSizeList), mat2str(kmeansMaxIterList));
fprintf('结果文件：%s\n', resultFilePath);

searchConfig = build_search_config(datasetInfo, betaList, lambdaList, rhoList, tauSList, ...
    bicPenaltyList, minNodeSizeList, kmeansMaxIterList, epsilonValue, repeatNum, ...
    baseSeed, adjustmentOptions, evaluationOptions, resultFilePath, saveCheckpointEveryCombo);

searchRecords(totalSearchNum, 1) = create_empty_record(metricNames, viewNum);
bestResult = create_empty_record(metricNames, viewNum);
bestResult.ACC = -inf;

comboSummary = repmat(create_empty_combo_summary(viewNum), comboCount, 1);
searchIdx = 0;
comboIdx = 0;

save_search_checkpoint(resultFilePath, datasetInfo, searchConfig, searchRecords, searchIdx, ...
    comboSummary, comboIdx, bestResult, false);

for ibic = 1:numel(bicPenaltyList)
    bicPenalty = bicPenaltyList(ibic);
    for imn = 1:numel(minNodeSizeList)
        minNodeSize = minNodeSizeList(imn);
        for ikm = 1:numel(kmeansMaxIterList)
            kmeansMaxIter = kmeansMaxIterList(ikm);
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
            baseFusionOptions.epsilon = epsilonValue;

            fprintf(['BIC-LR-HBNC 预计算完成：bicPenalty=%g | minNodeSize=%d | ' ...
                'kmeansMaxIter=%d | targetView=%d | 质量分数=%s | 单视图耗时=%s\n'], ...
                bicPenalty, minNodeSize, kmeansMaxIter, targetView, ...
                vector_to_text(qualityScores), vector_to_text(neighborTime));

            for ib = 1:numel(betaList)
                beta = betaList(ib);
                for il = 1:numel(lambdaList)
                    lambda = lambdaList(il);
                    for irho = 1:numel(rhoList)
                        rho = rhoList(irho);
                        for its = 1:numel(tauSList)
                            tauS = tauSList(its);
                comboIdx = comboIdx + 1;
                comboACC = nan(repeatNum, 1);
                comboTime = nan(repeatNum, 1);
                comboWeights = nan(repeatNum, viewNum);
                comboAlignmentErrors = nan(repeatNum, viewNum);

                for ir = 1:repeatNum
                    currentSeed = baseSeed + ir - 1;
                    rng(currentSeed, 'twister');
                    tic;

                    iterNum = NaN;
                    obj = [];
                    metricMean = nan(1, numel(metricNames));
                    metricStd = nan(1, numel(metricNames));
                    fusionInfo = create_empty_fusion_info(viewNum, rho, tauS, epsilonValue);
                    status = 'success';
                    errorMessage = '';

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
                    searchIdx = searchIdx + 1;
                    searchRecords(searchIdx) = build_search_record(datasetInfo, metricNames, viewNum, ...
                        bicPenalty, minNodeSize, kmeansMaxIter, beta, lambda, rho, tauS, ...
                        epsilonValue, ir, currentSeed, targetView, iterNum, obj, ...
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
                            beta, lambda, rho, tauS, ...
                            ir, repeatNum, currentSeed, metricMean(1), elapsedTime);
                        fprintf('  质量分数: %s\n', vector_to_text(qualityScores));
                        fprintf('  对齐残差: %s\n', vector_to_text(fusionInfo.alignmentErrors));
                        fprintf('  联合得分: %s\n', vector_to_text(fusionInfo.jointScores));
                        fprintf('  视图权重: %s\n', vector_to_text(fusionInfo.weights));

                        if metricMean(1) > bestResult.ACC || ...
                                (abs(metricMean(1) - bestResult.ACC) <= eps && elapsedTime < bestResult.elapsedTime)
                            bestResult = searchRecords(searchIdx);
                        end
                    else
                        fprintf(['搜索 %4d/%4d | bicPenalty=%-5g | minNode=%-3d | kmIter=%-3d | ' ...
                            'beta=%-8g | lambda=%-8g | rho=%.2f | tauS=%-6g | ' ...
                            'repeat=%d/%d | seed=%d | 失败 | Time=%.2fs | 错误=%s\n'], ...
                            searchIdx, totalSearchNum, bicPenalty, minNodeSize, kmeansMaxIter, ...
                            beta, lambda, rho, tauS, ...
                            ir, repeatNum, currentSeed, elapsedTime, errorMessage);
                    end
                end

                comboSummary(comboIdx) = build_combo_summary(comboSummary(comboIdx), ...
                    bicPenalty, minNodeSize, kmeansMaxIter, beta, lambda, rho, tauS, ...
                    comboACC, comboTime, comboWeights, comboAlignmentErrors);

                fprintf(['组合汇总 %3d/%3d | bicPenalty=%-5g | minNode=%-3d | kmIter=%-3d | ' ...
                    'beta=%-8g | lambda=%-8g | rho=%.2f | tauS=%-6g | ' ...
                    '最佳ACC=%.6f | 平均ACC=%.6f | 平均耗时=%.2fs\n'], ...
                    comboIdx, comboCount, bicPenalty, minNodeSize, kmeansMaxIter, beta, lambda, ...
                    rho, tauS, comboSummary(comboIdx).bestACC, ...
                    comboSummary(comboIdx).meanACC, comboSummary(comboIdx).meanTime);
                fprintf('  平均对齐残差: %s\n', comboSummary(comboIdx).meanAlignmentErrorsText);
                fprintf('  平均视图权重: %s\n', comboSummary(comboIdx).meanWeightsText);
                if saveCheckpointEveryCombo
                    save_search_checkpoint(resultFilePath, datasetInfo, searchConfig, searchRecords, ...
                        searchIdx, comboSummary, comboIdx, bestResult, false);
                    fprintf('  检查点已保存：%s\n', resultFilePath);
                end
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
save_search_checkpoint(resultFilePath, datasetInfo, searchConfig, searchRecords, searchIdx, ...
    comboSummary, comboIdx, bestResult, true, searchTable, comboTable);

if isfinite(bestResult.ACC)
    fprintf(['\n最优参数组合：bicPenalty=%g | minNodeSize=%d | kmeansMaxIter=%d | ' ...
        'beta=%g | lambda=%g | rho=%.2f | tauS=%g | ' ...
        'ACC=%.6f | NMI=%.6f | Time=%.2fs | seed=%d\n'], ...
        bestResult.bicPenalty, bestResult.minNodeSize, bestResult.kmeansMaxIter, ...
        bestResult.beta, bestResult.lambda, bestResult.rho, bestResult.tauS, ...
        bestResult.ACC, bestResult.NMI, bestResult.elapsedTime, bestResult.seed);
    fprintf('数据调整摘要：%s\n', bestResult.adjustmentSummary);
    fprintf('对应视图质量分数：%s\n', bestResult.qualityScoresText);
    fprintf('对应对齐残差：%s\n', bestResult.alignmentErrorsText);
    fprintf('对应联合得分：%s\n', bestResult.jointScoresText);
    fprintf('对应视图权重：%s\n', bestResult.viewWeightsText);
    fprintf(['其余指标：Purity=%.6f | Fscore=%.6f | Precision=%.6f | ' ...
        'Recall=%.6f | AR=%.6f | Entropy=%.6f\n'], ...
        bestResult.Purity, bestResult.Fscore, bestResult.Precision, ...
        bestResult.Recall, bestResult.AR, bestResult.Entropy);
    fprintf('完整搜索结果已保存至：%s\n', resultFilePath);
else
    warning('所有参数组合均搜索失败，请检查数据集、随机种子或搜索网格范围。结果文件：%s', ...
        resultFilePath);
end


function adjustmentOptions = normalize_adjustment_options(adjustmentOptions)
% NORMALIZE_ADJUSTMENT_OPTIONS 规范化 Caltech101-all 的内存级数据调整配置。

if ~isstruct(adjustmentOptions)
    error('adjustmentOptions 必须是结构体。');
end

adjustmentOptions = ensure_default_field(adjustmentOptions, 'removeBackgroundClass', false);
adjustmentOptions = ensure_default_field(adjustmentOptions, 'backgroundLabelCandidates', 1);
adjustmentOptions = ensure_default_field(adjustmentOptions, 'selectedLabels', []);
adjustmentOptions = ensure_default_field(adjustmentOptions, 'maxSamplesPerClass', []);
adjustmentOptions = ensure_default_field(adjustmentOptions, 'adjustmentSeed', 1);
adjustmentOptions = ensure_default_field(adjustmentOptions, 'remapLabels', true);
adjustmentOptions = ensure_default_field(adjustmentOptions, 'autoTransposeViews', true);
end


function structValue = ensure_default_field(structValue, fieldName, defaultValue)
% ENSURE_DEFAULT_FIELD 为缺失字段补齐默认值。

if ~isfield(structValue, fieldName) || isempty(structValue.(fieldName))
    structValue.(fieldName) = defaultValue;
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


function [thetaAll, qualityScores, neighborTime] = precompute_neighbor_statistics(X, Y, neighborOptions)
% PRECOMPUTE_NEIGHBOR_STATISTICS 预计算指定 BIC-LR-HBNC 参数下的邻域结果。

if nargin < 3 || isempty(neighborOptions)
    neighborOptions = struct();
end
if ~isstruct(neighborOptions)
    error('neighborOptions 必须是结构体。');
end
neighborOptions.computeClusterMetric = false;

viewNum = numel(X);
thetaAll = cell(viewNum, 1);
qualityScores = nan(viewNum, 1);
neighborTime = nan(viewNum, 1);

if should_use_parallel_for_views(viewNum)
    parfor iv = 1:viewNum
        [~, timeNeighbor, ~, object, theta] = Neighbor(X{iv}, Y, neighborOptions);
        thetaAll{iv, 1} = theta;
        qualityScores(iv, 1) = sum(object);
        neighborTime(iv, 1) = timeNeighbor;
    end
else
    for iv = 1:viewNum
        [~, timeNeighbor, ~, object, theta] = Neighbor(X{iv}, Y, neighborOptions);
        thetaAll{iv, 1} = theta;
        qualityScores(iv, 1) = sum(object);
        neighborTime(iv, 1) = timeNeighbor;
    end
end
end


function useParallel = should_use_parallel_for_views(viewNum)
% SHOULD_USE_PARALLEL_FOR_VIEWS 判断 Neighbor 预计算阶段是否适合并行。

useParallel = false;
if viewNum <= 1
    return;
end

try
    useParallel = license('test', 'Distrib_Computing_Toolbox');
catch
    useParallel = false;
end
end


function [X, Y, datasetInfo] = load_multiview_dataset_with_adjustment(datasetDir, datasetFile, ...
    labelFieldCandidates, adjustmentOptions)
% LOAD_MULTIVIEW_DATASET_WITH_ADJUSTMENT 加载并在内存中适配多视图数据。

datasetPath = fullfile(datasetDir, datasetFile);
if exist(datasetPath, 'file') ~= 2
    error('未找到数据集文件：%s。请确认 datasetFile 是否正确。', datasetPath);
end

datasetStruct = load(datasetPath);
if ~isfield(datasetStruct, 'X')
    error('数据集 %s 中缺少变量 X，无法继续运行。', datasetFile);
end

datasetName = resolve_dataset_name(datasetStruct, datasetFile);
X = datasetStruct.X;
if ~iscell(X) || isempty(X)
    error('数据集 %s 中的 X 必须是非空 cell 数组。', datasetFile);
end
X = X(:);

labelField = resolve_label_field(datasetStruct, labelFieldCandidates, datasetFile);
Y = datasetStruct.(labelField);
Y = double(Y(:));

[X, orientationSummary] = maybe_transpose_views(X, Y, datasetFile, adjustmentOptions.autoTransposeViews);
[X, Y] = validate_multiview_data(X, Y, datasetFile);

originalSampleNum = numel(Y);
originalClassNum = numel(unique(Y));

[X, Y, adjustmentSummary, backgroundLabels] = apply_dataset_adjustment( ...
    X, Y, datasetFile, adjustmentOptions, orientationSummary, datasetStruct);
[X, Y] = validate_multiview_data(X, Y, datasetFile);

datasetInfo = struct();
datasetInfo.datasetFile = datasetFile;
datasetInfo.datasetName = datasetName;
datasetInfo.datasetPath = datasetPath;
datasetInfo.labelField = labelField;
datasetInfo.originalSampleNum = originalSampleNum;
datasetInfo.originalClassNum = originalClassNum;
datasetInfo.sampleNum = numel(Y);
datasetInfo.viewNum = numel(X);
datasetInfo.classNum = numel(unique(Y));
datasetInfo.adjustmentSummary = adjustmentSummary;
datasetInfo.removedBackgroundLabels = backgroundLabels(:)';
if isfield(datasetStruct, 'categories') && iscell(datasetStruct.categories)
    datasetInfo.categoryNum = numel(datasetStruct.categories);
else
    datasetInfo.categoryNum = NaN;
end
end


function datasetName = resolve_dataset_name(datasetStruct, datasetFile)
% RESOLVE_DATASET_NAME 解析数据集别名，便于日志输出。

datasetName = erase(datasetFile, '.mat');
if isfield(datasetStruct, 'data_name') && ~isempty(datasetStruct.data_name)
    rawName = datasetStruct.data_name;
    if iscell(rawName) && ~isempty(rawName) && (ischar(rawName{1}) || isstring(rawName{1}))
        datasetName = char(string(rawName{1}));
    elseif ischar(rawName) || (isstring(rawName) && isscalar(rawName))
        datasetName = char(string(rawName));
    end
end
end


function [X, summaryText] = maybe_transpose_views(X, Y, datasetFile, autoTransposeViews)
% MAYBE_TRANSPOSE_VIEWS 若视图写成 d x n，则在内存中自动转为 n x d。

if ~autoTransposeViews
    summaryText = '未启用视图自动转置检查';
    return;
end

sampleNum = numel(Y);
summaryParts = cell(numel(X), 1);
summaryCount = 0;
for iv = 1:numel(X)
    Xi = X{iv};
    if ~(isnumeric(Xi) || islogical(Xi))
        error('数据集 %s 的第 %d 个视图必须是数值矩阵。', datasetFile, iv);
    end
    if size(Xi, 1) ~= sampleNum && size(Xi, 2) == sampleNum
        X{iv} = Xi';
        summaryCount = summaryCount + 1;
        summaryParts{summaryCount} = sprintf('第 %d 个视图已在内存中由 %d x %d 转为 %d x %d', ...
            iv, size(Xi, 1), size(Xi, 2), size(X{iv}, 1), size(X{iv}, 2));
    end
end

if summaryCount == 0
    summaryText = '未触发视图方向修正';
else
    summaryText = strjoin(summaryParts(1:summaryCount), '；');
end
end


function [X, Y, summaryText, removedBackgroundLabels] = apply_dataset_adjustment( ...
    X, Y, datasetFile, adjustmentOptions, orientationSummary, datasetStruct)
% APPLY_DATASET_ADJUSTMENT 在内存中执行 Caltech101-all 适配，不改动原始 .mat 文件。

summaryParts = cell(8, 1);
summaryCount = 0;
removedBackgroundLabels = [];
if ~isempty(orientationSummary)
    summaryCount = summaryCount + 1;
    summaryParts{summaryCount} = orientationSummary;
end

currentLabels = unique(Y);
if adjustmentOptions.removeBackgroundClass
    [backgroundLabels, labelSource] = resolve_background_labels(datasetStruct, currentLabels, adjustmentOptions);
    if isempty(backgroundLabels)
        warning('未识别到可移除的背景类标签，当前将保留全部类别。');
    else
        keepMask = ~ismember(Y, backgroundLabels);
        if ~any(keepMask)
            error('移除背景类后无剩余样本，请检查 adjustmentOptions.removeBackgroundClass 设置。');
        end
        X = subset_multiview_data(X, keepMask);
        Y = Y(keepMask);
        removedBackgroundLabels = backgroundLabels(:)';
        summaryCount = summaryCount + 1;
        summaryParts{summaryCount} = sprintf('已在内存中移除背景类标签=%s（来源=%s）', ...
            mat2str(removedBackgroundLabels), labelSource);
    end
end

if ~isempty(adjustmentOptions.selectedLabels)
    selectedLabels = unique(double(adjustmentOptions.selectedLabels(:)));
    keepMask = ismember(Y, selectedLabels);
    if ~any(keepMask)
        error('selectedLabels 未命中任何样本，请检查 adjustmentOptions.selectedLabels。');
    end
    X = subset_multiview_data(X, keepMask);
    Y = Y(keepMask);
    summaryCount = summaryCount + 1;
    summaryParts{summaryCount} = sprintf('已在内存中筛选指定标签，共保留 %d 个标签', numel(unique(Y)));
end

if ~isempty(adjustmentOptions.maxSamplesPerClass)
    [X, Y, sampledClassCount] = limit_samples_per_class(X, Y, adjustmentOptions.maxSamplesPerClass, ...
        adjustmentOptions.adjustmentSeed);
    summaryCount = summaryCount + 1;
    summaryParts{summaryCount} = sprintf('已按类限样，每类最多保留 %d 个样本，当前类别数=%d', ...
        adjustmentOptions.maxSamplesPerClass, sampledClassCount);
end

if adjustmentOptions.remapLabels
    Y = remap_labels_to_consecutive(Y);
    summaryCount = summaryCount + 1;
    summaryParts{summaryCount} = '已将标签重映射为从 1 开始的连续整数';
end

if summaryCount == 0
    summaryText = '未做内存级数据调整';
else
    summaryText = strjoin(summaryParts(1:summaryCount), '；');
end
end


function [backgroundLabels, labelSource] = resolve_background_labels(datasetStruct, currentLabels, adjustmentOptions)
% RESOLVE_BACKGROUND_LABELS 识别可在内存中移除的背景类标签。

backgroundLabels = [];
labelSource = '';

if isfield(datasetStruct, 'categories') && ~isempty(datasetStruct.categories)
    categories = datasetStruct.categories;
    if isstring(categories)
        categories = cellstr(categories);
    end
    if iscell(categories)
        categoryMask = false(numel(categories), 1);
        for ic = 1:numel(categories)
            currentCategory = categories{ic};
            if ischar(currentCategory) || (isstring(currentCategory) && isscalar(currentCategory))
                categoryText = lower(char(string(currentCategory)));
                if contains(categoryText, 'background')
                    categoryMask(ic) = true;
                end
            end
        end
        backgroundLabels = find(categoryMask);
        backgroundLabels = intersect(backgroundLabels(:), currentLabels(:));
        if ~isempty(backgroundLabels)
            labelSource = 'categories';
            return;
        end
    end
end

candidateLabels = adjustmentOptions.backgroundLabelCandidates(:);
candidateLabels = double(candidateLabels(isfinite(candidateLabels)));
candidateLabels = unique(candidateLabels(candidateLabels == floor(candidateLabels)));
backgroundLabels = intersect(candidateLabels(:), currentLabels(:));
if ~isempty(backgroundLabels)
    labelSource = 'backgroundLabelCandidates';
end
end


function X = subset_multiview_data(X, mask)
% SUBSET_MULTIVIEW_DATA 用统一逻辑对子集样本做视图筛选。

mask = logical(mask(:));
for iv = 1:numel(X)
    X{iv} = X{iv}(mask, :);
end
end


function [X, Y, classCount] = limit_samples_per_class(X, Y, maxSamplesPerClass, adjustmentSeed)
% LIMIT_SAMPLES_PER_CLASS 在内存中对每类样本数做上限裁剪。

if ~isscalar(maxSamplesPerClass) || ~isnumeric(maxSamplesPerClass) || ...
        ~isfinite(maxSamplesPerClass) || maxSamplesPerClass < 1 || ...
        maxSamplesPerClass ~= floor(maxSamplesPerClass)
    error('adjustmentOptions.maxSamplesPerClass 必须是正整数。');
end
if ~isscalar(adjustmentSeed) || ~isnumeric(adjustmentSeed) || ...
        ~isfinite(adjustmentSeed) || adjustmentSeed ~= floor(adjustmentSeed)
    error('adjustmentOptions.adjustmentSeed 必须是有限整数。');
end

prevRngState = rng;
cleanupObj = onCleanup(@() rng(prevRngState));
rng(adjustmentSeed, 'twister');

classLabels = unique(Y);
selectedIndexCell = cell(numel(classLabels), 1);
for ic = 1:numel(classLabels)
    classIndex = find(Y == classLabels(ic));
    if numel(classIndex) > maxSamplesPerClass
        sampledPos = randperm(numel(classIndex), maxSamplesPerClass);
        classIndex = classIndex(sort(sampledPos));
    end
    selectedIndexCell{ic} = classIndex(:);
end
selectedIndex = vertcat(selectedIndexCell{:});

clear cleanupObj;
selectedIndex = sort(selectedIndex);

keepMask = false(numel(Y), 1);
keepMask(selectedIndex) = true;
X = subset_multiview_data(X, keepMask);
Y = Y(keepMask);
classCount = numel(unique(Y));
end


function Y = remap_labels_to_consecutive(Y)
% REMAP_LABELS_TO_CONSECUTIVE 将标签压缩为从 1 开始的连续整数。

uniqueLabels = unique(Y);
remappedY = zeros(size(Y));
for i = 1:numel(uniqueLabels)
    remappedY(Y == uniqueLabels(i)) = i;
end
Y = remappedY;
end


function validate_search_config(datasetFile, betaList, lambdaList, rhoList, tauSList, ...
    bicPenaltyList, minNodeSizeList, kmeansMaxIterList, epsilonValue, repeatNum, ...
    baseSeed, labelFieldCandidates, adjustmentOptions, evaluationOptions, resultFilePath, ...
    saveCheckpointEveryCombo)
% VALIDATE_SEARCH_CONFIG 校验网格搜索配置参数。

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
if isempty(bicPenaltyList) || ~isnumeric(bicPenaltyList) || any(~isfinite(bicPenaltyList)) || any(bicPenaltyList <= 0)
    error('bicPenaltyList 必须是非空正数向量。');
end
if isempty(minNodeSizeList) || ~isnumeric(minNodeSizeList) || ...
        any(~isfinite(minNodeSizeList)) || any(minNodeSizeList < 2) || ...
        any(minNodeSizeList ~= floor(minNodeSizeList))
    error('minNodeSizeList 必须是大于等于 2 的非空整数向量。');
end
if isempty(kmeansMaxIterList) || ~isnumeric(kmeansMaxIterList) || ...
        any(~isfinite(kmeansMaxIterList)) || any(kmeansMaxIterList < 1) || ...
        any(kmeansMaxIterList ~= floor(kmeansMaxIterList))
    error('kmeansMaxIterList 必须是正整数向量。');
end
if ~isscalar(epsilonValue) || ~isnumeric(epsilonValue) || ~isfinite(epsilonValue) || epsilonValue <= 0
    error('epsilonValue 必须是有限正数。');
end
if ~isscalar(repeatNum) || repeatNum < 1 || repeatNum ~= floor(repeatNum)
    error('repeatNum 必须是大于等于 1 的整数。');
end
if ~isscalar(baseSeed) || ~isfinite(baseSeed) || baseSeed ~= floor(baseSeed)
    error('baseSeed 必须是有限整数。');
end
if ~iscell(labelFieldCandidates) || isempty(labelFieldCandidates)
    error('labelFieldCandidates 必须是非空 cell 数组。');
end
if ~isstruct(adjustmentOptions)
    error('adjustmentOptions 必须是结构体。');
end
if ~isstruct(evaluationOptions)
    error('evaluationOptions 必须是结构体。');
end
if ~(ischar(resultFilePath) || (isstring(resultFilePath) && isscalar(resultFilePath)))
    error('resultFilePath 必须是字符向量或字符串标量。');
end
if ~(islogical(saveCheckpointEveryCombo) || ...
        (isscalar(saveCheckpointEveryCombo) && isnumeric(saveCheckpointEveryCombo)))
    error('saveCheckpointEveryCombo 必须是逻辑值或 0/1 数值。');
end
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
    sampleNum = max(size(datasetStruct.X{1}));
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


function searchConfig = build_search_config(datasetInfo, betaList, lambdaList, rhoList, tauSList, ...
    bicPenaltyList, minNodeSizeList, kmeansMaxIterList, epsilonValue, repeatNum, ...
    baseSeed, adjustmentOptions, evaluationOptions, resultFilePath, saveCheckpointEveryCombo)
% BUILD_SEARCH_CONFIG 组织本次网格搜索的配置信息。

searchConfig = struct();
searchConfig.datasetFile = datasetInfo.datasetFile;
searchConfig.datasetName = datasetInfo.datasetName;
searchConfig.betaList = betaList(:)';
searchConfig.lambdaList = lambdaList(:)';
searchConfig.rhoList = rhoList(:)';
searchConfig.tauSList = tauSList(:)';
searchConfig.bicPenaltyList = bicPenaltyList(:)';
searchConfig.minNodeSizeList = minNodeSizeList(:)';
searchConfig.kmeansMaxIterList = kmeansMaxIterList(:)';
searchConfig.epsilonValue = epsilonValue;
searchConfig.repeatNum = repeatNum;
searchConfig.baseSeed = baseSeed;
searchConfig.adjustmentOptions = adjustmentOptions;
searchConfig.evaluationOptions = evaluationOptions;
searchConfig.resultFilePath = char(string(resultFilePath));
searchConfig.saveCheckpointEveryCombo = logical(saveCheckpointEveryCombo);
searchConfig.neighborPrecomputeMode = 'per BIC-LR-HBNC parameter combination';
searchConfig.generatedAt = datestr(now, 'yyyy-mm-dd HH:MM:SS');
searchConfig.scriptFile = 'grid_search_Caltech101_all.m';
end


function record = create_empty_record(metricNames, viewNum)
% CREATE_EMPTY_RECORD 创建单次搜索结果结构体模板。

record = struct( ...
    'datasetFile', '', ...
    'datasetName', '', ...
    'labelField', '', ...
    'originalSampleNum', NaN, ...
    'originalClassNum', NaN, ...
    'sampleNum', NaN, ...
    'viewNum', viewNum, ...
    'classNum', NaN, ...
    'adjustmentSummary', '', ...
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
record.datasetName = datasetInfo.datasetName;
record.labelField = datasetInfo.labelField;
record.originalSampleNum = datasetInfo.originalSampleNum;
record.originalClassNum = datasetInfo.originalClassNum;
record.sampleNum = datasetInfo.sampleNum;
record.classNum = datasetInfo.classNum;
record.adjustmentSummary = datasetInfo.adjustmentSummary;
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


function save_search_checkpoint(resultFilePath, datasetInfo, searchConfig, searchRecords, searchIdx, ...
    comboSummary, comboIdx, bestResult, isFinalSave, searchTable, comboTable)
% SAVE_SEARCH_CHECKPOINT 将当前搜索进度和最终结果保存到一个 .mat 文件。

if nargin < 10
    searchTable = [];
end
if nargin < 11
    comboTable = [];
end

resultDir = fileparts(char(string(resultFilePath)));
if ~isempty(resultDir) && exist(resultDir, 'dir') ~= 7
    mkdir(resultDir);
end

savedSearchRecords = searchRecords(1:searchIdx);
savedComboSummary = comboSummary(1:comboIdx);
checkpointInfo = struct();
checkpointInfo.searchIdx = searchIdx;
checkpointInfo.comboIdx = comboIdx;
checkpointInfo.isFinalSave = logical(isFinalSave);
checkpointInfo.saveTime = datestr(now, 'yyyy-mm-dd HH:MM:SS');

if isFinalSave
    if isempty(searchTable)
        if isempty(savedSearchRecords)
            searchTable = table();
        else
            searchTable = struct2table(savedSearchRecords, 'AsArray', true);
        end
    end
    if isempty(comboTable)
        if isempty(savedComboSummary)
            comboTable = table();
        else
            comboTable = struct2table(savedComboSummary, 'AsArray', true);
        end
    end
    save(resultFilePath, 'datasetInfo', 'searchConfig', 'savedSearchRecords', ...
        'savedComboSummary', 'bestResult', 'searchTable', 'comboTable', ...
        'checkpointInfo', '-v7.3');
else
    save(resultFilePath, 'datasetInfo', 'searchConfig', 'savedSearchRecords', ...
        'savedComboSummary', 'bestResult', 'checkpointInfo', '-v7.3');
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


function safeName = sanitize_name_for_filename(rawName)
% SANITIZE_NAME_FOR_FILENAME 将数据集名转换为适合文件名的文本。

safeName = char(string(rawName));
safeName = erase(safeName, '.mat');
safeName = regexprep(safeName, '[^\w\-]+', '_');
safeName = regexprep(safeName, '_+', '_');
end
