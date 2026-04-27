%% GRID_SEARCH_CALTECH101_20 对 Caltech101-20 执行 BIC-LR-HBNC 粗网格搜索
% 功能简介：
% 本脚本面向 dataset/Caltech101-20.mat，搜索 BIC-LR-HBNC 锚点选择参数以及
% beta、lambda、rho、tauS。Caltech101-20 当前数据文件中的 6 个视图均为
% n x d 方向，默认仍保留 autoTransposeViews=true 以兼容后续数据方向变化。
%
% 输入参数说明：
% 本脚本无函数输入。可在运行前预先定义同名变量覆盖默认搜索网格。
%
% 输出参数说明：
% 运行结束后，工作区将生成 searchRecords、searchTable、comboTable、
% bestResult、datasetInfo 和 searchConfig。
%
% 维度说明：
% Caltech101-20 当前样本数为 2386，类别数为 20，视图数为 6。
%
% 注意事项：
% 1. 默认使用数量级粗搜索，repeatNum=1。
% 2. 搜索结果默认保存到当前项目目录下的 .mat 文件。
% 3. qualityScores 会随 BIC-LR-HBNC 参数变化而重新计算，融合参数搜索只
%    复用同一组 BIC 参数下的锚点与质量分数。
% 4. 数据集文件名包含连字符，MATLAB 脚本入口使用下划线命名以保证可运行。
%
% See also run_bic_lr_hbnc_grid_search, BIC_LR_HBNC, Neighbor

clearvars -except datasetFile betaList lambdaList rhoList tauSList ...
    bicPenaltyList minNodeSizeList kmeansMaxIterList epsilonValue repeatNum ...
    baseSeed labelFieldCandidates evaluationOptions autoTransposeViews ...
    saveResult resultFilePath searchOptions
clc;
warning off;

projectRoot = fileparts(mfilename('fullpath'));

if ~exist('datasetFile', 'var') || isempty(datasetFile)
    datasetFile = 'Caltech101-20.mat';
end
if ~exist('betaList', 'var') || isempty(betaList)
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
if ~exist('evaluationOptions', 'var') || isempty(evaluationOptions)
    evaluationOptions = struct( ...
        'numRuns', 10, ...
        'kmeansMaxIter', 100, ...
        'kmeansReplicates', 3, ...
        'useParallel', 'auto');
end
if ~exist('autoTransposeViews', 'var') || isempty(autoTransposeViews)
    autoTransposeViews = true;
end
if ~exist('saveResult', 'var') || isempty(saveResult)
    saveResult = true;
end
if ~exist('resultFilePath', 'var') || isempty(resultFilePath)
    timestampText = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    resultFilePath = fullfile(projectRoot, ...
        sprintf('grid_search_Caltech101-20_bic_lr_hbnc_results_%s.mat', timestampText));
end

searchOptions = struct();
searchOptions.betaList = betaList;
searchOptions.lambdaList = lambdaList;
searchOptions.rhoList = rhoList;
searchOptions.tauSList = tauSList;
searchOptions.bicPenaltyList = bicPenaltyList;
searchOptions.minNodeSizeList = minNodeSizeList;
searchOptions.kmeansMaxIterList = kmeansMaxIterList;
searchOptions.epsilonValue = epsilonValue;
searchOptions.repeatNum = repeatNum;
searchOptions.baseSeed = baseSeed;
searchOptions.labelFieldCandidates = labelFieldCandidates;
searchOptions.evaluationOptions = evaluationOptions;
searchOptions.autoTransposeViews = autoTransposeViews;
searchOptions.saveResult = saveResult;
searchOptions.resultFilePath = resultFilePath;

[searchRecords, searchTable, comboTable, bestResult, datasetInfo, searchConfig] = ...
    run_bic_lr_hbnc_grid_search(datasetFile, searchOptions);
