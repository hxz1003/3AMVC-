%% GRID_SEARCH_BBCSPORT 对 BBCSport 执行 BIC-LR-HBNC 粗网格搜索
% 功能简介：
% 本脚本面向 dataset/BBCSport.mat，搜索 BIC-LR-HBNC 锚点选择参数以及
% beta、lambda、rho、tauS。BBCSport 当前数据文件中的视图为 d x n 方向，
% 因此默认启用 autoTransposeViews，在内存中转置为 n x d 后运行算法。
%
% 输入参数说明：
% 本脚本无函数输入。可在运行前预先定义同名变量覆盖默认搜索网格。
%
% 输出参数说明：
% 运行结束后，工作区将生成 searchRecords、searchTable、comboTable、
% bestResult、datasetInfo 和 searchConfig。
%
% 注意事项：
% 1. 默认使用数量级粗搜索，repeatNum=1。
% 2. 搜索结果默认保存到当前项目目录下的 .mat 文件。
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
    datasetFile = 'BBCSport.mat';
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
    minNodeSizeList = [5, 20, 50];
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
        sprintf('grid_search_BBCSport_bic_lr_hbnc_results_%s.mat', timestampText));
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
