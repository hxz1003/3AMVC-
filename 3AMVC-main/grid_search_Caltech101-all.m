% GRID_SEARCH_CALTECH101-ALL Caltech101-all 的 BIC-LR-HBNC 网格搜索兼容入口脚本
% 功能简介：
% MATLAB 标准文件名不能包含连字符，因此实际可运行的主脚本位于
% grid_search_Caltech101_all.m。本文件保留用户指定的文件名，用于兼容
% 调用习惯；运行本文件时，会将当前工作区中的 BIC-LR-HBNC 与融合网格
% 同名配置变量继续传递给主脚本。
%
% 运行方式：
% run(fullfile(pwd, 'grid_search_Caltech101-all.m'))

wrapperFullPath = mfilename('fullpath');
if isempty(wrapperFullPath)
    wrapperDir = pwd;
else
    wrapperDir = fileparts(wrapperFullPath);
end

run(fullfile(wrapperDir, 'grid_search_Caltech101_all.m'));
