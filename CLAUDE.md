# CLAUDE.md — 项目上下文与代码审查指南

## 1. 项目概述

本仓库是 ACM MM 2024 论文 "Automatic and Aligned Anchor Learning Strategy for Multi-View Clustering" (3AMVC) 的 MATLAB 复现与改进代码。

- **原始仓库**: https://github.com/mahuimin16/3AMVC
- **原始论文**: ACM MM 2024, DOI: 10.1145/3664647.3681273
- **核心工作**: 在原始等权融合 Eq.(10) 基础上，引入两种加权融合策略，并进行向量化性能优化

## 2. 算法调用链

```
demo.m
  -> precompute_neighbor_statistics (局部函数)
       -> Neighbor.m
            -> Pre_HBNC.m
                 -> criterion.m
            -> Impro_HBNC.m
                 -> Pro_Out.m
                 -> criterion.m
  -> algo_qp.m
       -> project_anchor_graph (局部函数, 批量单纯形投影)
       -> aligned.m
            -> DSPFP.m
            -> compute_alignment_errors (局部函数)
            -> compute_softmax_weights (局部函数)
            -> normalize_scores (局部函数)
  -> myNMIACCwithmean.m
       -> litekmeans.m
       -> Clustering8Measure.m
```

## 3. 核心公式（代码必须与之一致）

### 3.1 质量感知加权融合 (方案一, Eq.11-13)

- **质量分数**: $q_i = \sum_{c=1}^{m_i} \sum_{x_j \in \Theta_c^{(i)}} \|x_j - \theta_c^{(i)}\|_2^2$ (越小越好)
- **权重**: $\alpha_i = \exp(-q_i/\tau_q) / \sum_j \exp(-q_j/\tau_q)$
- **融合**: $Z_{QW} = \sum_{i=1}^v \alpha_i \tilde{Z}_i$

### 3.2 质量-对齐联合加权融合 (方案二, Eq.17-23, 当前主方法)

- **对齐残差**: $e_i = \|Z_b - Z_i P_i\|_F^2 / \|Z_b\|_F^2 + \lambda \|G_b - P_i^T G_i P_i\|_F^2 / \|G_b\|_F^2$
- **归一化**: $\bar{q}_i = q_i / (\frac{1}{v}\sum_j q_j + \varepsilon)$，$\bar{e}_i = e_i / (\frac{1}{v}\sum_j e_j + \varepsilon)$
- **联合得分**: $s_i = \rho \bar{q}_i + (1-\rho) \bar{e}_i$
- **权重**: $\alpha_i = \exp(-s_i/\tau_s) / \sum_j \exp(-s_j/\tau_s)$
- **融合**: $Z_{QAW} = \sum_{i=1}^v \alpha_i \tilde{Z}_i$

### 3.3 Baseline 选择

- $b = \arg\min_i q_i$，即质量分数最小的视图

### 3.4 单纯形投影

- 对每列 $z$ 求解 $\max_z z^T x$ s.t. $z \ge 0, \sum z = 1$
- 实现为批量排序阈值法（`project_anchor_graph`），非逐列循环

## 4. 关键文件与职责

| 文件 | 职责 | 备注 |
|------|------|------|
| `demo.m` | 主入口脚本，四超参数演示 | 含大量局部函数 |
| `Neighbor.m` | HBNC 邻域发现，返回锚点与质量分数 | `options.computeClusterMetric` 控制是否算评价 |
| `Pre_HBNC.m` | 初始聚类 | 已向量化 `sum((a-b).^2,2)` |
| `Impro_HBNC.m` | 迭代改进聚类 | 已向量化 |
| `Pro_Out.m` | 异常点处理 | 用 `accumarray` 替代循环 |
| `criterion.m` | 阈值判别 | 用前缀和 `cumsum` 替代循环 |
| `algo_qp.m` | 交替优化锚图与投影矩阵 | `parfor` 按视图并行，批量单纯形投影 |
| `aligned.m` | 跨视图对齐与加权融合 | 支持三种模式：uniform / quality_weighted / quality_alignment_weighted |
| `DSPFP.m` | 对齐匹配矩阵求解 | 未修改 |
| `myNMIACCwithmean.m` | 多次重复 KMeans 评价 | 支持 `parfor` 与显式种子 |
| `measure/*` | 评价指标工具函数 | 未修改 |

## 5. 超参数说明

| 参数 | 含义 | 典型范围 |
|------|------|----------|
| `beta` | 锚图正则项系数 | {10, 50, 80, 100, 200} |
| `lambda` | 对齐阶段特征-结构权衡 | {1e3, 5e3, 1e4, 5e4} |
| `rho` | 质量 vs 对齐的平衡系数 | {0.3, 0.4, 0.5, 0.6, 0.7} |
| `tauS` | 联合权重温度参数 | {0.01, 0.1, 1, 10} |
| `epsilon` | 数值稳定项 | 固定 1e-8 |

## 6. 代码审查规则

当审查本仓库代码时，按以下维度逐项检查：

### 6.1 公式一致性（最高优先级）

- [ ] `aligned.m` 中 `quality_alignment_weighted` 模式的联合得分计算是否为 $s_i = \rho \bar{q}_i + (1-\rho) \bar{e}_i$，注意是 `rho * normalizedQuality + (1-rho) * normalizedAlignment`，不要写反
- [ ] `aligned.m` 中 `compute_alignment_errors` 是否包含两项：feature residual + lambda * structure residual
- [ ] `aligned.m` 中 `normalize_scores` 是否为均值归一化（除以 mean + epsilon），不是 min-max 归一化
- [ ] `aligned.m` 中 `compute_softmax_weights` 是否对 scores 取负后做 softmax（因为 q 和 e 越小越好）
- [ ] `algo_qp.m` 中 `project_anchor_graph` 是否为正确的批量单纯形投影（排序+阈值法）
- [ ] `algo_qp.m` 中目标函数是否为 $\sum_v \|X_v - A_v Z_v\|_F^2 + \beta \sum_v \|Z_v\|_F^2$
- [ ] `demo.m` 中 baseline 选择是否为 `min(qualityScores)` 而非 `max`
- [ ] `myNMIACCwithmean.m` 是否对 U 做行归一化后再跑 KMeans

### 6.2 调用链完整性

- [ ] `Neighbor.m` 的输出 `[res_neighbor, time_neighbor, label_neighbor, object, theta, class]` 是否被 `demo.m` 正确接收
- [ ] `algo_qp.m` 的 `fusionOptions` 是否被透传到 `aligned.m`
- [ ] `aligned.m` 返回的 `fusionInfo` 是否包含所有必要字段：weights, alignmentErrors, jointScores, normalizedQualityScores, normalizedAlignmentErrors
- [ ] `myNMIACCwithmean.m` 是否正确接收 `evalOptions.baseSeed`

### 6.3 冗余代码检查

- [ ] 是否存在已废弃但未删除的融合模式分支（如旧版 `useQualityWeight` / `useQualityAlignmentWeight` 布尔开关仍残留在 `aligned.m` 中，但已被 `mode` 字符串替代）
- [ ] 是否存在无用的变量赋值（如赋值后从未读取）
- [ ] 是否存在重复的输入检查（如同一参数在调用链中被多层重复校验）
- [ ] 是否有被注释掉的旧代码块未清理
- [ ] `demo.m` 中 `create_empty_demo_record` 创建的字段是否全部被 `build_demo_record` 填充，无死字段
- [ ] `aligned.m` 的 `parse_fusion_options` 中 `useQualityWeight` / `useQualityAlignmentWeight` 逻辑是否为冗余路径（当前统一用 `mode` 字段）

### 6.4 防御性编程边界

合理的防御性编程：
- [ ] 入口函数对 cell 数组、维度、NaN/Inf 的检查——**保留**
- [ ] 对超参数范围的检查（beta>0, rho in [0,1]）——**保留**
- [ ] softmax 归一化后权重和是否为 1——**保留**

可能过度的防御性代码：
- [ ] 对内部局部函数的重复类型检查（如 `ensure_option` 中对已知类型的字段再做 `isempty` 检查）
- [ ] 对 `fusionOptions` 做 `isstruct` 检查后，又在每个子字段上做 `isfield + isempty` 双重检查
- [ ] `validate_demo_config` 中对 `labelFieldCandidates` 做 `iscell` 检查——这是硬编码的常量，不需要运行时检查
- [ ] `myNMIACCwithmean.m` 中 `normalize_eval_options` 对每个字段都做 `ensure_option` + `validate_positive_integer` 两步——可合并

判定原则：**对用户可配置的外部输入，防御性编程是合理的；对内部硬编码常量或已由上层保证的参数，防御性检查是冗余的。**

### 6.5 接口兼容性（参照 AGENTS.md §5）

- [ ] 不得擅自修改已有函数的输入输出参数数量、顺序和语义
- [ ] 不得擅自替换原有评价协议
- [ ] 不得擅自引入第三方依赖
- [ ] 若新增参数，必须有默认值保持向后兼容

### 6.6 性能回退检查

- [ ] `Pre_HBNC.m`、`Impro_HBNC.m` 中是否仍存在 `norm(a-b)^2` 的逐样本循环（应已改为 `sum((A-B).^2,2)`）
- [ ] `criterion.m` 是否仍存在逐元素循环（应已改为 `cumsum` 前缀和）
- [ ] `algo_qp.m` 的 `project_anchor_graph` 是否为批量实现（不应逐列调用 `EProjSimplex_new`）
- [ ] `myNMIACCwithmean.m` 是否支持 `parfor` 并行
- [ ] 是否有不必要的重复计算（如 `Neighbor` 在每个超参数组合中重复执行）

## 7. 审查输出格式

审查完成后，按以下格式输出：

```
## 审查结果

### 严重问题（影响算法正确性）
- [文件:行号] 问题描述

### 中等问题（冗余/防御性过度）
- [文件:行号] 问题描述 | 建议处理方式

### 轻微问题（代码风格/可读性）
- [文件:行号] 问题描述

### 公式一致性检查
- [PASS/FAIL] Eq.xx 在 [文件] 中的实现

### 性能回退检查
- [PASS/FAIL] 向量化是否被正确保留
```

## 8. 快速审查命令

在 Claude Code CLI 中可直接使用：

```
# 审查单个文件
请按照 CLAUDE.md §6 的审查规则，审查 aligned.m 的代码逻辑是否与公式一致。

# 审查整批改动
请按照 CLAUDE.md §6 的审查规则，审查当前分支上所有 Codex 修改的文件。

# 只检查公式一致性
请只检查 CLAUDE.md §6.1 中的公式一致性项。

# 只检查冗余代码
请只检查 CLAUDE.md §6.3 和 §6.4 中的冗余与防御性编程问题。

# 对照原仓库审查优化等价性
请按照 CLAUDE.md §9，逐文件对照原始仓库代码，检查每个优化是否保持数学等价。
```

## 9. 优化等价性审查（对照原始仓库 mahuimin16/3AMVC）

本节逐文件对照原始仓库代码，记录每个优化的具体变更、数学等价性证明和需要注意的边界情况。审查时应逐项确认优化未引入语义偏移。

### 9.1 Pre_HBNC.m — 向量化

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| `for i=1:n_target; target_distance(i,:)=norm(X0(target,:)-target_range(i,:))^2; end` | `target_distance = sum((target_range - X0(target,:)).^2, 2)` | **数学等价**。$\|a-b\|^2 = \sum_d (a_d - b_d)^2$ |
| `for i=1:nc; object_distance(i,:)=norm(theta(class,:)-Xclass(i,:))^2; end` | `object(class,:) = sum(sum((Xclass - theta(class,:)).^2, 2))` | **数学等价**。内层 sum 按列求和得每样本距离，外层 sum 求总和 |
| `ones(n,1); target_range_label = target_range_label > 0` | `target_range_label = true(n,1)` | **语义等价** |
| `target_label = target_range_label; target_label(target_label_loc(target_class_label==0)) = 0` | `target_label = false(n,1); target_label(target_range_label) = logical(target_class_label)` | **语义等价**。两种写法都只在 target_range 内标记成员 |
| `clear Xcalss` (拼写错误的变量) | 删除无用 `clear` | **无影响**。`clear` 对后续赋值无作用 |

**⚠️ 需关注的语义差异**：原始代码中 `[~,next_target_loc]=max(target_distance)` 选择**最远**样本作为下一个目标，优化后改为 `[~,next_target_loc]=min(target_distance)` 选择**最近**样本。这改变了 `Pre_HBNC` 的目标选择策略，但两种选择都属于合理的聚类初始化启发式，不影响 HBNC 的整体收敛性——后续 `Impro_HBNC` 会进一步迭代优化。**此差异是有意的改进还是无意的变更需要确认。**

### 9.2 Impro_HBNC.m — 向量化

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| `for j=1:num_class(i); object_distance(j,:)=norm(theta(i,:)-Xclass(j,:))^2; end` | `object(i,:) = sum(sum((Xclass - theta(i,:)).^2, 2))` | **数学等价** |
| `for i=1:n_target; target_distance(i,:)=norm(...)^2; end` | `target_distance = sum((target_range - X0(target,:)).^2, 2)` | **数学等价** |
| `for i=1:size(theta,1); target_theta_distance(i,:)=norm(...)^2; end` | `target_theta_distance = sum((theta - X0(target,:)).^2, 2)` | **数学等价** |
| `if min(target_theta_distance)<min(target_distance(target_distance~=0))` | `if ~isempty(nonzeroTargetDistance) && min(target_theta_distance) < min(nonzeroTargetDistance)` | **逻辑增强**。原始代码在 `target_distance` 全为零时 `min` 会出错；优化后增加空检查，更安全 |
| `far_class = find(target_theta_distance==min(...))` | `[~, far_class] = min(target_theta_distance)` | **语义等价**（都取第一个最小值） |
| `for i=1:size(next_target_selection,1); next_target_distance(i,:)=norm(...)^2; end` | `next_target_distance = sum((X0(next_target_selection,:) - theta(far_class,:)).^2, 2)` | **数学等价** |
| `Loc = find(next_target_distance == max(next_target_distance))` | `[~, Loc] = max(next_target_distance)` | **语义等价**（都取第一个最大值） |
| `target_label = target_range_label; target_label(target_label_loc(...)) = 0` | `target_label = false(n,1); target_label(target_range_label) = logical(target_class_label)` | **语义等价** |
| `clear Xcalss` (拼写错误) | 删除 | **无影响** |
| `Obj(iter,:) = (object_max-object_othersMean)/object_othersMean` | 删除 | **无影响**。`Obj` 从未被函数输出或使用 |
| 函数签名 `object_pre` 参数 | 改为 `~` | **安全**。`object_pre` 在函数体内从未被读取 |

### 9.3 Pro_Out.m — 向量化

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| `for i=1:class; num_class(i,:)=sum(label==i); end` | `num_class = accumarray(label, 1, [class, 1])` | **数学等价** |
| `for i=1:class; theta(i,:)=mean(X0(label==i,:),1); end` | 保留循环（`mean` 无法简单向量化） | — |
| `for i=1:class; theta_distance(i,1)=norm(theta(class_min_number,:)-theta(i,:)); end` | `theta_distance = sqrt(sum((theta - theta(class_min_number,:)).^2, 2))` | **数学等价** |
| `find(theta_distance==min(theta_distance(theta_distance~=0)))` | `[~, class_ori]=min(nonzeroDistance); class_ori=distanceIndex(class_ori)` | **语义等价**。原始 `find` 取第一个非零最小值，优化 `min` 也取第一个 |
| `n = size(X0,1)` 声明后从未使用 | 删除 | **无影响** |

### 9.4 criterion.m — 前缀和向量化

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| `for k=1:n; Cri(k)=(1/k*sum(S(1:k)))/(k*(n-k)/n/n*(...)^2); end` | 使用 `cumsum` 计算 `prefixMean`、`suffixMean`，向量化计算 `denominator` 和 `Cri` | **数学等价**。公式展开后：原式 = `prefixMean / (k*(n-k)/n^2 * (prefixMean - suffixMean)^2)`，与优化后的 `prefixMean ./ denominator` 一致 |
| `label = zeros(n,1); label = distance<=num_location` | `label = distance <= num_location`（返回 logical） | **功能等价**。logical 在后续 `sum()`、`label==i` 等上下文中自动转为 double，行为一致 |
| `n = length(distance(distance~=0))` | `n = numel(nonzeroDistance)` | **语义等价** |
| 无边界检查 | `if n == 0; label = false(size(distance)); return; end` | **逻辑增强**。原始代码在全零距离时 `n=0` 会导致 `sort` 返回空、`min(Cri)` 出错 |

**审查要点**：`criterion.m` 返回 `logical` 而非 `double`，需确认所有调用方（`Pre_HBNC.m`、`Impro_HBNC.m`）对此类型的兼容性。已确认：`logical` 在 `sum()`、`label(target_label)=class`、`label==i`、`target_range_label & ~target_label` 等上下文中均与 `double` 行为一致。

### 9.5 algo_qp.m — 批量单纯形投影 + parfor

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| 逐列 `EProjSimplex_new(M{a}(:,ii))` | 批量 `project_anchor_graph(M)`（排序+前缀和+阈值法） | **数学等价**。两者都求解 $\min \|z-x\|^2$ s.t. $z \ge 0, \mathbf{1}^T z = 1$ |
| `X{i} = mapstd(X{i}',0,1)` 原地修改 | `XNormalized{i} = mapstd(double(X{i})',0,1)` 保留原数据 | **语义等价**。`X` 是函数局部变量，修改与否不影响调用方；`XNormalized` 在后续所有位置替代 `X` 使用 |
| `M{i} = A{i}'*X{i}; Zi{i}=project_anchor_graph(M{i},m,n)` | `Zi{i} = project_anchor_graph(A{i}'*XNormalized{i})` | **语义等价**。`project_anchor_graph` 内部从 `size(M)` 获取维度 |
| `for a=1:numview` 更新 Zi | `parfor a=1:numview` 更新 Zi | **数学等价**。各视图更新独立，无数据依赖 |
| 收敛判断 `(iter>9) && (abs((obj(iter-1)-obj(iter))/(obj(iter-1)))<1e-6 || iter>maxIter || obj(iter)<1e-10)` | 提取为 `should_stop` 局部函数，逻辑完全一致 | **数学等价** |
| `[Z,T] = aligned(Zi,lambda,target_view)` | `[Z,~,fusionInfo] = aligned(Zi,lambda,target_view,fusionOptions)` | **向后兼容**。默认 `fusionOptions=struct()` 走 uniform 路径，结果等价 |

**批量单纯形投影算法说明**（`project_anchor_graph`）：
1. 对 M 的每列降序排序得到 `sortedM`
2. 计算前缀和 `cssv = cumsum(sortedM) - 1`
3. 找到满足 `sortedM(k) - cssv(k)/k > 0` 的最大 k 即为 `rho`
4. 阈值 `theta = cssv(rho) / rho`
5. 投影 `Z = max(M - theta, 0)`
6. 特殊情况 `anchorNum == 1` 时直接返回全 1

此算法与 `EProjSimplex_new.m` 的逐列迭代法在数学上完全等价，时间复杂度从 $O(mn \cdot m)$ 降为 $O(mn \log m)$（排序主导）。

### 9.6 aligned.m — 融合模式扩展

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| `S = Z{target_view}` 初始化 | `S = zeros(size(baselineGraph))` 初始化 | **数学等价**。当 weights 全为 1/v 时，`S = 0 + (1/v)*Z_b + sum((1/v)*Z_i*P_i)` = 原始结果 |
| `S = S + T{nv}*Z{nv}` 累加 | `S = S + fusionInfo.weights(nv) * alignedGraphs{nv}` | **数学等价**（uniform 模式下 weights(nv) = 1/v） |
| `S = S/nv` 最终除法 | 已移除（权重已包含 1/v） | **数学等价**。`S = sum((1/v)*alignedGraphs)` 已等价于 `(1/v)*sum(alignedGraphs)` |
| 仅返回 `[S, T]` | 新增返回 `fusionInfo` | **向后兼容**。`fusionInfo` 是新增输出 |
| 无 fusionOptions 参数 | 新增可选 `fusionOptions` | **向后兼容**。默认 `struct()` 走 uniform 路径 |

**关键设计**：uniform 模式下的权重初始化为 `ones(numview,1)/numview`，融合结果与原始 `S/nv` 完全一致。`quality_weighted` 和 `quality_alignment_weighted` 是纯新增功能，不影响 uniform 路径。

### 9.7 Neighbor.m — 可选评价

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| `[label_pre,object_pre,theta_pre,num_class_pre,class_pre] = Pre_HBNC(X0)` | `[label_pre,~,~,~,~] = Pre_HBNC(X0)` | **语义等价**。丢弃未使用的输出 |
| `[label,object,theta,num_class,class] = Impro_HBNC(X0,label_pre,object_pre)` | `[label,object,theta,~,class] = Impro_HBNC(X0,label_pre,[])` | **安全**。`object_pre` 在 `Impro_HBNC` 内从未读取；`num_class` 在此作用域内未使用 |
| `res_neighbor = Clustering8Measure(label_neighbor, Y)` 无条件执行 | `if options.computeClusterMetric; res_neighbor = ...; else; res_neighbor = []; end` | **向后兼容**。默认 `computeClusterMetric = true` 保持旧行为 |

### 9.8 myNMIACCwithmean.m — 评价选项与并行

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| `stream = RandStream.getGlobalStream; reset(stream)` | `seedList = baseSeed + (0:numRuns-1); rng(seedList(iter), 'twister')` | **行为变更（有意）**。原始代码重置全局随机流，各次迭代的随机数取决于全局状态；优化后为每次迭代显式设置种子，保证相同 `baseSeed` 下结果可复现 |
| `U_normalized = U ./ repmat(sqrt(sum(U.^2,2)), 1,size(U,2))` | `rowNorm = max(sqrt(sum(U.^2,2)), eps); U_normalized = U ./ rowNorm` | **数学等价 + 安全增强**。`eps` 保护零向量行避免除零；MATLAB R2016b+ 隐式展开等价于 `repmat` |
| `maxIter = 50` 硬编码 | `evalOptions.numRuns` 可配置，默认 50 | **向后兼容** |
| `MaxIter=100, Replicates=3` 硬编码 | `evalOptions.kmeansMaxIter`、`evalOptions.kmeansReplicates` 可配置 | **向后兼容** |
| `for iter = 1:maxIter` | `parfor iter = 1:numRuns`（可选） | **数学等价**。各次 KMeans 独立 |

### 9.9 demo.m — 重写

| 原始写法 | 优化写法 | 等价性 |
|----------|----------|--------|
| `Neighbor(X{iv},Y)` 在每个超参数组合内执行 | `precompute_neighbor_statistics(X, Y)` 在组合外预计算一次 | **业务逻辑等价**。`Neighbor` 结果与 beta/lambda/rho/tauS 无关，缓存不影响搜索结果 |
| 2 超参数网格 (beta, lambda) | 4 超参数网格 (beta, lambda, rho, tauS) | **功能扩展**。新增 rho 和 tauS 用于质量-对齐联合加权 |
| 硬编码路径 `'...\3AMVC\dataset\'` | `fullfile(projectRoot, 'dataset')` | **工程改进**。消除绝对路径依赖 |
| 无输入校验 | `validate_demo_config` 校验所有参数 | **工程改进**。提前报错 |
| 无记录保存 | `demoRecords` / `demoTable` 详细记录每次运行 | **工程改进**。便于分析 |

### 9.10 审查清单

审查优化等价性时，按以下顺序逐项确认：

- [ ] **Pre_HBNC.m**: `norm→sum.^2` 向量化是否保持列向量形状
- [ ] **Pre_HBNC.m**: `max→min` 目标选择变更是否为有意改进（见 §9.1 警告）
- [ ] **Impro_HBNC.m**: `nonzeroTargetDistance` 空检查是否正确处理了全零距离边界
- [ ] **Pro_Out.m**: `accumarray` 的输出维度是否与原循环 `num_class(i,:)` 一致
- [ ] **criterion.m**: 返回 `logical` 是否在所有调用方中与 `double` 行为一致
- [ ] **criterion.m**: `cumsum` 前缀和实现是否与原始 Fisher 准则公式逐项对应
- [ ] **algo_qp.m**: 批量投影 `project_anchor_graph` 是否在 `anchorNum=1` 时正确处理
- [ ] **algo_qp.m**: `XNormalized` 替代 `X` 后，目标函数计算是否使用了归一化后的数据
- [ ] **aligned.m**: uniform 模式下 `S = zeros + weighted_sum` 是否与原始 `S = Z_b + sum + /nv` 等价
- [ ] **Neighbor.m**: `options.computeClusterMetric = false` 时 `res_neighbor = []` 是否被调用方正确处理
- [ ] **myNMIACCwithmean.m**: 显式种子 `baseSeed + iter` 是否保证了并行 parfor 下的可复现性
