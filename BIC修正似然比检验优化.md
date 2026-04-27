**ChatGPT:**

明白。下面我**不再给 MATLAB 代码**，只写到 **Proposed Method + 伪代码**。这一版可以直接作为论文方法部分的初稿使用，定位为：

$$\boxed{  
\text{用 BIC 修正似然比检验模块替换 3AMVC 中的 HBNC，其余模块完全沿用原论文。}  
}$$

3AMVC 原论文中，HBNC 的作用是自动为每个视图选择 anchors，随后再基于 intra-cluster distance 评价 anchor quality、选择 baseline view，并进行 anchor graph alignment 与融合；因此，把 HBNC 替换成一个新的 anchor selection module 是合理的，而后续图学习和对齐部分不需要重写。[开放评论+1](https://openreview.net/forum?id=TKRqWQVawP&referrer=%5Bthe+profile+of+Siwei+Wang%5D%28%2Fprofile%3Fid%3D~Siwei_Wang4%29&utm_source=chatgpt.com) 你当前材料里也已经把这一思路概括为 “BKHK direction + 1D projection scan + BIC-LR split acceptance + automatic stopping”，即用 BIC-LR 评分替代原来的分裂/停止准则。

BKHK 聚类算法创新

---

# Proposed Method: BIC-LR-HBNC for Anchor Selection

## 1. Motivation

The original 3AMVC employs Hierarchical Bipartite Neighbor Clustering, HBNC, to adaptively select anchors for each view. HBNC avoids manually specifying the number of anchors by recursively splitting nodes until the representative difference of anchors becomes acceptable. However, the original splitting strategy is inspired by Otsu-style thresholding. In this work, we replace the Otsu-based HBNC module with a likelihood-ratio-based statistical model selection criterion.

The key idea is to reformulate the decision of whether to split a node as a comparison between two statistical hypotheses:

$$H_0: C \text{ can be sufficiently represented by one cluster},$$ $$H_1: C \text{ should be divided into two sub-clusters}.$$

If the two-cluster model provides enough likelihood improvement over the one-cluster model after considering model complexity, the node is split. Otherwise, it becomes a terminal leaf node and contributes one anchor.

This idea is closely related to the model selection principle used in X-means, where BIC is adopted to estimate the number of clusters automatically rather than manually fixing $K$.[CMU School of Computer Science+1](https://www.cs.cmu.edu/~dpelleg/download/xmeans.pdf?utm_source=chatgpt.com) The BIC criterion itself originates from Schwarz’s model dimension selection framework, which balances data likelihood and model complexity.[统计网站+1](https://sites.stat.washington.edu/courses/stat527/s13/readings/ann_stat1978.pdf?utm_source=chatgpt.com)

---

## 2. Position in the 3AMVC Framework

For multi-view data:

$$\mathcal{X}  
=  
\{X^{(1)},X^{(2)},\ldots,X^{(V)}\},$$

where:

$$X^{(v)}  
=  
[x_1^{(v)},x_2^{(v)},\ldots,x_n^{(v)}]^\top  
\in  
\mathbb{R}^{n\times d_v},$$

the original 3AMVC pipeline can be written as:

$$X^{(v)}  
\xrightarrow{\mathrm{HBNC}}  
\Theta^{(v)},\mathcal{C}^{(v)},Q^{(v)}  
\xrightarrow{\mathrm{Original\ 3AMVC}}  
Z^{(v)}, b, Z_{\mathrm{aligned}}.$$

In the proposed method, only the anchor selection module is replaced:

$$\boxed{  
X^{(v)}  
\xrightarrow{\mathrm{BIC\text{-}LR\text{-}HBNC}}  
\Theta^{(v)},\mathcal{C}^{(v)},Q^{(v)}  
\xrightarrow{\mathrm{Original\ 3AMVC}}  
Z^{(v)}, b, Z_{\mathrm{aligned}}.  
}$$

That is, the proposed module only needs to provide the same outputs as HBNC:

$$\boxed{  
\Theta^{(v)},\mathcal{C}^{(v)},Q^{(v)}.  
}$$

Here:

* $\Theta^{(v)}$ denotes the anchors selected from the $v$-th view;
* $\mathcal{C}^{(v)}$ denotes the final leaf clusters;
* $Q^{(v)}$ denotes the anchor quality used for baseline view selection.

The subsequent modules, including anchor graph learning, anchor quality evaluation, baseline view selection, cross-view anchor alignment, and graph fusion, remain the same as the original 3AMVC.

---

## 3. Node-Level Statistical Modeling

Consider a current node $C$ in the $v$-th view. For clarity, we omit the view superscript $(v)$ and write:

$$C=\{x_i\mid i\in \mathcal{I}_C\},  
\quad  
x_i\in\mathbb{R}^{d},  
\quad  
n_C=|C|.$$

The centroid of node $C$ is:

$$\mu_C  
=  
\frac{1}{n_C}  
\sum_{x_i\in C}x_i.$$

The within-cluster squared error is:

$$W(C)  
=  
\sum_{x_i\in C}  
\|x_i-\mu_C\|_2^2.$$

To keep the method lightweight, we use a spherical Gaussian assumption instead of a full covariance Gaussian model. This avoids estimating a $d\times d$ covariance matrix and keeps the replacement module low-complexity.

---

## 4. One-Cluster Model

Under the null hypothesis $H_0$, node $C$ is assumed to be generated from a single spherical Gaussian distribution:

$$\mathcal{M}_0:  
x_i\sim \mathcal{N}(\mu_C,\sigma_C^2I),  
\quad x_i\in C.$$

The maximum likelihood estimate of the variance is:

$$\hat{\sigma}_C^2  
=  
\frac{W(C)}{n_C d}  
+  
\varepsilon,$$

where $\varepsilon$ is a small numerical constant.

The log-likelihood of the one-cluster model is:

$$\ell_0(C)  
=  
-\frac{n_Cd}{2}  
\left[  
\log(2\pi \hat{\sigma}_C^2)+1  
\right].$$

---

## 5. Two-Cluster Model

For the alternative hypothesis $H_1$, a candidate binary split is generated:

$$C\rightarrow C_1\cup C_2,  
\quad  
C_1\cap C_2=\varnothing.$$

Let:

$$n_1=|C_1|,  
\quad  
n_2=|C_2|,  
\quad  
n_1+n_2=n_C.$$

The centroids of the two sub-clusters are:

$$\mu_1  
=  
\frac{1}{n_1}  
\sum_{x_i\in C_1}x_i,  
\quad  
\mu_2  
=  
\frac{1}{n_2}  
\sum_{x_i\in C_2}x_i.$$

Their within-cluster squared errors are:

$$W(C_1)  
=  
\sum_{x_i\in C_1}  
\|x_i-\mu_1\|_2^2,$$ $$W(C_2)  
=  
\sum_{x_i\in C_2}  
\|x_i-\mu_2\|_2^2.$$

The shared spherical variance of the two-cluster model is:

$$\hat{\sigma}_{12}^2  
=  
\frac{W(C_1)+W(C_2)}{n_C d}  
+  
\varepsilon.$$

The mixture proportions are:

$$\pi_1=\frac{n_1}{n_C},  
\quad  
\pi_2=\frac{n_2}{n_C}.$$

The log-likelihood of the two-cluster model is:

$$\ell_1(C_1,C_2)  
=  
n_1\log \pi_1  
+  
n_2\log \pi_2  
-  
\frac{n_Cd}{2}  
\left[  
\log(2\pi\hat{\sigma}_{12}^2)+1  
\right].$$

The term:

$$n_1\log \pi_1+n_2\log \pi_2$$

naturally penalizes extremely unbalanced splits. Therefore, the method does not require a hard balanced partition constraint like BKHK.

---

## 6. BIC-Regularized Likelihood-Ratio Score

A direct likelihood-ratio test is not ideal here because the comparison between one Gaussian component and two Gaussian components belongs to a mixture-model-type setting, where the regular chi-square asymptotic approximation may fail under nonstandard conditions. Self and Liang showed that likelihood-ratio tests may have nonstandard asymptotic distributions when regularity conditions are violated.[卡内基梅隆大学统计与数据科学+1](https://www.stat.cmu.edu/~brian/763-2015/week06/papers/self-liang-1987.pdf?utm_source=chatgpt.com)

Therefore, instead of using a conventional LRT $p$-value, we define a BIC-regularized likelihood-ratio score:

$$S(C\rightarrow C_1,C_2)  
=  
2[\ell_1(C_1,C_2)-\ell_0(C)]  
-  
\lambda\Delta p\log n_C.$$

Here, $\lambda$ is a penalty coefficient. The default setting is:

$$\lambda=1.$$

The one-cluster model has:

$$p_0=d+1$$

parameters, including one $d$-dimensional centroid and one variance.

The two-cluster model has:

$$p_1=2d+2$$

parameters, including two $d$-dimensional centroids, one shared variance, and one independent mixture proportion.

Thus:

$$\Delta p=p_1-p_0=d+1.$$

Therefore, the final split score is:

$$\boxed{  
S(C\rightarrow C_1,C_2)  
=  
2[\ell_1(C_1,C_2)-\ell_0(C)]  
-  
\lambda(d+1)\log n_C.  
}$$

The split decision is:

$$\boxed{  
C\text{ is split if }S(C\rightarrow C_1,C_2)>0.  
}$$

Otherwise, the node is not split:

$$\boxed{  
C\text{ becomes a terminal leaf if }S(C\rightarrow C_1,C_2)\le 0.  
}$$

---

## 7. Candidate Split Generation

The proposed module needs to replace HBNC while keeping a similar hierarchical binary structure. Therefore, instead of fitting a full Gaussian mixture model by EM, we generate candidate splits through a lightweight projection-based strategy.

First, for node $C$, obtain a coarse binary direction using binary k-means or the original BKHK-style binary partition. Let the two preliminary centers be $c_1$ and $c_2$. The split direction is:

$$u  
=  
\frac{c_1-c_2}{\|c_1-c_2\|_2+\varepsilon}.$$

Each sample is projected onto this direction:

$$z_i=u^\top x_i.$$

After sorting:

$$z_{(1)}\le z_{(2)}\le\cdots\le z_{(n_C)},$$

each valid split point $k$ defines:

$$C_1(k)=\{x_{(1)},x_{(2)},\ldots,x_{(k)}\},$$ $$C_2(k)=\{x_{(k+1)},x_{(k+2)},\ldots,x_{(n_C)}\}.$$

To avoid meaningless tiny clusters, only split points satisfying:

$$n_{\min}\le k\le n_C-n_{\min}$$

are considered.

For each valid $k$, compute:

$$S_k  
=  
S(C\rightarrow C_1(k),C_2(k)).$$

Then choose:

$$k^*  
=  
\arg\max_k S_k.$$

The node is split only if:

$$S_{k^*}>0.$$

This preserves the recursive binary structure of HBNC, while replacing its Otsu-style thresholding with a statistically motivated model-selection criterion.

---

## 8. Automatic Stopping Rule

For each view $v$, the algorithm maintains a leaf-node set:

$$\mathcal{L}^{(v)}.$$

Initially:

$$\mathcal{L}^{(v)}=\{X^{(v)}\}.$$

For every node $C\in\mathcal{L}^{(v)}$, the algorithm evaluates the best BIC-LR split score:

$$S^*(C)=\max_k S_k.$$

If:

$$S^*(C)>0,$$

then $C$ is replaced by two child nodes.

If:

$$S^*(C)\le 0,$$

then $C$ remains a leaf node.

The recursion terminates when all current leaf nodes satisfy:

$$S^*(C)\le 0.$$

The final number of anchors for the $v$-th view is:

$$m_v=|\mathcal{L}^{(v)}|.$$

Thus, the proposed module automatically determines the anchor number for each view without manually specifying $m_v$.

---

## 9. Anchor Output and Anchor Quality

After the recursion terminates, the final leaf nodes are:

$$\mathcal{L}^{(v)}  
=  
\{C_1^{(v)},C_2^{(v)},\ldots,C_{m_v}^{(v)}\}.$$

Each leaf node generates one anchor. To keep the interface consistent with 3AMVC, the anchor can be defined as the centroid of the leaf cluster:

$$\theta_j^{(v)}  
=  
\frac{1}{|C_j^{(v)}|}  
\sum_{x_i^{(v)}\in C_j^{(v)}}x_i^{(v)}.$$

Then:

$$\Theta^{(v)}  
=  
\{\theta_1^{(v)},\theta_2^{(v)},\ldots,\theta_{m_v}^{(v)}\}.$$

The anchor quality follows the original 3AMVC intra-cluster distance criterion:

$$Q^{(v)}  
=  
\sum_{j=1}^{m_v}  
\sum_{x_i^{(v)}\in C_j^{(v)}}  
\|x_i^{(v)}-\theta_j^{(v)}\|_2^2.$$

A smaller $Q^{(v)}$ indicates higher anchor quality. The baseline view is selected as in the original 3AMVC:

$$b=\arg\min_v Q^{(v)}.$$

No new baseline selection rule is introduced.

---

# Pseudocode

## Algorithm 1: BIC-LR-HBNC Anchor Selection

```
Algorithm 1: BIC-LR-HBNC Anchor Selection

Input:
    X ∈ R^{n×d}: data matrix of one view
    λ: BIC penalty coefficient
    n_min: minimum allowable node size
    ε: numerical constant

Output:
    Θ: selected anchors
    C_set: final leaf clusters
    Q: anchor quality

1:  Initialize the leaf set:
        L ← { {1,2,...,n} }

2:  repeat
3:      split_flag ← false
4:      L_new ← ∅

5:      for each node C in L do

6:          if |C| < 2n_min then
7:              Add C into L_new
8:              continue
9:          end if

10:         Generate a preliminary binary partition of C
            and obtain two coarse centers c1 and c2

11:         Compute the projection direction:
                u ← (c1 - c2) / (||c1 - c2||2 + ε)

12:         Project all samples in C:
                z_i ← u^T x_i

13:         Sort samples according to z_i:
                z_(1) ≤ z_(2) ≤ ... ≤ z_(|C|)

14:         Compute the one-cluster log-likelihood ℓ0(C)

15:         best_score ← -∞
16:         best_split ← null

17:         for k = n_min to |C| - n_min do

18:             Define candidate sub-clusters:
                    C1(k) ← {x_(1),...,x_(k)}
                    C2(k) ← {x_(k+1),...,x_(|C|)}

19:             Compute the two-cluster log-likelihood:
                    ℓ1(C1(k), C2(k))

20:             Compute the BIC-LR score:
                    S_k ← 2[ℓ1(C1(k),C2(k)) - ℓ0(C)]
                          - λ(d+1)log|C|

21:             if S_k > best_score then
22:                 best_score ← S_k
23:                 best_split ← {C1(k), C2(k)}
24:             end if

25:         end for

26:         if best_score > 0 then
27:             Add the two child nodes in best_split into L_new
28:             split_flag ← true
29:         else
30:             Add C into L_new
31:         end if

32:     end for

33:     L ← L_new

34: until split_flag = false

35: C_set ← L

36: for each leaf cluster C_j in C_set do
37:     Generate anchor θ_j as the centroid of C_j
38: end for

39: Θ ← {θ_j}_{j=1}^{|C_set|}

40: Compute anchor quality:
        Q ← Σ_j Σ_{x_i∈C_j} ||x_i - θ_j||_2^2

41: return Θ, C_set, Q
```

---

## Algorithm 2: 3AMVC with BIC-LR-HBNC Replacement

```
Algorithm 2: 3AMVC with BIC-LR-HBNC Anchor Selection

Input:
    Multi-view data {X^(v)}_{v=1}^V
    Parameters of original 3AMVC
    λ, n_min, ε for BIC-LR-HBNC

Output:
    Final clustering labels

1:  for each view v = 1,...,V do

2:      Replace the original HBNC module with BIC-LR-HBNC:
            [Θ^(v), C_set^(v), Q^(v)]
            ← BIC-LR-HBNC(X^(v), λ, n_min, ε)

3:      Learn the anchor graph Z^(v)
        using the original 3AMVC anchor graph learning module

4:  end for

5:  Select the baseline view using the original 3AMVC rule:
        b ← argmin_v Q^(v)

6:  for each non-baseline view v ≠ b do

7:      Align Z^(v) to the baseline anchor graph Z^(b)
        using the original 3AMVC anchor alignment module

8:  end for

9:  Fuse the aligned anchor graphs:
        Z_aligned ← original 3AMVC graph fusion rule

10: Perform spectral embedding on Z_aligned

11: Apply K-means to obtain final clustering labels

12: return final labels
```

---

# Complexity Discussion

For a node $C$ with $n_C$ samples and feature dimension $d$, the preliminary binary partition costs approximately:

$$O(I n_C d),$$

where $I$ is the number of iterations used in binary k-means or the preliminary bipartite partition.

Projection and sorting cost:

$$O(n_C d+n_C\log n_C).$$

If the candidate split scores are computed with sufficient statistics or prefix sums, scanning all valid split points costs:

$$O(n_C d).$$

Therefore, the node-level complexity is:

$$\boxed{  
O(I n_C d+n_C\log n_C).  
}$$

If the resulting binary tree is approximately balanced and produces $m_v$ anchors in the $v$-th view, the anchor selection complexity is:

$$\boxed{  
O(I n d_v\log m_v+n\log n).  
}$$

This replacement does not introduce an $n\times n$ similarity matrix, full covariance estimation, or EM-based Gaussian mixture fitting. Therefore, it remains a lightweight replacement for the original HBNC module and preserves the low-complexity design motivation of 3AMVC.

---

最终你这一节可以命名为：

$$\boxed{  
\text{BIC-Regularized Likelihood-Ratio Anchor Selection}  
}$$

或者更贴近原论文模块命名：

$$\boxed{  
\text{BIC-LR-HBNC}  
}$$

我建议论文里用 **BIC-LR-HBNC**，因为它明确表达了：这是对原 HBNC 模块的替换，而不是重写整个 3AMVC。