<a id="top"></a>

<div align="center">

<h1>Votes Unseen · 隐形选票与公平重构</h1>

<p>
  <strong>《与星共舞》隐形粉丝投票反演、赛制反事实推演与公平性机制重构</strong><br />
  <sub>2026 美国大学生数学建模竞赛（MCM）&middot; Problem C &middot; 队伍 <code>#2612205</code> &middot; 34 季节目 &middot; 280+ 淘汰周</sub>
</p>

<p>
  <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/stargazers"><img src="https://img.shields.io/github/stars/orbit-nomad/2026_MCM_Problem_C?style=flat-square&logo=github&color=2563EB&labelColor=0F172A" alt="GitHub Stars" /></a>
  <a href="./2612205.pdf"><img src="https://img.shields.io/badge/完整论文-PDF%20全文-E11D48?style=flat-square&logo=adobeacrobatreader&logoColor=white&labelColor=0F172A" alt="完整论文 PDF" /></a>
  <a href="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.pdf"><img src="https://img.shields.io/badge/建模框架-LaTeX%20矢量%20PDF-7C3AED?style=flat-square&logo=latex&logoColor=white&labelColor=0F172A" alt="LaTeX 框架 PDF" /></a>
  <img src="https://img.shields.io/badge/赛事-2026%20MCM%20Problem%20C-0284C7?style=flat-square&labelColor=0F172A" alt="2026 MCM Problem C" />
  <img src="https://img.shields.io/badge/核心成果-帕累托最优%20LBG--Runoff-059669?style=flat-square&labelColor=0F172A" alt="帕累托最优" />
  <img src="https://img.shields.io/badge/技术栈-Python%20%C2%B7%20XGBoost%20%C2%B7%20SHAP%20%C2%B7%20TikZ-D97706?style=flat-square&labelColor=0F172A" alt="Python XGBoost SHAP TikZ" />
</p>

<p>
  <a href="./README.md">English</a> &nbsp;&middot;&nbsp; <strong>简体中文</strong>
</p>

<p>
  <a href="#tldr">核心摘要</a> &bull;
  <a href="#framework">LaTeX 框架图</a> &bull;
  <a href="#benchmarks">量化基准</a> &bull;
  <a href="#methodology">四大任务方法</a> &bull;
  <a href="#visual-tour">图表精选</a> &bull;
  <a href="#reproduce">一键复现</a> &bull;
  <a href="#structure">目录结构</a> &bull;
  <a href="#citation">引用格式</a>
</p>

<br />

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-zh-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-zh-light.png" />
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-zh-light.png" alt="Votes Unseen — CCF-A 顶会风格多面板主视觉图（《与星共舞》34 季真实数据驱动）" width="100%" />
</picture>

<br />
<sub>
  <em>基于 34 季真实处理数据由 Python（<code>matplotlib</code>）直接绘制的 CCF-A 顶会风格主图（<a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/blob/assets/assets/generate_hero_ccfa.py">generate_hero_ccfa.py</a>）&middot; 自动适配 GitHub 浅色与深色模式。</em>
</sub>

</div>

<details>
<summary><strong>🌗 对比预览浅色与深色双风格顶会主图</strong></summary>
<br />
<table>
  <tr>
    <th width="50%">☀️ 浅色模式 · 顶会论文白</th>
    <th width="50%">🌙 深色模式 · 午夜石板蓝</th>
  </tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-zh-light.png" alt="主视觉图浅色模式" width="100%" /></td>
    <td><img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-zh-dark.png" alt="主视觉图深色模式" width="100%" /></td>
  </tr>
</table>
</details>

<br />

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="tldr"></a>

## 核心摘要与主要贡献（TL;DR）

> [!IMPORTANT]
> **核心科学问题**：《与星共舞》（DWTS）34 季的每周淘汰由专业评委分与数百万**从未公开的粉丝选票**共同决定。本文将隐形粉丝选票建模为**带约束贝叶斯逆向优化问题**，基于全 34 季**反事实推演**审计赛制偏向，运用 **TreeSHAP** 解耦评委与观众评价机制，并提出帕累托最优新赛制 **LBG-Runoff**——将争议指数降低 **14.8%**，同时将节目精彩度提升 **18.5%**。

<table>
  <tr>
    <td width="25%" align="center">
      <h3>87.2% / 76.8%</h3>
      <sub><strong>淘汰预测交叉验证准确率</strong><br />百分比制 / 排名制<br />（95% CI 均值 &plusmn;8.3% &middot; 命中 0.839）</sub>
    </td>
    <td width="25%" align="center">
      <h3>26.7%</h3>
      <sub><strong>跨赛制周淘汰分歧率</strong><br />超四分之一周次结果不同<br />（评委救人制改变 19.1% 周次）</sub>
    </td>
    <td width="25%" align="center">
      <h3>13.7&times;</h3>
      <sub><strong>粉丝年龄敏感度倍差</strong><br />SHAP 0.165 vs 0.012<br />（评委 R&sup2; 0.951 vs 粉丝 0.309）</sub>
    </td>
    <td width="25%" align="center">
      <h3>&minus;14.8% CI &middot; +18.5%</h3>
      <sub><strong>LBG-Runoff 帕累托收益</strong><br />争议指数下降 &amp; 精彩度跃升<br />（极端结果率 8.7% &rarr; 5.3%）</sub>
    </td>
  </tr>
</table>

- **`[C1]` 贝叶斯隐形选票反演（`BFE-Prior`）** — 在对数空间融合 Google Trends 热度增幅、收视率幂律（$T = 0.1043\,V^{3.282}$）、评委分与地区先验，结合带松弛变量的淘汰约束求解 QP / MILP 并以 Bootstrap 量化置信区间。
- **`[C2]` 全 34 季赛制反事实审计** — 统计检验证明百分比法显著更偏向粉丝（**73.7% vs. 66.6%** 一致率，$p < 0.05$），量化「评委救人制」干预比例（**19.1%** 适用周次），并对四大争议案例开展 1,000 次蒙特卡洛风险压测。
- **`[C3]` 双评价体系 TreeSHAP 解耦** — 交叉验证 OLS、Ridge、随机森林与 XGBoost，揭示评委与观众的本质分歧：技术分高度可预测（$R^2 > 0.87$）且人口学中立，粉丝投票则呈现 **13.7&times;** 年龄敏感度、行业溢价分化与较弱舞伴相关性（$r = 0.47$）。
- **`[C4]` 帕累托最优 `LBG-Runoff` 赛制与制片人备忘录** — 结合对数压缩（$\ln(1+V)$）、动态几何融合（$\alpha_t: 0.6 \to 0.4$）与两阶段 **Danger Zone ($k=3$) + Runoff** 机制，无需改造节目基础设施即可落地。

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="framework"></a>

## 端到端系统建模框架（LaTeX / TikZ）

<div align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.png" alt="Votes Unseen — 2026 美赛 C 题 LaTeX 建模与赛制重构框架图" width="100%" />
  <br />
  <sub>
    原生 <strong>LaTeX / TikZ</strong> 精绘，内置 8 枚定制双色矢量图标与数学微图表 &middot;
    <a href="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.pdf">下载矢量 PDF</a> &bull;
    <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/blob/assets/assets/framework.tex">查看 TikZ 源码</a> &bull;
    <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/blob/assets/assets/generate_icons.py">图标生成脚本</a>
  </sub>
</div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="benchmarks"></a>

## 量化基准与历史回测结果

### 表 1 &middot; 三种投票赛制公平性、精彩度与经典争议案例回测（34 季，280 有效周）

| 投票合并机制 | 争议指数 (CI &darr;) | 极端结果概率 (ERP &darr;) | 综合精彩度 (&uarr;) | Bobby Bones (S27) | Bristol Palin (S11) | Jerry Rice (S2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **百分比法** *(S3–S27)* | `1.42 ± 0.31` | `8.7%` | `0.453` | 冠军 *(第 1 名)* | 季军 *(第 3 名)* | 亚军 *(第 2 名)* |
| **排名法** *(S1–2, S28–34)* | `1.38 ± 0.28` | `7.9%` | `0.473` | — | — | — |
| **LBG-Runoff（本文方案）** | **`1.21 ± 0.24`** *(−14.8%)* | **`5.3%`** *(相对下降 39.1%)* | **`0.537`** *(+18.5%)* | **第 6 名** | **第 5 名** | **第 4 名** |

### 表 2 &middot; 多模型五折交叉验证预测基准（任务三）

| 模型 | 评委分 $R^2$ | 粉丝投票 $R^2$ | 可解释性 | 核心职责 |
| :--- | :---: | :---: | :---: | :--- |
| **XGBoost** ($\eta=0.1,\, d=4$) | `0.951 ± 0.023` | `0.309 ± 0.029` | TreeSHAP ($O(TLD^2)$) | 精确边际特征归因 |
| **随机森林（Random Forest）** | **`0.957 ± 0.012`** | **`0.407 ± 0.096`** | Gini / 置换重要度 | 非线性稳定性交叉验证 |
| **岭回归（Ridge）** | `0.874 ± 0.038` | `0.321 ± 0.088` | 显式系数与优势比 OR | 参数显著性与行业效应检验 |

> [!TIP]
> **面向节目制片人的落地蓝图**：将动态评委权重 $\alpha_t$ 随赛程由 `0.6`（前期重技术）平滑递减至 `0.4`（决赛期顺应观众情感共鸣），稳稳落在平衡区间 $\alpha \in [0.4, 0.6]$（$B(\alpha) > 0.82$）。蒙特卡洛模拟预计可将高争议周次（$\text{CI} > 2$）降低 **45%**（`12.3% → 6.7%`），周均直播悬念时长由 **8 分钟延长至 14 分钟**。

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="methodology"></a>

## 四大任务建模方法详解

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>任务一 &middot; BFE-Prior 隐形粉丝选票反演</h4>
      <ul>
        <li><strong>对数空间几何先验</strong>：融合评委 Softmax 份额 $s_i^{(w)}$、Google Trends 热度增幅 $\Delta p_i$、播前即时热度 $t_i^{(w)}$ 与地区权重 $d_i$，结合收视幂律 $T = 0.1043\,V^{3.282}$ 标定总票池。</li>
        <li><strong>带松弛逆向优化</strong>：在单纯形与每周淘汰不等式约束下求解 QP / MILP（6 种求解器对比，<code>PercentSmooth</code> 平均命中率 <strong>0.839</strong>；交叉验证 <strong>87.2%</strong> / <strong>76.8%</strong>）。</li>
        <li><strong>不确定性诊断</strong>：Bootstrap 与蒙特卡洛区间证明不同选手与不同周次的可辨识度存在显著异质性（95% CI 均值 <strong>&plusmn;8.3%</strong>）。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>任务二 &middot; 赛制反事实推演与偏向审计</h4>
      <ul>
        <li><strong>全 34 季反事实重演</strong>：将<strong>百分比法</strong>（$p_J + p_V$）与<strong>排名法</strong>（$r_J + r_V$）同时应用于全部赛季，发现两者在 <strong>26.7%</strong> 周次中产生不同淘汰结果。</li>
        <li><strong>偏向性统计检验证明</strong>：百分比法保留绝对票差，与纯粉丝意愿一致率显著更高（<strong>73.7% vs. 66.6%</strong>，$p &lt; 0.05$）；排名法将悬殊票差压缩为序数，相对更偏向评委技术分。</li>
        <li><strong>评委救人制与争议案例</strong>：Judges' Save 改变了 <strong>19.1%</strong> 适用周次的淘汰结果；1,000 次含噪蒙特卡洛模拟深入剖析 Jerry Rice、Billy Ray Cyrus、Bristol Palin 与 Bobby Bones。</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>任务三 &middot; 多模型集成与 TreeSHAP 特征归因</h4>
      <ul>
        <li><strong>可预测性不对称</strong>：可观测舞技主导评委打分（$R^2 = 0.951$–$0.957$），而粉丝投票受外生情绪与热度影响显著（$R^2 = 0.309$–$0.407$）。</li>
        <li><strong>驱动机制本质分歧</strong>：评委对人口学特征保持中立；粉丝投票呈现高达 <strong>13.7&times;</strong> 的年龄敏感度（SHAP <code>0.165</code> vs <code>0.012</code>），系统性偏爱年轻选手。</li>
        <li><strong>行业背景与职业舞伴效应</strong>：喜剧演员享有人气溢价（OR <code>1.218</code>），模特面临劣势（OR <code>0.607</code>）；30 位职业舞伴在评委与粉丝两端的效应仅呈弱正相关（$r = 0.47,\, p = 0.008$）。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>任务四 &middot; LBG-Runoff 新赛制与敏感性分析</h4>
      <ul>
        <li><strong>对数压缩 + 几何融合</strong>：$\ln(1+V_{i,t})$ 将 5:1 极端刷票差距压缩至 <code>1.11:1</code>；几何平均 $J_{i,t}^{\alpha_t} \cdot F_{i,t}^{1-\alpha_t}$ 引入「短板惩罚」，抑制偏科晋级。</li>
        <li><strong>两阶段危险区加赛</strong>：LBG 末三位（$k=3$）进入 Danger Zone，加赛阶段按 $R_i = 0.6\,p_J^{(i)} + 0.4\,p_V^{(i)}$ 决出淘汰，兼具救赎弧线与高戏剧张力。</li>
        <li><strong>帕累托前沿与制片人备忘录</strong>：在公平–精彩度空间实现帕累托占优，并随论文附带致 DWTS 执行制片人的完整决策备忘录。</li>
      </ul>
    </td>
  </tr>
</table>

<details>
<summary><strong>📐 核心数学公式展开（BFE-Prior、LBG-Runoff 与三维精彩度）</strong></summary>

#### 1. 对数空间几何平均先验（Model A: BFE-Prior）

$$\log \hat{f}_i^{(w)} = \frac{1}{\sum_k \alpha_k}\Big(\alpha_1 \log s_i^{(w)} + \alpha_2 \log \Delta p_i + \alpha_3 \log t_i^{(w)} + \alpha_4 \log d_i\Big) + C$$

#### 2. 对数融合几何评分与两阶段加赛（任务四：LBG-Runoff）

$$C_{i,t} = \left(J_{i,t}\right)^{\alpha_t} \times \left(F_{i,t}\right)^{1-\alpha_t}, \qquad J_{i,t} = \frac{S_{i,t}}{\sum_j S_{j,t}}, \qquad F_{i,t} = \frac{\ln(1 + V_{i,t})}{\sum_j \ln(1 + V_{j,t})}$$

$$\alpha_t = 0.6 - 0.2 \cdot \frac{t}{T}, \qquad R_i = 0.6\,\frac{S_i}{\sum_j S_j} + 0.4\,\frac{V_i}{\sum_j V_j} \quad (i \in \text{Danger Zone},\; k=3)$$

#### 3. 三维综合精彩度指标

$$\text{Excitement} = \frac{1}{3}\Big(\underbrace{\frac{1}{1+\text{CV}}}_{\text{竞争烈度 Comp}} + \underbrace{\frac{1}{1+\Delta_{\text{gap}}}}_{\text{逆袭潜力 UP}} + \underbrace{\frac{k}{n}\Big(1 - \frac{|C_{(n-k+1)}-C_{(n-k)}|}{C_{(1)}-C_{(n)}}\Big)}_{\text{悬念指数 DI}}\Big)$$

</details>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="visual-tour"></a>

## 核心可视化图表精选

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task2_alignment.png" alt="赛制与纯粉丝/纯评委一致率对比" width="100%" /><br />
      <strong>任务二 &middot; 34 季投票规则一致率对比</strong><br />
      <sub>百分比法与排名法分别与纯粉丝意愿、纯评委评分的逐季一致率演化。</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task3_shap_importance.png" alt="TreeSHAP 特征重要性对比" width="100%" /><br />
      <strong>任务三 &middot; TreeSHAP 特征归因对比</strong><br />
      <sub>基于全局平均 <code>|SHAP|</code> 揭示评委模型与粉丝模型高达 13.7&times; 的年龄敏感度差异。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task4_lbg_formula.png" alt="LBG 公式对技术与人气的平衡作用" width="100%" /><br />
      <strong>任务四 &middot; LBG 对数压缩与几何融合机制</strong><br />
      <sub>直观展示 $\ln(1+V)$ 压缩如何抑制极端票差碾压技术分，重塑平衡综合得分。</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task4_pareto_scatter.png" alt="公平性与精彩度帕累托前沿" width="100%" /><br />
      <strong>任务四 &middot; 公平性–精彩度帕累托前沿</strong><br />
      <sub>LBG-Runoff（绿色）同时压低争议指数并抬升周精彩度，全面占据帕累托占优象限。</sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>📊 展开更多图表：$\alpha$ 参数敏感性、SHAP-XGBoost 流程与任务一求解器对比</strong></summary>
<br />
<p align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/sensitivity_alpha.png" alt="Alpha 权重参数敏感性分析" width="90%" /><br />
  <sub><strong>参数敏感性分析</strong> — 评委/粉丝相关性权衡曲线与综合平衡分优化，验证 $\alpha \in [0.4, 0.6]$ 稳健区间。</sub>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task3_shap_framework.png" alt="SHAP-XGBoost 解释框架" width="90%" /><br />
  <sub><strong>SHAP-XGBoost 归因框架</strong> — 评委与粉丝双支路特征工程、五折训练与多模型交叉验证流程。</sub>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task1_consistency.png" alt="任务一模型一致性指标" width="85%" /><br />
  <sub><strong>任务一模型一致性</strong> — 六种逆向优化求解器的淘汰命中率、Bottom-2 匹配率与 Kendall's $\tau$ 对比。</sub>
</p>
</details>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="reproduce"></a>

## 一键复现完整管线

```bash
# 1. 克隆仓库并安装 Python 依赖
git clone https://github.com/orbit-nomad/2026_MCM_Problem_C.git
cd 2026_MCM_Problem_C
pip install -r requirements.txt

# 2. 运行全流程建模脚本（预处理 → 任务一至四 → 敏感性分析）
python 2026_MCM_C/src/date_preprocess.py
python 2026_MCM_C/src/task1.py --emit-fan-share-final --estimate-total-votes --emit-fan-votes
python 2026_MCM_C/src/task2.py
python 2026_MCM_C/src/task3.py
python 2026_MCM_C/src/task4.py
python 2026_MCM_C/src/sensitivity.py
```

<details>
<summary><strong>🎨 重新生成论文图表与编译 LaTeX 最终论文（<code>2612205.pdf</code>）</strong></summary>

```bash
# 重新生成 2026_MCM_C/figs/ 下的高清分析图表
python scripts/task_1_visualization.py
python scripts/task_2_visualization.py
python scripts/task_3_visualization.py
python scripts/task_4_visualization.py

# 编译完整美赛论文（请保持 2026_MCM_C/figs/ 目录结构不变）
xelatex report-en.tex
xelatex report-en.tex
```

</details>

<a id="structure"></a>

<details>
<summary><strong>📂 仓库目录结构与核心入口</strong></summary>

```text
2026_MCM_Problem_C/
├── README.md / README.zh-CN.md        # 中英文项目主页（默认英文）
├── 2612205.pdf                        # 最终提交论文 PDF（队伍编号 #2612205）
├── report-en.tex / mcmthesis.cls      # 论文完整 LaTeX 源码与美赛排版模板
├── requirements.txt                   # Python 环境依赖清单
├── scripts/                           # 四大任务可视化图表重绘脚本
├── 2026_MCM_C/
│   ├── src/                           # 核心建模源码（预处理、Task 1–4、敏感性分析）
│   ├── data/raw/                      # 官方 DWTS 评分、Bottom-2 与收视率原始数据
│   ├── data/processed/                # 隐票反演结果、蒙特卡洛模拟与 SHAP 输出表
│   ├── figs/                          # 论文引用的全套高清图表
│   ├── Task1.md .. Task4.md           # 各任务建模思路与 Task2_Report.md 详尽报告
│   └── problem_zh.md                  # 赛题中文解读笔记
└── 额外数据集/                         # 补充的 Google Trends、首播日期与地区发展程度数据
```

| 入口路径 | 说明 |
| :--- | :--- |
| **[`2612205.pdf`](./2612205.pdf)** | 最终提交论文全文（*Votes Unseen*） |
| **[`report-en.tex`](./report-en.tex)** | 论文 LaTeX 完整源码 |
| **[`2026_MCM_C/Task2_Report.md`](./2026_MCM_C/Task2_Report.md)** | 投票规则比较与四大争议案例详析报告 |
| **[`2026_MCM_C/data/processed/`](./2026_MCM_C/data/processed/)** | 全部建模输出 CSV、Bootstrap 区间与 SHAP 汇总表 |
| **[`assets` 独立分支](https://github.com/orbit-nomad/2026_MCM_Problem_C/tree/assets/assets)** | 托管 Python CCF-A 顶会主图、LaTeX `framework.{tex,pdf,png}`、自定义图标与精选图表 |

</details>

<a id="citation"></a>

<details>
<summary><strong>📖 引用格式（BibTeX）</strong></summary>

```bibtex
@misc{orbitnomad2026mcm_c,
  title  = {Votes Unseen: Inferring Hidden Fan Votes and Redesigning ``Fairness''},
  author = {MCM Team 2612205 (orbit-nomad)},
  year   = {2026},
  note   = {2026 Mathematical Contest in Modeling (MCM), Problem C},
  url    = {https://github.com/orbit-nomad/2026_MCM_Problem_C}
}
```

</details>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<div align="center">
  <p>
    <sub>
      <strong>2026 MCM Problem C</strong> &middot; Team <code>#2612205</code> &middot;
      <a href="./2612205.pdf">完整论文 (PDF)</a> &middot;
      <a href="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.pdf">建模框架 (PDF)</a> &middot;
      <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/tree/assets/assets">视觉资产分支</a> &middot;
      <a href="#top">返回顶部 &uarr;</a>
    </sub>
  </p>
</div>
