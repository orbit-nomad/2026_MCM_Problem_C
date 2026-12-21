<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/banner-zh-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/banner-zh-light.svg" />
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/banner-zh-dark.svg" alt="Votes Unseen — 2026 美赛 C 题完整建模方案" width="960" />
</picture>

<br /><br />

<p>
  <strong>Votes Unseen：《与星共舞》隐形粉丝投票反演与「公平性」机制重构</strong><br />
  <sub><strong>2026 美国大学生数学建模竞赛（MCM）C 题</strong> 完整数学建模代码、可复现数据管线与最终论文（涵盖 34 季节目数据）。</sub>
</p>

<p>
  <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/stargazers"><img src="https://img.shields.io/github/stars/orbit-nomad/2026_MCM_Problem_C?style=flat-square&logo=github&color=4F46E5&labelColor=0F172A" alt="GitHub Stars" /></a>
  <img src="https://img.shields.io/badge/赛事-2026%20MCM%20Problem%20C-6D28D9?style=flat-square&labelColor=0F172A" alt="2026 MCM Problem C" />
  <img src="https://img.shields.io/badge/队伍编号-%232612205-0284C7?style=flat-square&labelColor=0F172A" alt="Team 2612205" />
  <img src="https://img.shields.io/badge/数据范围-34%20季%20%C2%B7%20280%2B%20周-059669?style=flat-square&labelColor=0F172A" alt="34 季" />
  <a href="./2612205.pdf"><img src="https://img.shields.io/badge/完整论文-PDF%20全文-E11D48?style=flat-square&logo=adobeacrobatreader&logoColor=white&labelColor=0F172A" alt="完整论文 PDF" /></a>
  <img src="https://img.shields.io/badge/技术栈-Python%20%C2%B7%20XGBoost%20%C2%B7%20LaTeX-D97706?style=flat-square&labelColor=0F172A" alt="Python XGBoost LaTeX" />
</p>

<p>
  <a href="./README.md">English</a> &nbsp;&middot;&nbsp; <strong>简体中文</strong>
</p>

<p>
  <a href="#overview">项目概览</a> &bull;
  <a href="#framework">建模框架</a> &bull;
  <a href="#key-results">核心结论</a> &bull;
  <a href="#methodology">四大任务方法</a> &bull;
  <a href="#visual-tour">图表精选</a> &bull;
  <a href="#reproduce">一键复现</a> &bull;
  <a href="#structure">目录结构</a> &bull;
  <a href="./2612205.pdf">完整论文</a>
</p>

</div>

<br />

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="overview"></a>

## 项目概览

在美国热门竞技综艺《与星共舞》（*Dancing with the Stars*, DWTS）中，每周淘汰由专业评委打分与数百万观众投票共同决定，但**真实粉丝投票数据从未对外公开**。节目在 34 个赛季间先后采用**排名法（Ranking）**与**百分比法（Percentage）**，屡次引发技术分垫底却凭人气一路晋级甚至夺冠的公平性争议。

本仓库提供一套端到端、完全可复现的数学建模体系：将不可观测的粉丝选票建模为**带约束潜变量**（Model A: BFE-Prior），通过**反事实历史推演**量化赛制偏向，利用 **SHAP-XGBoost** 揭示评委与观众评价机制的本质分歧，并提出帕累托最优的新赛制——**LBG-Runoff（对数融合几何加权加赛制）**。

<table>
  <tr>
    <td width="25%" align="center">
      <h3>87.2% / 76.8%</h3>
      <sub><strong>淘汰预测交叉验证准确率</strong><br />百分比制 / 排名制<br />（95% 置信区间均值 &plusmn;8.3%）</sub>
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

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="framework"></a>

## 系统建模框架（LaTeX / TikZ 绘制）

<div align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.png" alt="Votes Unseen — 2026 美赛 C 题 LaTeX 建模与赛制重构框架图" width="100%" />
  <br />
  <sub>
    采用 LaTeX / TikZ 结合自定义双色矢量图标与内嵌数学微图表绘制 &middot;
    <a href="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.pdf">高清矢量 PDF</a> &bull;
    <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/blob/assets/assets/framework.tex">TikZ 源码</a>
  </sub>
</div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="key-results"></a>

## 核心量化结论与赛制对比

基于 **34 个赛季（280 个有效淘汰周）**的历史回测验证，**LBG-Runoff** 在「公平性」与「节目观赏性」两个维度上同时帕累托占优：

| 投票合并机制 | 争议指数 (CI &darr;) | 极端结果概率 (ERP &darr;) | 综合精彩度 (&uarr;) | Bobby Bones (S27) | Bristol Palin (S11) | Jerry Rice (S2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **百分比法** *(S3–S27)* | `1.42 ± 0.31` | `8.7%` | `0.453` | 冠军 *(第 1 名)* | 季军 *(第 3 名)* | 亚军 *(第 2 名)* |
| **排名法** *(S1–2, S28–34)* | `1.38 ± 0.28` | `7.9%` | `0.473` | — | — | — |
| **LBG-Runoff（本文方案）** | **`1.21 ± 0.24`** *(−14.8%)* | **`5.3%`** *(相对下降 39.1%)* | **`0.537`** *(+18.5%)* | **第 6 名** | **第 5 名** | **第 4 名** |

> [!TIP]
> **面向节目制片人的落地建议**：采用动态权重策略，使 $\alpha_t$ 随赛程由 `0.6`（前期重技术）平滑递减至 `0.4`（后期顺应情感共鸣），在稳健区间 $\alpha \in [0.4, 0.6]$ 内综合平衡分 $B(\alpha)=\sqrt{\rho_J \rho_F}$ 始终高于 `0.82`，高争议周次（$\text{CI} > 2$）预计降低 **45%**，周均悬念时长由 8 分钟延长至 14 分钟。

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
        <li><strong>对数空间几何先验</strong>：融合评委表现 Softmax 份额 $s_i^{(w)}$、Google Trends 热度增幅 $\Delta p_i$、播前即时热度 $t_i^{(w)}$ 与地区发展权重 $d_i$，结合收视幂律 $T = 0.1043\,V^{3.282}$ 标定总票池。</li>
        <li><strong>带松弛逆向优化</strong>：在概率单纯形与每周淘汰不等式约束下求解 QP / MILP（6 种求解器对比，<code>PercentSmooth</code> 平均命中率 <strong>0.839</strong>；交叉验证 <strong>87.2%</strong> / <strong>76.8%</strong>）。</li>
        <li><strong>不确定性量化</strong>：Bootstrap 与蒙特卡洛抽样证明不同选手与不同周次的可辨识度存在显著差异（95% 置信宽度均值 <strong>&plusmn;8.3%</strong>）。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>任务二 &middot; 赛制反事实推演与偏向审计</h4>
      <ul>
        <li><strong>全 34 季反事实重演</strong>：将<strong>百分比法</strong>（$p_J + p_V$）与<strong>排名法</strong>（$r_J + r_V$）同时应用于全部赛季，发现两者在 <strong>26.7%</strong> 的周次中产生不同淘汰结果。</li>
        <li><strong>偏向性统计检验证明</strong>：百分比法保留绝对票差，与纯粉丝意愿一致率显著更高（<strong>73.7%</strong> vs <strong>66.6%</strong>，$p &lt; 0.05$）；排名法将悬殊票差压缩为序数，相对更偏向评委技术分。</li>
        <li><strong>评委救人制与争议案例</strong>：Judges' Save 改变了 <strong>19.1%</strong> 适用周次的淘汰结果；1,000 次含噪蒙特卡洛模拟深入剖析 Jerry Rice、Billy Ray Cyrus、Bristol Palin 与 Bobby Bones。</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>任务三 &middot; 多模型集成与 TreeSHAP 特征归因</h4>
      <ul>
        <li><strong>四模型五折交叉验证</strong>：OLS、Ridge、随机森林与 XGBoost 对评委分预测精度极高（$R^2 = 0.951$ XGB / $0.957$ RF），而粉丝投票受外生情绪影响大、可预测性显著偏低（$R^2 = 0.309$ / $0.407$）。</li>
        <li><strong>驱动机制本质分歧</strong>：评委打分聚焦技术、对人口学特征保持中立；粉丝投票呈现高达 <strong>13.7&times;</strong> 的年龄敏感度（SHAP <code>0.165</code> vs <code>0.012</code>），系统性偏爱年轻选手。</li>
        <li><strong>行业背景与职业舞伴效应</strong>：喜剧演员享有人气溢价（OR <code>1.218</code>），模特则面临劣势（OR <code>0.607</code>）；30 位职业舞伴在评委与粉丝两端的效应仅呈弱正相关（$r = 0.47,\, p = 0.008$）。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>任务四 &middot; LBG-Runoff 新赛制与敏感性分析</h4>
      <ul>
        <li><strong>对数压缩 + 几何融合</strong>：$\ln(1+V_{i,t})$ 将 5:1 极端刷票差距压缩至 <code>1.11:1</code>；几何平均 $J_{i,t}^{\alpha_t} \cdot F_{i,t}^{1-\alpha_t}$ 引入「短板惩罚」，抑制偏科晋级。</li>
        <li><strong>两阶段危险区加赛</strong>：LBG 末三位（$k=3$）进入 Danger Zone，加赛阶段按 $R_i = 0.6\,p_J^{(i)} + 0.4\,p_V^{(i)}$ 决出淘汰，兼具救赎机会与高戏剧张力。</li>
        <li><strong>帕累托最优与制片人备忘录</strong>：在公平–精彩度前沿占优，并随论文附带致 DWTS 节目执行制片人的完整决策备忘录。</li>
      </ul>
    </td>
  </tr>
</table>

<details>
<summary><strong>📐 核心数学公式展开（BFE-Prior 与 LBG-Runoff）</strong></summary>

#### 1. 对数空间几何平均先验（Model A: BFE-Prior）

$$\log \hat{f}_i^{(w)} = \frac{1}{\sum_k \alpha_k}\Big(\alpha_1 \log s_i^{(w)} + \alpha_2 \log \Delta p_i + \alpha_3 \log t_i^{(w)} + \alpha_4 \log d_i\Big) + C$$

#### 2. 对数融合几何评分与两阶段加赛（任务四：LBG-Runoff）

$$C_{i,t} = \left(J_{i,t}\right)^{\alpha_t} \times \left(F_{i,t}\right)^{1-\alpha_t}, \qquad J_{i,t} = \frac{S_{i,t}}{\sum_j S_{j,t}}, \qquad F_{i,t} = \frac{\ln(1 + V_{i,t})}{\sum_j \ln(1 + V_{j,t})}$$

$$\alpha_t = 0.6 - 0.2 \cdot \frac{t}{T}, \qquad R_i = 0.6\,\frac{S_i}{\sum_j S_j} + 0.4\,\frac{V_i}{\sum_j V_j} \quad (i \in \text{Danger Zone},\; k=3)$$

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
      <strong>任务二 &middot; 投票规则一致率对比</strong><br />
      <sub>34 个赛季中百分比法与排名法分别与纯粉丝意愿、纯评委评分的逐季一致率演化。</sub>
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
<summary><strong>📊 展开更多图表：$\alpha$ 参数敏感性、SHAP-XGBoost 流程与任务一一致性</strong></summary>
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

### 1. 安装依赖
```bash
git clone https://github.com/orbit-nomad/2026_MCM_Problem_C.git
cd 2026_MCM_Problem_C
pip install -r requirements.txt
```

### 2. 运行全流程建模脚本（任务一至四 + 敏感性分析）
```bash
python 2026_MCM_C/src/date_preprocess.py
python 2026_MCM_C/src/task1.py --emit-fan-share-final --estimate-total-votes --emit-fan-votes
python 2026_MCM_C/src/task2.py
python 2026_MCM_C/src/task3.py
python 2026_MCM_C/src/task4.py
python 2026_MCM_C/src/sensitivity.py
```

<details>
<summary><strong>重新生成论文图表与编译 LaTeX 最终论文（<code>2612205.pdf</code>）</strong></summary>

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

- **[`2612205.pdf`](./2612205.pdf)** — 最终提交论文全文（*Votes Unseen*）
- **[`report-en.tex`](./report-en.tex)** — 论文 LaTeX 完整源码
- **[`2026_MCM_C/Task2_Report.md`](./2026_MCM_C/Task2_Report.md)** — 投票规则比较与四大争议案例详析报告
- **[`2026_MCM_C/data/processed/`](./2026_MCM_C/data/processed/)** — 全部建模输出 CSV 与汇总表
- **[`assets` 独立分支](https://github.com/orbit-nomad/2026_MCM_Problem_C/tree/assets/assets)** — 托管 LaTeX 架构图（`framework.tex` / `.pdf` / `.png`）、自定义双色图标、自适应浅/深色 SVG 横幅及 README 精选图表

</details>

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
      <a href="./2612205.pdf">阅读完整论文 (PDF)</a> &middot;
      <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/tree/assets/assets">查看视觉资产分支</a> &middot;
      <a href="#top">返回顶部 &uarr;</a>
    </sub>
  </p>
</div>
