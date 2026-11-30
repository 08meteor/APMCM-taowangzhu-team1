# Problem D 最终建模路线与结果边界

本文档按已归档的最终脚本整理，替代最初的项目骨架方案。可执行代码位于 `modeling/` 和 `charts/scripts/`；命令行用法见仓库首页。

## 数据与标签口径

- `V` 是五项惩罚的和。训练时读取赛题 CSV 自带 `V`；脚本复算仅作一致性检查，保留浮点舍入差异。
- 原始训练、验证和 holdout 切分保持不变，Q1 交叉验证按 `(A,B)` 分组。`gap = 0` 表示金属性，不当作缺失值。
- 文件 02 用于 Q1 拟合，文件 03 用于选择和报告验证表现。两者没有 `V=0` 样本，因此不能用它们报告零违反度命中率。
- 文件 04 只有候选成分和 ID，没有官方真实 `V`。其预测只用于排序，不称作真实材料性能或官方命中标签。
- 外部公开数据库的对照是对已保存预测的回顾性审计，不重新拟合、不调参，也不替代组委会 holdout 标签。来源快照的哈希在审计输出中记录。
- 原始竞赛 CSV 保存在本地 `data/raw/`，默认不提交到 Git。

## Problem 1：代理模型与 holdout 排序

`modeling/surrogate/models.py` 将元素类别及交互编码，并从固定的 PubChem 元素表读取原子序数、电负性、原子半径、电离能和电子亲和能。物理描述符按 A/B 两侧编码，同时加入属性均值、绝对差和缺失指示。

脚本比较 Ridge、带 A-B 项的 Ridge、LightGBM 和 XGBoost；树模型同时比较纯类别特征与物理描述符。回归目标为 `log1p(V)`，预测后用 `expm1` 还原。报告 MAE、RMSE、Spearman 相关和 file 03 的 top-50 `V < 1` 命中数。

Q1 file 04 输出由 02 拟合的 LightGBM 描述符配置产生，按预测 `V` 升序排名。代码不读取 file 04 的真实标签。

## Problem 2 与 3：成对交互 QUBO

Q2/Q3 的 LightGBM 描述符教师模型使用 02 与 03 的合并数据重新拟合，再对完整候选池评分：Q2 使用 07 的固定 NO2 池，Q3 使用 08 中的 O3、NO2、FO2 三类 X。候选推理只依赖成分和固定元素表派生的物理描述符，不用 `id` 或候选池没有的晶格、带隙等标签。

`modeling/qubo/optimization.py` 将评分投影为成对 ANOVA 结构，保留 A、B、X 主效应及 A-B、A-X、B-X 交互。Q2 使用 52 个 A 位与 52 个 B 位，共 104 个二进制变量；Q3 再加 3 个 X 位，共 107 个变量。每组施加一个 one-hot 惩罚。代码检查合法状态的 QUBO 能量等于投影分数，并记录投影相对 LightGBM 教师分数的误差；因此 QUBO 是对教师分数的成对近似，不应描述成对任意树模型的无损精确展开。

矩阵、变量次序、惩罚、偏移量和评分表写入 `modeling/results/`。输出应与输入文件哈希和代码版本一同归档。

## 求解与稳定性范围

`modeling/solver/annealing.py` 运行 Kaiwu 本地经典模拟退火，比较多个随机种子和惩罚系数，并记录返回数、可行率、可行解目标差和运行时间。整数精度分析关注 Ising 系数取整造成的合法状态并列。

这段代码没有调用量子硬件或 SPQC。除非另有对应新矩阵的真实设备日志，不得据此声称完成了量子硬件稳定性、shots、任务数或 DFT 成本测量。Kaiwu SDK 单独安装；授权码和 license 不入库。

## 外部公开数据回顾性审计

`modeling/evaluation/audit_public.py` 接受官方 CSV、Matminer Castelli 快照和 CMR cubic perovskites 数据库，先核对哈希，再比较公开来源与 02/03 标签，并将已保存的 04 排序与 Matminer 公开记录匹配。输出需标记为回顾性公开源核验，不能表述为独立盲测、实验验证或官方评奖结果。

## 可复现运行顺序

在仓库根目录准备 `data/raw/` 下的官方文件，并按 `requirements.txt` 安装 Python 依赖：

```bash
python -m modeling.evaluation.screening data/raw --out modeling/results
python -m modeling.qubo.optimization data/raw --out modeling/results
python -m modeling.solver.annealing --out modeling/results
python charts/scripts/figures.py
```

公共源审计为可选步骤，需要单独提供已固定版本的 Matminer JSON.GZ 和 CMR SQLite 文件：

```bash
python -m modeling.evaluation.audit_public data/raw /path/to/castelli_perovskites.json.gz /path/to/cubic_perovskites.db
```

脚本输出 CSV 和 PDF 到 `modeling/results/` 与 `charts/outputs/`。审定的论文图再复制至 `paper/figures/`。Python 版本为 3.10.22；Kaiwu SDK 1.4.3 须按竞赛平台渠道另行安装。运行 SA 还需有效的本地授权。
