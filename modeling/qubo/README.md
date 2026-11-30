# QUBO

`optimization.py` 对 Q2 固定 NO2 的 A/B 网格和 Q3 的 A/B/X 网格构造 QUBO。它以成对 ANOVA 投影保留 A、B、X 主效应及 A-B、A-X、B-X 交互；每个类别组各施加一个 one-hot 惩罚。代码检查合法候选上的 QUBO 分数与投影分数一致，并记录投影对原始 LightGBM 教师分数的近似误差。

Q2 有 104 个二进制变量，Q3 有 107 个。惩罚强度、变量顺序和投影常数保存在生成的 `projection.json`；结果 CSV 默认写入 `modeling/results/`。
