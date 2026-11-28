# 算法代码与复现顺序

此目录整理了论文中使用的建模与优化算法。输入数据按组委会公布的 CSV 文件提供，数据集本身不随代码发布。所有脚本从仓库相对路径读取 data/raw/，将可重建的表格和模型写入 modeling/results/。

## 代码入口

| 阶段 | 文件 | 方法与主要输出 |
|---|---|---|
| 代理模型 | modeling/surrogate/train_surrogate.py | 以 (A,B) 为组做重复交叉验证，选择 Ridge 代理模型，验证 03 并预测无标签 04 |
| QUBO | modeling/qubo/analyze_qubo.py | 将二次代理精确写成 Q2/Q3 QUBO，枚举 one-hot 罚项，检查 Kaiwu Ising 转换与整数精度 |
| 离线求解 | modeling/solver/offline_sampling.py | 使用全精度 QUBO 的单比特 Metropolis 退火作本地基准，并与精确穷举对照 |
| SPQC 结果复核 | modeling/solver/audit_spqc_result.py | 校验提交矩阵、复算平台能量、解码自旋并核对 one-hot 可行性 |
| 标签预算 | modeling/evaluation/budget_replay.py | 在按 (A,B) 留出的候选池上比较随机、静态排序、EI 与枚举策略 |
| 匹配退火 | modeling/evaluation/matched_sa.py | 使用同候选池、同随机种子与预算，评估受约束退火策略 |
| 稳健性 | modeling/evaluation/robustness.py | 分析罚系数、量化位宽、模型种子、训练规模和代理阈值敏感性 |

## 本地数据

把题目提供的数据文件放入 data/raw/ 并保持文件名不变。完整清单见 data/README.md。脚本不会上传或下载原始数据。需要 sha256_public.json 和 02_castelli_train.csv、03_castelli_val.csv、04_castelli_test_holdout.csv、07_castelli_q2_pool.csv、08_castelli_q3_pool.csv、11_castelli_q2_pool_blind.csv、12_castelli_q3_pool_blind.csv。M3 还校验官方文件哈希。

## 运行顺序

从仓库根目录运行，每个阶段使用同一 Python 环境：

    python modeling/surrogate/train_surrogate.py
    python modeling/qubo/analyze_qubo.py
    python modeling/solver/offline_sampling.py
    python modeling/solver/audit_spqc_result.py --matrix PATH_TO_UPLOADED_INT8_MATRIX.csv --source-matrix modeling/results/qubo/tables/M4_Q3_Ising_8bit_integer.csv --candidate-pool modeling/results/qubo/tables/M4_Q3_full_pool_排名与标签.csv --result-json PATH_TO_PLATFORM_RESULT.json --output-dir modeling/results/spqc_audit
    python modeling/evaluation/budget_replay.py
    python modeling/evaluation/matched_sa.py --project . --output modeling/results/matched_sa
    python modeling/evaluation/robustness.py

budget_replay.py 生成 matched_sa.py 所需的基准记录。robustness.py 依赖 M3 与 M4 输出。数据较大，M3 的重复交叉验证和 M7 敏感性分析需要一定运行时间。结果目录由脚本创建，可以从原始公开数据重新生成。

## 依赖与硬件边界

基础分析依赖列在仓库根目录的 requirements.txt。QUBO 分析中的 Ising 矩阵转换使用 Kaiwu SDK。请按竞赛平台说明在本地单独安装受支持的 SDK。SDK 不包含在本仓库，SPQC 任务凭证也不得放入代码或 GitHub Secrets。offline_sampling.py 和预算实验使用本地经典退火或解析枚举，并不提交量子云任务。

SPQC 结果复核工具只读取你提供的平台矩阵导出、结果 JSON 和候选池，不会登录或提交平台任务。结果表中的公开 V 值仅供事后核对，不构成独立盲测成绩。
