# 最终建模代码

六个论文配套脚本已按功能放入仓库：

- `surrogate/models.py`：类别交互编码、元素描述符、Ridge/Ridge-AB/LightGBM/XGBoost 与指标。
- `evaluation/screening.py`：官方切分上的模型比较，以及 file 04 预测。
- `qubo/optimization.py`：Q2/Q3 候选打分、成对交互投影、one-hot 惩罚与 QUBO 导出。
- `solver/annealing.py`：整数精度敏感性与本地经典模拟退火记录。
- `evaluation/audit_public.py`：用固定公开数据快照回顾性核验已保存的 file 04 预测。
- `../charts/scripts/figures.py`：由结果 CSV 生成定量图。

所有入口从仓库根目录运行，默认结果目录为 `modeling/results/`。原始竞赛 CSV 留在本地 `data/raw/`，不会上传。普通 Python 依赖已固定在根目录 `requirements.txt`；Kaiwu SDK 单独安装，且只有本地 SA 求解需要授权。完整方法边界见 `docs/modeling_plan.md`。
