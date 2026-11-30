# V 代理模型

`models.py` 比较 Ridge、带 A-B 交互的 Ridge、LightGBM 和 XGBoost。树模型比较类别特征与加入元素物理描述符后的版本。元素属性来自 `modeling/features/pubchem_elements.csv`；目标在 `log1p(V)` 空间拟合，预测后以 `expm1` 还原并截断为非负。

Q1 用官方 02 训练、03 选择，04 只用于输出预测；Q2/Q3 按独立配置使用 02+03 拟合描述符 LightGBM。模型选择指标、切分及 holdout 标签不可用的限制见 `docs/modeling_plan.md`。
