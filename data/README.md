# 数据目录

将组委会文件放在本地 `data/raw/`。原始文件保持只读，并按 `sha256_public.json` 检查完整性。原始 CSV 默认被 `.gitignore` 排除；脚本通过命令行目录读取文件，不要把本地绝对路径写进代码。

## 题目数据清单

- `02_castelli_train.csv`：Problem 1 训练；Problem 2/3 可与验证集一起训练代理模型。
- `03_castelli_val.csv`：Problem 1 模型选择；Problem 2/3 训练数据的一部分。
- `04_castelli_test_holdout.csv`：仅成分和 ID，最终盲测。
- `06_castelli_no_physics.csv`：无物理量组合池。
- `07` / `08`：Problem 2 / 3 全量候选池。
- `11` / `12`：Problem 2 / 3 holdout 盲池。
- `sha256_public.json` 与 `README_数据集说明.md`：校验和口径说明。

代码入口见根目录 README。Problem 1 筛选需要 02、03、04；Problem 2/3 优化还需要 07、08、11、12。训练/验证数据中没有 `V=0` 样本。04 holdout 文件不含真实 `V`，任何公开来源回顾性匹配都应标为非官方盲测。

训练与验证按 `(A,B)` 分组，二者没有 `V=0` 样本；`gap=0` 表示金属性，不是缺失值。任何重切分或标签重算都需要先记录原因和影响。
