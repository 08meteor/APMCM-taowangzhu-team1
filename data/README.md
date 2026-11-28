# 数据目录

组委会提供的文件放在本地 data/raw/。原始文件保持只读，并使用 sha256_public.json 核验完整性。原始 CSV 默认被 .gitignore 排除，不会随算法源代码提交。

## 算法入口所需文件

- 02_castelli_train.csv：模型拟合、Q2/Q3 训练和预算实验。
- 03_castelli_val.csv：模型验证与 Q2/Q3 联合拟合。
- 04_castelli_test_holdout.csv：只含成分的最终盲测候选。
- 07_castelli_q2_pool.csv、08_castelli_q3_pool.csv：Q2 与 Q3 完整候选池。
- 11_castelli_q2_pool_blind.csv、12_castelli_q3_pool_blind.csv：Q2 与 Q3 盲池交集。
- sha256_public.json：公开数据哈希清单。

M3 读取 02/03/04 并验证官方哈希。M4 与 M5 读取 02/03/04/07/08/11/12，其中 M3 输出供 M4 使用，M4 输出供 M5 使用。M6 与 M7 使用 02/03；M7 还读取此前生成的 M3/M4 结果。

数据文件的来源与许可遵循竞赛数据说明。把文件放到本地目录不会改变原始内容或标签口径。02、03 按 (A,B) 分组；gap=0 表示金属性而非缺失值。04 的物理标签由赛方保留。
