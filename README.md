# APMCM 2026 - Problem D

团队数学建模项目主仓库。这里统一维护题目理解、数据处理、代理模型、QUBO 求解、图表和论文材料。

## 项目入口

- [项目架构](docs/project_architecture.md)：目录职责、文件流转和协作约定。
- [建模路线](docs/modeling_plan.md)：Problem 1、2、3 的数据与方法路线。
- [数据说明](data/README.md)：本地数据放置、标签定义和可复现性规则。
- [协作规范](CONTRIBUTING.md)：分支、提交和评审约定。

## 快速导航

| 目录 | 用途 |
|---|---|
| `data/` | 原始、处理中和派生数据；原始竞赛数据默认不提交到 Git。 |
| `modeling/` | 数据核查、特征、V 代理模型、QUBO、Kaiwu 求解和评估。 |
| `charts/` | 用代码生成的统计图和论文图表。 |
| `image_generation/` | 说明性插图的提示词与生成素材；不存放定量图表。 |
| `paper/` | 论文正文、附录和最终引用图表。 |
| `docs/` | 项目架构、建模口径和团队决策记录。 |
| `scripts/` | 可从命令行运行的薄入口脚本。 |
| `tests/` | 数据、模型、QUBO 与评估的自动检查。 |

## 推荐推进顺序

1. 在 `data/` 放置本地数据并完成完整性核对。
2. 在 `modeling/data_audit/` 核查字段、标签和切分。
3. 在 `modeling/surrogate/` 建立并验证 \(\hat V\)。
4. 在 `modeling/qubo/` 建立 Q2/Q3 的 QUBO，并在 `modeling/solver/` 使用 Kaiwu 求解。
5. 将分析结果交给 `charts/` 生成可复现图表，再把定稿图放入 `paper/figures/`。
6. 在 `paper/sections/` 写作，引用模型结果和图表的固定版本。

## 当前阶段

仓库先建立项目骨架和统一约定。数据、模型输出、图表与论文内容按各自目录逐步加入；原始数据不因建立骨架而自动上传。
