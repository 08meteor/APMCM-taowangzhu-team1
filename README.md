# APMCM 2026 - Problem D

团队数学建模项目主仓库。代码、数据说明和论文材料按功能分开放置。

## 项目入口

- [算法代码与复现顺序](docs/algorithm_pipeline.md)：代理模型、QUBO、本地求解、SPQC 结果复核、预算实验和稳健性分析的运行说明。
- [项目架构](docs/project_architecture.md)：目录职责与协作约定。
- [建模路线](docs/modeling_plan.md)：Problem 1、2、3 的数据与方法路线。
- [数据说明](data/README.md)：本地数据清单、标签定义和可复现性规则。
- [协作规范](CONTRIBUTING.md)：分支、提交和结果复核方式。

## 目录用途

| 目录 | 用途 |
|---|---|
| data/ | 本地竞赛原始数据和可重建派生数据 |
| modeling/surrogate/ | 代理模型训练、验证和 04 排名 |
| modeling/qubo/ | Q2/Q3 二次目标、约束和精度分析 |
| modeling/solver/ | 本地求解与硬件结果核查 |
| modeling/evaluation/ | 预算、候选策略与稳健性实验 |
| modeling/results/ | 脚本生成的模型、表格和日志 |
| charts/, paper/ | 可复现图表和论文材料 |

## 数据与运行

把组委会提供的数据文件放到 data/raw/ 后，按算法代码与复现顺序的文档运行。竞赛原始数据不会随算法源码提交。
