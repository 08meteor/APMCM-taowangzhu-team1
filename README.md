# APMCM 2026 - Problem D

团队数学建模项目主仓库。这里统一维护题目理解、数据处理、代理模型、QUBO 求解、图表和论文材料。

## 项目入口

- [项目架构](docs/project_architecture.md)：目录职责、文件流转和协作约定。
- [最终建模路线](docs/modeling_plan.md)：与最终代码一致的 Problem 1、2、3 方法和边界。
- [APMCM Problem D skill](skills/apmcm-problem-d/SKILL.md)：后续 AI 协作的准确项目约定。
- [代码使用说明](modeling/README.md)：输入数据、运行顺序和模块入口。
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
| `skills/` | 与当前代码和结果边界同步的 APMCM 项目 skill。 |
| `scripts/` | 可从命令行运行的薄入口脚本。 |
| `tests/` | 数据、模型、QUBO 与评估的自动检查。 |

## 当前代码流程

在仓库根目录放好组委会 CSV（默认目录 `data/raw/`）后，依次运行：

```bash
python -m modeling.evaluation.screening data/raw --out modeling/results
python -m modeling.qubo.optimization data/raw --out modeling/results
python -m modeling.solver.annealing --out modeling/results
python charts/scripts/figures.py
```

Kaiwu SDK 需按竞赛平台说明另行安装；本地模拟退火求解可能需要授权。`annealing.py` 运行的是本地经典 SA，不代表量子硬件实验。外部公共数据库核验是单独的回顾性流程，见 `docs/modeling_plan.md`。

比赛原始 CSV、API 密钥、授权码和 SDK license 不提交到 Git。`data/raw/` 的 CSV 已由 `.gitignore` 排除。
