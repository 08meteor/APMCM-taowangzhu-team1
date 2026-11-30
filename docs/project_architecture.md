# 项目架构

## 目标

仓库是 Problem D 的唯一协作入口。代码、定量图表、说明性插图、数据说明和论文材料按用途分开放置；任何最终数字都能追溯到数据版本、脚本和模型配置。

## 目录树

```text
.
├── README.md
├── AGENTS.md
├── CONTRIBUTING.md
├── requirements.txt
├── config/                      # 可复现实验参数，不放密钥
├── data/
│   ├── raw/                      # 原始竞赛文件，只读；默认不提交
│   ├── interim/                  # 临时清洗/转换结果，可重建
│   ├── processed/                # 建模所用派生数据，可重建
│   └── README.md
├── docs/
│   ├── project_architecture.md
│   ├── modeling_plan.md
│   └── decisions/                # 重要口径和决定记录
├── skills/
│   └── apmcm-problem-d/           # 与当前模型和证据边界同步的 Codex skill
├── modeling/
│   ├── data_audit/               # 字段、缺失、重复、切分与标签检查
│   ├── features/                 # 成分编码和可用描述符
│   ├── surrogate/                # V 标签与 V-hat 模型
│   ├── qubo/                     # Q2/Q3 变量、目标项与约束
│   ├── solver/                   # Kaiwu/SPQC 调用和参数记录
│   ├── evaluation/               # 回归、排序、候选命中和成本分析
│   └── results/                  # 指标表、候选排名、模型元数据
├── charts/
│   ├── scripts/                  # 定量图表脚本
│   └── outputs/                  # 可重建的工作图
├── image_generation/
│   ├── prompts/                  # 插图提示词和版本
│   └── assets/                   # 生成的说明性素材
├── paper/
│   ├── sections/                 # 论文分节草稿
│   └── figures/                  # 论文采用的最终图表/插图
├── scripts/                      # 命令行工作流入口
└── tests/                        # 数据、模型、QUBO 和结果检查
```

## 数据与结果流

```text
data/raw -> modeling/data_audit -> data/processed -> modeling/features
         -> modeling/surrogate -> modeling/qubo -> modeling/solver
         -> modeling/evaluation -> modeling/results -> charts -> paper
```

- `data/raw/` 保存原始文件副本，不在原文件上清洗；校验值与来源记在 `data/README.md`。
- `data/interim/` 和 `data/processed/` 默认可重建，不作为手工修改的最终真值。
- `modeling/results/` 保存可复现的指标、候选排序、QUBO 系数和求解元数据。
- `charts/outputs/` 是绘图的工作输出；只将论文最终采用版本复制到 `paper/figures/`。
- `image_generation/assets/` 只放概念图、流程图底图等说明性素材；数据图必须由 `charts/scripts/` 绘制。

## 代码职责

- `modeling/features/` 负责将 A/B/X 与推理时可用的元素描述符转成模型输入。
- `modeling/surrogate/` 负责按固定数据切分训练和验证 \(\hat V\)，输出模型卡片和预测接口。
- `modeling/qubo/` 将候选评分转成二次目标，并分别写明 Q2 与 Q3 的 one-hot 约束。
- `modeling/solver/` 负责 Kaiwu QUBO 适配、本地经典模拟退火、精度敏感性和运行记录；不把本地 SA 写成量子硬件实验。
- `modeling/evaluation/` 区分回归误差、低分候选排序、盲池结果及资源成本。
- `skills/apmcm-problem-d/SKILL.md` 约束后续 AI 协作时的数据、算法、QUBO 与结论口径，并应随代码方案更新。
- `scripts/` 只放协调上述模块的入口，不复制核心算法。

## 命名与记录

- Python 文件和函数使用英文 `snake_case`；说明文档可用中文，数学符号和数据字段保持题目原名。
- 结果文件名带任务与版本，例如 `q2_blind_rank_v1.csv`、`q3_validation_metrics_v1.csv`。
- 每次结果至少记录：数据文件校验值、代码提交、特征清单、随机种子、模型参数、QUBO 变量顺序、惩罚权重、缩放比例和求解配置。
- `id` 仅作追踪键，不作预测特征；Q2/Q3 不使用候选池中不可获得的物理量。
