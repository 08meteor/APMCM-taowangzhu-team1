# Kaiwu / 本地经典模拟退火

`annealing.py` 将 QUBO 转换为 Ising 形式，在多个种子和惩罚系数下调用 Kaiwu 本地经典模拟退火，记录返回数、可行率、可行解目标差和耗时。整数精度分析检查 Ising 系数取整造成的合法状态并列。

这段代码没有调用量子硬件或 SPQC。新论文对应的 Q2/Q3 矩阵没有真实硬件运行记录。

Python 版本为 3.10.22（`.python-version`）。先按根目录 `requirements.txt` 安装普通依赖，再按竞赛平台说明单独安装 Kaiwu SDK 1.4.3。仅运行本地 SA 需要有效授权。不要把账号、SDK 授权码、license 或本地 wheel 上传到仓库。

从仓库根目录运行：

```bash
python -m modeling.solver.annealing --out modeling/results
```

这些数据反映软件模拟退火，不是量子硬件稳定性或性能实测；硬件结论必须有对应设备日志支持。
