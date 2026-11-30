# 特征工程

`pubchem_elements.csv` 是随最终模型归档的 PubChem 周期表属性快照，含原子序数、电负性、原子半径、电离能和电子亲和能（来源：<https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV>）。唯一的特征构造实现位于 `modeling/surrogate/models.py`：类别主效应与交互编码，加上 A/B 两侧的元素属性、属性差和均值。

Q2/Q3 打分只使用候选成分及固定元素表可推得的属性；不使用 `id` 或候选池中没有的晶格/电子结构标签。元素表来源说明见 skill 文档和交付论文附录。
