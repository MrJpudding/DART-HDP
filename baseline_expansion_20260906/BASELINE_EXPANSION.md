# 对比算法扩充：优先复用既有实验

日期：2026-09-06。当前论文和原始实验不覆盖。

## 已执行的复用

从原实验目录读取逐目标记录，建立统一CSV及输入SHA-256清单。不重训练，不从其他论文抄入实验数值，不把一个seed复制成十个。

本批纳入FD-HDP、MSMDA、MJWDEL、CTDP、HYDRA、CFPS、CAMEL、TCA+、eCPDP、BFilterNB、BurakMHD、CCA+、CLSUP、CPDP-IFS、HDP-KS。准确方法名、覆盖及指标见 `reuse_coverage_and_means.csv`，每条结果的原路径见 `reused_target_results.csv`。

FD-HDP已经跑过，应直接使用现有68目标记录，不再因为未进入七方法严格比较表而误说没有近期基线。原记录注明20%目标标签，表格可以展示，但方法设置必须说明这一条件。其他方法也保留原seed和信息使用标记。

MJWDEL名称含complete_reference的目录实际仅有33个目标。本次采用完整修复后的 `mjwdel_matlab_fixed_68_seed42/mscpdp_10_method_comparison_metrics.csv`，避免按目录名称误判完成度。

本批旧结果主要为seed42。CPDP的部分方法另有十种子实验；此CSV是旧实验复用清单，不宣称已替代每个方法的最新所有协议版本。

## 新检索的重点候选

以下是候选登记，不是已完成的新增结果列。

| 方法 | 文献年份与来源 | 本次状态 | 加入理由 |
| --- | --- | --- | --- |
| JIFA | IEEE Transactions on Reliability 2024，DOI 10.1109/TR.2023.3305356 | 已有文献，先前和本次精确查询未定位可验证源码 | 联合实例和特征适配，可补充现代HDP/CPDP迁移对比 |
| MNAFM | Automated Software Engineering 2025，在线2024，DOI 10.1007/s10515-024-00480-7 | 出版社页面确认方法；尚未定位可执行作者代码 | 注意力特征匹配与蒸馏，适合对比异构表征 |
| ENTL | IEEE Access 2024，DOI 10.1109/ACCESS.2023.3343329 | 已定位作者机构全文，尚未定位作者代码 | 编码器与迁移学习，可补充神经方法 |
| UFR-OSFA | Journal of Software: Evolution and Process 2025，DOI 10.1002/smr.70049 | 出版社摘要确认，尚未定位可验证代码 | 混合项目异构特征统一和分布对齐 |
| LDASP | Electronics 2024，DOI 10.3390/electronics13020456 | 出版社检索页确认，全文抓取本次失败 | 地标适配和选择性伪标签，适合对照目标侧信息利用 |

另检索到PEAPOD（2025，DOI 10.1142/S0218194025500172），但出版社全文本次返回403，仅保留待核实登记，不计入优先已核验方法。

## 来源

- JIFA：https://ieeexplore.ieee.org/document/10273729/ （本次正文访问需验证）
- MNAFM：https://link.springer.com/article/10.1007/s10515-024-00480-7
- ENTL作者机构全文：https://pure.ulster.ac.uk/files/130014670/Heterogeneous_Cross-Project_Defect_Prediction_using_Encoder_and_Transfer_Learning.pdf
- UFR-OSFA：https://onlinelibrary.wiley.com/doi/10.1002/smr.70049
- LDASP：https://www.mdpi.com/2079-9292/13/2/456
- FD-HDP公开源码：https://github.com/shiyanshi-yu/FD-HDP

## 后续执行约束

1. 先将已完成的相关方法恢复到扩展比较展示，保留HDP/CPDP任务边界；不因发表较早就删除经典基线。
2. 新候选先拿到全文和作者实现；没有源码时只能按论文单独复现并验证，不用简化替代方法冒充原算法。
3. 不要求所有方法强制采用DART专用源选择器；保留方法自身机制，登记实际源池、标签访问、划分和seed。
4. 真正新跑的方法用冻结68目标、10seed与原指标；先进行小规模完整性核查，再全量运行。补跑结果不用于调整DART。
5. 当前未把候选写入论文为已完成实验，也未改动论文排名和统计显著性。
