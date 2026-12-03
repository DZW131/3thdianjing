# 肌原纤维内Z线候选预实验（2026-11-04）

## 实验目的

验证已公开的肌原纤维mask能否为传统Z线候选定位提供有效区域约束。
使用CellSMB旧版11层原图和cell1肌原纤维分割输出，无医院数据，无新训练。

## 实现

独立脚本tools/pilot_myofibril_z_candidates.py，不修改生产分割与量化入口。
输入使用此前审计的paired_samples_v3：原图uint16，mask仅做最近邻XY二倍缩小。
在mask内腐蚀2px，二维最近有效像素填充后做3px中值滤波，比较沿X轴的短/长均值，
短均值低于长均值的0.98倍为候选，剔除小于6px的连通域。

这是借鉴上游segmentZDesk.m的探索适配，不是MATLAB精确复现。
二维填充、边界模式、阈值和形态处理均不同；固定水平滤波不代表已估计局部肌束方向。

## 已完成结果

11层×3条件，共33个候选mask。

|短/长窗口（px）|逐层候选连通域数之和|候选像素总数|逐层候选占肌原纤维面积比例均值|
|---|---:|---:|---:|
|10 / 25|5948|105101|4.9090%|
|20 / 50|3731|93962|4.4026%|
|40 / 100|3319|129054|6.0449%|

这些计数不是Z盘数，不是准确率，跨层也未做实例关联，不能用于数量或肌节长度量化。

## 视觉结论

同一层、同一固定视野对照显示，较多候选沿肌原纤维长条纹理、局部边缘或强度变化，
没有形成稳定的、经确认的横向Z线序列。窗口变化也明显改变候选数量与覆盖范围。
因此本轮结果不具备直接生成训练伪标签的条件，暂不接入SarcGraph作为可信节点。
没有人工Z线GT，不能据此计算或声称Dice、IoU或临床准确率。

## 下一步方向

优先在已核验的纵向视野内加入局部肌束方向，再研究垂直于肌束方向的窄线、邻域连续性
及周期候选。方向和周期仅能作候选约束，不能代替Z盘人工判读。先让医生少量确认
候选真伪，之后才训练或报告邻接性能；继续申请匹配原图的公开Z-disc人工标注。

不要从现有几何分割文件、缺少标签的Zenodo侦察图，或本轮暗带响应中制造金标准。

## 文件与复现

结果位于outputs/research/myofibril_z_candidates_20261104：
candidate_statistics.csv、provenance.json、window_comparison.png及三组完整候选mask。

```sh
python tools/pilot_myofibril_z_candidates.py --data outputs/research/cellsmb_audit_20261103/paired_samples_v3 --output outputs/myofibril_candidates_new
python tools/test_myofibril_z_candidates.py
```

依赖numpy、scipy、Pillow。输出目录需不存在。三个合成测试覆盖空mask、常量图、
暗条响应及mask外不产生候选；测试只验证实现行为，不代表生物学有效性。
