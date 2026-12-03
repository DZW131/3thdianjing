# Z 断片合并与肌束边缘延伸修补（2026-11-19）

本轮增加可选修复，不改权重、不覆盖原始节点或标签。

## 两级 Z 合并

`--merge-z-fragments`：原始 Z 对象端点距离 <=32 原图像素、侧向偏移 <=8 像素、
夹角 <=15 度、切向不重叠，双方无其他竞争者时合并。复用既有几何模块，
唯一对合并、不迭代串联；重新拟合端点，中心改为两端中点。
随后合并“同一原始 Z、同一区域”内的局部断片，相邻缺口 <=32 原图像素。
这一局部层允许连续短缺口串联，需人工检查是否跨过真实横向分支。两级均保存 ID 映射。

## 受约束区域修补

`--bridge-region-boundaries`：从不同区域的骨架端点估计走向和内侧宽度，追至区域边界。
边界间距 <=12 网格像素，朝向对接余弦 >=0.85，轴向一致余弦 >=0.9，宽度比 <=2。
延续两端估计侧边，形成梯形补丁：半宽上限6网格像素，向两端回接2像素。
这是宽度/走向引导的近似边缘延伸，不是模型已学到真实侧边界。

候选不可跨第三个区域、不可覆盖预测线粒体；端点须互为最近，第二候选距离比 >=1.2。
不产生区域连接环、不与已选补丁重叠，并验证两端确实连通。仅填 label=0。
预测线粒体可能误判，阻挡不代表医生已确认不能补。

## 主结果

主交付：`outputs/research/bundle_boundary_repair_v2_20261119/`。
对照为上轮同样图像、权重、scale=0.25 的局部路径＋Z缺口修补版。

| 图像 | 原始Z→合并后Z | 局部片段前→后 | 区域延伸候选/通过 | 序列前→后 | 连接前→后 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev00 | 56→54 | 12→10 | 2/0 | 1→1 | 1→1 |
| dev05 | 73→72 | 30→27 | 1/0 | 8→7 | 12→11 |

3对原始Z被合并，局部片段数减少5。节点定义变化造成计数减少，并非准确率证据。
3个区域补丁均被预测线粒体阻挡；本轮没有实际新增区域像素，不能报告连续覆盖提升。
检查图保留这些待审位置，不为了增加数量而强制填补。
早期只做原始Z合并、只做区域延伸的对照均为dev00=1/dev05=12条边；
它们未含后加的局部断片合并，不应当作最终完整开关消融。
旧 `bundle_repair_*`、`bundle_boundary_repair_final_20261119/` 为开发中间产物，以v2为准。

## 验证与复现

新增5项测试：对齐断裂可填补、线粒体不可覆盖、共线Z重算中点、相邻Z不合并、
局部断片不跨身份合并；既有11项测试也通过，共16项。无人工解剖学准确率评估。
保存合并表、两级ID映射、有效节点/mask、补丁JSON、实际新增像素图和逐边拒绝原因。
`repair_review_sheet.png`：青色原Z，橙色合并线、红色中点；区域橙色轮廓是被拒绝的建议，不是已填补。

```powershell
python -m unittest discover -s tools -p test_bundle_boundary_repair.py -v
python tools/model_bundle_local_z.py --inputs outputs/research/sarcgraph_development_inputs --nodes outputs/research/sarcgraph_texture_development_v2 --regions outputs/research/myofibril_region_20261112/region_learning_v2 --output outputs/research/bundle_boundary_repair_rerun --repair-z-gaps --ordering local-geodesic --merge-z-fragments --bridge-region-boundaries
python tools/report_bundle_repairs.py --results outputs/research/bundle_boundary_repair_rerun --inputs outputs/research/sarcgraph_development_inputs --nodes outputs/research/sarcgraph_texture_development_v2
```

依赖numpy/pandas/Pillow/scipy/networkx/scikit-image，输出目录必须不存在。
运行依赖授权图像和此前导出的Z/区域标签；本轮没有重新训练或推送GitHub。
下一步核查3个补丁与5处局部合并，判断障碍证据是否可信，而非直接取消障碍约束。
