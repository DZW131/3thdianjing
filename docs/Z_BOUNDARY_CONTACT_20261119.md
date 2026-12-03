# 完整 Z 边界与局部路径接触点（2026-11-19）

## 实际改动

针对用户dev04截图，在保留原始Z证据恢复后的完整边界基础上，
增加 `--ordering boundary-geodesic`，不再只从整条边界中点寻找骨架。
候选节点是骨架与边界的局部接触位置；JSON的 `boundary_fragments` 保留完整边界，
`fragments` 在该模式中特指局部接触节点，通过 `source_boundary_id` 回溯边界。
这两种节点不能混称为新检出的Z。

## 接触点与配对方法

每个候选区域内部独立计算骨架，寻找距局部Z线段 <=2.5网格像素、投影不超出端点的骨架点。
先按骨架局部分支分组，长接触按8网格像素分箱；同一边界的接触点切向间隔至少8网格像素。
局部骨架半径4网格像素邻域的主方向若近似沿Z切向（绝对余弦>0.87），则拒绝作为穿越接触。
接触点投影到原Z边界上，记录骨架吸附距离，局部切向探针只用于方向判断，不改变完整Z端点。

随后复用区域内最短路、方向、长度、第三Z阻挡、同侧互选与交叉检查。
同一父Z的接触点不直接构成肌节；仍可能在不同位置对应不同局部路径。
本轮也向量化了路径/Z相交检查，包含恰好落在路径顶点的相交，不改变端点容差口径。

## 配对对照

两例均固定r12/区域边界32、允许覆盖辅助mito、Z合并、原始Z证据支持的跨度恢复。

| 图像 | 恢复后边界数 | 中点版连接/序列/最长Z节点 | 接触版连接/序列/最长接触节点 |
| --- | ---: | --- | --- |
| dev04 | 42 | 19 / 9 / 8 | 21 / 14 / 4 |
| dev05 | 55 | 33 / 13 / 8 | 32 / 18 / 5 |

dev04恢复6处Z跨度、dev05恢复1处，两版保留相同完整边界。
接触版分别65/70个局部节点，不能把它们与42/55个边界直接当相同粒度统计。
dev04用户框选处有些局部连接接回，但整体最长序列明显变短；dev05连接数还少1条。
因此本轮只完成了“完整边界与局部连接位置解耦”的原型，**未证明整体建模提升，未替换旧版**。
同一Z两侧的接触点可能不同，目前互选只作用于各接触点，缺少它们之间的轨迹延续匹配。
这会把原本连贯的图分成多个短序列，是下一轮应解决的具体问题。
局部NMS、方向筛选也可能漏掉真接触，需要联合审计，不能断言上述原因已被独立消融证实。

## 验证与文件

新增3项测试：远离整线中点仍能找到接触并配对；同一长Z可保留两个局部路径接触；
不在Z端点范围内的骨架不建立接触。既有5项局部路径测试通过，语法检查通过。
程序核对全部135个接触投影在相应完整边界内、53条路径在对应区域内，两例序列无重复父Z。
这些不代表人工验证同束或相邻，尚无解剖学准确率。

主输出：`outputs/research/dev04_boundary_contact_v2_20261119/` 和
`outputs/research/dev05_boundary_contact_20261119/`。
dev04首版113接触/18连接未含接触去重与局部方向筛选，以v2为准。
对照：`dev04_z_extent_restore_20261119/`、`dev05_restored_midpoint_20261119/`。
`roi_comparison.png` 展示框选位置的截断版、完整边界中点版、完整边界接触版；标题计数是整图统计。

```powershell
python -m unittest discover -s tools -p test_boundary_contacts.py -v
python -m unittest discover -s tools -p test_bundle_z_geodesics.py -v
python tools/model_bundle_local_z.py --inputs outputs/research/sarcgraph_development_inputs --nodes outputs/research/sarcgraph_texture_development_v2 --regions outputs/research/region_eight_case_20261119 --output outputs/research/boundary_contact_rerun --cases dev04 dev05 --repair-z-gaps --ordering boundary-geodesic --merge-z-fragments --bridge-region-boundaries --allow-mito-overwrite --z-gap-radius 12 --boundary-gap 32 --restore-z-extent
```

沿用现有依赖与私有输入。未重新训练或推送GitHub，源mask/旧结果未覆盖。
下一步是对同一Z两侧的路径做切向位置与纵向方向匹配，建立穿过边界的轨迹延续关系；
不是把同一Z的全部接触点无条件合并，否则会重新引入跨束连接。
