# 八例开发图的肌节重建范围探索（2026-11-19）

## 实际完成

将原先两例扩展至已有dev00--dev07共8例，固定同一份区域试验权重与已有Z对象，
完成5种设置x8张图=40次建模。没有长时间训练，没有更换或覆盖生产模型。
样本仍是历史“按排序病例取首张合格图”的开发集，不是新随机独立测试集。

新脚本 `infer_myofibril_regions.py` 在每张图缩至0.25后使用1/99百分位归一化，
128窗口/96步长平均概率，保持此前私有TEM试验口径。
dev00/dev05重算概率与之前保存结果逐像素完全相同，排除新旧推理差异影响。

## 设置

strict：原Z缺口单侧搜索4网格像素、区域边界最大缺口12网格像素、不可覆盖辅助mito类。
radius4/8/12/16：允许覆盖辅助mito预测，区域边界缺口统一32网格像素，
仅改变Z缺口单侧搜索半径为4/8/12/16。四个radius组之间可比较范围效应；
strict与radius4同时改变障碍规则和边界范围，不能视为纯半径消融。
网格scale=0.25，像素阈值不代表已完成物理尺度校准。
节点合并、局部Z归属、路径方向/第三Z阻挡与互选规则均保持一致。

## 汇总结果（全部为候选，不是人工正确数量）

| 方案 | 候选连接总数 | 候选序列总数 | 最长序列局部Z数 | 区域桥接数 | 覆盖原mito预测像素 | 新增myof像素 | 绕行比>1.4的边 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| strict | 54 | 29 | 5 | 0 | 0 | 7177 | 5 |
| radius4 | 56 | 28 | 5 | 40 | 2065 | 10872 | 5 |
| radius8 | 96 | 39 | 7 | 38 | 2836 | 30273 | 7 |
| radius12 | 102 | 40 | 8 | 38 | 3570 | 37045 | 6 |
| radius16 | 107 | 43 | 8 | 38 | 4145 | 41806 | 8 |

修改像素在缩小网格上计数；路径绕行比=骨架长度/片段中心直线距离，>1.4只是复核线索，不是错误判定。
radius12新增面积占各图原myof面积的平均5.0%、最大11.4%；radius16分别5.6%、11.9%。
同区域身份与路径不离开区域的程序检查覆盖全部415条输出边（包括不同设置重复的边），均通过。
40个图结果均未发现候选序列重复引用同一个父Z；这不保证没有跨束错误。

## 逐图连接数

| 图像 | strict | r4 | r8 | r12 | r16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev00 | 1 | 1 | 2 | 3 | 6 |
| dev01 | 5 | 5 | 11 | 10 | 10 |
| dev02 | 0 | 0 | 0 | 0 | 0 |
| dev03 | 4 | 5 | 7 | 7 | 7 |
| dev04 | 15 | 15 | 23 | 26 | 27 |
| dev05 | 11 | 11 | 32 | 33 | 34 |
| dev06 | 4 | 5 | 5 | 5 | 5 |
| dev07 | 14 | 14 | 16 | 18 | 18 |

## 解释与下一步

较宽的Z附近修补能在多例恢复更多序列，不仅在原先dev05上有效。
但是最大半径没有持续延长最长序列，新增改动和绕行复核量却增加；dev01的候选数从r8到r12还下降。
这些说明不应以最大连线数量选择参数，也不能宣称准确率提升。
从对比图观察，dev04部分中部横向结构延伸更连续，但也有路径沿边缘绕行和上下邻近结构归属不清的情况。
dev02所有设置仍为0，图中可获得区域归属的Z片段很少；这提示仅靠扩大修补不足，
须联合检查Z检出、区域支持及图像切面特征，当前未证实单一原因。

后续主攻8--12像素探索区间，并以局部宽度、Z间距和方向构建自适应范围，
同时人工检查r12的高绕行候选。8--12只是下一阶段起点，不是已验证最优值。
无实例/邻接金标准，不报告肌节Dice、连接正确率、临床长度和α角。

## 产物

`outputs/research/region_eight_case_20261119/`：固定权重的8张区域概率/mask及输入哈希。
`outputs/research/bundle_eight_case_radius_20261119/`：五组全部有效输入、区域、Z图、序列、补丁和日志。

- `comparison.csv`：40个图设置的主统计。
- `audit_comparison.csv` / `aggregate.csv`：修补面积、重复父Z、绕行等审计。
- `review_edges.csv`：每例r12中绕行最高的最多2条边，人工检查字段保留空白。
  dev02无边，不生成虚假的待审条目。该排序不是自动标定错连。
- `radius12_review_crops.png`：上述候选检查图。
- `devXX_sweep.png`：原图与五种设置的六联图。
- `dev04_radius_comparison.png`：strict/r8/r12示例。
- `commands.json`、每组日志、summary与依赖哈希：完整命令和来源。

```powershell
python tools/infer_myofibril_regions.py --inputs outputs/research/sarcgraph_development_inputs --checkpoint outputs/research/myofibril_region_20261112/region_learning_v2/region_pilot.pt --output outputs/research/region_eight_case_rerun
python tools/run_bundle_repair_sweep.py --inputs outputs/research/sarcgraph_development_inputs --nodes outputs/research/sarcgraph_texture_development_v2 --regions outputs/research/region_eight_case_rerun --output outputs/research/bundle_eight_case_rerun --profile radius --cases dev00 dev01 dev02 dev03 dev04 dev05 dev06 dev07
python tools/report_bundle_sweep_audit.py --sweep outputs/research/bundle_eight_case_rerun --regions outputs/research/region_eight_case_rerun --inputs outputs/research/sarcgraph_development_inputs
```

沿用PyTorch/numpy/pandas/Pillow/scipy/networkx/scikit-image；需要授权图像、既有Z对象和试验权重。
输出目录必须不存在。新CLI帮助、语法检查及18项已有测试通过；审计另验证全部415条路径。
未推送GitHub，患者派生图和包仅在团队授权范围使用。
