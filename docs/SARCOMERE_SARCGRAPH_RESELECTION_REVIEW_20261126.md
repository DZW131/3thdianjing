# SarcGraph 软约束重选差异复核（2026-11-26）

## 本轮问题

全量审计发现，方向/周期信息若只接在 SarcGraph 最终路径图之后，不能恢复上游修剪阶段已经丢弃的邻居。本轮因此使用冻结的 102,277 条预修剪 KNN 候选，在 SarcGraph 原 mutual-best 规则中给边分数增加连续软证据，并与 λ=0 的原图逐边比较。目标是检查差异规模与证据自洽性，不是训练或确认新模型。

## 全量差异

λ=0 精确复现上游输出 652/652。随着物理证据权重增加，选择发生如下变化：

| λ | 新增边 | 移除基线边 | 新增边同时满足几何+方向 | 新增边同时满足几何+方向+局部间距 | 分量中位节点数 |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 1,270 | 1,172 | 153 | 124 | 3 |
| 0.50 | 2,424 | 2,285 | 258 | 209 | 3 |
| 1.00 | 4,408 | 4,354 | 519 | 414 | 3 |

λ=0.25 的被移除基线边中，几何+方向支持为 5 条、三项同时支持为 2 条；λ=0.5 时分别为 13/8，λ=1 时为 21/11。原最终图与重排图均无分支，但组件数及最大链长没有显示实质性改善（λ=0 时 12,182 个组件、最大 25 节点；λ=0.25 时 12,120 个组件、最大 25 节点）。

**不能把上述支持数解释成准确率或精度提升。** 这些指标直接参与了排序，属于循环的内部一致性统计；更高 λ 必然倾向于增加这些指标。局部间距也来自 SarcGraph 邻接图，不是独立肌节长度真值。边界轨迹交叉列仍为 `not_evaluated`，没有被当成正向束中心线证据。

### 根本限制：对象级节点没有局部 Z 接触槽

随后对同一候选池的 54,995 个 Z 对象检查每条候选边的有限 Z 线段接触位置。虽然每个 Z 均有多个对象级候选邻居，但所有候选接触位置都坍缩为单一质心投影点；8 网格像素间隔下，出现多个空间槽位的 Z 为 0。最大跨度仅 1.70×10⁻⁹ 网格像素，属浮点误差。这意味着只改边权不可能恢复“同一长 Z 的不同局部束段分别连接不同 Z”的关系。全量明细和下一阶段图表示见 [长 Z 局部接触槽位审计](/D:/work/fenge/docs/SARCOMERE_LOCAL_CONTACT_SLOT_AUDIT_20261126.md)。

## 冻结开发图差异图

使用开发集 manifest 精确映射 8 张原图，仅 6 张发生边变化。图中青色是预测 Z 片段，左图绿色为原候选，右图绿色为保留边、黄色为新增边、红色为移除的原边。颜色不代表边可信度。

- [dev00 差异图](/D:/work/fenge/outputs/research/sarcgraph_reselection_diff_dev8_20261126_v2/dev00_100404__2025_03_20_14_58_23_305559__4592541.jpg)
- [dev03 差异图](/D:/work/fenge/outputs/research/sarcgraph_reselection_diff_dev8_20261126_v2/dev03_100727__2025_09_29_09_59_10_133471__1859979.jpg)
- [逐图变化计数](/D:/work/fenge/outputs/research/sarcgraph_reselection_diff_dev8_20261126_v2/dev_case_differences.csv)

在这 6 张开发图上，λ=0.25 每张新增 1–4 条、移除 1–4 条。全图叠加仍较拥挤，不能据此判定新边在解剖上更正确；本轮没有人工边级复核，也没有 Z-Z 邻接穷尽真值。

### 变化边原分辨率局部图

为避免全图缩略图掩盖 Z 片段接触关系，另生成 28 张变化边局部图：左侧为基线，右侧为重排结果；仅绘制该条变化边和附近预测 Z 片段。候选端点由 0.25 网格映射回原图；Z 片段端点本来就是原图坐标。首版/第二版裁图曾把 Z 坐标重复放大，**不得用于审阅**；最终正确版本为：

- 目录：`outputs/research/sarcgraph_changed_edge_crops_dev8_20261126_v3/`
- [dev00 新增 Z38-Z40 局部图](/D:/work/fenge/outputs/research/sarcgraph_changed_edge_crops_dev8_20261126_v3/dev00_added_z38_z40.jpg)
- [变化边清单与软证据字段](/D:/work/fenge/outputs/research/sarcgraph_changed_edge_crops_dev8_20261126_v3/changed_edges.csv)
- 输入哈希：同目录 `input_manifest.json`

对示例图的目视 spot-check 只能确认线段叠加与 Z 片段坐标现已对齐；新增边一端对应较短预测片段，局部超微结构复杂，不能据此裁定它是正确相邻 Z。28 张均仍未获得人工边级判定。旧目录 `sarcgraph_changed_edge_crops_dev8_20261126_v1/` 与 `_v2/` 保留作为调试记录，不作为复核材料。

## 实现与复现

- 差异渲染器：`tools/render_sarcgraph_reselection_diff.py`
- 原分辨率局部裁图工具：`tools/render_sarcgraph_changed_edge_crops.py`
- 单测：`tools/test_render_sarcgraph_reselection_diff.py` 与 `tools/test_render_sarcgraph_changed_edge_crops.py`，合计 6 项通过。测试只检查坐标换算、裁图边界、无向边键、证据分类与增删计数。
- 结果：`outputs/research/sarcgraph_reselection_diff_dev8_20261126_v2/`
- `input_manifest.json` 保存了候选池、Z 对象、基线边、新选边和开发集 manifest 的 SHA-256。

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_render_sarcgraph_reselection_diff.py -v
python tools/render_sarcgraph_reselection_diff.py `
  --inputs outputs/research/sarcgraph_development_inputs `
  --candidates outputs/research/sarcgraph_preprune_candidates_652_20261126_v1/preprune_candidate_pool.csv `
  --z-objects outputs/research/sarcgraph_physical_constraints_652_20261126_v3/z_objects.csv `
  --baseline outputs/research/sarcgraph_soft_reselect_20261126_v2/selected_edges_lambda_0.csv `
  --selected outputs/research/sarcgraph_soft_reselect_20261126_v2/selected_edges_lambda_0.25.csv `
  --output outputs/research/sarcgraph_reselection_diff_dev8_rerun
python tools/render_sarcgraph_changed_edge_crops.py `
  --inputs outputs/research/sarcgraph_development_inputs `
  --candidates outputs/research/sarcgraph_preprune_candidates_652_20261126_v1/preprune_candidate_pool.csv `
  --z-objects outputs/research/sarcgraph_physical_constraints_652_20261126_v3/z_objects.csv `
  --baseline outputs/research/sarcgraph_soft_reselect_20261126_v2/selected_edges_lambda_0.csv `
  --selected outputs/research/sarcgraph_soft_reselect_20261126_v2/selected_edges_lambda_0.25.csv `
  --output outputs/research/sarcgraph_changed_edge_crops_rerun
```

## 阶段门

| 阶段 | 状态 | 本轮判断 |
|---|---|---|
| 像素级 Z 检测 | 未通过/未改变 | 使用冻结预测；全量检测准确度未由本轮验证 |
| 束段连续性 | 未通过/不可验证 | 纹理迹线可能沿束边界，不作为中心线或身份标签 |
| Z 片段到束段归属 | 未实现 | 仍未把长 Z 边界按束段拆成局部接触节点 |
| 同束相邻链接 | 不可验证 | 新增/移除边无独立人工邻接真值 |
| 全图候选稳定性 | 部分通过工程复现 | 652 张可重选；λ 增大明显改变边集，但链长与拓扑摘要未实质改善 |

## 下一步

不把 λ=0.25 固化成新主流程，也不继续用更多同源分数追求支持率。28 张局部图可作为人工复核材料；在独立束段身份或相邻 Z 关系被复核前，不校准阈值、不接受自动链接。边界迹线交叉最多只作跨束风险提示，绝不作为束中心线或正向结构监督。当前最可靠的结论是：候选生成入口已能前移到 SarcGraph 修剪之前，软证据可以改变候选选择；尚无证据证明这些变化提升了解剖正确性。
