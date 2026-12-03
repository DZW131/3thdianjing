# SarcGraph 加方向场与周期约束审计（2026-11-26）

## 目标与纠正

本轮按照“**SarcGraph 继续提出 Z-Z 邻接候选；方向场/周期约束 SarcGraph 的边与路径**”实现。纹理轨迹在图上主要沿束边界或其他纹理边缘，不能当作肌原纤维中心线，也不要求 Z 端点落到同一条稀疏轨迹上。边界样曲线只提供软性的跨界风险提示。

## 实现

对冻结开发集 8 张全图、209 条原始 SarcGraph 候选边逐条计算：

- 使用 SarcGraph 的 Z 对作为边候选，不改写或删掉原图。
- 将候选轴与两个 Z 连通片段的线段求交，得到每个 Z 上的局部接触点；无法相交时保留最近线段回退及残差，供审查。
- 在局部接触点间采样多尺度结构张量方向场，输出方向一致性、场质量和支持比例。
- 以同一 SarcGraph 邻接图中共享 Z 节点的边长，估计相对局部间距；不使用固定生理长度阈值。
- 统计候选连线与弱纹理边界曲线相交次数，作为风险提示，不作为硬删除条件。
- 所有边仍标为 `candidate_requires_review`；`review_priority` 只是未校准的排序提示，不是连接概率。

## 八图汇总

| 审计项 | 数量 | 含义 |
|---|---:|---|
| SarcGraph 候选边 | 209 | 保留原始候选图 |
| Z 接触几何基本相容 | 153 | Z 方向与候选连线大体横交 |
| Z 方向与连线冲突 | 56 | 作为需要优先复核的几何异常 |
| 方向场支持 | 19 | 沿线样点中方向支持比例和加权对齐达到探索性门槛 |
| 方向场弱/冲突 | 190 | 不据此自动删边，降低复核优先级 |
| 与边界样曲线相交 | 45 | 弱跨束风险提示，曲线本身未确认为束边界 |
| 有足够邻接边可估相对间距 | 88 | 共享节点的邻接样本数至少 2 |
| 相对间距在局部中位数 ±30% 内 | 77 | 探索性一致性描述 |
| 相对间距离群 | 11 | 需复核，不等同病理异常 |
| 邻接不足，周期关系未知 | 121 | 不强行给周期判断 |

这些数字只描述算法审计信号，**不代表 19 条连接正确，也不能用来计算精确率/召回率**。尤其方向场与周期分数尚未用人工确认的 Z-Z 邻接校准。相对间距是局部 SarcGraph 边长的自洽检查，存在循环论证风险，只作软约束。

## 结论

这一版把 SarcGraph 作为拓扑候选生成器、纹理方向/相对周期作为可审计约束特征，概念上比“把稀疏边界轨迹当中心线”正确。当前最有用的结果是给每条原始边附上局部接触、方向、相对间距、边界相交和弃权/复核信息；尚未证明这些约束能提高真实肌节连接准确率，也没有输出已确认完整肌节。

下一步优先对 56 条 Z-连线方向冲突边、19 条方向支持边、11 条相对间距离群边做图像复核，检查方向/周期信号是否与结构判断相符；再据复核结果校准软权重。不能直接把现有启发式门槛转成最终删边规则。

## 复现

- 实现：`tools/sarcgraph_physical_constraints.py`、`tools/run_sarcgraph_physical_constraints.py`
- 单测：`tools/test_sarcgraph_physical_constraints.py`（4 项通过，验证几何、局部周期和边界交叉计算）
- 输出：`outputs/research/sarcgraph_physical_constraints_20261126_v1/`
- 总览示例：`outputs/research/sarcgraph_physical_constraints_20261126_v1/dev05/whole_view_constraint_overlay.jpg`

```powershell
python tools/run_sarcgraph_physical_constraints.py `
  --inputs outputs/research/sarcgraph_development_inputs `
  --tracks outputs/research/texture_bundle_trajectories_20261126_all8_v2 `
  --sarcgraph outputs/research/sarcgraph_texture_development_v2 `
  --output outputs/research/sarcgraph_physical_constraints_rerun `
  --scale 0.25
```
