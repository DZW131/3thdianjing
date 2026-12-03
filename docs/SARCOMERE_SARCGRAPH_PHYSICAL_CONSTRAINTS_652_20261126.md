# 全量 SarcGraph 物理约束审计（652 张，2026-11-26）

## 这轮做了什么

按当前约定，SarcGraph 负责提出 Z-Z 候选；局部纹理方向和邻接图内的相对间距仅作为候选边的软约束/复核信号。没有把稀疏纹理轨迹当成肌原纤维中心线，也没有把 Z 端点投影到这些轨迹上。它们可能沿束边界，不能直接用于束内建模。当前全量脚本未运行边界轨迹交叉审计。

对服务器上冻结的 652 张原图和同一版 SarcGraph 候选图，逐边计算局部 Z 片段接触、候选方向与图像纹理方向的一致性、相邻图边的相对长度。输出中保留全部候选，没有自动增删、确认连接或生成“已验证肌节”。

## 全量统计

| 项目 | 结果 | 解读 |
|---|---:|---|
| 图像 | 652/652 | 全部完成 |
| SarcGraph 候选边 | 32,452 | 候选数，不是肌节数 |
| Z 方向与连接方向大体横交 | 9,768（30.1%） | 几何筛查通过，不等于真实连接 |
| Z 方向与连接方向冲突 | 22,684（69.9%） | 应优先复核；不能直接自动删除 |
| 两端均为有限 Z 线段真实交点 | 10,573（32.6%） | 接触位置相对可靠 |
| 至少一端需最近线段回退 | 21,879（67.4%） | Z 片段断裂/短小等导致接触位置不确定 |
| 纹理方向支持 | 5,242（16.2%） | 图像纹理代理支持，不代表同束身份或真实连接 |
| 相对间距局部一致 / 离群 | 8,764 / 3,460 | 仅由候选图邻边推导，存在循环论证 |
| 邻接不足，无法评估相对间距 | 20,228 | 不强行判断 |
| 解剖学确认的边 | 0 | 目前没有穷尽 Z-Z 邻接真值 |

几何基本相容与纹理方向支持同时成立的候选为 1,219/32,452；再要求局部相对间距一致后仅余 406 条（1.25%），分布在 239/652 张图。这是启发式信号交集，不是精度估计。覆盖骤降说明这些特征现阶段不能作硬阈值级联；后续应作为连续排序/弃权信息，并校验其是否在代表图上确实把肉眼明显的同束相邻关系排到前面。

## 重要实现修正与统计边界

复核代码时发现，有限 Z 片段无法与 SarcGraph 候选轴相交时，旧回退分支把候选轴端点误记成了 Z 片段接触点，而不是端点在有限 Z 片段上的最近投影。现已修正并增加单元测试；修正后完整重跑 652 张。几何类别总数未变，但约 67.4% 的候选至少有一端走回退，因此几何冲突统计只能视为筛查信号，不能作为已校准的拒绝规则。

方向场来自 TEM 纹理，不是肌原纤维实例分割；相对周期来自同一 SarcGraph 候选图，不是独立物理真值。像素距离是在 0.25 缩放图上计算，未做 μm 校准。候选图的边是否对应同一条肌原纤维仍未得到证明。

## 当前判断与下一步

这次审计支持一个明确结论：只靠原始 SarcGraph 候选，再叠加通用纹理方向/周期分数，尚不足以可靠建模完整肌节。特别是全量候选中方向冲突比例高、接触点回退比例高，说明下一步不应把这些分数直接变成自动连线规则。

下一步应在相同 652 张输入上挑选一组有代表性的高冲突/双端真实交点/方向支持候选，叠加 Z 片段轮廓和候选边人工核对坐标、方向与实际局部走向；随后以“局部束内最近相邻 Z 配对”为单位校准软约束。纹理边界轨迹只保留为跨束风险提示，不当中心线。未完成这一步前，结果仍是候选图筛查，不声称已实现可靠重建。

## 阶段门状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| 像素级 Z 检测 | 候选输入已具备；本轮未重训/未重评 | 使用冻结的已有 Z 预测；其像素准确性与漏检率不能由本轮连线审计证明 |
| 肌原纤维束段连续性 | 未通过/不可验证 | 纹理代理可能沿束边界，不作为束中心线或实例身份 |
| 局部 Z 片段到束段归属 | 未实现 | 本轮仍以 SarcGraph 的 Z-Z 对作为候选，不将长 Z 边界拆分归属到束段 |
| 同束相邻 Z 链接 | 未验证 | 32,452 条均是未确认候选；无穷尽邻接真值 |
| 652 张全图覆盖 | 已完成候选审计与可视化 | 只证明运行覆盖 652 张，不代表结构准确或稳定 |

### 全量候选图拓扑审计

对这版稀疏 Z 预测对应的 54,995 个 Z 连通域和 32,452 条 SarcGraph 最终输出边重新建图：10,361 个 Z 节点孤立；其余形成 12,182 个连通分量，全部是非分支开放路径，节点度数只出现 0/1/2，未见环或分支。路径节点数中位数 3，最大 25。该结果说明“最终图”已经经过度数受限的选择/修剪；当前方向/周期打分只能审查或弃权已有边，无法重新选择被 SarcGraph 丢弃的候选，也无法补出漏连。

因此下一步的算法入口必须前移到候选生成/修剪之前：保留每个 Z 的多个局部候选邻居，再用 SarcGraph 几何、局部方向与可信的相对周期共同排序，支持冲突时弃权；而不是继续在已被压成路径的最终图上加后处理。方向/周期仍为软证据，未验证邻接不会自动接受。

## 全量复核图

新增 652 张全图叠加图：青色为 SarcGraph 输入中的 Z 片段线段；候选边颜色对应几何冲突（红）、纹理方向支持（黄）、相对间距离群（洋红）及其他候选（白）。这些颜色仅表示审计信号。图像经过 0.25 缩放，适合全图浏览，不适合细节裁决。

- 本地：`outputs/research/sarcgraph_physical_constraints_652_20261126_v2/review_overlays_with_z/`
- 服务器同目录：`/home/duyanhong/Workspace/3thdianjing_sarcomere_prior/outputs/research/sarcgraph_physical_constraints_652_20261126_v2/review_overlays_with_z/`
- 生成脚本：`tools/render_sarcgraph_review_overlays.py`

### 候选轴口径复核（v3）

为确保纹理方向和几何关系是约束 SarcGraph 本身，而非接触点回退后形成的新轴，v3 明确将方向采样、Z 横交、边长/相对间距统一定义在 SarcGraph 原始连通域质心到质心轴上；线段交点/最近投影只留作接触诊断。全量复跑后，候选边覆盖与离散统计与 v2 相同。逐边检查 32,452 条记录，质心轴与 v2 接触坐标最大差小于 2×10⁻⁹ 个缩放像素，方向支持分数与几何标记无变化。可视化仍可复用本地 v2 的 652 张叠加图；v3 提供质心轴显式字段，后续新图以此为准。

- v3 结果目录：`outputs/research/sarcgraph_physical_constraints_652_20261126_v3/`，服务器同名目录；本地包含边明细、逐图汇总和 manifest。
- 全量最终图拓扑审计：`outputs/research/sarcgraph_graph_topology_20261126_v3/`；工具 `tools/audit_sarcgraph_graph_topology.py`，2 项单测通过。
- 这一复核澄清了实现定义，但没有带来或证明建模精度提升。方向/间距仍是弱代理；硬筛交集仅 406/32,452，不能把它作为自动接受规则。

服务器复现命令（在项目目录执行）：

```bash
python tools/render_sarcgraph_review_overlays.py \
  --images /home/duyanhong/Dataspace/jijie/JPEGImages \
  --z-objects outputs/research/sparse_z_full200_global_20261126_all652/sarcgraph_v0_2_652/z_objects.csv \
  --audit-csv outputs/research/sarcgraph_physical_constraints_652_20261126_v2/sarcgraph_physical_constraints_652.csv \
  --output outputs/research/sarcgraph_physical_constraints_652_20261126_v2/review_overlays_with_z
```

复现单测：

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_sarcgraph_physical_constraints.py -v
```

## 产物与复现

- 远端全量结果：`/home/duyanhong/Workspace/3thdianjing_sarcomere_prior/outputs/research/sarcgraph_physical_constraints_652_20261126_v2/`
- 本地镜像：`outputs/research/sarcgraph_physical_constraints_652_20261126_v2/`，含 32,452 条边明细、652 张汇总、16 张警示抽样图和 manifest。
- 实现：`tools/sarcgraph_physical_constraints.py`、`tools/run_sarcgraph_physical_constraints_652.py`
- 单元测试：`tools/test_sarcgraph_physical_constraints.py`，5 项通过。

本地快速复测：

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_sarcgraph_physical_constraints.py -v
```
