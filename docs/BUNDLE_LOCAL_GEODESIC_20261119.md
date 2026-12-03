# 区域内局部 Z 序列优化（2026-11-19）

## 本轮改动

保持肌原纤维区域/实例→局部 Z 归属→束内连接的顺序，不改现有权重，不退回全图中心点连线。
在 `model_bundle_local_z.py` 增加 `--ordering local-geodesic`，旧的 `principal` 模式保留。

此前要求整个区域的主干占骨架 70%，一处不规则会拒绝整块区域。本轮用局部 Z 接触点
在**同一区域的骨架图**上计算最短路径，对每对局部 Z 独立检查，不再整块放弃。
这处理的是分叉 mask 内的局部可用性，不是完成了真实肌原纤维实例分离。

## 具体约束

- 原有局部片段提取、最小区域面积、Z 缺口修补均不变，便于比较。
- 片段中心距骨架不超过 8 网格像素；不同骨架连通块之间不补桥。
- 局部片段中心距离 20--400 原图像素；两端 Z 法向偏离 <=35 度，彼此夹角 <=30 度。
- 骨架路径长度为片段中心距离的 0.4--1.7 倍，拒绝塌缩投影和严重绕行。
- 连接路径（含中心到骨架吸附段）不得穿过另一条已检测 Z 的内部。
  修复了骨架折点恰好落在 Z 上时的漏检：路径段端点接触 Z 内部也作为阻挡。
- 同一条原始 Z 的两个片段不能直接构成一个肌节；不同区域的片段不进入同一个候选集合。
- 每个局部片段的每个法向侧最多一个互选邻居；代价前两名差小于 0.05 时拒绝歧义。
- 代价 = 中心距离/400 + 最大法向偏离/35*0.3 + (骨架长度/中心距离-1)*0.2。
- 贪心拒绝非共享局部节点的中心连线交叉；未做不同序列骨架路径共享的完整判别。

短缺口修补仍为可选：只在 Z 法向两侧 4 网格像素内都找到肌原纤维支持时补中间背景，
遇到预测线粒体则不覆盖。误检 Z 仍可能造成错误合并，不能视为真实身份恢复。

## 实测对照

同样的两例、同样的区域网络输出和开发阈值，scale=0.25。

| 方案 | dev00 片段 / 连接 | dev05 片段 / 连接 |
| --- | ---: | ---: |
| 上轮整区域主干门控＋Z 缺口修补 | 12 / 0 | 30 / 0 |
| 本轮局部路径，不修补 | 4 / 1 | 3 / 0 |
| 本轮局部路径＋Z 缺口修补 | 12 / 1 | 30 / 12 |

本轮修补版 dev00 有 1 个候选序列（2 个局部 Z）；dev05 有 8 个候选序列，
局部 Z 节点数为 5、2、2、2、3、2、2、2。最长序列为 5 个局部 Z 串起的 4 段连接。
这些是候选图计数，不是正确肌节数量或准确率提升。两例共 13 条输出边已程序核对：
两端区域 ID 相同，骨架路径所有离散点均落在对应区域内。
路径位于同连通域只证明算法满足该约束，不证明真实同束。

可视化：部分中央纵向结构已出现连续连接，但覆盖仍很有限；个别路径曲折，
与同一不规则大连通域中的错误归属仍需核查。不能据此开展医院侧长度/角度统计。
尚无人工实例/邻接参考，不能报告连接正确率或宣称完成整条肌原纤维建模。

## 结果与复现

最终修补版：`outputs/research/bundle_local_geodesic_final_20261119/`。
最终无修补对照：`outputs/research/bundle_local_geodesic_raw_final_20261119/`。
之前 `bundle_local_geodesic_repair*` 与 `bundle_local_geodesic_raw_20261119` 为中间版本，不作为本次主交付。

JSON 包含局部 Z、实际选择边及候选序列 ID；CSV 包含每对的拒绝原因；
`dependency_hashes.json`、`summary.json` 保存来源哈希和参数。
`backbone_rc_native` 为原图 row,column，`backbone_length_px` 只是内部骨架长度，不是临床 Z-Z 长度。
序列 ID 也不是人工确认的肌原纤维实例 ID。图片青色为局部 Z，黄色为区域内路径，绿色为片段中心连接。

```powershell
python -m unittest discover -s tools -p test_bundle_local_z.py -v
python -m unittest discover -s tools -p test_bundle_z_geodesics.py -v
python tools/model_bundle_local_z.py --inputs outputs/research/sarcgraph_development_inputs --nodes outputs/research/sarcgraph_texture_development_v2 --regions outputs/research/myofibril_region_20261112/region_learning_v2 --output outputs/research/bundle_local_geodesic_rerun --repair-z-gaps --ordering local-geodesic
```

依赖沿用 numpy、pandas、Pillow、scipy、networkx、scikit-image，输出目录必须不存在。
总计 11 项测试通过，包括三 Z 相邻顺序、第三 Z 阻挡、侧枝不整块拒绝、
断裂不跨越、同原始 Z 不连接、输入不改写，以及原有区域归属/修补测试；语法检查通过。
未提交到 GitHub、未覆盖旧模型，结果包仅用于授权团队内部检查。

## 下一步优先事项

逐一核查 dev05 的 8 条候选序列，标注同束、相邻、跨束错误；不能只以恢复了连接作为成功标准。
对区域大粘连进行局部轨迹分离，核查 Z 重入与重复片段，避免一条真实 Z 在同一区域内被当作多个独立轨迹。
连续区域学习仍需目标域校正与包含 Z 带的标签定义；本次并未训练新的区域/实例网络。
