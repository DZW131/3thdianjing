# 放宽修补约束的五组探索（2026-11-19）

本轮主动检验“辅助区域模型的线粒体类别是否错误阻止修补”和“Z 带附近缺口修补范围是否太窄”。
不将任何组提升为生产模型，不改源图像/权重/源 mask，但允许实验副本覆盖预测线粒体。
所有结果与覆盖像素数都保留，不仅选择最好看的图。

## 设计

两例 dev00/dev05，统一使用原来的区域网络概率输出、Z 对象、Z断片合并及局部路径约束。
网格 scale=0.25。修补半径和边界间距均为网格像素，不是已校准微米。

| 组名 | 允许覆盖预测线粒体 | Z附近单侧修补搜索半径 | 区域边界最大缺口 |
| --- | --- | ---: | ---: |
| strict | 否 | 4 | 12 |
| remove_mito_barrier | 是 | 4 | 12 |
| wider_boundaries | 是 | 4 | 32 |
| wider_z_gaps | 是 | 12 | 12 |
| combined | 是 | 12 | 32 |

边界仍需方向/宽度对接；Z修补仍需法向两侧有区域支持；本轮没有放宽后续路径的方向、
第三Z阻挡、邻居互选等约束，故可观察修补范围对图重建的影响。
允许覆盖的是初步区域网络的辅助 mito 类，不是医生标注或生产线粒体模型的真值。

## 全部结果

| 图像/组别 | 区域桥接通过 | 局部片段 | 连接 | 候选序列 | 最长序列Z片段数 | 覆盖预测mito像素 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev00 strict | 0 | 10 | 1 | 1 | 2 | 0 |
| dev00 remove_mito_barrier | 2 | 11 | 1 | 1 | 2 | 80 |
| dev00 wider_boundaries | 4 | 11 | 1 | 1 | 2 | 125 |
| dev00 wider_z_gaps | 2 | 16 | 3 | 2 | 3 | 121 |
| dev00 combined | 4 | 16 | 3 | 2 | 3 | 166 |
| dev05 strict | 0 | 27 | 11 | 7 | 5 | 0 |
| dev05 remove_mito_barrier | 1 | 27 | 11 | 7 | 5 | 17 |
| dev05 wider_boundaries | 5 | 27 | 11 | 7 | 5 | 494 |
| dev05 wider_z_gaps | 0 | 56 | 32 | 13 | 7 | 69 |
| dev05 combined | 4 | 56 | 33 | 13 | 8 | 577 |

像素计数都在缩小网格上。combined dev05新增肌原纤维像素11465，其中577原本预测为mito；
不是把所有mito都覆盖掉。新增面积和区域合并本身不是正确性证据。
dev05 combined 的最长候选连通序列有8个不同的局部Z/父Z身份，对应7段连接。
Z节点ID指合并后的有效Z，源ID可查映射表。

## 目前得到的认识

1. 取消辅助mito屏障可以让区域延伸通过，但单独这一项没有增加这两例的序列连接。
2. 放宽Z带修补范围后，能提取更多局部Z并重建更长序列；在本次设置中效果明显，值得继续。
3. 边界延伸与较宽Z修补组合，dev05比仅宽Z修补多1条连接，最长序列多1个Z。
   这只是两张开发图、固定参数的探索，不是已经验证的通用最优配置。
4. 对比图能看到中央肌束连接更连续，但左上等处有较斜的新连接、部分骨架路径弯折，
   尚需逐边判断跨束/漏Z问题。候选更多不能直接解释为准确率提升。
5. dev00改善有限，提示病变纹理、区域漏检及局部身份仍需进一步建模，不能只扩大范围。

## 复现与输出

```powershell
python tools/run_bundle_repair_sweep.py --inputs outputs/research/sarcgraph_development_inputs --nodes outputs/research/sarcgraph_texture_development_v2 --regions outputs/research/myofibril_region_20261112/region_learning_v2 --output outputs/research/bundle_exploration_rerun
```

依赖沿用现有实验环境，输出目录必须不存在。全流程在本地CPU完成，未重新长训。
批处理脚本逐组运行，失败会立即停止，并保存各组日志和 `commands.json`。
结果目录 `outputs/research/bundle_exploration_sweep_20261119/`，含五组完整图/节点/标签/审计，
以及 `comparison.csv`、六联图、strict与combined对比图。
默认仍为严格模式；探索需要显式 `--allow-mito-overwrite`。
新增覆盖模式测试加上已有测试共18项通过；语法检查通过。
未推送GitHub，患者图像及派生产物仅用于授权团队内检查。

下一步优先沿宽Z修补路线扩大样本，对比不同gap范围，检查新增序列、跨束和重复Z，
同时将可信修补形成候选结构标签，探索区域网络的连续性训练，而非只守住原始mask。
