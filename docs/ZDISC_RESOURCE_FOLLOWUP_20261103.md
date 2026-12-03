# Z-disc公开资源后续验证（2026-11-03）

## 本轮结论

已获得可以继续开发的分割几何数据和传统Z-disc算法代码，尚未获得确认可用的
“原图+人工Z-disc标签+预训练权重”组合。没有启动新训练，没有替换现有模型。
本轮从公开数据读取小块，不使用医院患者图像。

## 1. 旧版CellSMB v2代码

仓库：https://github.com/CellSMB/sbfsem-cardiac-cell-segmenter-v2

已核对commit e78af138b0779665635f8adda55f4d051f1eb744。
实际仓库只有README与code.zip（下载25,230字节），ZIP内可读MATLAB源文件包括
Code/segmentZDesk.m。它依赖已有肌原纤维mask，通过局部强度归一化、median filter、
横向20/50像素滑动均值比值<1、disk=5形态开运算产生Z-disc候选。

这说明它可作为“肌原纤维区域内找Z线”的传统参考，但不是可直接加载的深度学习权重，
也未证明这段旧代码就是2019论文所描述的完整Sobel流程。固定像素尺度与横向滤波
不适合直接用于任意方向或尺度的心肌TEM，本轮没有执行或声称复现该算法。

README的CloudStor样例链接本轮访问发生TLS连接失败；不能据此断言文件已经被删除。
该仓库本身未列出配对Z-disc原图/GT或模型权重。

## 2. 2026研究的实际Z-disc分割输出

代码：https://github.com/CellSMB/CardiacMyofibrilsInduceShearStress

数据：https://doi.org/10.26188/31883983

实际通过https://api.figshare.com/v2/articles/31883983核对：

- 标题Segmentation Files，许可CC BY 4.0。
- 共18个NPY：seg_0至seg_17，每个约198/200MB。
- 记录描述为用于模拟的1000×1000×100分割文件，而非原始显微图像。
- seg_0.npy的实际header：shape=(1000,1000,100)，uint16，小端，C-order。
- 已采样8个axis0位置，选择非零像素最多处附近的64层索引slab。
- 实际读取14,400,128字节，不是完整下载200MB文件。
- slab shape=(64,1000,100)，原始axis0起点416。
- 包含1771个非零label ID，327099个前景体素；1214个ID接触slab边缘，557个未接触。

注意：这是“块中出现的编号数”，不是完整生物学Z盘数量。未接触边缘也不保证结构完整，
也不能把所有不同编号视为不同语义类别。部分标号可能有碎片，应先做一致性检查。

上游_rawMorphologicalStats.py使用regionprops与PIXX/PIXY/PIXZ=11/11/50，
但同时涉及旋转和模拟tile变换；未确认这一组常数能直接用于发布的每个seg文件。
因此本轮仅导出索引单位的质心、bbox、体素数和边界标记，不计算物理角度、长度或邻接真值。

本地：outputs/research/cellsmb_zdisc_20261103/geometry与geometry_inventory。
CSV为label_inventory.csv，原图缺失意味着可先用来开发几何模块，不能直接训练图像分割模型。
本轮核对到的文件清单里未见训练权重，不能推广为作者在任何地方都没有提供权重。

## 3. Zenodo Heart1纵向方向侦察

源：https://zenodo.org/records/5796264

为避免只在可能近似横切的XY视野中寻找周期结构，新增沿Z采样的薄条体积：

- shape Z/Y/X=(64,16,1024)。
- 原始起点Z/Y/X=(861,953,1235)，Z每8层采样一次。
- 采样间距0.08/0.01/0.01μm，不是各向同性10nm连续体。
- 实际下载3,878,648字节；XZ预览按真实间距比例显示。
- 保存NPY、带明确各向异性间距的TIFF、4张不同Y位置XZ图及请求范围记录。

视觉检查显示纵向延伸的细胞器与条状纹理，但当前4张切面仍不足以可靠确认完整Z—Z
配对。不能把可见条纹自动称为Z盘，也不能将插值或显示拉伸当成恢复高分辨率。
本轮没有用周期性检测伪造Z-disc GT，没有报告肌节长度或α角。

本地：outputs/research/heart1_longitudinal_20261103。

## 4. 当前可开展与仍需补足

| 内容 | 当前是否可做 | 限制 |
|---|---|---|
| 肌原纤维区域识别预实验 | 可以准备 | 旧版公开mask是分割结果；需校准配对与伪标签属性 |
| Z-disc几何适配及边界处理 | 可以 | 本轮已导出实例编号清单，物理尺度仍需确认 |
| 原图到Z-disc的监督训练 | 暂不能依赖上述文件直接启动 | 缺确认的原图/人工标签配对 |
| Zenodo方向侦察 | 已完成一个位置 | 当前不是可靠的Z盘标注区域 |
| 同肌束Z—Z训练及三维高级量化 | 尚不能声称完成 | 缺同束/相邻关系真值与已核验尺度 |

下一步优先向作者申请：配套原图、人工Z-disc标注、数据轴与体素解释、训练/验证划分、
预训练权重与授权说明。与此同时，可以在已有肌原纤维mask内尝试Z线候选定位，
但必须独立命名为探索算法，不当作人工GT或已通过临床验证的输出。

## 复现与检查

```sh
python tools/audit_public_zdisc_geometry.py --output outputs/zdisc_geometry_new
python tools/summarize_zdisc_geometry_slab.py --input outputs/zdisc_geometry_new/slab.npy --output outputs/zdisc_inventory_new
python tools/sample_heart1_longitudinal.py --output outputs/heart1_scout_new
python tools/test_zdisc_geometry_inventory.py
python tools/test_remote_heart_tiff.py
```

保留上游元数据、下载范围和SHA-256。原始整体文件未完整下载，不能声称其整体MD5已核验。
