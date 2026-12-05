# BRPO式一致性融合探索扩展

独立入口与配置，不覆盖原Part3。主探索流程：双真实参考分别引导GeoQuery → 独立DA3几何残差融合 → 官方MASt3R描述子互匹配及已知相机重投影验证 → 1/0.5/0置信度监督 → 六轮重建。SIFT版本保留为轻量消融。相机固定；额外alpha损失掩码关闭。

完整设计、来源、差异、对照与命令见[扩展协议](../../../../../docs/part3_brpo_consistency.md)。

| 文件 | 功能 |
|---|---|
| config.py | 独立配置验证及与原基线的优化设置对齐 |
| geometry.py | 投影、z-buffer、遮挡、尺度适配、残差融合、第二参考选择 |
| matcher.py | MASt3R/SIFT后端分派、真实参考几何验证与离散置信度 |
| mast3r.py | 固定官方版本、本地权重加载、官方互匹配及裁剪坐标回映射 |
| losses.py | 置信度L1和局部SSIM，无无效区域梯度 |
| engine.py | 继承原Scene；只增加伪图置信度损失和全零拒绝 |
| generation.py | 双GeoQuery推理、证据与可视化保存 |
| pipeline.py | 独立副本保留六轮预算、R0及真实图对照 |
| artifacts.py | 独立审计，允许并如实记录全拒绝轮次 |
| evaluate.py | 保留原独立评价，接入扩展审计 |

不是BRPO官方实现；生成器仍为GeoQuery，采用MASt3R官方desc24匹配示例，不宣称逐项相同于LiYian2的3D点对应模式。不引入SLAM、专用adapter训练或非刚性形变。接入说明见[MASt3R协议](../../../../../docs/part3_mast3r_consistency.md)。
