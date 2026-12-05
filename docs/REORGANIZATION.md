# 本次整理说明

这个目录是独立的 GitHub 发布版，原来的 CV 实验、数据、权重、环境和完整交付包均未迁移或删除。

- `src/reconstruction/part1`、`part2` 包含实际适配代码；`part3` 保留生成闭环、最终一致性融合和当前 27B Agentic 扩展。
- 第三方依赖各保留一份，实验间的后端差异由 `patches/` 管理。路径适配单独记录，不能把适配版描述成官方源码完全未修改。
- `configs/` 管具体实验，`protocols/splits/` 管固定图片名单，`configs/paths.local.json` 管本机资源且不上传。
- `results/tables/` 保留论文表格和作图所需的小文件；大模型、完整数据集、完整高斯模型和训练目录不上传。
- README 按 Part1→Part2→Part3 展示；Mip-NeRF 360 九场景分别列出；诊断图说明选图规则，缺失结果保持 Pending。
- 完整合并报告在 `reports/combined/report.md`。原指定总结及结果图保存在 `reports/archive/parts1_2_summary_20261122/`，15 个文件逐一核对，字节不变。
- 已通过 CPU 配置/源码/后端/文档/相机去重检查。整理后的新入口尚未重新跑 GPU 实验，已有指标来自此前完成的实验。

上传与后续同步见 [GITHUB.md](GITHUB.md)，资源配置及复现边界见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。
