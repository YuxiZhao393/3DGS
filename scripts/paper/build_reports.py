#!/usr/bin/env python3
"""Build the combined Markdown report from byte-preserved result evidence."""
from pathlib import Path
import csv,json,re
from mip_scene_tables import part3 as mip_part3_table

ROOT=Path(__file__).resolve().parents[2]
def write(name,text):
 p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text.rstrip()+'\n')
def table(headers,rows):
 def clean(v):return str(v).replace('|','\\|').replace('\n','<br>')
 return '\n'.join(['|'+'|'.join(map(clean,headers))+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(clean,r))+'|' for r in rows])+'\n'

def part3_report():
 blocks=json.loads((ROOT/'reports/part3/source_report_blocks.json').read_text())['blocks']
 output=['# Part 3：闭环生成式稀疏三维重建\n',
 '**结果来源：2026-12-04 迁移包；代码与任务状态补充截至 2026-12-05。** 本报告采用最终 `brpo_aligned6`，不混入旧 HPC `brpo_mast3r6` 指标。主比较按同场景、同为 14k 的终点加粗最佳值；R0/转换后模型是不同步数的参考，不参与该排名。差值、耗时诊断和待完成结果不做优劣加粗。\n']
 for i,b in enumerate(blocks):
  if i in [0,1]:continue
  kind=b['type']
  if kind=='heading':output.append('## '+b['text']+'\n')
  elif kind=='paragraph':
   text=b['text']
   if i==25:
    text='Agentic 继承普通单参考 GeoQuery 后端，主开发代码已更新为本地 Qwen3.5-27B BF16、non-thinking、XGrammar JSON 约束输出。它读取真实训练参考、当前渲染、已知目标外参、COVER 原始方向覆盖与上一轮实际反馈，自主 propose/inspect/recall/select；测试 RGB 和测试指标不进入规划。旧迁移包中的 8B 设计文字属于历史版本。'
   if i==28:
    text+=' 新版补充实际相机＋参考图身份校验：同轮相同物理相机与相同真实参考不能靠不同 ID 或 target 标签重复占预算。重复批次整体退回 Agent 自行修改，程序不自动移动或替换相机；近重复只提示风险。跨轮重访和同位姿更换真实参考仍可保留，分别记录其意义。'
   if i==30:
    text='Qwen3.5-27B 已通过 ModelScope 下载并完成 24 个文件的完整性确认（11 个权重分片；55.59 GB），CPU tokenizer、图像处理器、模型结构与 JSON 语法适配检查通过。三课程场景作业 14341275 已提交；本发布快照中没有完成 GPU 推理和独立测试评价的质量指标，因此 Agentic 表格保持待补。CPU 适配不是 GPU 成功或质量提高的证据。'
   if i==64:
    text='本 GitHub 目录中的 assets/demo/index.html 提供当前渲染对比、逐轮 GIF 和可旋转的抽样高斯中心预览。预览不是完整高斯渲染，也不是表面几何真值；各模型独立居中缩放，仅对显示样本剔除最外侧 2% 半径，不改变原模型。PNG、PDF、SVG 图和机器可读数据可直接用于论文排版。'
   if i==65:
    text='GitHub 目录保留源码、配置、指标、逐图评价、精选图像、来源及轻量点云；不包含完整 PLY、真实训练序列、预训练权重、环境和可续训 R0。它们仍在原服务器或独立迁移包中。重跑需要导入确切 R0（含 Adam/RNG）、相机/深度、完整数据与离线模型。当前代码通过 configs/paths.local.json 绑定外部资源；整理后的入口仅做过 CPU 检查，未重新进行 GPU 实验。迁移边界见 docs/REPRODUCIBILITY.md。'
   text=text.replace('code/brpo_final/src/','src/').replace('code/agentic/src/','src/')
   output.append(text+'\n')
  elif kind=='table':
   rows=[list(r) for r in b['rows']]
   if i==32:
    for scene in dict.fromkeys(r[0] for r in rows):
     selected=[r for r in rows if r[0]==scene and r[2]=='14000']
     for j in [3,4,5]:
      best=(min if j==5 else max)(float(r[j]) for r in selected)
      for r in selected:
       if float(r[j])==best:r[j]='**'+r[j]+'**'
   elif i in [37,38,39]:
    for r in rows:
     best=max(float(x) for x in r[2:])
     for j in range(2,len(r)):
      if float(r[j])==best:r[j]='**'+r[j]+'**'
   elif i==45:
    for r in rows:
     valid=[(j,float(r[j])) for j in [3,4,5] if re.fullmatch(r'[0-9.]+',str(r[j]))]
     if valid:
      best=max(x[1] for x in valid)
      for j,x in valid:
       if x==best:r[j]='**'+r[j]+'**'
   output+=['**'+b.get('caption','')+'**\n',table(b['headers'],rows)]
   if i==45:
    output+=['**逐场景完整渲染指标（PSNR↑ / SSIM↑ / LPIPS↓；14k）**\n',mip_part3_table(),
             '九个场景分别报告；Pending 表示尚未完成独立评价，不填0，也不跨场景计算平均值。\n']
  elif kind=='figure':
   output.append('!['+b['caption']+'](../../assets/'+b['path'].replace('figures/','comparisons/part3/')+')\n\n'+b['caption']+'\n')
 output+=['## 13. 新增可复核可视化\n',
  '![三指标逐轮曲线](../../assets/comparisons/part3/six_round_metrics.png)\n',
  '![全部测试图的配对差异](../../assets/comparisons/part3/paired_view_deltas.png)\n',
  '上图保留所有测试视角，横轴按 BRPO−普通 GeoQuery 的 PSNR 差值排序；既显示改善也显示退化。它不是跨随机种子的置信区间。\n',
  '![分项记录时间](../../assets/comparisons/part3/recorded_runtime.png)\n',
  '[完整逐阶段指标](../../results/tables/part3/all_stage_metrics.csv) · [可用性](../../results/tables/part3/availability.json) · [融合诊断](../../results/tables/part3/fusion_diagnostics.csv)\n']
 return '\n'.join(output)

def main():
 historical=(ROOT/'reports/archive/parts1_2_summary_20261122/report.md').read_text()
 # Keep the full old evidence untouched; only the new report has portable navigation.
 adapted=historical
 # Present nine scenes separately in the current report; retain the historical original unchanged.
 adapted=re.sub(r'^\|九场景等权均值\|—\|[^\n]*\n','',adapted,flags=re.M)
 adapted=re.sub(r'\n\|九场景等权均值\|PSNR\|SSIM\|LPIPS\|重建秒\|\n(?:\|[^\n]*\n){3}','\n',adapted)
 adapted=re.sub(r'^在两版都完成的相同五场景[^\n]*\n',
                '两版均完成与空点云失败的场景均在上表逐项报告，不将不同成功集合合并成跨场景平均数。\n',adapted,flags=re.M)
 for name in ['part1_latest_36.csv','part1_course_convergence.csv','part1_threshold_and_export_comparisons.csv','part1_unknown_K_control.csv','mip_vggt_threshold_5_to_2.csv']:
  adapted=adapted.replace(']('+name+')','](../../results/tables/part1/'+name+')')
 adapted=adapted.replace('](part2_latest_24.csv)','](../../results/tables/part2/part2_latest_24.csv)')
 adapted=adapted.replace('](configuration_and_provenance.json)','](../../reports/archive/parts1_2_summary_20261122/configuration_and_provenance.json)')
 for name in ['part1_latest_PSNR.png','part1_course_convergence.png','part2_latest_PSNR.png']:
  adapted=adapted.replace(']('+name+')','](../../reports/archive/parts1_2_summary_20261122/'+name+')')
 adapted=re.sub(r'\[([^\]]+)\]\(\.\./\.\./experiments/[^)]+\)',r'\1（历史来源路径保存在原始报告；本目录见 docs/provenance/source_collection.json）',adapted)
 p3=part3_report();write('reports/part3/report.md',p3)
 intro='''# Generative Sparse-View 3D Reconstruction：Part 1–3 完整实验报告

**整理日期：2026-12-05。** 这是完整结果与方法素材报告，供最终论文筛选和引用；不是已经完成排版的课程最终论文。Part1/2 数据版本为 11 月 22 日正式总结；Part3 采用 12 月 4 日迁移包中已完成的独立评价，另记录 12 月 5 日的 27B Agentic 代码与待运行作业。

![项目总览](../../assets/comparisons/overview/pipeline.png)

## 结果版本与研究问题

|部分|研究问题|完成范围|当前边界|
|---|---|---|---|
|Part 1|经典几何、基础模型及扩展模型如何影响初始化与最终3DGS？|课程3场景＋MipNeRF360全部9场景，36组|VGGT Depth τ=2；不是全部官方默认参数；初始化可见测试RGB|
|Part 2|未知位姿且极稀疏输入时质量、覆盖、位姿如何变化？|12场景×Full/Sparse，24组|官方原生终点；ATE集合不同；测试RGB的可见性需明确|
|Part 3|生成观测和一致性融合能否改善稀疏重建？|课程3场景普通/一致性6轮；普通14轮；Mip普通5/9、一致性4/9|brpo_aligned6为项目适配；Agentic指标待补，不宣称九场景全部完成|

Part1/2 的60组主结果与Part3各轮评价属于不同实验层次，不能简单加总为同一种训练次数。Part3 最新服务器结果与本机早期运行略有差异，本报告统一以迁移包来源为主；旧结果不混入同机消融主表。

## 核心发现

1. **Part1：质量与速度存在取舍。** 课程三场景和Mip九场景的原生相机指标均为COLMAP最好；Omega总体优于VGGT，且通常初始化更快。不能把Omega全部收益只归因于模型或数据规模。
2. **Part2：稀疏退化体现在质量与覆盖。** Mip九场景Full三项渲染指标均优于16-view Sparse；Re10k稀疏仅5/10张成为关键帧。原生ATE较小不能抵消覆盖不足，关键帧少也不等于全部PnP失败。
3. **Part3：生成有用但收益有限。** 同为14k，普通GeoQuery相对无生成在三个课程场景的PSNR提升分别为0.5120、0.1698、0.3317 dB。最终一致性融合再增加0.0536、0.0825、0.0265 dB，但Re10k、Waymo的LPIPS略变差；单种子小幅变化不能声称稳定统计优势。最终融合版本经过开发迭代选择，现有资料未记录独立验证集选型，需保留版本选择可能产生乐观偏差的局限。
4. **预算和终点必须对应。** R0是3k共同起点，real-only是14k等步数对照；14轮30k用于时长分析，不能代替6轮14k模块消融。DL3DV最终生成结果仍低于其3k R0 PSNR，应同时保留这一事实。
5. **Agentic仍待实证。** 27B版已修复同轮相机＋参考身份重复问题并提交，但本报告没有完成的GPU质量证据。

## 指标与公平性速查

|项目|使用方式|不能据此声称|
|---|---|---|
|ATE RMSE|文件名匹配、一组全局Sim(3)，报告单位、拟合集合和覆盖|跨任意尺度平均；不同注册集合的全轨迹公平胜负|
|PSNR / SSIM / LPIPS|按测试身份与具体相机协议评分；Part2/3使用固定共同参考位姿|原生估计相机表与共同参考相机表完全等价|
|Runtime|初始化/优化/生成分项、记录计时边界|包含排队/下载的统一端到端秒数，或单次精确通用加速比|
|Convergence|在线测试曲线、原始训练loss、固定预设终点|依据测试峰值选最终checkpoint；要求每轮单调改善|
|Geometry completeness|关键帧、渲染缺失、投影不透明度与点云诊断|没有GT表面时的真实Completeness或Chamfer|
|Official reproduction|固定上游版本，项目导出/兼容适配逐项公开|整套系统是完全未经修改的官方代码|

## A. Part 1 与 Part 2 完整结果

以下保留正式总结的实验配置、逐场景指标、阈值5→2消融、未知K对照、ATE边界及研究讨论。按当前要求，Mip-NeRF 360九场景分别报告，删除本版的跨场景均值汇总；原始受保护归档保持不变。每个场景内部的测试集评价口径保持原样。

'''
 extras='''
## A.14 本次为最终论文补充的可视化

![Part1质量与初始化耗时](../../assets/comparisons/part1/quality_runtime.png)

![Part1收敛与原始训练loss](../../assets/comparisons/part1/convergence_and_loss.png)

上图训练loss显示10条日志样本的后向滑动均值，原始4050条样本见 training_loss.csv。它包含L1与DSSIM项，不是独立几何loss。迭代数是优化步，不是完整数据集epoch。

![Part1轨迹与逐帧位置误差](../../assets/comparisons/part1/trajectories_and_errors.png)

轨迹投影显示X–Z平面，颜色方法使用各自同一全局Sim(3)后的估计；Waymo误差以米计，另外两组保持参考任意尺度。

![DL3DV三方法渲染](../../assets/comparisons/part1/examples_DL3DV-2.png)
![Re10k三方法渲染](../../assets/comparisons/part1/examples_Re10k-1.png)
![Waymo三方法渲染](../../assets/comparisons/part1/examples_Waymo-405841.png)

每图是固定测试名单排序的中间帧，下排使用相同中心30%裁剪。三方法使用各自估计测试相机，不能把差异解释为纯外观差异；完整首/中/末帧原图和选择来源见 assets/examples/selection_manifest.json。全部来自当前阈值2与Omega新导出版本。

### 重点差异实例：一致裁剪与误差图

![Waymo诊断区域与统一色标误差](../../assets/comparisons/part1/diagnostic_Waymo-405841.png)

![DL3DV诊断区域与统一色标误差](../../assets/comparisons/part1/diagnostic_DL3DV-2.png)

以上诊断图从已保留的首/中/末三张测试身份中，在固定13×13网格上寻找VGGT相对COLMAP绝对RGB误差差距最大的方形区域，便于观察边界错位、模糊与细节差异。所有方法裁剪坐标相同，误差图统一使用[0,0.2]色标、超过上限截断显示，原始RGB不做逐方法对比度调整。它们是刻意展示困难区域的实例，不是平均场景表现；不改变固定45k模型或完整测试指标。选择规则和坐标见 assets/examples/diagnostic_selection.json。

![Part2质量与关键帧比例](../../assets/comparisons/part2/quality_and_registration.png)

![Re10k的Full/Sparse失败实例](../../assets/comparisons/part2/Re10k-1_comparison.png)

Re10k示例展示共同参考测试视角上的黑色缺失与模糊。该图与关键帧/覆盖指标共同支持稀疏退化结论，不用较低的原生ATE掩盖它。

## B. Part 3 最新已完成结果

以下是12月4日迁移包中的最终一致性融合版本。它与上述Part1/2原生终点不同，不能直接把跨部分的分数差都归因于生成模块。

'''
 combined=intro+adapted.replace('# Part 1 与 Part 2 实验结果报告','### 正式 Part1/2 总结正文',1)+extras+p3.replace('# Part 3：闭环生成式稀疏三维重建','### Part3 总结正文',1)
 combined+='''
## C. 最终论文与可复现材料清单

- 论文主表建议分别报告Part1三方法、Part2 Full/Sparse和Part3等14k对照，不将不同协议合并成总排行榜。
- 主图可采用总流程、Part1质量/初始化耗时、Part2覆盖失败、Part3逐轮三指标与成功/退化实例；每幅新图同时有PNG、PDF、SVG。
- [论文图表索引](../../docs/FIGURES.md)记录选择与解释边界；[复现说明](../../docs/REPRODUCIBILITY.md)区分源码复查、图表重建与完整GPU重跑。
- [原始Part1/2报告](../../reports/archive/parts1_2_summary_20261122/report.md)字节保持不变；[Part3完整表](../../results/tables/part3/all_stage_metrics.csv)保留所有已完成阶段。
- [轻量3D与图像演示](../../assets/demo/index.html)展示抽样高斯中心和实际渲染，不附完整数GB高斯模型。完整模型和环境仍保存在原目录，不被本次整理移动或删除。
- GitHub仓库地址、作者姓名及最终论文PDF在实际发布后补充，不编造项目发布或论文录用信息。
'''
 write('reports/combined/report.md',combined)
 write('reports/part1/report.md','# Part 1：初始化分析\n\n完整配置、36组表格、阈值消融与讨论见[三部分合并报告](../combined/report.md)。\n\n![质量与速度](../../assets/comparisons/part1/quality_runtime.png)\n\n[完整指标CSV](../../results/tables/part1/part1_latest_36.csv) · [收敛与loss](../../assets/comparisons/part1/convergence_and_loss.png)\n')
 write('reports/part2/report.md','# Part 2：无位姿稀疏重建\n\n完整官方流程、24组结果、ATE与覆盖讨论见[三部分合并报告](../combined/report.md)。\n\n![质量与覆盖](../../assets/comparisons/part2/quality_and_registration.png)\n\n[完整指标CSV](../../results/tables/part2/part2_latest_24.csv) · [原生协议](../../docs/provenance/part2/PROTOCOL.md)\n')
 print('Combined and per-part Markdown reports rebuilt.')

if __name__=='__main__':main()
