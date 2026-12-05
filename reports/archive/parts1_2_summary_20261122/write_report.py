"""Write the requested Markdown report from saved evaluations, preserving experiment outputs."""
import csv
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
CV=HERE.parents[1]
NEW=CV/'experiments/part1_threshold_controls_20261120'
MIP=CV/'experiments/mipnerf360_official_20261113'
P2=CV/'experiments/part2_i3dgs_official_20261031'
COURSE=['Waymo-405841','DL3DV-2','Re10k-1']
SCENES=['bicycle','bonsai','counter','flowers','garden','kitchen','room','stump','treehill']
METHODS=['COLMAP','VGGT','Omega']

def read(path):return list(csv.DictReader(path.open()))
def load(path):return json.loads(path.read_text())
def fmt(x,n=3):return f'{float(x):.{n}f}' if x not in ['',None] else '—'
def delta(new,old,n=3):return f'{float(new)-float(old):+.{n}f}' if old not in ['',None] else '不适用'
def table(headers,rows):
    rows=[[str(x) for x in row] for row in rows]
    def number(value):
        try:return float(value.replace('**',''))
        except ValueError:return None
    def bold(value):return value if value.startswith('**') else '**'+value+'**'
    def mark(indices,columns):
        for column,higher in columns:
            values=[(i,number(rows[i][column])) for i in indices]
            values=[(i,v) for i,v in values if v is not None]
            if len(values)<2:continue
            best=(max if higher else min)(v for _,v in values)
            for i,v in values:
                if v==best:rows[i][column]=bold(rows[i][column])
    directions={'PSNR':True,'SSIM':True,'LPIPS':False,'ATE':False,
                '初始化秒':False,'训练分钟':False,'GS训练分钟':False,'重建秒':False}
    metric_columns=[(i,next(v for k,v in directions.items() if h.startswith(k)))
                    for i,h in enumerate(headers) if any(h.startswith(k) for k in directions)]
    if headers[:2] in [['场景','方法'],['场景','设置']]:
        for scene in dict.fromkeys(row[0] for row in rows):
            mark([i for i,row in enumerate(rows) if row[0]==scene],metric_columns)
    elif headers[0] in ['DL3DV配置','九场景等权均值']:
        mark(list(range(len(rows))),metric_columns)
    elif headers[0]=='场景' and 'COLMAP' in headers and headers[-1]=='Omega':
        columns=[i for i,h in enumerate(headers) if h in ['COLMAP','VGGT，τ=2','Omega']]
        for row in rows:
            triples={i:row[i].split(' / ') for i in columns}
            if all(len(v)==3 for v in triples.values()):
                for j,higher in enumerate([True,True,False]):
                    best=(max if higher else min)(float(triples[i][j]) for i in columns)
                    for i in columns:
                        if float(triples[i][j])==best:triples[i][j]=bold(triples[i][j])
                for i in columns:row[i]=' / '.join(triples[i])
    elif headers[0]=='场景' and headers[1] in ['VGGT PSNR：5→2','SSIM：5→2']:
        pairs=[(1,True),(3,headers[1]=='VGGT PSNR：5→2')]
        for row in rows:
            for column,higher in pairs:
                values=row[column].split(' → ')
                if len(values)!=2 or any(number(v) is None for v in values):continue
                best=(max if higher else min)(float(v) for v in values)
                row[column]=' → '.join(bold(v) if float(v)==best else v for v in values)
    elif headers[0]=='场景' and headers[1] in ['τ=5状态','τ=5共同相机PSNR']:
        columns=[2,3] if headers[1]=='τ=5状态' else [1,2]
        for row in rows:
            if any(number(row[i]) is None for i in columns):continue
            best=max(float(row[i]) for i in columns)
            for i in columns:
                if float(row[i])==best:row[i]=bold(row[i])
    def clean(x):return str(x).replace('|','\\|').replace('\n','<br>')
    return '\n'.join(['|'+'|'.join(map(clean,headers))+'|','|'+'|'.join(['---']*len(headers))+'|',
                      *['|'+'|'.join(map(clean,r))+'|' for r in rows]])

p1=read(HERE/'part1_latest_36.csv');p2=read(HERE/'part2_latest_24.csv')
old_mip=[r for r in read(MIP/'reports/summary.csv') if r['part']=='part1' and r['variant']=='vggt']
new_comparisons=read(NEW/'reports/summary.csv')
old_course=read(CV/'experiments/part1_vggt_k_ablation_20261119/reports/new_vs_previous.csv')
sections=[]
def add(s):sections.append(s.strip())

add('''# Part 1 与 Part 2 实验结果报告

更新日期：2026年11月22日。本文汇总保存于项目目录中的实际实验结果，不重新训练、不覆盖旧模型。

**当前主结果共60组：Part 1为36组，Part 2为24组。另有1组COLMAP未知内参对照，以及旧版阈值、导出策略和失败记录。**

本报告采用最新VGGT Depth分支阈值2.0和最新Omega导出配置作为当前工程结果；VGGT阈值5.0保留为官方默认基线。阈值2.0尚未通过独立验证场景证明是统一最优设置，不能把最新配置等同于全部官方默认参数。

## 阅读指标与结果文件

- PSNR、SSIM越高越好；LPIPS、ATE RMSE越低越好。
- Waymo ATE单位为米。DL3DV、Re10k是所给参考坐标中的任意尺度；MipNeRF360是发布SfM参考中的任意尺度，均不能写成米。
- 不跨场景平均原始任意尺度ATE，也不把不同图像评分协议下的分数混合成一个总排名。
- 表格均为四舍五入显示；CSV保留原始精度。下文“完成”包括模型保存和评估文件齐全，不等同于所有场景的几何与画质都理想。
- **加粗规则：** 在同一场景、同一评分口径的对照中，PSNR／SSIM最高值及LPIPS／可比ATE／耗时最低值加粗；显示精度相同时并列加粗。阈值对照只加粗两版均有结果时较优的指标值。Part 2的ATE相机集合不同，不加粗作为优劣排名；帧数、配置值与指标差值也不按“最优”加粗。

完整机器可读结果：[Part 1，36组](part1_latest_36.csv)、[Part 2，24组](part2_latest_24.csv)、[配置与来源](configuration_and_provenance.json)。

## 1. 完成范围与当前版本
''')
add(table(['范围','Part 1','Part 2','状态'],[
    ['课程三个场景','3场景×3方法＝9组','3场景×Full/Sparse＝6组','全部完成'],
    ['MipNeRF360九场景','9场景×3方法＝27组','9场景×Full/Sparse＝18组','全部完成'],
    ['COLMAP未知K对照','DL3DV额外1组','不适用','完成']]))
add('''最新Part 1任务数组为`14030289`，结果汇总任务为`14030290`；MipNeRF360 Part 2正式数组为`14023697`。这两批正式任务均已结束。

旧MipNeRF360总报告仍显示4个VGGT失败案例，指的是阈值5.0的旧版本。阈值2.0的新结果保存在独立目录，本报告已选用新结果，未删除旧失败证据。

## 2. Part 1：技术流程与配置

流程：COLMAP／VGGT／Omega估计相机与初始几何 → 转换为标准3DGS输入 → 固定相机训练3DGS → 评价初始化耗时、位姿、收敛和测试视角渲染。

### 2.1 初始化配置
''')
add(table(['项目','COLMAP','VGGT','Omega'],[
    ['相机与几何','特征匹配、三角化和BA','网络相机预测＋Depth分支反投影','网络相机预测＋Depth分支反投影'],
    ['内参','课程主表提供K并固定；Mip自行估计共享PINHOLE','预测K','预测K'],
    ['预处理','对应准备图像','官方1024→518流程','官方balanced resize，416'],
    ['置信度','原生SfM几何筛选','depth_conf ≥ 2.0','深度边缘置零后取全局第20百分位'],
    ['额外深度边缘过滤','不适用','未新增Omega式过滤','开启，rtol=0.03'],
    ['初始点上限','原生SfM实际输出','100,000','300,000'],
    ['点数限制','不适用','官方全局随机限制，seed 42','官方np.linspace确定性全局限制'],
    ['预测后BA','SfM本身含BA','不使用','不使用']]))
add('''VGGT实际读取`depth`和`depth_conf`，不是Point Map的`world_points`和`world_points_conf`。课程VGGT保留此前原始RGB有效区域掩码及颜色取整适配；Mip版按其既有官方导出适配运行。因此，本次阈值消融是在各自数据组内保持既有适配再调整阈值，不主张两组外部包装逐行完全一致。

Omega采用官方可视化导出的数值辅助函数：先将深度边缘置信度置零，再在有限点上求全局第20百分位，保留满足阈值且置信度大于1e-5的点，最后限制到300,000点。20表示百分位，不是绝对置信度20，也不表示只保留20%的点；边缘零值和并列分数会影响最终保留比例。它是官方导出策略向3DGS的适配，不是官方提供的完整标准3DGS训练配方。

三方法的原生相机／几何机制、神经输入分辨率和初始点数上限存在差异。因此这些结果比较的是完整初始化方案；不能把Omega相对VGGT的全部变化归因于网络规模或单一参数。

课程COLMAP主表还保留既有匹配与几何配置，Waymo使用了基于图像几何的初始化图像对选择；不能把它标为所有参数均未改动的默认COLMAP。Mip版为SIFT、穷举匹配和原生增量mapper，自行估计内参。

### 2.2 训练、划分与最终保存
''')
add(table(['范围','迭代数','测试划分','最终保存与评分'],[
    ['课程三个场景','45,000','原始文件顺序[::8]','固定45,000步；原生估计测试相机；保存PNG后评分'],
    ['MipNeRF360九场景','30,000','原始文件顺序[::8]','固定30,000步；浮点RGB评分，另有共同参考相机评分']]))
add('''同一场景的三方法采用相同训练／测试图片和3DGS训练配置。使用标准3DGS优化与增密流程，SH阶数为3，DSSIM损失权重0.2，增密至15,000步，位置学习率计划保持30,000步，GS随机种子为0。初始化不复用旧预测或旧训练模型。

课程Waymo最终训练与评分分辨率为960×640；DL3DV、Re10k为256×256。MipNeRF360使用全部九场景1940张图像，室外采用发布的images_4，室内采用images_2；这是全图像序列配合降采样分辨率，不是仅取短片段。

初始化阶段可以看到包括测试帧在内的全部输入RGB；测试RGB不进入3DGS图像损失。它不是初始化阶段也完全未见测试图像的盲测试协议。最终checkpoint按预设迭代保存，不按测试分数挑选最佳迭代。

### 2.3 运行时间边界

课程新版神经初始化独立准备原始图像，Waymo包含图像校正；课程COLMAP主表计时也包含对应准备步骤，避免神经方法复用已完成校正图像造成端到端计时误解。Mip使用已发布、已准备的无畸变RGB，初始化计时不包含数据集下载和先前准备过程。排队、环境安装及外部最终评分不计入重建／训练耗时。

各表时间来自独立分配中的单次墙钟测量，受缓存、输入处理及设备运行情况影响；不能将单次差值解释为精确、普适的加速比。

## 3. Part 1：课程三个场景结果
''')
add(table(['场景','输入','GS训练帧','测试帧'],[[d,
    next(x['input_frames'] for x in p1 if x['dataset']==d),
    int(next(x['input_frames'] for x in p1 if x['dataset']==d))-int(next(x['test_views'] for x in p1 if x['dataset']==d)),
    next(x['test_views'] for x in p1 if x['dataset']==d)] for d in COURSE]))
add(table(['场景','方法','PSNR↑','SSIM↑','LPIPS↓','ATE RMSE↓','初始化秒','训练分钟'],[
    [x['dataset'],x['method'],fmt(x['PSNR'],2),fmt(x['SSIM']),fmt(x['LPIPS']),fmt(x['ATE'],5),
     fmt(x['initialization_seconds'],1),fmt(float(x['training_seconds'])/60,1)] for x in p1 if x['cohort']=='course']))
add('''三个课程场景的最终原生相机渲染指标均为COLMAP最好、Omega其次、VGGT再次。神经初始化通常更快，但其后GS训练时间不一定更短；初始化点数、后续高斯数量和场景都会影响训练成本。

### 3.1 VGGT阈值5→2与Omega导出配置更新

下表VGGT基线已使用1024→518和全局抽样，比较的是其后阈值5→2的变化。Omega比较旧导出与Mip一致的新导出，是包含多个配置变化的对照。
''')
course_changes=[]
for d in COURSE:
    a=next(x for x in old_course if x['dataset']==d and x['method']=='vggt')
    v=next(x for x in new_comparisons if x['dataset']==d and x['method']=='vggt')
    o=next(x for x in new_comparisons if x['dataset']==d and x['method']=='vggt-omega')
    course_changes.append([d,fmt(a['PSNR'],2)+' → '+fmt(v['PSNR'],2),delta(v['PSNR'],a['PSNR'],2),
                           fmt(o['previous_PSNR'],2)+' → '+fmt(o['PSNR'],2),delta(o['PSNR'],o['previous_PSNR'],2)])
add(table(['场景','VGGT PSNR：5→2','ΔPSNR','Omega PSNR：旧→新','ΔPSNR'],course_changes))
add('''DL3DV的VGGT提升约6.21 dB，支持此前“阈值5过滤过多几何、影响3DGS初始化”的判断。阈值降低本身并未改变VGGT相机头预测，原生位姿ATE不随点云筛选自动改善。

### 3.2 COLMAP未知K对照
''')
control=read(HERE/'part1_unknown_K_control.csv')[0]
known=next(x for x in p1 if x['dataset']=='DL3DV-2' and x['method']=='COLMAP')
add(table(['DL3DV配置','PSNR','SSIM','LPIPS','ATE','初始化秒'],[
    ['提供并固定K',fmt(known['PSNR'],2),fmt(known['SSIM'],4),fmt(known['LPIPS'],4),fmt(known['ATE'],5),fmt(known['initialization_seconds'],1)],
    ['不提供K，自行估计',fmt(control['PSNR'],2),fmt(control['SSIM'],4),fmt(control['LPIPS'],4),fmt(control['ATE'],5),fmt(control['initialization_seconds'],1)]]))
add('''该场景未知K对照仍取得很好的结果，说明COLMAP领先不能主要解释为提前提供了K。这是单场景、单次对照，不证明未知K普遍更优。

## 4. Part 1：MipNeRF360九场景当前结果

### 4.1 原生估计相机渲染质量

每格依次为PSNR／SSIM／LPIPS；下表使用各方法自己估计的测试相机，且为浮点RGB评分。
''')
mip_quality=[]
for s in SCENES:
    rr=[next(x for x in p1 if x['dataset']==s and x['method']==method) for method in METHODS]
    mip_quality.append([s,rr[0]['input_frames']+'/'+rr[0]['test_views'],*[f"{fmt(x['PSNR'],2)} / {fmt(x['SSIM'])} / {fmt(x['LPIPS'])}" for x in rr]])
mip_quality.append(['九场景等权均值','—',*[f"{statistics.mean(float(x['PSNR']) for x in p1 if x['cohort']=='mipnerf360' and x['method']==method):.2f} / {statistics.mean(float(x['SSIM']) for x in p1 if x['cohort']=='mipnerf360' and x['method']==method):.3f} / {statistics.mean(float(x['LPIPS']) for x in p1 if x['cohort']=='mipnerf360' and x['method']==method):.3f}" for method in METHODS]])
add(table(['场景','输入／测试帧','COLMAP','VGGT，τ=2','Omega'],mip_quality))
add('''九场景在该口径下，PSNR、SSIM和LPIPS均为COLMAP优于Omega、Omega优于VGGT。降低VGGT阈值使原先四个空点云场景完成训练，但并未令其达到COLMAP的质量。

### 4.2 位姿与运行时间

ATE参考是发布COLMAP/SfM伪真值，单位为任意尺度，不是独立运动捕捉真值。这反映与发布相机的一致性，参考来源与COLMAP相关，需要在讨论中明确。
''')
add(table(['场景','方法','ATE RMSE','初始化秒','GS训练分钟'],[
    [x['dataset'],x['method'],fmt(x['ATE'],5),fmt(x['initialization_seconds'],1),fmt(float(x['training_seconds'])/60,1)]
    for x in p1 if x['cohort']=='mipnerf360']))
add('''### 4.3 共同参考测试相机评分

这一协议以非测试注册相机拟合一个全局Sim(3)，把相同参考测试位姿变换到模型坐标中，并使用相同参考K渲染，不做逐测试图像的位姿或曝光拟合。它与上一张原生相机质量表不同，不能互换。

每格仍为PSNR／SSIM／LPIPS。
''')
add(table(['场景','COLMAP','VGGT，τ=2','Omega'],[[s,*[
    ' / '.join([fmt(next(x for x in p1 if x['dataset']==s and x['method']==method)['common_'+k],2 if k=='PSNR' else 3) for k in ['PSNR','SSIM','LPIPS']])
    for method in METHODS]] for s in SCENES]))
add('''共同参考相机PSNR中，COLMAP仍在九场景全部领先；Omega不再逐场景都优于VGGT，例如counter和kitchen的VGGT PSNR更高。这说明相机估计误差和评分视角定义会影响结论，不能用原生相机排名替代共同相机排名。

## 5. 补充重点：MipNeRF360九场景VGGT阈值5→2

两版均使用Depth分支、1024→518、无预测后BA、全局随机点上限100,000、同一测试身份和30,000步3DGS。此处比较既有导出适配下的深度置信度阈值变化，不切换Point Map分支。

### 5.1 成功率与失败原因

- 阈值5：5/9完成，bicycle、flowers、garden、stump为4个空点云失败案例。
- 阈值2：9/9完成，九场景均导出100,000初始点并完成训练与评估。
- 四个失败场景之前最高置信度分别约为3.302、3.332、3.790、4.650，均低于5。因此阈值5没有任何候选点。这里失败不是由NaN或显存不足导致。
- 失败组没有可比的训练后指标；表中保留“—／不适用”，不会把失败分数写成0或人为计算提升。

### 5.2 原生相机PSNR变化：九场景逐项结果
''')
ablation=[]
for s in SCENES:
    a=next(x for x in old_mip if x['scene']==s)
    b=next(x for x in p1 if x['dataset']==s and x['method']=='VGGT')
    success=a['status']=='completed'
    ablation.append(dict(scene=s,status_tau5=a['status'],status_tau2='completed',
        PSNR_tau5=a['native_PSNR'],PSNR_tau2=b['PSNR'],PSNR_delta=(float(b['PSNR'])-float(a['native_PSNR'])) if success else '',
        SSIM_tau5=a['native_SSIM'],SSIM_tau2=b['SSIM'],SSIM_delta=(float(b['SSIM'])-float(a['native_SSIM'])) if success else '',
        LPIPS_tau5=a['native_LPIPS'],LPIPS_tau2=b['LPIPS'],LPIPS_delta=(float(b['LPIPS'])-float(a['native_LPIPS'])) if success else '',
        common_PSNR_tau5=a['common_PSNR'],common_PSNR_tau2=b['common_PSNR'],
        common_SSIM_tau5=a['common_SSIM'],common_SSIM_tau2=b['common_SSIM'],
        common_LPIPS_tau5=a['common_LPIPS'],common_LPIPS_tau2=b['common_LPIPS'],
        ATE_tau5=a['ATE_RMSE_reference_units'],ATE_tau2=b['ATE']))
add(table(['场景','τ=5状态','τ=5 PSNR','τ=2 PSNR','ΔPSNR（2−5）','τ=2状态'],[
    [x['scene'],'完成' if x['status_tau5']=='completed' else '失败：空点云',fmt(x['PSNR_tau5'],3),fmt(x['PSNR_tau2'],3),
     delta(x['PSNR_tau2'],x['PSNR_tau5']), '完成'] for x in ablation]))
add('''### 5.3 原生相机SSIM与LPIPS变化

Δ均按“阈值2减阈值5”计算：SSIM正值表示改善，LPIPS负值表示改善。
''')
add(table(['场景','SSIM：5→2','ΔSSIM','LPIPS：5→2','ΔLPIPS'],[
    [x['scene'],fmt(x['SSIM_tau5'],4)+' → '+fmt(x['SSIM_tau2'],4),delta(x['SSIM_tau2'],x['SSIM_tau5'],4),
     fmt(x['LPIPS_tau5'],4)+' → '+fmt(x['LPIPS_tau2'],4),delta(x['LPIPS_tau2'],x['LPIPS_tau5'],4)] for x in ablation]))
add('''### 5.4 共同参考相机PSNR变化

共同相机变化单列，避免与原生相机结果混用。完整共同相机SSIM、LPIPS也保存在附带消融CSV中。
''')
add(table(['场景','τ=5共同相机PSNR','τ=2共同相机PSNR','ΔPSNR'],[
    [x['scene'],fmt(x['common_PSNR_tau5'],3),fmt(x['common_PSNR_tau2'],3),delta(x['common_PSNR_tau2'],x['common_PSNR_tau5'])] for x in ablation]))
paired=[x for x in ablation if x['status_tau5']=='completed']
ps0=statistics.mean(float(x['PSNR_tau5']) for x in paired);ps1=statistics.mean(float(x['PSNR_tau2']) for x in paired)
add(f'''### 5.5 对阈值消融的解释

在两版都完成的相同五场景（bonsai、counter、kitchen、room、treehill）上，原生相机PSNR等权均值从{ps0:.3f}升到{ps1:.3f} dB，变化为{ps1-ps0:+.3f} dB。不能拿阈值5的五个成功场景均值，与阈值2的九个场景均值直接比较来宣称优劣。

原生指标中，bonsai、counter、room、treehill三指标均改善；kitchen的PSNR与SSIM略降、LPIPS略升。room变化也很小，因此不能将所有正差异都解释为具有统计显著性的提升。实验是单次运行，没有跨随机种子的置信区间。

对四个原先失败的场景，结论是“从无法形成初始化点云恢复为能够训练并输出结果”，不是“已证明获得高质量几何”。例如flowers阈值2后仍只有约15.36 dB，仍是困难案例。

阈值调整作用在几何点筛选之后，相机头预测没有因阈值改变而重新优化。对五个两版都完成的场景，保存的ATE数值相同；四个失败基线则没有完成的同口径ATE结果，不人为补填。

**本次结果支持2.0在这些输入上比固定5.0更有覆盖能力和运行鲁棒性，但不证明2.0是所有场景或3DGS任务的最优阈值。** 更严谨的统一阈值应在独立验证场景选择后固定，而不是按测试场景逐个挑最优结果。

逐项完整消融数据：[MipNeRF360阈值5→2 CSV](mip_vggt_threshold_5_to_2.csv)。

## 6. Part 1：收敛与可视化

![Part 1最新原生相机PSNR](part1_latest_PSNR.png)

![课程三场景最新在线收敛曲线](part1_course_convergence.png)

曲线是在线浮点RGB PSNR，课程最终表为PNG指标，两者存在量化上的小差异。部分阶段会因标准增密、剪枝或不透明度重置出现波动；不能要求测试分数逐步单调上升，也不能仅凭曲线波动认定数值异常。

当前不能得出神经初始化一定让3DGS更快收敛的结论。Waymo的VGGT和Omega较早进入平台；DL3DV的VGGT在7,000到45,000步仍明显提升，Omega在DL3DV和Re10k的30,000到45,000步增益则较小。45,000步最终模型不保证是测试分数最高的checkpoint。

在线曲线数据：[课程收敛CSV](part1_course_convergence.csv)。

## 7. Part 2：i3dgs配置与公平比较边界

采用Option A，固定官方i3dgs提交`cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42`。Full和Sparse独立从图像重建，不给COLMAP或GT相机位姿和内参，不复用Full模型。

保留官方关键帧选择、匹配、PnP、局部BA、增量高斯优化及异步调度。`num_iterations=30`、`max_active_keyframes=250`、`save_at_finetune_epoch=[]`。30是内部优化配置，不是整场只做30步或30个全数据epoch。最终模型为原生序列处理结束的模型，不额外做自定义20,000步微调。

不加入补定位、更新拒绝、优化器状态重置或改变超参数的自动重试。保留必要本地权重、兼容性、固定测试身份、可变大小bootstrap缓冲适配、颜色校正保存恢复及独立评估适配。数值检查在重建之后执行，不修改模型。

### 7.1 采样与测试身份
''')
add(table(['范围','Full输入','Sparse输入','共同测试视角'],[
    ['Waymo','199','Section 6：[::10]，20张','20'],
    ['DL3DV','306','Section 6：[::30]，11张','36'],
    ['Re10k','279','Section 6：[::30]，10张','32'],
    ['MipNeRF360九场景','各场景全部图像','每场景16张固定均匀采样的非测试RGB','各场景固定测试集，共246视角']]))
add('''课程稀疏采样按原始文件名顺序、offset为0执行，测试集为原始[::8]再剔除Sparse输入身份。Mip的固定16视图属于额外扩展协议，不是Section 6比例采样。

Full测试RGB可以参与官方特征匹配、bootstrap和位姿细化，但不参与高斯创建和共享高斯图像损失。Sparse仅收到采样RGB，不包含共同测试RGB。因此共同输出视角统一了评分位置，不表示两者输入都完全未见测试图像。

### 7.2 指标、关键帧与运行时间

外部评价在重建冻结后读取参考K和位姿，基于非测试注册相机拟合一个全局Sim(3)，在全部固定参考测试视角渲染，不做逐测试视角的位姿或曝光拟合。PSNR／SSIM／LPIPS使用浮点RGB，LPIPS输入正确归一化。

关键帧数是官方流程最终保留的位姿／模型相机数，不等于输入图片数。未成为关键帧可能来自冗余帧跳过等原生逻辑，不能一律归类为PnP失败。高斯训练关键帧还需排除测试关键帧。

主要重建耗时包含模块启动、原生重建、保存及原生内部测试工作；不包含排队、下载、先前图像准备、独立模型检查和外部评分。Full和Sparse原生内部工作量不同；这里不是固定全局迭代数的对照。

## 8. Part 2：课程三个场景
''')
add(table(['场景','设置','关键帧／输入','高斯训练关键帧','PSNR','SSIM','LPIPS','重建秒'],[
    [x['dataset'],x['setting'],x['keyframes']+'/'+x['input_frames'],x['training_keyframes'],
     fmt(x['PSNR'],2),fmt(x['SSIM']),fmt(x['LPIPS']),fmt(x['reconstruction_seconds'],1)] for x in p2 if x['cohort']=='course']))
add('''Waymo Sparse轻度退化、时间更短。DL3DV Sparse的PSNR和SSIM较高，但LPIPS更差，不能称为全面优于Full。Full输入306张，原生关键帧只有66张，其中真正用于高斯训练的非测试关键帧30张；不能把该Full结果理解为306张都充分参与高斯训练。

Re10k Sparse只保留5/10张关键帧，PSNR降至10.97 dB，存在覆盖不足、模糊和变形。其投影不透明度覆盖率由Full近100%降到约80%，但该指标不是GT表面完整率。

## 9. Part 2：MipNeRF360九场景
''')
add(table(['场景','设置','关键帧／输入','训练关键帧','PSNR','SSIM','LPIPS','重建秒'],[
    [x['dataset'],x['setting'],x['keyframes']+'/'+x['input_frames'],x['training_keyframes'],
     fmt(x['PSNR'],2),fmt(x['SSIM']),fmt(x['LPIPS']),fmt(x['reconstruction_seconds'],1)] for x in p2 if x['cohort']=='mipnerf360']))
add(table(['九场景等权均值','PSNR','SSIM','LPIPS','重建秒'],[[setting,*[
    fmt(statistics.mean(float(x[k]) for x in p2 if x['cohort']=='mipnerf360' and x['setting']==setting),2 if k=='PSNR' else (1 if k=='reconstruction_seconds' else 3))
    for k in ['PSNR','SSIM','LPIPS','reconstruction_seconds']]] for setting in ['full','sparse']]))
add('''九场景中Full的PSNR、SSIM和LPIPS全部优于Sparse。Sparse更快，但16张输入最终仅8–10张关键帧，质量显著下降。room、bonsai、garden的Sparse投影不透明度覆盖率约57.5%、75.5%、77.0%，支持覆盖不足的讨论；高覆盖率本身也不保证正确几何。

![Part 2共同参考相机PSNR](part2_latest_PSNR.png)

## 10. Part 2：ATE与覆盖范围

下表保留已有报告的原生ATE：课程版采用非测试注册相机拟合Sim(3)后评分，Mip版原生ATE采用全部注册相机拟合并评分。CSV另含课程版独立evo的全注册拟合／评分对照。两种对齐方式不能在不说明的情况下混用。
''')
ate=[]
for s in COURSE+SCENES:
    a=next(x for x in p2 if x['dataset']==s and x['setting']=='full')
    b=next(x for x in p2 if x['dataset']==s and x['setting']=='sparse')
    key='ATE_native_train_anchor' if a['cohort']=='course' else 'ATE_native_all_align_score'
    ate.append([s,fmt(a[key],5),fmt(b[key],5),a['common_native_cameras'],'米' if s=='Waymo-405841' else '参考任意尺度'])
add(table(['场景','Full ATE','Sparse ATE','共同输出相机','单位'],ate))
add('''每组原生ATE只评价各自真正输出的相机，Full和Sparse相机集合不同，因此不能视为完全相同轨迹上的误差比较。课程DL3DV、Re10k分别只有1个共同输出相机，不能因为Sparse原生ATE更小就称其整条轨迹更准确。Re10k的较小ATE不能抵消其覆盖不足和渲染退化。

MipNeRF360有5–8个共同输出相机，Full原生ATE均较小，与渲染趋势一致，但仍须注明覆盖与相机集合不同。相机交集数量并不代表已完成整个轨迹的同集合评分。

Waymo单位为米；DL3DV／Re10k参考单位和Mip SfM参考单位均为任意尺度。Mip参考并非独立GT。不能跨这些场景直接平均原始ATE，也不能凭不同覆盖集合上的单个ATE判断全轨迹优劣。

## 11. 几何完整性、数值检查与局限

已检查模型存在、评估文件齐全、主要浮点指标有限，并在各原生验证流程中检查保存参数、相机与保存恢复。数值有限不等于高斯形状健康或几何正确；此前记录的极端细长高斯等诊断不能被“程序完成”掩盖。

本项目目前没有对应GT网格／表面上的统一精确Completeness／Chamfer结果。现有几何证据来自关键帧覆盖、模型可视化、渲染缺失、投影深度与不透明度支撑范围，必须写作诊断代理，而非GT表面完整性。

课程结果与Mip结果的训练步数、分辨率、评分量化口径及参考来源不同，应分别报告；Part 1固定步数离线优化与Part 2原生增量终点也不能直接称为同预算方法排名。

## 12. 可以支持的研究结论与尚未完成的方向

1. **Part 1：** 在当前较密集观测下，COLMAP方案最终原生渲染质量最好；神经方法缩短初始化时间，Omega总体优于VGGT，但没有全面超过COLMAP。
2. **数据驱动与经典几何的区别：** 本实验中，网络一次预测相机与深度，减少逐场景匹配与BA的初始化成本，但存在相机误差、置信度迁移和远处几何覆盖问题；COLMAP通过多视图几何优化取得更高质量，代价是更长、且随场景变化明显的初始化时间。这里是本项目观测，不是普适胜负结论。
3. **进一步扩展的含义：** Omega相对VGGT的整体改善可以讨论，但不能全归因于参数量增大。两者均为本项目使用的约1B级模型，训练／架构、预处理和导出点数也不同；不是隔离模型／数据规模变量的严格scaling实验。
4. **阈值：** 阈值2修复了四个空点云失败，并改善了部分最终渲染；kitchen轻微变差，证明降低阈值不是无条件改善，也尚未证明2最优。
5. **Part 2：** Mip九场景一致显示极稀疏观测带来的渲染与覆盖退化；课程DL3DV是指标不一致案例，Re10k是覆盖不足案例，应如实保留。
6. **后续：** 可在独立验证场景选择统一阈值，增加跨随机种子重复与同相机集合位姿评价；在具备GT几何时补充表面完整性；TUM位姿专项和Part 3不属于本报告60组完成结果。

## 13. 数据与代码来源索引

- [Part 1当前36组完整CSV](part1_latest_36.csv)：含原生／共同参考相机指标、ATE、耗时、初始点数及模型路径。
- [Part 2当前24组完整CSV](part2_latest_24.csv)：含关键帧、训练关键帧、相机交集、ATE口径、渲染指标、耗时和覆盖代理。
- [Mip VGGT阈值5→2逐场景CSV](mip_vggt_threshold_5_to_2.csv)：含失败状态、原生三指标差值及共同参考指标。
- [课程阈值与导出对照CSV](part1_threshold_and_export_comparisons.csv)。
- [COLMAP未知K对照CSV](part1_unknown_K_control.csv)。
- [配置与来源JSON](configuration_and_provenance.json)。
- [最新神经实验完成记录](../../experiments/part1_threshold_controls_20261120/reports/completion.json)。
- [课程Part 2协议](../../experiments/part2_i3dgs_official_20261031/reports/PROTOCOL.md)。
- [Mip旧默认版本总表](../../experiments/mipnerf360_official_20261113/reports/summary.csv)：其中四个VGGT失败对应阈值5，需与本报告的新结果区分。

本报告仅整理已有结果，所有旧实验、旧失败证据、权重和环境均保留。报告生成未新增网络下载或训练任务。
''')

report=HERE/'report.md'
assert not report.exists(),'Preserve an existing report; use explicit review before replacing'
report.write_text('\n\n'.join(sections)+'\n')
with (HERE/'mip_vggt_threshold_5_to_2.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(ablation[0]));writer.writeheader();writer.writerows(ablation)
assert len(p1)==36 and len(p2)==24 and len(ablation)==9
assert sum(x['status_tau5']=='completed' for x in ablation)==5
assert all(x['status_tau2']=='completed' for x in ablation)
for x in paired:
    assert float(x['ATE_tau5'])==float(x['ATE_tau2'])
print('REPORT_WRITTEN',report,report.stat().st_size,'bytes')
print('MIP_PAIRED_FIVE_MEAN_PSNR',ps0,ps1,ps1-ps0)
