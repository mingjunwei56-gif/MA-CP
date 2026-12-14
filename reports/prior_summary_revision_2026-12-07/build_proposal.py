"""Build an isolated, reviewable PDF proposal; no experiment or source edits."""
from pathlib import Path
import hashlib
import json
import sys
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'tmp/pdfs/deps'))
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Flowable, KeepTogether

HERE = Path(__file__).resolve().parent
OUTPUT = ROOT/'output/pdf/先验摘要语义通信模型_修订建议稿_20261207.pdf'
SOURCE = Path('C:/Users/wmj/AppData/Roaming/dsh-desktop/harness/whale-work/先验摘要语义通信模型_v0.4.pdf')


def body(text): return ('body', text)
def head(text): return ('head', text)
def note(text): return ('note', text)
def equation(text): return ('eq', text)
def table(rows, widths): return ('table', rows, widths)


PAGES = [
    ('研究主线与当前证据', [
        ('cover', '不确定先验驱动的\n时空一致语义通信'),
        note('实施修订建议稿 · 2026-12-07 · 基于现有v0.4补充；原稿保留'),
        body('核心问题：接收端“看到了什么”的反馈本身可能陈旧、错位。如何让一份有成本的摘要同时服务几何校正和条件编码，在有限通信量下传递真正有用的增量信息？'),
        head('1. 保留的研究假设'),
        body('摘要由细几何锚点、粗语义状态及来源元数据组成。校正结果与可靠性共同影响空间选择、编码内容和接收端使用方式。该结构是待验证的设计假设，不由充分统计量等式或通用率失真定理自动推出。'),
        head('2. 已有证据与尚待结果'),
        table([
            ['证据', '范围', '可支持的结论'],
            ['原CoSDH联合基线', '测试集2090帧，seed303', '无损AP70=0.919592；自车0.762125；age1+平移0.2m/轴+航向0.5度降至0.456350。'],
            ['仅年龄对照', '相同2090帧', 'age1的AP70=0.597196；消除位姿误差并未消除历史观测损伤。'],
            ['筛选/对齐诊断', '10帧已验收；完整集待回传', '小样本主要改善出现在特征和晚期框几何路径。尚不能宣布完整集结论。'],
            ['条件编码研究', '1980帧验证集，两节点', '与上述多车2090帧协议不同，不能直接用AP数字宣称优于原基线。']
        ], [.24, .25, .51]),
        head('3. 当前实施边界'),
        body('先做一个接收端与一个邻车的因果闭环；固定感知骨干和检测头，保护原CoSDH、受控分支及PC5分支。先验证几何校正与净通信收益，再考虑多节点调度。本文不启动训练，也不新增实验结果。'),
    ]),
    ('变量、时刻与操作性目标', [
        head('1. 区分真实任务、观测、摘要与实际消息'),
        table([
            ['记号', '定义与可用性'],
            ['X_A(t_s)', '发送端在t_s采集的观测及其因果历史。'],
            ['S_B(t_q), S_B(T)', '摘要生成时刻的接收端状态，以及检测时刻T真实可用的本地/历史状态。两者不必相同。'],
            ['Y_T, Y_hat_T', '目标时刻T的真实检测标签与预测。Y_T仅用于训练/离线评估，不指导推理发送动作。'],
            ['M, Z, J', 'M为实际反馈报文；Z为待量化/编码的语义表示；J为实际前向报文。区分潜变量与码字索引。'],
            ['Theta, Theta_hat', '真实相对位姿/时间不一致隐状态与可计算估计。注入误差真值不提供给部署方法。'],
            ['C', '预部署的模型、量化和坐标协议。动态配置/版本信令若实际发送，计入通信。']
        ], [.26, .74]),
        head('2. 两段年龄均需记录'),
        equation('t_q ≤ t_recv(M) ≤ t_encode ≤ t_recv(J) ≤ T\nA_feedback = t_encode - t_q ; A_remote = T - t_s'),
        body('摘要反馈变旧，会使发送端误判接收端已有信息；前向观测变旧，会使接收端融合旧场景。两者不能用一个“时延参数”替代。首轮可假设时钟可对齐，但必须保留来源时间戳；时钟偏差是另一个明确变量。'),
        head('3. 以实际长度定义预算'),
        equation('min_policy E[L_det(Y_hat_T, Y_T)]\nsubject to E[L(M) + L(J) + L_control] ≤ B_total\nand output_time ≤ deadline'),
        body('L以比特/决策周期计，包含摘要、锚点、特征、索引、位姿/时间/版本及报文头。初期可使用可靠内存报文；若未接入网络，不宣称实际空口资源或端到端时延。评估始终明确目标T与输出时刻，避免用不同GT混比等待策略。'),
        note('不使用I(X;Z)或训练中的软掩码率，替代实际序列化通信量。'),
    ]),
    ('理论部分：可用性质与不可越过的边界', [
        head('1. 一个严格但有限的消息熵界'),
        body('给定共享静态配置C，考虑具体的确定性块编码M=f(S[1:n],C)、J=e(X[1:n],M,C)。若完整报文采用唯一可译/自定界表示，并把长度传递代价计入，则：'),
        equation('E[L(M)] ≥ H(M|C) = I(S[1:n]; M|C)\nE[L(J)] ≥ H(J|M,C) = I(X[1:n]; J|M,C)'),
        body('这是具体实际消息的熵下界，不是一般交互任务编码的闭式最优率失真函数，也没有给出可达性。若采用随机编码，要注明共享随机性并相应条件化；若改用随机辅助表示Z，不得把上述J直接替换成Z。'),
        head('2. 三个必须分开的端点'),
        table([
            ['方案', '发送端知道什么', '接收端仍有什么'],
            ['无反馈摘要', 'X_A；不读取完整S_B', '完整本地旁信息仍可用于解码。'],
            ['不使用解码旁信息', '按方案定义', '解码器被明确限制不使用S_B。'],
            ['免费完整先验oracle', '额外获得完整S_B', '仅作理想参考；不与付费反馈方案混称同预算可实现对照。']
        ], [.29, .32, .39]),
        head('3. 不再使用“充分统计量当且仅当取等”'),
        body('在简化的单次模型M=f(S)、Z-(X,M)-S下，链式法则仅给出：'),
        equation('I(X;Z|M) - I(X;Z|S) = I(S;Z|M)'),
        body('右侧为零描述所选Z的条件独立关系，不自动刻画任务充分性。分层摘要、单次反馈和特定网络结构均需另行验证。实验折点也不能证明这一“当且仅当”。'),
        note('参考Wyner-Ziv及交互/辅助编码文献时，应逐一核对消息方向、Markov结构、失真和已知信息；不直接移植其定理。'),
    ]),
    ('分层摘要与因果数据流', [
        ('diagram',),
        head('1. 一份报文，三类内容'),
        table([
            ['部分', '候选内容', '作用'],
            ['来源元数据', '观测/生成时间、坐标系、来源ID、序号、摘要规格和位姿估计版本', '让两端解释同一网格和时刻；避免重复warp。'],
            ['精细几何锚点', '局部坐标、量化描述子、稳定性/匹配质量；需要时附因果运动估计', '跨车匹配与配准；估计校正残差和可用性。'],
            ['粗语义状态', '低分辨率学习特征、有效观测范围；区分未知区域与可靠空闲区域', '估计接收端已有信息，驱动选择和条件编码。']
        ], [.22, .44, .34]),
        head('2. 锚点不直接等于检测头anchor boxes'),
        body('首版候选采用具有短历史稳定性的BEV关键点与局部描述子。将稳定对应用于全局SE(2)校正，将动态对象的局部运动单独处理。不能把所有检测中心当作静态地标；无法可靠匹配时允许保留原位姿或降低远端依赖。'),
        head('3. 坐标与时间基准必须显式选择'),
        body('候选首版以摘要时刻的接收端网格G_M作为共同参考。发送端将本地特征投影到G_M后编码；接收端把当前本地状态映射到同一网格，并依据来源时间处理远端运动。输出检测框再变换到评测时刻T的接收端坐标系。若改用发送端网格编码，需另改协议，不能混用两套warp。'),
        body('前向J记录摘要版本、来源时间、目标网格及已应用的变换。粗语义用于比较信息，精细坐标用于配准，两者尺度可以不同，但必须描述清楚如何采样、量化与映射。'),
        note('锚点数量、描述子维度与量化步长先作为候选参数；在实际编解码和重复匹配测试前，不给定“最优比特数”或精度保证。'),
    ]),
    ('时空校正如何进入语义编码', [
        head('1. 首轮采用可诊断的校正模块'),
        body('使用接收到的锚点与发送端自身可见特征建立对应，结合初始相对位姿估计做鲁棒SE(2)拟合。检查内点数、空间分布、匹配残差及历史一致性。高残差、退化几何或缺少共同观测时回退，而不是输出强制校正量。'),
        body('全局刚体变换处理参考坐标误差，局部运动处理动态对象的时间差；单个SE(2)不能对齐整个动态场景。首版运动传播可复用因果恒速度估计，不宣称该组件本身创新。未校准的可靠性得分只称“代理分数”，不称真实成功概率。'),
        head('2. 条件编码器读取什么'),
        equation('(selection, Z) = E(F_A, Q_B_aligned, reliability, age, budget)\nJ = Serialize(Quantize(selected_Z), support, frame_and_time_meta)'),
        body('E只读取本地特征、实际收到的摘要及由它们估计的校正/可靠性；不能读取完整接收端特征、真实注入误差或GT。空间选择与内容编码可以共享表示，但不强制共享网络；此前共享结构没有显示优势，应保留分离结构作为对照。'),
        head('3. 可靠性改变“依赖方式”，不只改变融合权重'),
        body('可靠重合区域可以少传；先验陈旧或配准不确定且任务重要的区域，需要刷新或更自足的编码。不能简单规定“不确定就多传”，还要考虑任务价值和预算。所谓残差是对可推断任务信息的补充，不默认两车原始特征可以逐元素相减。'),
        head('4. 接收端仍要处理前向陈旧'),
        body('接收端根据J的来源时间与坐标基准，结合已收到的因果运动线索或自身历史做传播与一致性检查。摘要能减少冗余和辅助配准，但不能凭空恢复未知运动，也不能消除通信延迟。整个闭环不能只替换CoSDH需求图而绕过实际特征和晚期框对齐路径。'),
        note('本地原CoSDH实现先压缩/解码再在接收网格筛选。新方法应放在独立研究适配器中；论文架构图、本地实现及新报文流程分别说明。'),
    ]),
    ('训练目标与公平对照', [
        head('1. 训练范围与梯度'),
        body('首轮固定CoSDH感知骨干、融合基准和检测头权重。新摘要、编码/解码及选择模块按明确范围训练；冻结检测头参数不意味着切断其对输入的梯度。匹配与鲁棒拟合可先作为不训练的显式模块，避免一次引入过多未知项。'),
        equation('L = L_det + lambda * R_surrogate + beta * L_align + gamma * L_reliability'),
        body('L_det来自接收端最终任务；后两项按实现需要添加并做消融。硬选择/量化要声明STE或连续松弛；训练R_surrogate和实际报文字节分开保存。第一版无需额外训练任务效用网络。初筛可沿用单seed303与一轮训练；不能据此宣称统计优越。'),
        head('2. 最小对照集合'),
        table([
            ['对照', '回答的问题'],
            ['原CoSDH受损基线＋自车', '任务问题确实存在，以及协同收益是否为负。'],
            ['相同扰动训练的普通压缩', '收益是否只来自噪声数据增强。'],
            ['常规校正＋压缩串联', '联合摘要是否优于已有模块的直接组合。'],
            ['仅几何锚点 / 仅粗语义', '两类反馈各自是否值得其通信成本。'],
            ['联合摘要与条件编码', '相同总预算下，信息复用是否带来净任务收益。']
        ], [.43, .57]),
        head('3. 预算和数据必须同时公平'),
        body('同一总预算下，独立编码对照可将省下的反馈额度用于前向特征。也可比较达到相同验证集精度所需的最小总字节。不能仅锁定前向载荷后忽略反馈。训练/验证/测试按场景隔离，预算和阈值在验证集选择后锁定到测试集。'),
        body('新两节点实验必须重建共同有效帧集合和邻车身份；不能将1980帧验证集、2051帧两节点测试集与2090帧多车历史基线的AP直接横比。保留既有1个百分点失败记录；如采用后续2个百分点容差，应注明参考与工程含义，不当作统计等效。'),
    ]),
    ('预算分配与等待：条件结论而非预设曲线', [
        head('1. 分开实际发送量与预算上限'),
        equation('B_feedback = B_anchor + B_semantic + B_meta\nB_total_used = B_feedback + B_forward + B_control'),
        body('更多反馈可能减少前向载荷，但实际总消耗不保证下降。若增加的是允许的预算上限，最优方案可以不使用额外额度；这并不意味着总量必然严格下降。应绘制实际反馈、前向、总量及检测性能，而不是预先规定折点。'),
        head('2. 几何优先可以检验，但不能先当作必然'),
        body('几何可用性取决于锚点对应、空间覆盖和误匹配，不只取决于比特数。首版不设整个任务失真为无穷的硬阈值。若限定D=D_g(B_g)+D_s(B_s)并固定B_g+B_s，内点导数相等只是特定可微模型下的必要条件；角点和唯一阈值还需要函数及边界条件。'),
        head('3. 正确的等待状态与动作'),
        equation('V(h) = min { C_stop(h), c_wait * Delta + E[V(h_next) | h] }'),
        body('h包含消息来源时间、已等待时长、校正可靠性、预计到达分布及剩余检测时限。终端动作可为“无反馈编码但仍用本地旁信息解码”，也可为“只做自车检测”；两者不同。推理时的代价须由可获得状态估计，不能读取真实任务标签。'),
        body('等待同一个已生成报文会增加年龄；等待更新报文则需要更新过程模型。只有明确单调性、单交叉和边界条件后，才可能证明阈值形式。当前不保留109ms等无来源数值，不把示意曲线称为实测。'),
        head('4. 数据时间分辨率与网络时间分开'),
        body('OPV2V历史记录偏移按100ms整数帧解释。连续网络交付时间可以更细，但不产生新的真实20/40ms点云。5G RTT不替代PC5单向时延；传感器遮挡不替代无线NLOS；PTP/gPTP能力不自动证明整条采集管线已同步。'),
    ]),
    ('多智能体扩展：新增v0.4内容的适用条件', [
        head('1. 误差按1/sqrt(N)缩小有严格前提'),
        body('该规律适用于对同一量的独立、无偏、等方差估计做等权平均，并不自动适用于CoSDH最大值特征融合。若K份标量误差具有等方差sigma²、等相关系数rho，则均值误差方差为：'),
        equation('Var(mean_error) = sigma² * [1 + (K - 1) * rho] / K'),
        body('正相关会产生误差下限，共同偏置不会因平均而消失。更多节点还可能带来误匹配、时空错位和竞争负载，因此不能保证AP随有效覆盖单调增加。'),
        head('2. N*公式只能属于明确的简化效用模型'),
        equation('J(N) = J_max - a / sqrt(N) - b * N , a > 0, b > 0\nN_continuous* = [a / (2*b)]^(2/3)'),
        body('这是指定函数的连续内点解；需要再比较可用整数节点数与预算边界。不能直接把通信成本项写成真实AP损失，除非给出可检验的链路/任务模型。若a、b与定位误差sigma有关，节点数增大的条件是：'),
        equation('d log(N_continuous*) / d sigma\n= (2/3) * [a_prime(sigma)/a(sigma) - b_prime(sigma)/b(sigma)]'),
        body('所以“定位越差越应叫更多节点”并非必然，需要前项大于后项。误差增大也可能提高匹配和校正成本，使最优节点数下降。原稿对此的导数符号应改为待检验条件。'),
        head('3. 反馈成本取决于通信方式'),
        body('N份单播摘要可以产生约N倍反馈开销；同一摘要一次广播、公共粗摘要加个性化补充、节点筛选或固定总预算时，增长形式可能不同。不能普遍断言供需选择只能改变常数而不能改变总量随N的关系。'),
        note('本轮不实施多节点优化。先完成两节点的可重复净收益，再扩展相关误差、广播/单播、半双工与资源竞争；不以候选公式替代网络仿真。'),
    ]),
    ('下一步执行顺序、判据与参考', [
        head('1. 分阶段推进，每一步有停止点'),
        table([
            ['阶段', '工作', '进入下一阶段的依据'],
            ['A：收现有诊断', '核对2090帧六模式结果、逐帧一致性和掩码统计。', '明确筛选几何、特征/late几何及剩余历史损伤的观察边界。'],
            ['B：几何摘要小原型', '序列化锚点和元数据；匹配/校正；零误差与退化场景验收。', '不读取GT的校正有效；记录新增反馈成本；失败可回退。'],
            ['C：接入条件编码', '沿用已验证结构，校正摘要基准，加入可靠性条件。', '同预算优于对照，或同任务质量节省净总字节；坏结果照实保存。'],
            ['D：联合时空评估', '先沿用age0/1、xy0/0.2m、yaw0/0.5度的受控等级。', '同帧同邻车协议、固定参数测试；再决定是否扩展预算/误差范围。']
        ], [.21, .39, .40]),
        body('先报告AP50、AP70、相对自车收益、总应用字节与各类开销。补充校正残差、匹配覆盖、可靠性分组误差及失败回退次数。未做网络交付前，不报告真实无线吞吐、按时率或设备部署结论。'),
        head('2. 本次修订的结论地位'),
        body('保留共享分层摘要的设计思想；撤去一般率失真取等、必然两条阈值、必然最优节点数及定位越差节点越多的无条件表述。当前产物是可实施研究方案，不是新算法已验证报告。原始文件与正在运行的实验均保留。'),
        head('3. 原始资料与引用边界'),
        ('refs', [
            ('Wyner & Ziv, 1976：解码端旁信息率失真。', 'https://www.mit.edu/~6.454/www_fall_2001/kusuma/wynerziv.pdf'),
            ('Permuter, Steinberg & Weissman：Two-way source coding with a helper。其拓扑与Markov条件不能直接套用。', 'https://arxiv.org/abs/0811.4773'),
            ('CoSDH, CVPR2025：供需选择与中期—晚期混合；不是本建议的锚点—语义摘要分层。', 'https://arxiv.org/abs/2503.03430'),
            ('How2comm, NeurIPS2023：通信筛选与流引导时延补偿。', 'https://proceedings.neurips.cc/paper_files/paper/2023/hash/4f31327e046913c7238d5b671f5d820e-Abstract.html'),
            ('CoAnchor：目标级锚点与时空校正，作为相关工作核对。', 'https://arxiv.org/abs/2608.21055'),
            ('V2X-DSC：接收端旁信息辅助条件压缩，作为相关工作核对。', 'https://arxiv.org/abs/2602.00687'),
        ]),
        note('潜在创新点是“带时空可靠性的反馈如何联合改变校正与编码”，不是把已存在组件相加。原创性和优越性均需进一步比较与验证。'),
    ]),
]


class DataFlow(Flowable):
    def __init__(self, width, styles):
        super().__init__()
        self.width, self.height, self.styles = width, 116, styles

    def draw(self):
        c = self.canv
        gap = 16
        w = (self.width-2*gap)/3
        labels = [
            ['接收端B\n本地与因果历史状态', '反馈M\n锚点＋粗语义＋元数据', '发送端A\n校正与条件编码'],
            ['发送端A\n任务相关增量', '前向J\n压缩特征＋基准元数据', '接收端B\n时间传播与融合检测']
        ]
        for row, items in enumerate(labels):
            y = 68-row*53
            for col, text in enumerate(items):
                x = col*(w+gap)
                c.setFillColor(colors.HexColor('#EDF4F5'))
                c.setStrokeColor(colors.HexColor('#B5CDCF'))
                c.roundRect(x, y, w, 39, 5, fill=1, stroke=1)
                p = Paragraph(escape(text).replace('\n', '<br/>'), self.styles['diagram'])
                _, h = p.wrap(w-12, 35)
                p.drawOn(c, x+6, y+(39-h)/2)
                if col < 2:
                    a, b = x+w+3, x+w+gap-3
                    c.setStrokeColor(colors.HexColor('#247079'))
                    c.line(a, y+20, b, y+20)
                    c.line(b, y+20, b-4, y+23)
                    c.line(b, y+20, b-4, y+17)


def build():
    pdfmetrics.registerFont(TTFont('YaHei', 'C:/Windows/Fonts/msyh.ttc', subfontIndex=0))
    pdfmetrics.registerFont(TTFont('YaHeiBold', 'C:/Windows/Fonts/msyhbd.ttc', subfontIndex=0))
    pdfmetrics.registerFontFamily('YaHei', normal='YaHei', bold='YaHeiBold')
    navy, teal = colors.HexColor('#173343'), colors.HexColor('#246C73')
    styles = {
        'title': ParagraphStyle('title', fontName='YaHeiBold', fontSize=20, leading=29, textColor=navy, spaceAfter=12, wordWrap='CJK'),
        'cover': ParagraphStyle('cover', fontName='YaHeiBold', fontSize=25, leading=36, textColor=navy, spaceAfter=14, wordWrap='CJK'),
        'head': ParagraphStyle('head', fontName='YaHeiBold', fontSize=11, leading=17, textColor=teal, spaceBefore=9, spaceAfter=5, keepWithNext=True, wordWrap='CJK'),
        'body': ParagraphStyle('body', fontName='YaHei', fontSize=10.6, leading=17.5, spaceAfter=7, wordWrap='CJK', alignment=TA_LEFT),
        'eq': ParagraphStyle('eq', fontName='YaHei', fontSize=9.2, leading=15.5, leftIndent=10, rightIndent=8, spaceBefore=3, spaceAfter=9, backColor=colors.HexColor('#F1F5F7'), borderPadding=7, wordWrap='CJK'),
        'note': ParagraphStyle('note', fontName='YaHei', fontSize=9.2, leading=14.3, spaceBefore=4, spaceAfter=8, textColor=colors.HexColor('#526570'), wordWrap='CJK'),
        'cell': ParagraphStyle('cell', fontName='YaHei', fontSize=9.2, leading=14.5, wordWrap='CJK'),
        'cell_head': ParagraphStyle('cell_head', fontName='YaHeiBold', fontSize=9.2, leading=14.5, textColor=colors.white, wordWrap='CJK'),
        'diagram': ParagraphStyle('diagram', fontName='YaHei', fontSize=8.7, leading=13, alignment=1, wordWrap='CJK'),
        'refs': ParagraphStyle('refs', fontName='YaHei', fontSize=9.0, leading=14.0, spaceAfter=4, wordWrap='CJK'),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=44, leftMargin=44,
        topMargin=47, bottomMargin=43, title='不确定先验驱动的时空一致语义通信：修订建议稿', author='研究讨论整理')
    width = A4[0]-88
    flow = []
    text_sections = []
    for index, (title, blocks) in enumerate(PAGES):
        if index:
            flow.append(PageBreak())
        flow.append(Paragraph(escape(f'{index+1:02d}  {title}'), styles['title']))
        section = [f'{index+1:02d} {title}']
        for block in blocks:
            kind = block[0]
            if kind in ('body', 'head', 'note', 'eq', 'cover'):
                flow.append(Paragraph(escape(block[1]).replace('\n', '<br/>'), styles[kind]))
                section.append(block[1])
            elif kind == 'table':
                rows = [[Paragraph(escape(str(cell)), styles['cell_head' if i == 0 else 'cell']) for cell in row] for i, row in enumerate(block[1])]
                t = Table(rows, colWidths=[width*fraction for fraction in block[2]], hAlign='LEFT', repeatRows=1)
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), teal),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#F4F7F8'), colors.white]),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                    ('LEFTPADDING', (0, 0), (-1, -1), 7), ('RIGHTPADDING', (0, 0), (-1, -1), 7),
                    ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                    ('LINEBELOW', (0, 0), (-1, 0), .5, colors.HexColor('#B8CED2')),
                    ('LINEBELOW', (0, -1), (-1, -1), .5, colors.HexColor('#CAD9DD')),
                ]))
                flow.extend([t, Spacer(1, 6)])
                section.extend(' | '.join(map(str, row)) for row in block[1])
            elif kind == 'diagram':
                flow.append(DataFlow(width, styles))
                section.append('B本地/历史状态 -> 反馈M -> A校正/条件编码 -> 前向J -> B传播/融合检测')
            elif kind == 'refs':
                for label, url in block[1]:
                    flow.append(Paragraph(f'<link href="{escape(url)}" color="#246C73">{escape(label)}</link>', styles['refs']))
                    section.append(label+' '+url)
        text_sections.append('\n\n'.join(section))

    def decorate(canvas, document):
        canvas.saveState()
        canvas.setFont('YaHei', 8)
        canvas.setFillColor(colors.HexColor('#627985'))
        canvas.drawString(44, A4[1]-26, '先验摘要 · 时空一致语义通信 / 修订建议稿')
        canvas.setStrokeColor(colors.HexColor('#D7E2E6'))
        canvas.line(44, A4[1]-33, A4[0]-44, A4[1]-33)
        canvas.line(44, 32, A4[0]-44, 32)
        canvas.drawString(44, 19, '2026-12-07 · 研究设计，非已验证算法结论')
        canvas.drawRightString(A4[0]-44, 19, str(document.page))
        canvas.restoreState()

    doc.build(flow, onFirstPage=decorate, onLaterPages=decorate)
    text = '\n\n\n'.join(text_sections)+'\n'
    (HERE/'修订建议稿_文字版.txt').write_text(text, encoding='utf-8')
    (HERE/'proposal_content.json').write_text(json.dumps(PAGES, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    provenance = dict(date='2026-12-07', source=str(SOURCE), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        source_modified=False, output=str(OUTPUT), output_sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        status='DRAFT_RENDER_REVIEW_PENDING', empirical_results_added=False, model_training=False,
        source_scope='Read existing v0.4; retain original. Revises definitions and assumption strength; multi-agent section conditional only.')
    (HERE/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('PROPOSAL_PDF_WRITTEN', OUTPUT)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    build()
