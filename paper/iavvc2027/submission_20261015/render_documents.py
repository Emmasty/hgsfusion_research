"""Rebuild the review PDFs and IEEEtran/text sources from content.json.

Run using the existing hgsfusion Python environment, with matplotlib installed.
This renderer needs no dataset, GPU, model inference, network, or TeX engine.
The abstract PDF is a review layout; abstract.tex is the official-template source.
"""

from pathlib import Path
import json
import re
from functools import lru_cache

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.textpath import TextToPath
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'content.json').read_text(encoding='utf-8'))
EVIDENCE = json.loads((HERE / 'evidence.json').read_text(encoding='utf-8'))
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False})
ZH = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
SERIF = '/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf'
SERIF_BOLD = '/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf'
SANS = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
INK, ACCENT, MUTED, PALE = '#172b3a', '#126b79', '#62717b', '#eef5f6'
METRICS = TextToPath()
ZH_CHARS = set(TTFont(ZH).getBestCmap())


def font_runs(text, font):
    if font != ZH:
        return [(text, font)]
    runs = []
    for char in text:
        chosen = ZH if ord(char) in ZH_CHARS else SANS
        if runs and runs[-1][1] == chosen:
            runs[-1] = (runs[-1][0] + char, chosen)
        else:
            runs.append((char, chosen))
    return runs


@lru_cache(maxsize=16000)
def text_width(text, size, font):
    return sum(METRICS.get_text_width_height_descent(
        run, FontProperties(fname=selected, size=size), ismath=False)[0]
        for run, selected in font_runs(text, font))


def wrap(text, width, size, font, english=False):
    if english:
        tokens = re.findall(r'\S+\s*', text)
    else:
        tokens = re.findall(r'[A-Za-z0-9_./–−’+\-]+|\s+|.', text)
    lines, current = [], ''
    for token in tokens:
        if not english and token in '，。；：！？、）】》”’' and current.strip():
            current += token
            continue
        if text_width((current + token).rstrip(), size, font) <= width:
            current += token
            continue
        if current.strip():
            lines.append(current.rstrip())
        current = token.lstrip()
        if text_width(current.rstrip(), size, font) > width:
            partial = ''
            for char in current:
                if partial and text_width(partial + char, size, font) > width:
                    lines.append(partial)
                    partial = char
                else:
                    partial += char
            current = partial
    if current.strip():
        lines.append(current.rstrip())
    return lines


class Page:
    def __init__(self, width=595.28, height=841.89):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width / 72, height / 72), dpi=100)
        self.fig.patch.set_facecolor('white')
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis('off')
        self.y = 48

    def text(self, x, y, text, size=11, font=ZH, color=INK, ha='left'):
        if ha == 'center':
            x -= text_width(text, size, font) / 2
        elif ha == 'right':
            x -= text_width(text, size, font)
        for run, selected in font_runs(text, font):
            self.ax.text(x, y, run, fontproperties=FontProperties(fname=selected, size=size),
                         color=color, ha='left', va='top', parse_math=False)
            x += text_width(run, size, selected)

    def paragraph(self, text, size=10.5, leading=16, gap=9, font=ZH, color=INK,
                  x=42, width=None, english=False):
        width = self.w - x - 42 if width is None else width
        lines = wrap(text, width, size, font, english)
        assert self.y + len(lines) * leading < self.h - 45, (self.y, lines[-1])
        for line in lines:
            self.text(x, self.y, line, size, font, color)
            self.y += leading
        self.y += gap

    def heading(self, text):
        self.y += 7
        self.text(42, self.y, text, 12.5, color=ACCENT)
        self.y += 25

    def header(self, number, title, subtitle):
        self.text(42, 23, 'IAVVC 2027  /  研究阶段项目说明', 8, color=MUTED)
        self.text(self.w - 42, 23, '2026.10.15', 8, font=SANS, color=MUTED, ha='right')
        self.ax.plot([42, self.w - 42], [42, 42], color=ACCENT, linewidth=1.2)
        self.text(42, 58, title, 20, color=INK)
        self.text(42, 91, subtitle, 9, color=MUTED)
        self.y = 119
        self.text(42, self.h - 29, '方法已实现；最新版本的检测收益待正式实验验证。', 8, color=MUTED)
        self.text(self.w - 42, self.h - 29, f'{number:02d} / 04', 8, font=SANS,
                  color=MUTED, ha='right')

    def box(self, x, y, width, height, title, subtitle, face=PALE):
        self.ax.add_patch(FancyBboxPatch((x, y), width, height,
                         boxstyle='round,pad=0.0,rounding_size=5',
                         facecolor=face, edgecolor='#b8d2d5', linewidth=0.7))
        self.text(x + width / 2, y + 10, title, 10.5, ha='center', color=ACCENT)
        for n, line in enumerate(subtitle.split('\n')):
            self.text(x + width / 2, y + 29 + n * 14, line, 8.5, ha='center')

    def arrow(self, x1, y1, x2, y2, dashed=False):
        self.ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                         arrowstyle='-|>', mutation_scale=9, color=ACCENT,
                         linewidth=1, linestyle='--' if dashed else '-'))

    def save(self, pdf):
        pdf.savefig(self.fig)
        plt.close(self.fig)


def render_abstract():
    page = Page(612, 792)
    title_lines = wrap(DATA['title'], 520, 23, SERIF, english=True)
    y = 53
    for line in title_lines:
        page.text(306, y, line, 23, SERIF, '#000000', ha='center')
        y += 27
    y += 15
    if DATA['authors']:
        for author in DATA['authors']:
            page.text(306, y, author['name'], 11, SERIF, '#000000', ha='center')
            y += 14
            page.text(306, y, author['affiliation'], 10, SERIF, '#000000', ha='center')
            y += 13
            page.text(306, y, author['email'], 10, SERIF, '#000000', ha='center')
            y += 20
    else:
        page.text(306, y, '[Author names, affiliations and email addresses pending]',
                  10, SERIF, '#555555', ha='center')
        y += 23
    start = y + 12
    width, gutter, left = 252, 18, 45
    lines = wrap(DATA['abstract'], width, 10, SERIF, english=True)
    split = (len(lines) + 1) // 2
    for col, col_lines in enumerate((lines[:split], lines[split:])):
        x, yy = left + col * (width + gutter), start
        if col == 0:
            page.text(x, yy, 'Abstract—', 10, SERIF_BOLD, '#000000')
            yy += 13
        for line in col_lines:
            # Expand interword spaces to create conventional justified columns.
            words = line.split()
            if line != col_lines[-1] and len(words) > 1:
                words_width = sum(text_width(word, 10, SERIF) for word in words)
                gap = (width - words_width) / (len(words) - 1)
                xx = x
                for word in words:
                    page.text(xx, yy, word, 10, SERIF, '#000000')
                    xx += text_width(word, 10, SERIF) + gap
            else:
                page.text(x, yy, line, 10, SERIF, '#000000')
            yy += 12
        if col == 1:
            yy += 10
            for line in wrap('Index Terms—' + DATA['keywords'].replace(';', ','),
                             width, 10, SERIF_BOLD, english=True):
                page.text(x, yy, line, 10, SERIF_BOLD, '#000000')
                yy += 12
        assert yy < 738, 'Abstract exceeds one page'
    with PdfPages(HERE / 'abstract_draft.pdf') as pdf:
        pdf.infodict().update(Title=DATA['title'], Subject='IAVVC 2027 abstract review draft; author information pending')
        page.save(pdf)


def render_brief():
    with PdfPages(HERE / 'project_brief_zh.pdf') as pdf:
        pdf.infodict().update(Title='雷达锚定深度扩散与来源感知融合：项目介绍与摘要建议',
                              Subject='Code-grounded research brief, 2026-10-15')
        p = Page()
        p.header(1, '让生成几何服务于可信的融合', '4D雷达＋相机三维目标检测  /  项目定位与方法概览')
        p.paragraph('本项目基于HGSFusion/OpenPCDet，研究在真实雷达回波附近生成几何候选，并利用候选与实测回波的来源关系进行融合。当前论文主线是：在补充稀疏几何的同时，保留真实测量的独立作用，使候选贡献可以被选择和抑制。')
        p.heading('从研究问题到方法')
        p.paragraph('雷达点稀疏、角度估计存在误差；图像分割也可能漏掉遮挡、小目标或曝光区域。更多生成点并不自动带来更高AP。方法需要同时回答：候选应该位于哪里，以及检测器应该在多大程度上使用这些候选。')
        top = p.y + 3
        p.box(42, top, 148, 70, '真实雷达回波', '测量属性与局部邻域\n真实点PillarNet路径')
        p.box(222, top, 148, 70, '受约束深度扩散', '局部候选＋相机射线\n图像/分割为软条件')
        p.box(402, top, 148, 70, '来源分组融合', '实测点选项＋候选注意力\n双线性BEV散射')
        p.arrow(190, top + 35, 222, top + 35)
        p.arrow(370, top + 35, 402, top + 35)
        p.box(222, top + 101, 148, 62, '训练期LiDAR', '稀疏相机Z残差监督\n推理阶段不读取', face='#faf3e7')
        p.arrow(296, top + 101, 296, top + 70, dashed=True)
        p.arrow(115, top + 70, 115, top + 192)
        p.arrow(115, top + 192, 402, top + 192)
        p.arrow(476, top + 70, 476, top + 166)
        p.box(402, top + 166, 148, 62, '融合BEV与检测头', '独立雷达＋门控相机\n车辆、行人、骑行者')
        p.text(117, top + 199, '保留真实雷达基础路径', 8, color=MUTED)
        p.y = top + 246
        p.heading('适合论文展开的三个设计点')
        for text in [
            '1  几何约束：扩散预测一维相机Z残差，保持候选射线，并限制相对初始候选的位移及相对实测来源的距离差。',
            '2  来源关系：每个候选归属于实测锚点；真实回波保留为注意力选项，候选按组大小归一化后进入独立融合路径。',
            '3  可核查验证：在同候选、同监督配对和同训练预算下，同时检查几何误差、检测AP与完整推理开销。']:
            p.paragraph(text, size=10, leading=15, gap=5)
        p.paragraph('状态边界：最新LiDAR残差与几何约束方案已编码并通过CPU检查，尚无正式检测结果。Mask2Former目前预计算，“在线”指检测器前向中的点生成。',
                    size=9, leading=14, color=MUTED)
        p.save(pdf)

        p = Page()
        p.header(2, '建议题目与双语摘要', '英文摘要约295词  /  与当前代码和验证阶段一致')
        p.paragraph(DATA['title'], size=14, leading=18, gap=8, font=SERIF_BOLD, english=True)
        p.paragraph(DATA['title_zh'], size=11, leading=16, color=ACCENT)
        p.paragraph(DATA['abstract'], size=10.1, leading=12.8, gap=13, font=SERIF, english=True)
        p.paragraph('中文对照', size=11, leading=17, gap=2, color=ACCENT)
        p.paragraph(DATA['abstract_zh'], size=9.4, leading=14.2, gap=7)
        p.paragraph('关键词：4D雷达；雷达—相机融合；条件扩散；来源感知融合；三维目标检测。',
                    size=9, leading=14, color=MUTED)
        p.save(pdf)

        p = Page()
        p.header(3, '已有证据支持到哪一步', '重新核对原始日志  /  区分旧模型实验与最新实现')
        p.heading('VoD验证集：旧模型第25轮快照')
        p.paragraph('评测为官方val共1,296帧，单位AP百分点。下表均不属于最新LiDAR残差几何版本，亦不能当作严格控制消融。', size=10, leading=15)
        rows = [
            ['旧实验', 'Car', 'Ped.', 'Cyc.', '全区域', '走廊'],
            ['HGSFusion / RHGM', '50.71', '52.81', '68.73', '57.42', '76.41'],
            ['代理扩散＋DSM/SE', '49.11', '53.88', '69.54', '57.51', '75.82'],
            ['代理扩散＋局部注意力', '48.70', '46.84', '68.15', '54.56', '74.35'],
            ['代理扩散＋旧来源融合', '47.38', '54.13', '69.35', '56.95', '75.31'],
        ]
        widths = [175, 56, 56, 56, 84, 84]
        yy = p.y
        for i, row in enumerate(rows):
            xx = 42
            for j, cell in enumerate(row):
                p.ax.add_patch(FancyBboxPatch((xx, yy), widths[j], 31,
                    boxstyle='square,pad=0', facecolor=PALE if i % 2 == 0 else 'white',
                    edgecolor='white', linewidth=0))
                p.text(xx + 7, yy + 10, cell, 9 if j == 0 else 9.3,
                       color=ACCENT if i == 0 else INK)
                xx += widths[j]
            yy += 31
        p.y = yy + 15
        p.paragraph('旧来源融合的最佳全区域mAP为58.02（epoch 19），末轮降为56.95；不能与基线epoch 25混选后宣称稳定增益。基线实际总batch为5，其余三项为4，且DSM与融合结构存在共同变化。尚缺多种子统计。', size=10, leading=15)
        p.heading('同候选几何诊断：支持射线参数化，未支持扩散优势')
        p.paragraph('官方train中4个留出帧，固定5,653条候选—LiDAR配对：候选先验MAE 9.07 m；确定性修正8.49 m；确定性修正加噪8.52 m；一维代理扩散8.56 m。该子集不是官方val，不能代表完整检测模型。', size=10, leading=15)
        p.paragraph('旧三维扩散的投影漂移中位数54.06 px；一维沿射线版本的最大漂移约0.000089 px。这反映投影保持性质，不等于候选关联正确或检测精度提高。', size=10, leading=15)
        p.heading('最新版本：实现检查与尚待验证部分')
        p.paragraph('本次运行10项CPU检查，全部通过：射线与距离/位移约束、稀疏LiDAR配对及重复权重、无掩码候选、直接残差x0、推理不读LiDAR、联合反向和可微散射等。未运行完整CUDA检测器、正式训练或全量重评测。', size=10, leading=15)
        p.paragraph('尚不能写入摘要的结论：稳定提升AP、优于确定性修正、校准的不确定性、完整速度恢复、全天候鲁棒性或实时性。', size=10, leading=15, color=ACCENT)
        p.save(pdf)

        p = Page()
        p.header(4, '全文前的工作与投稿材料', '优先补齐决定论文结论的证据  /  保持方法可调整')
        p.heading('最小可比较实验')
        for text in [
            '生成：固定候选、LiDAR配对、融合和点数预算，对比先验/高斯、确定性修正、确定性加噪与直接LiDAR残差扩散。',
            '融合：固定生成器，对比真实雷达＋相机、普通候选注入和来源分组；独立拆分DSM、真实路径、组归一化及散射开关。',
            '复现：统一batch、SyncBN、AMP与选模规则，对关键对照使用至少3个相同种子；记录固定轮次与均值、波动。',
            '失败与开销：按类别/距离/雷达稀疏度/分割失败分组；同时报告覆盖率、监督拒绝率和误差。时延包含分割、生成与检测。']:
            p.paragraph(text, size=10, leading=15, gap=6)
        p.heading('与代码直接对应')
        for label, path in [
            ('生成与残差监督', 'pcdet/models/backbones_3d/vfe/online_radar_diffusion.py'),
            ('几何、配对、属性上下文', 'diffusion_online/geometry.py'),
            ('来源注意力与散射', 'pcdet/models/fusion/fusion_after_bev_anchor_groups.py'),
            ('最新实验配置', 'tools/cfgs/hgsfusion/hgsfusion_vod_online_diffusion_lidar_geometry.yaml'),
            ('实现检查', 'tests/test_online_lidar_geometry.py')]:
            p.paragraph(label, size=9.3, leading=12, gap=1, color=ACCENT)
            p.paragraph(path, size=7.8, leading=11, gap=6, font=SANS)
        p.paragraph('完整代码对应、四次运行日志及逐轮指标见同目录project_brief.md / evidence.json。此次只新增投稿材料，原摘要与模型代码保留。', size=9, leading=14)
        p.heading('投稿格式与待补信息')
        p.paragraph('官网要求摘要200–500词、IEEE格式、双栏10 pt、US Letter、最多1页。摘要截止2026-10-15，全文截止2026-12-01；具体时间和时区以EDAS为准。作者姓名、顺序、单位和邮箱待补。', size=9.5, leading=14)
        p.paragraph('abstract_draft.pdf为本地排版审阅稿；abstract.tex使用IEEEtran，建议补齐作者后在正式模板编译并通过EDAS格式检查。', size=9.5, leading=14)
        p.heading('资料链接与新颖性定位')
        refs = [
            ('IAVVC作者说明', 'https://iavvc.org/2027/authors/initial-author-instructions'),
            ('IAVVC截止日期', 'https://iavvc.org/2027/'),
            ('HGSFusion原论文', 'https://arxiv.org/abs/2412.11489'),
            ('HyperDet相关研究', 'https://arxiv.org/abs/2602.11554'),
            ('Dual-View Radar Reconstruction', 'https://doi.org/10.1049/ell2.70568'),
        ]
        for label, url in refs:
            p.text(42, p.y, label, 8.5, color=ACCENT)
            artist = p.ax.text(201, p.y, url, fontproperties=FontProperties(fname=SANS, size=6.7),
                               color=MUTED, va='top', url=url)
            p.y += 14
        p.y += 4
        p.paragraph('扩散雷达生成及原始/伪点云融合已有先行工作。此稿突出射线约束与锚点来源组织，不声称首次；新颖性仍需完整文献对比和受控实验支撑。', size=9, leading=13)
        p.save(pdf)


def write_sources():
    # Preserve UTF-8 en/em dashes in the review text, ASCII equivalents in TeX.
    def tex_text(text):
        return text.replace('–', '--').replace('—', '---').replace('’', "'").replace('&', '\\&')
    author = '\\author{\\IEEEauthorblockN{[Author names]}\n\\IEEEauthorblockA{[Affiliations and email addresses]}}'
    source = (
        '\\documentclass[conference,letterpaper,10pt]{IEEEtran}\n'
        '% Review draft. Fill author information before submission.\n'
        '\\title{' + tex_text(DATA['title']) + '}\n' + author + '\n'
        '\\begin{document}\n\\maketitle\n\\begin{abstract}\n' + tex_text(DATA['abstract']) + '\n'
        '\\end{abstract}\n\\begin{IEEEkeywords}\n' + tex_text(DATA['keywords'].replace(';', ',')) + '\n'
        '\\end{IEEEkeywords}\n\\end{document}\n')
    (HERE / 'abstract.tex').write_text(source, encoding='utf-8')
    text = DATA['title'] + '\n\n' + DATA['abstract'] + '\n\nIndex terms: ' + DATA['keywords'] + '\n'
    (HERE / 'abstract.txt').write_text(text, encoding='utf-8')
    brief = (HERE / 'project_brief.md').read_text(encoding='utf-8')
    brief = brief.split('\n## 英文摘要\n')[0]
    brief += '\n## 英文摘要\n\n' + DATA['abstract'] + '\n\n## 中文摘要\n\n' + DATA['abstract_zh'] + '\n'
    (HERE / 'project_brief.md').write_text(brief, encoding='utf-8')


if __name__ == '__main__':
    count = len(DATA['abstract'].split())
    assert 200 <= count <= 500, count
    for file in [ZH, SERIF, SERIF_BOLD, SANS]:
        assert Path(file).is_file(), file
    write_sources()
    render_abstract()
    render_brief()
    print(f'Wrote one-page abstract and four-page project brief; abstract = {count} whitespace-delimited words.')
