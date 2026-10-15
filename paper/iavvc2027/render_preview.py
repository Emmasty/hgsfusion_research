"""Render a one-page, two-column preview without a local TeX installation.

The editable submission source is abstract.tex (IEEEtran). This PDF is a
layout preview; compile the TeX source with IEEEtran for the final upload.
"""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath


HERE = Path(__file__).resolve().parent
source = (HERE / "abstract.tex").read_text(encoding="utf-8")
match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, re.S)
if match is None:
    raise ValueError("abstract.tex has no abstract environment")
body = " ".join(match.group(1).replace("--", "–").split())
word_count = len(re.findall(r"\b[\w]+(?:[-']\w+)*\b", body))
if not 200 <= word_count <= 500:
    raise ValueError(f"Abstract has {word_count} words, outside 200–500")

title = (
    "Radar-Anchored Online Diffusion and Source-Aware Fusion\n"
    "for 4D Radar–Camera 3D Detection"
)
font = FontProperties(family="Liberation Serif", size=10)
bold = FontProperties(family="Liberation Serif", size=10, weight="bold")
page_width, page_height = 612, 792  # US Letter in PostScript points
margin, gutter = 44, 18
column_width = (page_width - 2 * margin - gutter) / 2


def width(text):
    return TextPath((0, 0), text, prop=font).get_extents().width


def wrap(text, max_width):
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if line and width(candidate) > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


lines = wrap(body, column_width)
split = (len(lines) + 1) // 2
columns = [lines[:split], lines[split:]]
fig = plt.figure(figsize=(8.5, 11), dpi=72)
fig.patch.set_facecolor("white")
fig.text(0.5, 0.932, title, ha="center", va="top", fontsize=16,
         fontfamily="Liberation Serif", fontweight="bold", linespacing=1.08)
fig.text(0.5, 0.864, "[Author names]", ha="center", va="top", fontsize=10,
         fontfamily="Liberation Serif")
fig.text(0.5, 0.845, "[Affiliations and email addresses]", ha="center",
         va="top", fontsize=9, fontfamily="Liberation Serif")

top_y = 0.797 * page_height
line_step = 12.2
for col, col_lines in enumerate(columns):
    x = margin + col * (column_width + gutter)
    y = top_y
    if col == 0:
        fig.text(x / page_width, y / page_height, "Abstract—", ha="left",
                 va="top", fontproperties=bold)
        y -= line_step
    for line in col_lines:
        fig.text(x / page_width, y / page_height, line, ha="left", va="top",
                 fontproperties=font)
        y -= line_step
    if col == 1:
        y -= line_step / 2
        fig.text(x / page_width, y / page_height,
                 "Index Terms—4D radar, radar–camera fusion, diffusion,",
                 ha="left", va="top", fontproperties=bold)
        y -= line_step
        fig.text(x / page_width, y / page_height,
                 "3D object detection, automated driving", ha="left",
                 va="top", fontproperties=font)

fig.savefig(HERE / "abstract_preview.pdf", format="pdf", dpi=72)
plt.close(fig)
print(f"{word_count} words; {len(lines)} body lines; wrote abstract_preview.pdf")
