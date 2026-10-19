# IAVVC 2027 摘要与项目介绍（2026-10-15）

- `project_brief_zh.pdf`：4页中文项目介绍，含流程图、双语摘要、实验快照及后续验证重点。
- `abstract_draft.pdf`：1页英文双栏摘要审阅稿，正文295词（按空白分词）。作者信息待补。
- `abstract.txt`：可直接复制的英文题目、摘要和关键词。
- `abstract.tex`：IEEEtran会议模板源稿，作者信息为占位符，尚未编译。
- `project_brief.md`：详细中文解释、代码对应、文献与截止日期来源。
- `content.json`：题目、摘要的唯一编辑源。更改后运行渲染脚本重新生成PDF、TeX及TXT。
- `evidence.json`：静态源文件清单/哈希、4次旧运行的日志/逐轮指标、早期几何诊断及本次CPU验证记录。

当前环境没有TeX，英文PDF为本地排版审阅稿，未经过IEEEtran编译或EDAS格式验证。上传前需补齐作者顺序、单位、邮箱并核对提交系统要求。未代为投稿，也未修改原有论文稿或模型代码。

```bash
MPLCONFIGDIR=/tmp/hgsfusion_paper_mpl \
  /home/zhangyan/.conda/envs/hgsfusion/bin/python \
  paper/iavvc2027/submission_20261015/render_documents.py
```

具备IEEEtran的TeX环境中可编译：

```bash
cd paper/iavvc2027/submission_20261015
pdflatex -interaction=nonstopmode -halt-on-error abstract.tex
```

作者可填入`content.json`的`authors`数组，每项包含`name`、`affiliation`、`email`。当前`abstract.tex`中的作者栏应在正式编译前手工填写；PDF渲染脚本可直接读取该数组。

注意：最新几何版本未正式训练。既有AP来自旧代理残差模型；已实现、已验证和拟开展实验在材料中分别说明，不据此宣称精度提升或实时性。
