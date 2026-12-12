# 使用内置单文件模板

需要独立 HTML、没有现成站点组件，或要从上一版继续改时使用。现成工程已经有合适渲染器时，沿用其组件和数据格式即可。

## 项目构建与源码回查

在目标项目维护一份结构 JSON，按实际入口填入 `review.revision`、`review.entry`、`review.scope`。分别记录提交或文件摘要、调用入口和当前证据范围。将数据版本、运行 ID、配置覆盖与检查点身份放在相关来源或节点上。只有静态代码时，范围写明“源码核对”，激活值和运行时间保留为未采集。

来源记录添加 `file` 和 `lines` 即可定位到相对路径与从 1 开始的闭区间。节点的 `source` 指向来源 ID。完整图在 `atlas.sourceBySheet` 中按视图指定来源，某层需要单独定位时在绘图模块的 `page` 返回值中设置 `source` 覆盖。点击页面里的文件行号展开代码和文件摘要。

```bash
python3 scripts/guide.py check project.json --source-root /path/to/project
python3 scripts/guide.py build project.json implementation.html --source-root /path/to/project
python3 scripts/guide.py extract implementation.html frozen.json
python3 scripts/guide.py check frozen.json --source-root /path/to/project
```

`--source-root` 仅读取明确指定的 UTF-8 文件，将选定行及文件整体 SHA-256 嵌入构建结果。先核实待打包的行可以随页面分发。只需定位时省略该选项，使用文件名与行号。已有摘要或片段与源码冲突时构建会报错。先核对变更、重定行号、更新版本与证据。提取出的 JSON 带有已冻结的片段，可脱离源仓库重建。保留对应绘图模块以重放旧版。

## 内置回归检查

[直接打开交互模板](../assets/guide.html) 即可逐层核对分割测试路径、点选卷积输出、跟踪数据与训练。生成项目页面时，构建器会替换模型数据和绘图模块。完整实现页使用 [atlas 绘图接口](operator-atlas.md)，基础图用于索引、原始证据或独立流程。

下列路径相对于本技能目录。将输出路径换成目标工作区，生成器只依赖 Python 3 标准库。

```bash
python3 scripts/guide.py check assets/guide.html --source-root .
python3 scripts/guide.py check assets/segmentation.json
python3 scripts/guide.py build assets/segmentation.json /tmp/segmentation.html --source-root .
python3 scripts/guide.py build assets/message-passing.json /tmp/graph.html --source-root .
python3 scripts/guide.py build assets/attention.json /tmp/attention.html --source-root .
python3 scripts/guide.py extract /tmp/graph.html /tmp/graph-edit.json
python3 scripts/guide.py build /tmp/graph-edit.json /tmp/graph-v2.html
```

- [分割实现页](../assets/guide.html) · [配置](../assets/segmentation.json)含 8 处可展开计算、3×3 滑窗、通道拼接、样本流量、同步变换、逐像素目标与训练预算。
- [图网络实现页](../assets/message-passing.html) · [配置](../assets/message-passing.json)联动每轮旧状态、邻接矩阵、按边收集、按目标归约与图级读出。
- [注意力实现页](../assets/attention.html) · [配置](../assets/attention.json)含六层双头 Transformer、Q/V 低秩分支、RoPE、稳定 softmax、SwiGLU、两次残差与独立单头算例。
- 编写新内容时，在项目工作目录建立自己的 JSON。根据实际计算选模式与视图，删除无关示例。重复层多时，从配置或有依据的层表生成节点，保留生成源，避免手抄层号。
- 页面将 JSON、绘图模块和 [HTML、CSS、SVG 与脚本](../assets/guide.html)一起打包。[生成器](../scripts/guide.py)支持将旧成品提取为 JSON。`extract` 回取结构数据。保存项目副本时同时复制 `scripts/guide.py`、`assets/guide.html` 和使用到的 `assets/figures/*.js` 并保留相对目录；定制代码在项目副本中维护。
- 新版落在独立文件名或用户指定的可替换构建路径。生成前核对输出名，命令会原子替换现有输出文件。

## 图解结构

以下最小示例只验证节点索引和形状。做完整模型时另写 `atlas` 字段和对应绘图模块。

```json
{
  "version": 1,
  "title": "单样本通道投影",
  "summary": "格式校验用固定输入，最后一维表示通道。",
  "modes": [{"id":"forward","title":"前向"}],
  "sources": [{"id":"definition","title":"测试定义","detail":"用一个无偏置的 8 × 3 矩阵投影。"}],
  "views": [{
    "id":"network","title":"计算图","summary":"选中线性层查看公式。","focus":"project",
    "nodes":[
      {"id":"x","title":"输入 X","at":[0,0],"kind":"input","shape":"[1,8]","note":"一个样本，8 个通道。","source":"definition"},
      {"id":"project","title":"线性层","at":[1,0],"kind":"op","shape":"[1,3]","formula":"Y = X W","note":"每个输出通道读取全部输入通道。","source":"definition"}
    ],
    "edges":[{"from":"x","to":"project"}]
  }]
}
```

| 字段 | 填写方式 |
|---|---|
| 根对象 | `version` 取 1，`title`、`summary` 用短句。`modes`、`sources`、`views` 均为非空数组。各对象需 `id` 和 `title`，ID 在同级内唯一，用字母、数字、下划线、点或短横线，首字符用字母、数字或下划线。 |
| `modes` | 第一项是默认模式。可以是训练／推理、基线／候选、启用／消融、一步／多步。只给一个模式也合法。 |
| `sources` | 每条另填 `detail`。写清实测、实现、论文、推算或回归输入等证据类型，附可回查文件、函数、版本、字段或公式。可放短摘录。正文以纯文本显示。 |
| `views` | 每张图有 `summary`、`nodes`、`edges`，可加 `focus` 指向初始选中节点。默认打开当前模式的第一张可见图。可使用任意任务相关视图名，深层图按栈、重复组或层拆分。 |
| 节点 | `at:[列,行]` 从零开始，均为非负整数。`shape` 填输出维度、单位或数值，`note` 讲清该步的作用或原因，`source` 为来源 ID。`kind` 可用 `input / op / weight / state / merge / output`，默认 `op`。 |
| 节点详情 | `formula` 为可换行的纯文本，`facts` 是若干个 `[字段名,说明]` 字符串对。`weight` 是相同权重实例的短标签。同视图中使用同一标签的节点可互相定位，形状相同不自动视为共享。 |
| 算子矩阵 | `matrix.columns` 是列名数组，`matrix.rows` 每行包含 `label`、`values` 数值或文本数组、`note`。列数必须匹配。点击某行会显示该行解释并更新链接。 |
| 跨图定位 | `jump:"viewId/nodeId"` 指向展开图、来源细图或父图。模式会延续，目标须在当前节点所有可见模式下可达。跳转表达阅读关系，张量依赖单独画边。 |
| 边 | `from`、`to` 是本图的节点 ID。`kind` 可用 `flow / condition / skip / state`，默认 `flow`。`via` 可填折点坐标数组，允许小数，例如 `[[1,1.5],[4,1.5]]`。端点自动落在节点边框上，折点由作者放在空白通道。 |
| 条件显示 | 视图、节点和边都可用 `modes:["train"]` 限制。默认继承父视图，边默认在两端同时可见时出现。互斥节点可复用网格位置。某模式中删除目标时，同步检查所有跳转。 |

使用节点字段 `compare` 对齐同一视图下互斥的语义位置，例如两种可见域中的注意力。将两种节点的 `compare` 均设成 `visibility`。模式切换会保留对照位置，并按行名恢复相同的查询。它与 `weight` 表达的参数共享相互独立。

## 怎样做一次可复验的迭代

1. 保存旧链接和要改变的事实，例如 `#mode=two&view=operator&node=mean2&trace=0&row=1` 指向图网络第二轮的 B 行。`row` 从 0 计数。链接用 URL 片段保存可分享状态。关闭页后再打开带片段的地址可以恢复选中项。
2. 先在源数据修改。更换筛选标准时，连同通过量、排除分支、下游分母一起复算。增加条件时找出使用张量的具体节点。改变执行遍数时保留每次访问的 ID，复用同一参数标签，并更新状态边、模式和出口。
3. 执行 `check` 和 `build`。校验覆盖 ID、位置冲突、矩阵尺寸、端点、引用与按模式可达的跨图跳转。数值正确性、张量语义、线条遮挡和交互体验需要额外复验。
4. 回到原链接。切换模式，再切回，重新打开、浏览器后退、键盘操作各检查一次。选一个训练独有节点、一个共享算子和一个合流点，核对切换后的形状、来源、公式、邻接和上游追踪。示例默认在节点无效时回退到可见焦点或首节点。
5. 通过看图发现布局问题时，优先移动节点、给长跳连加折点或拆开局部图。文字移入详情，避免靠缩小字号解决。检查 390 px 左右的实际窄屏与桌面宽度。手机可横滑图板，页面正文应按屏宽换行。
6. 带媒体、曲线或复杂几何的定制页要同步验资源与静态回退。离线资源用内联 SVG、字节数据和必要的本地字体子集。大体积材料按用户的单文件要求取舍，不让远端链接成为阅读核心内容的前提。
