#!/usr/bin/env python3
"""校验图解数据、生成离线单页，或从同格式的旧页取回可编辑数据。"""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import tempfile


TEMPLATE = Path(__file__).resolve().parents[1] / "assets" / "guide.html"
MARKER = '<script id="guide-data" type="application/json">'
ARTWORK = '<script id="guide-artwork">'
IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
KINDS = {"input", "op", "weight", "state", "merge", "output"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def label(value, at):
    require(isinstance(value, str) and value.strip(), f"{at} 应为非空字符串")
    return value


def records(items, at):
    require(isinstance(items, list) and items, f"{at} 应为非空数组")
    by_id = {}
    for n, item in enumerate(items):
        require(isinstance(item, dict), f"{at}[{n}] 应为对象")
        key = label(item.get("id"), f"{at}[{n}].id")
        require(IDENTIFIER.fullmatch(key), f"{at} 的 id 无效 {key}")
        require(key not in by_id, f"{at} 有重复 id {key}")
        label(item.get("title"), f"{at}.{key}.title")
        by_id[key] = item
    return by_id


def point(coords, at, integral=False):
    require(isinstance(coords, list) and len(coords) == 2, f"{at} 需要一对坐标")
    for x in coords:
        require(type(x) in (int, float) and math.isfinite(x) and x >= 0, f"{at} 坐标无效")
        if integral:
            require(type(x) is int, f"{at} 需要整数网格坐标")


def validate_matrix(matrix, at):
    require(isinstance(matrix, dict), f"{at} 应为对象")
    columns = matrix.get("columns")
    rows = matrix.get("rows")
    require(isinstance(rows, list) and rows and isinstance(columns, list) and columns,
            f"{at} 需要非空的列名和行")
    for column in columns:
        label(column, f"{at}.columns")
    for row in rows:
        require(isinstance(row, dict), f"{at} 的行应为对象")
        label(row.get("label"), f"{at}.rows.label")
        label(row.get("note"), f"{at}.rows.note")
        values = row.get("values")
        require(isinstance(values, list) and len(values) == len(columns), f"{at} 矩阵列数不符")
        require(all(type(v) in (int, float, str) for v in values), f"{at} 矩阵只能包含数字或文字")


def active(item, modes, at):
    allowed = item.get("modes", list(modes))
    require(isinstance(allowed, list) and allowed and all(isinstance(x, str) and x in modes for x in allowed),
            f"{at} 包含未知模式或空模式集")
    return set(allowed)


def validate(doc):
    require(isinstance(doc, dict) and doc.get("version") == 1, "需要 version 为 1 的图解对象")
    label(doc.get("title"), "title")
    label(doc.get("summary"), "summary")
    modes = records(doc.get("modes"), "modes")
    if "atlas" in doc:
        validate_atlas(doc["atlas"], modes)
    sources = records(doc.get("sources"), "sources")
    views = records(doc.get("views"), "views")
    if "review" in doc:
        review = doc["review"]
        require(isinstance(review, dict), "review 应为对象")
        for key in ("revision", "entry", "scope"):
            label(review.get(key), "review." + key)
    sheet_sources = doc.get("atlas", {}).get("sourceBySheet", {})
    require(isinstance(sheet_sources, dict), "sourceBySheet 应是视图到来源 ID 的映射")
    for sheet, key in sheet_sources.items():
        require(isinstance(key, str) and key in sources, f"视图 {sheet} 来源不存在")
    for source in sources.values():
        label(source.get("detail"), "sources.detail")
        if "file" in source:
            path = Path(label(source["file"], "source.file"))
            require(not path.is_absolute() and ".." not in path.parts, "来源文件须在项目目录内")
            lines = source.get("lines")
            require(isinstance(lines, list) and len(lines) == 2 and
                    all(type(n) is int for n in lines) and 1 <= lines[0] <= lines[1],
                    f"{path} 需要从 1 起的闭区间行号")
            if "sha256" in source:
                require(re.fullmatch(r"[0-9a-f]{64}", label(source["sha256"], "source.sha256")),
                        f"{path} 文件摘要格式有误")
            if "excerpt" in source:
                require(isinstance(source["excerpt"], list) and
                        all(isinstance(line, str) for line in source["excerpt"]) and
                        len(source["excerpt"]) == lines[1] - lines[0] + 1 and "sha256" in source,
                        f"{path} 内嵌片段缺少文件摘要或行数不符")
    visible = {mode: {} for mode in modes}
    links = []
    for view_id, view in views.items():
        view_modes = active(view, modes, view_id)
        nodes = records(view.get("nodes"), view_id + ".nodes")
        edges = view.get("edges")
        require(isinstance(edges, list), f"{view_id}.edges 应为数组")
        label(view.get("summary"), view_id + ".summary")
        default = view.get("focus")
        if default is not None:
            require(isinstance(default, str) and default in nodes, f"{view_id} 默认节点不存在")
        for mode in view_modes:
            visible[mode][view_id] = set()
        occupied = set()
        comparisons = set()
        for key, node in nodes.items():
            here = f"{view_id}/{key}"
            point(node.get("at"), here + ".at", True)
            require(node.get("kind", "op") in KINDS, f"{here} 类型无效")
            for field in ("shape", "note", "source"):
                label(node.get(field), here + "." + field)
            require(node["source"] in sources, f"{here} 来源不存在")
            for field in ("weight", "formula", "compare"):
                if field in node:
                    label(node[field], here + "." + field)
            if "matrix" in node:
                validate_matrix(node["matrix"], here + ".matrix")
            facts = node.get("facts", [])
            require(isinstance(facts, list), f"{here}.facts 应为数组")
            for pair in facts:
                require(isinstance(pair, list) and len(pair) == 2, f"{here} 详情需成对")
                for field in pair:
                    label(field, here + ".facts")
            instances = active(node, view_modes, here)
            for mode in instances:
                if "compare" in node:
                    comparison = (mode, node["compare"])
                    require(comparison not in comparisons, f"{here} 在 {mode} 有重复的对照位置")
                    comparisons.add(comparison)
                slot = (mode, *node["at"])
                require(slot not in occupied, f"{here} 在 {mode} 与另一节点重叠")
                occupied.add(slot)
                visible[mode][view_id].add(key)
                if "jump" in node:
                    target = label(node["jump"], here + ".jump").split("/")
                    require(len(target) == 2, f"{here} 跳转格式应为 view/node")
                    links.append((mode, here, *target))
        for mode in view_modes:
            require(visible[mode][view_id], f"{view_id} 在 {mode} 没有可见节点")
        for index, edge in enumerate(edges):
            here = f"{view_id}.edges[{index}]"
            require(isinstance(edge, dict), f"{here} 应为对象")
            a = label(edge.get("from"), here + ".from")
            b = label(edge.get("to"), here + ".to")
            require(a in nodes and b in nodes and a != b, f"{here} 端点无效，请将自循环展开为两次访问")
            require(edge.get("kind", "flow") in ("flow", "skip", "condition", "state"), f"{here} 连线类型无效")
            via = edge.get("via", [])
            require(isinstance(via, list), f"{here}.via 应为折点数组")
            for coords in via:
                point(coords, here + ".via")
            path = [nodes[a]["at"], *via, nodes[b]["at"]]
            require(all(x != y for x, y in zip(path, path[1:])), f"{here} 有相邻重复折点")
            common = {m for m in view_modes if {a, b} <= visible[m][view_id]}
            require(common, f"{here} 两端没有共同模式")
            if "modes" in edge:
                active(edge, common, here)
    for mode in modes:
        require(visible[mode], f"{mode} 没有可见视图")
    for mode, here, view, key in links:
        require(key in visible[mode].get(view, set()), f"{here} 在 {mode} 无法跳转到 {view}/{key}")


def validate_atlas(atlas, modes):
    require(isinstance(atlas, dict), "atlas 应为对象")
    renderer = label(atlas.get("renderer"), "atlas.renderer")
    require(re.fullmatch(r"[a-z0-9-]+", renderer), "绘图模块名无效")
    presets = {"transformer": {"ar", "full"}, "segmentation": {"train", "infer"},
               "messages": {"two", "one"}}
    if renderer in presets:
        require(set(modes) == presets[renderer], f"{renderer} 的模式与图解数据不符")
    def matrix(value, rows, cols, at):
        require(isinstance(value, list) and len(value) == rows and
                all(isinstance(row, list) and len(row) == cols and
                    all(type(v) in (int, float) and math.isfinite(v) for v in row) for row in value),
                f"{at} 应为 {rows} × {cols} 的有限数值矩阵")
    if renderer == "segmentation":
        matrix(atlas.get("image"), 5, 5, "image")
        matrix(atlas.get("kernel"), 3, 3, "kernel")
        require(type(atlas.get("bias")) in (int, float), "缺少示例卷积偏置")
    if renderer == "messages":
        matrix([atlas.get("values")], 1, 3, "values")
        matrix([[atlas.get("self"), atlas.get("neighbor")]], 1, 2, "消息权重")
        require(atlas.get("edges") == [[0,1],[1,0],[1,2],[2,1]], "三节点示例与有向边表不一致")
    if renderer != "transformer":
        return
    matrix(atlas.get("input"), 4, 4, "input")
    blocks = atlas.get("blocks")
    require(isinstance(blocks, list) and len(blocks) == 6, "Transformer 算例需要 6 层")
    for index, block in enumerate(blocks, 1):
        require(isinstance(block, dict) and block.get("radius") in (1, 3), f"L{index} 窗口无效")
        for key, rows, cols in (("q",4,4),("k",4,4),("v",4,4),("o",4,4),
                                ("aq",4,2),("bq",2,4),("av",4,2),("bv",2,4),
                                ("gate",4,8),("up",4,8),("down",8,4)):
            matrix(block.get(key), rows, cols, f"L{index}.{key}")


def figure_file(renderer):
    return TEMPLATE.parent / "figures" / (renderer + ".js")


def split_guide(html):
    """生成和提取共用同一个 JSON 区域，直开模板时其中已有可操作的示例。"""
    require(html.count(MARKER) == 1, "页面需包含唯一的图解数据区")
    prefix, _, rest = html.partition(MARKER)
    payload, closing, suffix = rest.partition("</script>")
    require(closing, "内嵌数据不完整")
    return prefix + MARKER, payload, closing + suffix


def read_document(path, from_html):
    raw = path.read_text(encoding="utf-8")
    if from_html:
        _, raw, _ = split_guide(raw)
        require(raw.strip(), "图解数据区为空，请用 build 从源数据重新生成页面")
    doc = json.loads(raw)
    validate(doc)
    json.dumps(doc, allow_nan=False)
    return doc


def bind_sources(doc, root):
    root = root.resolve(strict=True)
    require(root.is_dir(), "来源根目录无效")
    files = {}
    for source in doc["sources"]:
        if "file" not in source:
            continue
        file = (root / source["file"]).resolve(strict=True)
        require(root in file.parents and file.is_file(), f"来源超出项目目录或不是文件 {source['file']}")
        if file not in files:
            raw = file.read_bytes()
            files[file] = (sha256(raw).hexdigest(), raw.decode("utf-8").splitlines())
        digest, lines = files[file]
        first, last = source["lines"]
        require(last <= len(lines), f"{source['file']} 只有 {len(lines)} 行")
        excerpt = lines[first-1:last]
        require(source.get("sha256", digest) == digest, f"{source['file']} 已变更，请重新核对版本和行号")
        require(source.get("excerpt", excerpt) == excerpt, f"{source['file']} 内容与内嵌片段不一致")
        source.update(sha256=digest, excerpt=excerpt)


def render(doc):
    prefix, _, suffix = split_guide(TEMPLATE.read_text(encoding="utf-8"))
    require(suffix.count(ARTWORK) == 1, "模板缺少唯一的绘图模块插入点")
    before, _, rest = suffix.partition(ARTWORK)
    _, close, after = rest.partition("</script>")
    require(close, "绘图模块标签不完整")
    artwork = ""
    if "atlas" in doc:
        module = figure_file(doc["atlas"]["renderer"])
        require(module.is_file(), f"缺少本地绘图模块 {module.name}")
        artwork = module.read_text(encoding="utf-8")
        require("function makeBook(" in artwork, f"{module.name} 缺少 makeBook 入口")
        require("</script" not in artwork.lower(), "绘图模块包含脚本结束标签")
    suffix = before + ARTWORK + artwork + close + after
    data = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return prefix + data + suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "build", "extract"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--source-root", type=Path, help="核对来源文件，构建时内嵌明确指定的代码行和 SHA-256")
    args = parser.parse_args()
    if bool(args.output) != (args.action != "check"):
        parser.error("build 和 extract 需要输出路径，check 只接收输入路径")
    try:
        if args.output and args.output.resolve() in {args.source.resolve(), TEMPLATE.resolve()}:
            parser.error("请将输出写到输入及模板以外的路径")
        check_html = args.action == "check" and args.source.suffix.lower() in {".html", ".htm"}
        doc = read_document(args.source, args.action == "extract" or check_html)
        if args.source_root:
            bind_sources(doc, args.source_root)
        count = sum(len(view["nodes"]) for view in doc["views"])
        if args.output:
            result = render(doc) if args.action == "build" else json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as temp:
                temp.write(result)
            os.replace(temp.name, args.output)
            print(args.output)
        artwork = f" · 绘图模块 {doc['atlas']['renderer']}" if "atlas" in doc else ""
        print(f"校验通过 · {len(doc['modes'])} 种模式{artwork} · 索引 {len(doc['views'])} 视图 / {count} 节点")
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
