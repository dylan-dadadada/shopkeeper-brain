"""
文档切分节点模块 (node_document_split)。

负责从图状态或本地 Markdown 文件中读取并校验待切分文本，
统一换行符格式后，按语义结构与长度规则将文档切分为可追溯的切片（chunk）。
"""
import json
import re
from pathlib import Path
from typing import Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.task_utils import node_task

# 文本切块最大长度：单个文本块最多包含 1000 字符（防止过长导致向量失真）
CHUNK_MAX_SIZE = 1000
# 文本切块基准长度：单个文本块理想大小为 600 字符（兼顾语义完整性 + 检索精度）
CHUNK_SIZE = 600
# 文本块重叠长度：相邻块之间重叠 50 字符，保证语义不被切断、上下文连贯
CHUNK_OVERLAP = 50
# 最小碎片阈值：低于这个长度判定为短碎片，需要尝试合并
CHUNK_MIN = 400


@step_log("validate_get_data")
def validate_get_data(state: ImportGraphState) -> tuple[str, str, str]:
    """
    校验并获取文档切分所需的输入数据。

    优先从图状态中读取 `md_content`；若为空则回退读取 `md_path` 指向的本地文件，
    同时补全缺失的 `file_title` 并将文本换行符统一为 LF (`\n`)。

    :param state: 导入流程图状态字典
    :return: 三元组 `(md_content, md_path, file_title)`
    :raises FileNotFoundError: 状态中无文本内容且 `md_path` 指向的文件不存在时抛出
    """
    # ------------------------ 1. 获取并校验 Markdown 文本内容 ------------------------
    md_content = state.get("md_content")
    md_path = state.get("md_path")
    md_path_obj = Path(md_path) if md_path else None

    if not md_content:
        # 若从状态中获取不到md内容,尝试从md_path读md内容
        if not md_path_obj or not md_path_obj.is_file():
            logger.error("要切分的md文件不存在!")
            raise FileNotFoundError(f"{md_path_obj}文档不存在！")

        md_content = md_path_obj.read_text(encoding="utf-8")
        state["md_content"] = md_content

    # ------------------------ 2. 提取或补全文档标题（用于切片溯源） ------------------------
    file_title = state.get("file_title")
    if not file_title:
        file_title = md_path_obj.stem
        logger.warning(f"file_title为空,将其填充为：{file_title}")
        state["file_title"] = file_title

    # ------------------------ 3. 统一换行符格式 ------------------------
    # • \r\n（CRLF，回车 + 换行）：Windows系统的标准换行符。
    # • \r（CR，仅回车）：早期老版本MacOS（MacOS9及更早） 的换行符，或者某些老旧文本工具 / 网络协议导出的文本。
    # • \n（LF，仅换行）：Linux / 现代macOS / Unix的标准换行符。
    # 后续我们在处理md内容的时候，是按照换行符进行分隔，一行一行处理的，所以在这提前将不同系统的换行符进行一个统一
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
    return md_content, md_path, file_title


@step_log("split_document_by_title")
def split_document_by_title(md_content, file_title) -> list[dict[str, Any]]:
    """
    按 Markdown 多级标题与代码块结构对文档进行语义切分。

    逐行扫描 Markdown 文本，识别围栏代码块（``` / ~~~）以避免将代码中的 `#` 注释误判为标题；
    维护标题层级栈（title_stack）以生成拼接后的完整层级标题路径（如 `一级_二级`），
    并将首个标题前出现的"孤儿文本"合并到首个有效正文切片中（若全文无标题则独立成块）。

    :param md_content: 统一换行符后的 Markdown 全文内容
    :param file_title: 文档标题（用于切片溯源及无标题文档的兜底标题）
    :return: 按标题切分后的切片字典列表，每个字典包含 `file_title`、`title`、`content`  [{"file_title":"","title":"","content":""},{},{}]
    """
    # 定义一个列表用于接收返回的数据
    chunks: list[dict[str, Any]] = []
    # 当前激活的标题
    current_title: str | None = None
    # 判断是不是代码块的标记位
    is_code: bool = False
    # 存储孤儿数据的缓冲区
    orphan_lines: list[str] = []
    # 存储正文数据的缓冲区
    current_content_lines: list[str] = []
    # 用于匹配标题的正则表达式
    title_rep = re.compile(r"^#{1,6}\s.+")
    # 存储标题的标题栈
    title_stack: list[str] = []

    document_list = md_content.splitlines()

    for line in document_list:
        line = line.strip()
        if not line:
            # 如果为空行,直接跳过
            continue

        # 判断是代码块开头标记
        if line.startswith("```") or line.startswith("~~~"):
            is_code = not is_code
            # 如果还没遇到标题,那么则是孤儿文本
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)
            continue

        # 判断是否接下来要处理代码块正文,如果is_code标记已为True,这说明接下来是代码块正文
        if is_code:
            # 如果还没遇到标题,那么则是孤儿文本
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)
            continue

        # 判断当前行是不是标题行
        # match方法是只检查开头是否匹配
        if title_rep.match(line):
            # 如果两个标题之间没有任何正文,则不应该被切
            if current_title and len(current_content_lines) > 0:
                # 如果有孤儿数据,则把孤儿数据放在第一个正文开头
                if len(orphan_lines) > 0:
                    current_content_lines = orphan_lines + current_content_lines
                    # 清空孤儿文本缓冲区
                    orphan_lines = []
                full_content = current_title + "\n" + "\n".join(current_content_lines)
                chunks.append({
                    "file_title": file_title,
                    "title": current_title,
                    "content": full_content,
                })
                # 清空正文缓冲区内容
                current_content_lines = []

            # 标题级别(#号的个数)= 当前行总长度 - 截掉#号后的长度
            title_level = len(line) - len(line.lstrip("#"))

            # 存在标题跳级以及缩级的情况:
            # 跳级eg: 标题一 标题二 标题四,需要将标题栈填充为 标题一 标题二 标题三 标题四
            while len(title_stack) < title_level:
                title_stack.append(None)

            # 缩级eg:标题一 标题六  --> 标题一 标题六  标题二
            title_stack = title_stack[:title_level]

            # 将标题放在标题栈的第[title_level-1]的位置
            title_stack[title_level - 1] = line.lstrip("#").strip()
            # 以下划线拼接激活的标题
            current_title = "_".join([title for title in title_stack if title])

        else:
            # 正文处理逻辑
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)

    # 最后标题的结算处理:由于for循环至最后一行后,没有遇到下一个标题,因此无法在循环中结算,需要手动结算最后一次
    if current_title and (len(orphan_lines) > 0 or len(current_content_lines) > 0):
        if len(orphan_lines) > 0:
            current_content_lines = orphan_lines + current_content_lines
            orphan_lines = []
        full_content = current_title + "\n" + "\n".join(current_content_lines)
        chunks.append({
            "file_title": file_title,
            "title": current_title,
            "content": full_content,
        })
        current_content_lines = []
    elif not current_title and len(orphan_lines) > 0:
        chunks.append({
            "file_title": file_title,
            "title": file_title,
            "content": "\n".join(orphan_lines),
        })
    logger.info(f"已经根据标题进行多级切块，现有的块: {len(chunks)}")
    return chunks


@step_log("_split_chunk_content")
def _split_chunk_content(chunk) -> list[dict[str, Any]]:
    """
    对超长切片的正文内容进行递归字符切分。

    保留原切片的 `title` 作为前缀和 `parent_title` 溯源字段，使用 `RecursiveCharacterTextSplitter`
    按优先级分隔符将正文拆分为不超过 `CHUNK_SIZE` 且带 `CHUNK_OVERLAP` 重叠窗口的子切片，
    并按顺序生成 `title_index` 和 `part` 编号。

    :param chunk: 长度超过 `CHUNK_SIZE` 的单个切片字典 {"file_title":"","title":"","content":""}
    :return: 切分后的子切片字典列表    [{"file_title":"","title":"","content":"","parent_title":"","part":1},{}]
    """
    sub_chunks: list[dict[str, Any]] = []

    # 提取原切片内容与标题前缀，仅对标题之后的正文部分进行长度切分
    content = chunk.get("content")
    prefix = chunk.get("title")
    deal_content = content[len(prefix):]

    # 扣除标题前缀长度作为实际正文切分上限，按中文标点与换行优先级递归切分
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE - len(prefix),
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "]
    )
    for index, text in enumerate(splitter.split_text(deal_content), start=1):
        sub_chunks.append({
            "file_title": chunk.get("file_title"),
            "parent_title": chunk.get("title"),
            "title": f"{chunk.get("title")}_{index}",
            "part": index,
            "content": prefix + "\n" + text,
        })
    return sub_chunks


def _merge_chunk_content(refined_chunks) -> list[dict[str, Any]]:
    """
    合并同属一个父标题下的过短碎片切片。

    遍历精切后的切片列表：若当前基准切片 `base_chunk` 长度不超过 `CHUNK_MIN`，
    且与下一个切片 `next_chunk` 拥有相同的 `parent_title`、合并后总长度未超过 `CHUNK_MAX_SIZE`，
    则剔除 `next_chunk` 的重复父标题前缀后将其正文拼接到 `base_chunk` 中。

    :param refined_chunks: 经过超长切分处理后的切片列表 [{"file_title":"","title":"","content":""},{"file_title":"","title":"","content":"","parent_title":"","part":1},{}]
    :return: 合并短碎片后的切片字典列表  [{"file_title":"","title":"","content":""},{"file_title":"","title":"","content":"","parent_title":"","part":1},{}]
    """
    # 定义一个列表用于接收返回的数据
    merged_chunks: list[dict[str, Any]] = []

    base_chunk: dict[str, Any] = None

    for next_chunk in refined_chunks:
        if base_chunk is None:
            base_chunk = next_chunk
            continue

        is_too_small = len(base_chunk.get("content")) <= CHUNK_MIN
        # 如果低于最小碎片阈值,则判断是否能够进行合并
        if is_too_small:
            is_same_parent_title = base_chunk.get("parent_title") and (
                    base_chunk.get("parent_title") == next_chunk.get("parent_title"))
            # 判断base_chunk与next_chunk是否有同一个父标题,有则继续进一步判断
            if is_same_parent_title:
                base_content = base_chunk.get("content")
                # 每一个小chunk切分后都带有子标题,但在合并后需要剔除无意义的子标题,因此统计时也要剔除后统计判断
                next_chunk_clear = next_chunk.get("content")[len(next_chunk.get("parent_title")) + 1:]
                # 判断合并后的长度是否超过CHUNK_MAX_SIZE,未超过则合并
                if (len(base_content) + len(next_chunk_clear)) < CHUNK_MAX_SIZE:
                    base_chunk["content"] = base_content + "\n" + next_chunk_clear
                else:
                    # 如果超过CHUNK_MAX_SIZE,则不合并
                    merged_chunks.append(base_chunk)
                    base_chunk = next_chunk

            else:
                # 如果不是同一个父标题,则无法合并
                merged_chunks.append(base_chunk)
                base_chunk = next_chunk

        else:
            # 如果不低于最小碎片阈值,直接原样放入
            merged_chunks.append(base_chunk)
            base_chunk = next_chunk

    if base_chunk:
        merged_chunks.append(base_chunk)
    logger.info(f"完成小于400的chunk的合并,合并后的数量:{len(merged_chunks)}")

    return merged_chunks


@step_log("refine_split_and_merge_chunks")
def refine_split_and_merge_chunks(chunks) -> list[dict[str, Any]]:
    """
    对按标题切分后的切片执行"先切长、后并短"的二次精化处理。

    1. 将内容长度超过 `CHUNK_SIZE` 的切片交给 `_split_chunk_content` 拆分为带重叠窗口的子切片；
    2. 调用 `_merge_chunk_content` 将同一父标题下过短（<= `CHUNK_MIN`）的碎片合并。

    :param chunks: 按标题初步切分得到的切片列表  [{"file_title":"","title":"","content":""},{},{}]
    :return: 长度分布更均匀的精化切片列表  [{"file_title":"","title":"","content":""},{"file_title":"","title":"","content":"","parent_title":"","part":1},{}]
    """
    # 定义一个列表用于接收返回的数据
    refined_chunks: list[dict[str, Any]] = []
    for chunk in chunks:
        # 如果每个chunk的内容长度大于最大CHUNK_SIZE,则需精细切分
        if len(chunk.get("content")) > CHUNK_SIZE:
            refined_chunks.extend(_split_chunk_content(chunk))
        else:
            refined_chunks.append(chunk)
    logger.info(f"chunks经过超长以后向短切割处理! 切割后的数量:{len(refined_chunks)}")

    # 合并逻辑
    refined_chunks = _merge_chunk_content(refined_chunks)
    return refined_chunks


@step_log("padding_chunks_metadata")
def padding_chunks_metadata(chunks):
    """
    为所有切片补全缺失的元数据字段，确保下游溯源字段结构统一。

    对于未经过二次切分（长度未超 `CHUNK_SIZE`）的切片，原地补充 `parent_title`（取自身 `title`）
    和 `part`（默认为 `1`）。

    :param chunks: 精化后的切片列表（原地修改）
    """
    for chunk in chunks:
        # 未经过超长拆分的切片缺少 parent_title，以自身 title 补齐
        if "parent_title" not in chunk:
            chunk["parent_title"] = chunk.get("title")

        # 默认分段序号为 1
        if "part" not in chunk:
            chunk["part"] = 1
    logger.info(f"完成chunks的元素补充,所有属性都完整!")


@step_log("backup_chunks_json")
def backup_chunks_json(chunks, md_path):
    """
    将最终切分结果序列化为 JSON 文件并持久化到 Markdown 同级目录。

    :param chunks: 补全元数据后的切片列表
    :param md_path: 原 Markdown 文件路径，用于推导同目录同名 `.json` 备份路径
    """
    md_path_obj = Path(md_path)
    # 在原 md 文件同级目录下生成同名 .json 文件
    split_chunks_path_obj = md_path_obj.with_name(f"{md_path_obj.stem}.json")
    split_chunks_path_obj.write_text(json.dumps(chunks, indent=4, ensure_ascii=False), encoding="utf-8")
    logger.info(f"完成chunks数据的备份,备份位置:{str(split_chunks_path_obj)}")


@node_task("node_document_split")
@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)

    功能:
        1. 校验并获取待切分的 Markdown 文本、路径及文档标题。
        2. 按标题、代码块等结构进行语义切分，并结合长度与重叠窗口做精化切分。
        3. 为切片补充可追溯元数据，持久化结果并更新图状态。

    :param state: 导入流程图状态字典
    :return: 更新后的图状态字典
    """
    # 1. 获取数据并进行校验
    md_content, md_path, file_title = validate_get_data(state)
    # 2. 按照标题、代码块等进行切分——保语义
    chunks: list[dict[str, Any]] = split_document_by_title(md_content, file_title)
    # 3. 精细化切分（第一步：切分并保留重叠长度 chunk_overlap -- 边界处理；第二步：合并过短片段）
    chunks: list[dict[str, Any]] = refine_split_and_merge_chunks(chunks)
    # 4. 补充元数据信息（来源文件、标题层级等）--> 保证可追溯
    padding_chunks_metadata(chunks)
    # 5. 将切分好的 chunk 持久化到磁盘
    backup_chunks_json(chunks, md_path)
    # 6. 更新图状态
    state["chunks"] = chunks
    return state


if __name__ == '__main__':
    test_md_path = r"E:\JetBrainWorkStation\PycharmWorkStation\shopkeeper-brain\output\hak180产品安全手册\hak180产品安全手册_replaced.md"

    test_state = {
        "md_path": test_md_path,
        "task_id": "test_task_123456"
    }
    result_state = node_document_split(test_state)
