"""
文档切分节点模块 (node_document_split)。

负责从图状态或本地 Markdown 文件中读取并校验待切分文本，
统一换行符格式后，按语义结构与长度规则将文档切分为可追溯的切片（chunk）。
"""

from pathlib import Path
from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState
from utils.task_utils import node_task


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


@node_task("node_document_split")
@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)

    功能:
        1. 校验并获取待切分的 Markdown 文本、路径及文档标题。
        2. 按标题、代码块等结构进行语义切分，并结合长度与重叠窗口做精细化切分。
        3. 为切片补充可追溯元数据，持久化结果并更新图状态。

    :param state: 导入流程图状态字典
    :return: 更新后的图状态字典
    """
    # 1. 获取数据并进行校验
    md_content, md_path, file_title = validate_get_data(state)
    # 2. 按照标题、代码块等进行切分——保语义
    # 3. 精细化切分（第一步：切分并保留重叠长度 chunk_overlap -- 边界处理；第二步：合并过短片段）
    # 4. 补充元数据信息（来源文件、标题层级等）--> 保证可追溯
    # 5. 将切分好的 chunk 持久化到磁盘
    # 6. 更新图状态
    return state
