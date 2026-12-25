"""
导入流程入口节点模块 (node_entry)。

负责对传入的本地文件路径进行合法性校验，根据文件扩展名（.pdf / .md）
设置后续图路由标记与对应路径字段，并提取文件标题写入图状态。
"""

from pathlib import Path

from common.logging.logger import logger, node_log
from processor.import_processor.state import ImportGraphState, create_default_state
from utils.task_utils import node_task


@node_task("node_entry")
@node_log("node_entry")
def node_entry(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 流程入口校验与路由标记 (node_entry)

    功能:
        1. 校验输入文件路径 `local_file_path` 是否存在且为有效文件。
        2. 根据文件后缀（`.pdf` / `.md`）设置分支标记及对应路径字段。
        3. 提取无后缀文件名写入 `file_title`。

    :param state: 导入流程图状态字典
    :return: 更新后的图状态字典
    :raises RuntimeError: 文件路径为空、文件不存在或文件类型不支持时抛出
    """
    # ------------------------ 1. 获取并校验输入文件路径 ------------------------
    local_file_path: str | None = state.get("local_file_path")
    if not local_file_path:
        logger.error("在状态中没有找到文件路径，流程结束")
        raise RuntimeError("在状态中没有找到文件路径，流程结束")

    local_file_path_obj: Path = Path(local_file_path)
    if not local_file_path_obj.is_file():
        logger.error(f"文件或路径不存在: {local_file_path_obj}")
        raise RuntimeError(f"文件或路径不存在: {local_file_path_obj}")

    # ------------------------ 2. 根据文件后缀设置路由标记 ------------------------
    file_suffix: str = local_file_path_obj.suffix.lower()
    if file_suffix == ".pdf":
        state["is_pdf_read_enabled"] = True
        state["pdf_path"] = str(local_file_path_obj)
    elif file_suffix == ".md":
        state["is_md_read_enabled"] = True
        state["md_path"] = str(local_file_path_obj)
    else:
        logger.error(f"暂不支持md或pdf以外的文件类型: {file_suffix}")
        raise RuntimeError(f"暂不支持md或pdf以外的文件类型: {file_suffix}")

    # ------------------------ 3. 提取文件标题并更新状态 ------------------------
    state["file_title"] = local_file_path_obj.stem
    return state

if __name__ == '__main__':
    # 模拟简单的路由逻辑，防止报错 (仅 node_entry 需要)
    # 单元测试：覆盖不支持类型、MD、PDF三种场景
    logger.info("===== 开始node_entry节点单元测试 =====")

    # 测试1: 不支持的TXT文件
    # test_state1 = create_default_state(
    #     task_id="test_task_001",
    #     local_file_path="联想海豚用户手册.txt"
    # )
    # final_state = node_entry(test_state1)

    # 测试2: MD文件
    # test_state2 = create_default_state(
    #     task_id="test_task_002",
    #     local_file_path="小米用户手册.md"
    # )
    # final_state = node_entry(test_state2)

    # 测试3: PDF文件
    test_state3 = create_default_state(
        task_id="test_task_003",
        local_file_path="万用表的使用.pdf"
    )
    final_state = node_entry(test_state3)

    logger.info("===== 结束node_entry节点单元测试 =====")
    logger.success(final_state)
