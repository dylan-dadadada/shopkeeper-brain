"""
文档导入处理主流程图模块 (main_graph)。

基于 LangGraph 构建文档导入状态图，串联入口校验、PDF 转 Markdown、
Markdown 图片处理、文档切分、商品名称识别、BGE 向量化及 Milvus 入库等节点。
"""

from langgraph.constants import START, END
from langgraph.graph import StateGraph
from common.logging.logger import logger
from processor.import_processor.nodes.node_bge_embedding import node_bge_embedding
from processor.import_processor.nodes.node_document_split import node_document_split
from processor.import_processor.nodes.node_entry import node_entry
from processor.import_processor.nodes.node_import_milvus import node_import_milvus
from processor.import_processor.nodes.node_item_name_recognition import node_item_name_recognition
from processor.import_processor.nodes.node_md_img import node_md_img
from processor.import_processor.nodes.node_pdf_to_md import node_pdf_to_md
from processor.import_processor.state import ImportGraphState, create_default_state

# ------------------------ 1. 创建状态图并注册节点 ------------------------
builder = StateGraph(ImportGraphState)
builder.add_node("node_entry", node_entry)
builder.add_node("node_pdf_to_md", node_pdf_to_md)
builder.add_node("node_md_img", node_md_img)
builder.add_node("node_document_split", node_document_split)
builder.add_node("node_item_name_recognition", node_item_name_recognition)
builder.add_node("node_bge_embedding", node_bge_embedding)
builder.add_node("node_import_milvus", node_import_milvus)

# 设置图入口：START -> 入口校验节点
builder.add_edge(START, "node_entry")


# ------------------------ 2. 定义条件路由与节点边关系 ------------------------
def after_node_entry(stage: ImportGraphState) -> str:
    """
    入口节点后的条件路由函数。

    根据 `node_entry` 设置的流程控制标记决定下一步流向：
        - PDF 文件 -> `node_pdf_to_md`
        - Markdown 文件 -> `node_md_img`
        - 其他异常/未命中情况 -> `END`

    :param stage: 当前导入流程图状态字典
    :return: 下一个目标节点名称或结束标记 END
    """
    if stage.get("is_pdf_read_enabled"):
        # 如果是pdf文件，跳转到pdf转md节点
        return "node_pdf_to_md"
    elif stage.get("is_md_read_enabled"):
        # 如果是md文件,跳转到md图片处理节点
        return "node_md_img"
    else:
        # 其他类型文件直接结束流程
        return END


# 绑定入口节点的条件分支映射
builder.add_conditional_edges(
    "node_entry",
    after_node_entry,
    path_map={
        "node_pdf_to_md": "node_pdf_to_md",
        "node_md_img": "node_md_img",
        END: END,
    },
)

# 串联后续主干处理流程
builder.add_edge("node_pdf_to_md", "node_md_img")
builder.add_edge("node_md_img", "node_document_split")
builder.add_edge("node_document_split", "node_item_name_recognition")
builder.add_edge("node_item_name_recognition", "node_bge_embedding")
builder.add_edge("node_bge_embedding", "node_import_milvus")
builder.add_edge("node_import_milvus", END)

# ------------------------ 3. 编译生成可执行图实例 ------------------------
graph = builder.compile()

if __name__ == '__main__':
    logger.info("===== 开始测试 =====")

    initial_state = create_default_state(local_file_path="万用表RS-12的使用.pdf")
    final_state = None

    graph.invoke(initial_state)

    logger.info("图结构:")
    # uv add grandalf
    graph.get_graph().print_ascii()

    logger.info("===== 测试结束 =====")