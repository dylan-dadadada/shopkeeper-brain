"""
PDF 转 Markdown 节点模块 (node_pdf_to_md)。

负责在解析前校验 PDF 输入路径并初始化本地输出目录，通过 MinerU 接口
上传 PDF 并轮询解析结果，最后下载结果压缩包并解压定位 Markdown 文件。
"""

import shutil
import time
from pathlib import Path

import requests

from common.config.mineru_config import mineru_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState, create_default_state
from utils.path_util import PROJECT_ROOT
from utils.task_utils import node_task


@step_log("upload_and_poll")
def upload_and_poll(pdf_path_obj: Path) -> str:
    """
    向 MinerU 申请上传地址，上传 PDF 文件并轮询解析结果。

    :param pdf_path_obj: 待解析的本地 PDF 文件 Path 对象
    :return: MinerU 解析完成后的结果压缩包下载链接 (full_zip_url)
    :raises ValueError: MinerU 配置缺失时抛出
    :raises TimeoutError: 轮询解析结果超时时抛出
    :raises RuntimeError: 申请上传地址、文件上传或解析失败时抛出
    """
    # ------------------------ 1. 读取并校验 MinerU 配置 ------------------------
    # 根据 https://mineru.net/apiManage/docs 中的示例进行改写处理
    api_key: str | None = mineru_config.api_key
    base_url: str | None = mineru_config.base_url
    if not api_key or not base_url:
        logger.error("minerU配置错误,请检查minerU配置!")
        raise ValueError("minerU配置错误,请检查minerU配置!")

    load_url: str = f"{base_url}/file-urls/batch"
    header: dict[str, str] = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    data: dict[str, object] = {
        "files": [
            {"name": pdf_path_obj.name, "data_id": pdf_path_obj.stem}
        ],
        "model_version": "vlm"
    }

    # ------------------------ 2. 申请文件上传地址 ------------------------
    response = requests.post(load_url, headers=header, json=data, timeout=30)

    if response.status_code != 200:
        logger.error(f"申请上传地址失败,返回状态码为:{response.status_code},请检查minerU配置!")
        raise RuntimeError(f"申请上传地址失败,返回状态码为:{response.status_code},请检查minerU配置!")

    upload_response_result: dict = response.json()

    #  MinerU申请上传地址结果返回示例：
    # {
    #   "code": 0,
    #   "data": {
    #     "batch_id": "2bb2f0ec-a336-4a0a-b61a-241afaf9cc87",
    #     "file_urls": ["https://***"]
    #   },
    #   "msg": "ok",
    #   "trace_id": "c876cd60b202f2396de1f9e39a1b0172"
    # }

    logger.debug(f"申请上传地址响应: {upload_response_result}")

    upload_response_result_code = upload_response_result.get("code")
    upload_response_result_msg = upload_response_result.get("msg")

    # 接口状态码，成功：0；接口处理信息，成功："ok"
    if upload_response_result_code != 0 or upload_response_result_msg != "ok":
        logger.error(
            f"申请地址网络状态成功!但是业务失败!错误码:{upload_response_result_code},"
            f"失败信息:{upload_response_result_msg}")
        raise RuntimeError(
            f"申请地址网络状态成功!但是业务失败!错误码:{upload_response_result_code},"
            f"失败信息:{upload_response_result_msg}")

    upload_data: dict = upload_response_result.get("data") or {}
    batch_id: str | None = upload_data.get("batch_id")
    file_urls_list: list[str] | None = upload_data.get("file_urls")

    if not batch_id:
        logger.error("MinerU未生成批量操作标识！")
        raise RuntimeError("MinerU未生成批量操作标识！")

    if not file_urls_list:
        logger.error("MinerU:未申请到上传地址！")
        raise RuntimeError("MinerU:未申请到上传地址！")

    logger.info(f">>>申请地址成功{file_urls_list}>>>")

    # ------------------------ 3. 上传 PDF 文件到预签名地址 ------------------------
    for url in file_urls_list:
        pdf_read_bytes: bytes = pdf_path_obj.read_bytes()
        res_upload = requests.put(url, pdf_read_bytes, timeout=120)
        if res_upload.status_code != 200:
            logger.error(f"上传文件失败,返回状态码为:{res_upload.status_code},请检查MinerU配置!")
            raise RuntimeError(f"上传文件失败,返回状态码为:{res_upload.status_code},请检查MinerU配置!")
        logger.info(f">>>向{url}上传{pdf_path_obj}成功>>>")

    # ------------------------ 4. 轮询获取 MinerU 解析结果 ------------------------
    # 终止条件：1、拿到了解析结果 2、报错了 3、超时
    time_out: int = 600       # 超时时间（秒）
    interval_time: int = 3    # 轮询间隔（秒）
    start_time: float = time.time()

    while True:
        if time.time() - start_time > time_out:
            logger.error("轮询超时,请检查MinerU配置!")
            raise TimeoutError("轮询超时,请检查MinerU配置!")

        poll_url: str = f"{base_url}/extract-results/batch/{batch_id}"
        # TODO 为何这里需要捕获异常？可能发生什么异常？跟下面判断状态码的区别是？
        try:
            poll_res = requests.get(poll_url, headers=header, timeout=30)
        except Exception as e:
            logger.warning(f"请求出现异常({e})!可以稍后重试!!")
            time.sleep(interval_time)
            continue

        if poll_res.status_code != 200:
            if 500 <= poll_res.status_code < 600:
                logger.warning(f"可恢复的网络异常,状态码为:{poll_res.status_code}")
                time.sleep(interval_time)
                continue
            else:
                logger.error(f"不可恢复的网络状态异常,状态码为:{poll_res.status_code}")
                raise RuntimeError(f"不可恢复的网络状态异常,状态码为:{poll_res.status_code}")

        poll_res_result: dict = poll_res.json()
        poll_res_code = poll_res_result.get("code")
        poll_res_msg = poll_res_result.get("msg")
        if poll_res_code != 0 or poll_res_msg != "ok":
            logger.error(f"轮询业务异常,错误码:{poll_res_code},失败信息:{poll_res_msg}")
            raise RuntimeError(f"轮询业务异常,错误码:{poll_res_code},失败信息:{poll_res_msg}")

        poll_res_data: dict = poll_res_result.get("data") or {}
        extract_results: list[dict] | None = (
            poll_res_data.get("extract_result") or poll_res_result.get("extract_result")
        )
        if not extract_results:
            logger.error(f"轮询结果中未找到 extract_result: {poll_res_result}")
            raise RuntimeError("轮询结果中未找到有效的解析结果！")

        extract_result_dict: dict = extract_results[0]
        poll_state: str | None = extract_result_dict.get("state")
        # MinerU官网 state 枚举类型说明:
        #   done: 完成
        #   waiting-file: 等待文件上传排队提交解析任务中
        #   pending: 排队中
        #   running: 正在解析
        #   failed: 解析失败
        #   converting: 格式转换中

        if poll_state == "failed":
            logger.error(f"解析失败,失败信息:{extract_result_dict.get('err_msg')}")
            raise RuntimeError(f"解析失败,失败信息:{extract_result_dict.get('err_msg')}")
        elif poll_state == "done":
            zip_url: str | None = extract_result_dict.get("full_zip_url")
            if not zip_url:
                logger.error("已经完成了解析,但是zip地址为空!!")
                raise RuntimeError("已经完成了解析,但是zip地址为空!!")
            logger.info(f">>>获取MinerU服务器的解析结果：{zip_url}>>>")
            return zip_url
        else:
            logger.warning(f"解析正在进行中,状态:{poll_state}!")
            time.sleep(interval_time)
            continue


@step_log("download_and_extract")
def download_and_extract(zip_url: str, local_dir_obj: Path, pdf_path_obj: Path) -> str:
    """
    从 MinerU 下载解析结果压缩包，解压并定位最终的 Markdown 文件路径。

    :param zip_url: MinerU 返回的结果压缩包下载链接
    :param local_dir_obj: 本地输出目录 Path 对象
    :param pdf_path_obj: 原始 PDF 文件 Path 对象（用于命名输出目录及 Markdown 文件）
    :return: 解压（并按需重命名）后的 Markdown 文件绝对/字符串路径
    :raises RuntimeError: 下载失败或压缩包中未找到 .md 文件时抛出
    """
    # ------------------------ 1. 下载解析结果压缩包 ------------------------
    response = requests.get(zip_url, timeout=60)
    if response.status_code != 200:
        logger.error(f"从{zip_url}下载文件失败!")
        raise RuntimeError(f"从{zip_url}下载文件失败!")

    zip_path_obj: Path = local_dir_obj / f"{pdf_path_obj.stem}_result.zip"
    zip_path_obj.write_bytes(response.content)

    # ------------------------ 2. 清理旧目录并解压压缩包 ------------------------
    extract_dir_obj: Path = local_dir_obj / pdf_path_obj.stem
    # 避免重复运行造成数据污染，解压前先清理同名目录
    if extract_dir_obj.is_dir():
        shutil.rmtree(extract_dir_obj)

    extract_dir_obj.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(zip_path_obj, extract_dir_obj)

    # ------------------------ 3. 查找并规范化 Markdown 文件 ------------------------
    md_file_list: list[Path] = list(extract_dir_obj.rglob("*.md"))
    if not md_file_list:
        logger.error(f"解压目录 {extract_dir_obj} 中未找到任何 .md 文件！")
        raise RuntimeError(f"解压目录 {extract_dir_obj} 中未找到任何 .md 文件！")

    # 优先匹配与原 PDF 同名的 .md 文件
    for md_file_obj in md_file_list:
        if md_file_obj.stem == pdf_path_obj.stem:
            logger.info(f"文件{md_file_obj}解压成功")
            return str(md_file_obj)

    # 其次匹配 MinerU 默认产出的 full.md，后续重命名为与 PDF 同名
    target_path_obj: Path | None = None
    for md_file_obj in md_file_list:
        if md_file_obj.name == "full.md":
            target_path_obj = md_file_obj
            logger.info("文件解压成功,但是名字是full.md,后续需要重命名")
            break

    # 若既无同名 .md 也无 full.md，则取列表中的第一个 .md 文件
    if target_path_obj is None:
        target_path_obj = md_file_list[0]

    final_md_path_obj: Path = target_path_obj.rename(target_path_obj.with_name(f"{pdf_path_obj.stem}.md"))
    logger.info(f"文件{final_md_path_obj}解压成功")
    return str(final_md_path_obj)


@step_log("validate_and_prepare_paths")
def validate_and_prepare_paths(state: ImportGraphState) -> tuple[Path, Path]:
    """
    校验 PDF 输入路径并初始化下载输出目录。

    :param state: 导入流程图状态字典
    :return: (pdf_path_obj, local_dir_obj) 二元组
    :raises RuntimeError: PDF 路径缺失/不存在，或 local_dir 指向非目录文件时抛出
    """
    # ------------------------ 1. 校验 PDF 输入路径 ------------------------
    pdf_path: str | None = state.get("pdf_path")
    if not pdf_path:
        logger.error("在状态中没有找到pdf文件路径，无法进行PDF转Markdown")
        raise RuntimeError("在状态中没有找到pdf文件路径，无法进行PDF转Markdown")

    pdf_path_obj: Path = Path(pdf_path)
    if not pdf_path_obj.is_file():
        logger.error(f"PDF文件不存在: {pdf_path_obj}")
        raise RuntimeError(f"PDF文件不存在: {pdf_path_obj}")

    # ------------------------ 2. 校验并初始化输出目录 ------------------------
    local_dir: str | None = state.get("local_dir")
    if not local_dir:
        local_dir = str(PROJECT_ROOT / "output")
        logger.warning(f"未指定下载路径,使用默认下载路径: {local_dir}")
        state["local_dir"] = local_dir

    local_dir_obj: Path = Path(local_dir)
    if local_dir_obj.exists() and not local_dir_obj.is_dir():
        logger.error(f"指定的下载路径不是有效目录: {local_dir_obj}")
        raise RuntimeError(f"指定的下载路径不是有效目录: {local_dir_obj}")
    if not local_dir_obj.is_dir():
        logger.warning(f"指定的路径不存在,正在为您创建路径: {local_dir_obj}")
        local_dir_obj.mkdir(parents=True, exist_ok=True)

    return pdf_path_obj, local_dir_obj


@node_task("node_pdf_to_md")
@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)

    核心流程:
        1. 前置校验 PDF 路径并初始化输出目录。
        2. 调用 MinerU 上传 PDF 并轮询等待解析完成。
        3. 下载解析结果压缩包并解压，提取 Markdown 文件路径写入 `state["md_path"]`。

    :param state: 导入流程图状态字典
    :return: 更新后的图状态字典
    """
    # ------------------------ 1. 前置路径校验与初始化 ------------------------
    # 避免上传解析后才发现输出路径异常
    pdf_path_obj, local_dir_obj = validate_and_prepare_paths(state)

    # ------------------------ 2. 上传 PDF 并轮询解析结果 ------------------------
    zip_url: str = upload_and_poll(pdf_path_obj)

    # ------------------------ 3. 下载解压并更新状态 ------------------------
    md_path: str = download_and_extract(zip_url, local_dir_obj, pdf_path_obj)
    state["md_path"] = md_path
    return state

if __name__ == "__main__":

    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")
    test_pdf_path = PROJECT_ROOT / "doc" /"hak180产品安全手册.pdf"

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=str(test_pdf_path),
        local_dir= PROJECT_ROOT/"output"
    )

    node_pdf_to_md(test_state)