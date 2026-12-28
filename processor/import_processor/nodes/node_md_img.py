import base64
import os
import re
from mimetypes import guess_type
from pathlib import Path
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject

from common.config.lm_config import lm_config
from common.config.minio_config import minio_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.minio_utils import get_minio_client
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.rate_limit_utils import apply_api_rate_limit
from utils.task_utils import add_running_task, add_done_task, node_task

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}


def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return Path(filename).suffix.lower() in IMAGE_EXTENSIONS


@step_log("validate_and_get_data")
def validate_and_get_data(state) -> tuple[str, Path, Path]:
    """

    :param state:
    :return:
    """
    # 需返回md_path_obj,md_images_dir_obj,md_content(用于提取上下文)
    md_path = state.get("md_path")

    md_path_obj = Path(md_path) if md_path else None
    if not md_path_obj or not md_path_obj.is_file():
        logger.error(f"{md_path_obj}不存在!")
        raise FileNotFoundError(f"{md_path_obj}不存在!")

    md_images_dir_obj = md_path_obj.parent / "images"

    md_content = md_path_obj.read_text(encoding="utf-8")

    state["md_content"] = md_content

    return md_content, md_path_obj, md_images_dir_obj


@step_log("scan_images")
def scan_images(md_content, md_images_dir_obj):
    # 定义一个列表用于接收返回的数据
    image_info_list: list[tuple[str, str, tuple[str, str]]] = []

    # 遍历images文件夹,取出名称、路径以及上下文
    for md_image_obj in md_images_dir_obj.iterdir():
        # 图片名
        image_name = md_image_obj.name
        # 图片路径
        md_image_path = str(md_image_obj)
        # 如果是非图片类型，则跳过本次处理
        if not is_supported_image(image_name):
            logger.warning(f"不支持的图片文件：{image_name}")
            continue

        rep = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")

        search_match = rep.search(md_content)
        # 表格类图片会被转为文本，因此在md中可能不会引用
        if not search_match:
            logger.warning(f"{image_name}没有被md_content引用引用,跳过,直接下一次!!")
            continue

        start = search_match.start()
        end = search_match.end()

        pre_content = md_content[max(start - 100, 0):start]
        post_content = md_content[end: min(end + 100, len(md_content))]

        logger.debug(
            f"{image_name}在md_content被引用,引用的位置:{start}:{end},截取的上文:{pre_content} , 下文:{post_content}")

        image_info_list.append((image_name, md_image_path, (pre_content, post_content)))

    logger.info(f"所有图片的上下文信息已经识别完毕,数量为:{len(image_info_list)}")
    return image_info_list


@step_log("image_summary")
def image_summary(image_info_list, stem):
    """
    调用视觉模型获取图片的摘要信息
    :param image_info_list:     [(图片名,图片路径,(上文,下文)),()]
    :param stem:                md文件名
    :return:                    {图片名:当前图片对应的摘要}
    """

    # 定义一个字典用于接收返回的数据
    image_summary_dict: dict[str, str] = {}

    # 创建模型对象
    vl_model = get_llm_client(model=lm_config.vl_model)

    # 封装调用链
    chain = vl_model | StrOutputParser()

    # 对图片列表进行遍历
    for image_name, image_path, image_content in image_info_list:
        # 封装HumanMessage
        # image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")

        image_data = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")

        # 获取图片的文字描述
        prompt_text = load_prompt("image_summary", root_folder=stem, image_content=image_content)

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{guess_type(image_name)[0]};base64,{image_data}"},
                },
            ]
        )

        # 通过滑窗限速器进行rpm请求的限制
        apply_api_rate_limit(max_requests=300)

        # 调用链获取结果
        image_summary = chain.invoke([message])

        image_summary_dict[image_name] = image_summary
        logger.debug(f"完成:{image_name}的视觉识别,对应的含义:{image_summary}")

    return image_summary_dict


@step_log("upload_images_get_url")
def upload_images_get_url(image_info_list, stem):
    image_url_dict: dict[str, str] = {}

    # 获取Minio客户端
    minio_client = get_minio_client()

    # 官方示例:https://www.minio.org.cn/docs/minio/linux/developers/python/API.html#list_objects
    # # List objects information recursively whose names starts with
    # # "my/prefix/".
    # objects = client.list_objects(
    #     "my-bucket", prefix="my/prefix/", recursive=True,
    # )
    # for obj in objects:
    #     print(obj)

    objects = minio_client.list_objects(
        bucket_name=minio_config.bucket_name,
        prefix=f"{minio_config.minio_img_dir[1:]}/{stem}",  # 在用list_objects方法时,路径前缀不能有/
        recursive=True,
    )

    # 为了保证程序的幂等性,在上传图片前进行删除
    # 官方示例:https://www.minio.org.cn/docs/minio/linux/developers/python/API.html#remove_objects
    # Remove list of objects.
    # errors = client.remove_objects(
    #     "my-bucket",
    #     [
    #         DeleteObject("my-object1"),
    #         DeleteObject("my-object2"),
    #         DeleteObject("my-object3", "13f88b18-8dcd-4c83-88f2-8631fdb6250c"),
    #     ],
    # )
    # for error in errors:
    #     print("error occurred when deleting object", error)

    # 应该从要上传的Minio路径中先读取所有的文件,删除后再上传,而不是根据要上传的列表删除
    delete_obj_list = [DeleteObject(obj.object_name) for obj in objects]

    errors = minio_client.remove_objects(bucket_name=minio_config.bucket_name, delete_object_list=delete_obj_list)

    # remove_objects返回一个生成器,因此需要遍历,调用__next__方法才能删除
    for error in errors:
        logger.info(f"{error.name}已删除！")

    # 上传图片到Minio
    # 官方示例:https://www.minio.org.cn/docs/minio/linux/developers/python/API.html#fput_object
    # # Upload data with content-type.
    # result = client.fput_object(
    #     "my-bucket", "my-object", "my-filename",
    #     content_type="application/csv",
    # )
    # print(
    #     "created {0} object; etag: {1}, version-id: {2}".format(
    #         result.object_name, result.etag, result.version_id,
    #     ),
    # )

    for image_name, image_path, _ in image_info_list:
        try:
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=f"{minio_config.minio_img_dir}/{stem}/{image_name}",
                file_path=image_path,
                content_type=guess_type(image_name)[0]
            )

            image_url = f"{minio_config.endpoint}/{minio_config.bucket_name}{minio_config.minio_img_dir}/{stem}/{image_name}"
            image_url_dict[image_name] = image_url
            logger.debug(f"{image_name}已经完成上传,对应的地址为:{image_url}")
        except Exception as e:
            logger.warning(f"{image_name}上传失败,跳过,继续下一张图片传递!!")

    return image_url_dict


@step_log("md_content_image_replace")
def md_content_image_replace(md_content, image_summary_dict, image_url_dict):
    if not md_content:
        logger.error("md内容为空！请检查md内容")
        raise ValueError("md内容为空！")

    if len(image_summary_dict) == 0:
        logger.error("图片摘要个数为空！请检查！")
        raise ValueError("图片摘要个数为空！")

    if len(image_url_dict) == 0:
        logger.error("图片url空！请检查！")
        raise ValueError("图片url空！请检查！")

    for image_name, image_summary in image_summary_dict.items():
        # 根据图片名称获取图片在Minio的url
        image_url = image_url_dict.get(image_name)
        # 利用正则替换md内容中的摘要以及url
        # re.recape() 方法作用:防止image_name本身有一些转移等特殊字符
        rep = re.compile(r"\!\[.*?\]\(.*?" + re.escape(image_name) + r"\)")
        # 如果大模型返回里带有换行符 \n 或]，就会把Markdown图片语法截断
        image_summary = image_summary.replace("\r", " ").replace("\n", " ").replace("]", "】").strip()
        # 为什么使用lambda表达式:image_summary或者image_url中可能包含转义字符(\)等特殊字符,影响字符串的解析
        # 因此通过一个函数,返回值是一个字符串来避免这个问题
        md_content = rep.sub(lambda _: f"![{image_summary}]({image_url})", md_content)

    return md_content


@step_log("backup_md_content_replaced")
def backup_md_content_replaced(md_content_replaced, md_path_obj) -> Path:
    if not md_content_replaced:
        logger.error("替换后的md为空,无法进行后续业务！")
        raise ValueError("替换后的md为空!")

    if not md_path_obj or not md_path_obj.is_file():
        logger.error("原md文件不存在！请检查文件")
        raise FileNotFoundError(f"{md_path_obj}不存在！")

    # 利用原md目录生成新Path对象
    md_replaced_path_obj = md_path_obj.with_name(md_path_obj.stem + "_replaced.md")
    # 持久化到磁盘,读和写的时候记得要指定编码
    md_replaced_path_obj.write_text(md_content_replaced, encoding="utf-8")
    logger.info(f"已经将新的md_content内容备份到:{str(md_replaced_path_obj)}")
    return md_replaced_path_obj


@node_task("node_md_img")
@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    """
    # 从状态中读取数据并校验
    md_content, md_path_obj, md_images_dir_obj = validate_and_get_data(state)

    # 判断图片目录是否存在  或者图片目录细是否存在图片文件
    if (not md_images_dir_obj.is_dir()) or (len(list(md_images_dir_obj.iterdir())) == 0):
        logger.info(f"{md_path_obj}对应的md,没有图片内容,无需后续处理,直接跳出!!")
        return state

    # 获取图片信息--->list[(图片名,图片路径,(上文,下文))]
    image_info_list: list[tuple[str, str, tuple[str, str]]] = scan_images(md_content, md_images_dir_obj)

    # 调用视觉模型获取图片的摘要信息--->  dict {图片名:摘要}
    image_summary_dict: dict[str, str] = image_summary(image_info_list, md_path_obj.stem)

    # 将图片上传到minio服务器上，并获取图片的网络地址  --->dict {图片名:网络地址}
    image_url_dict: dict[str, str] = upload_images_get_url(image_info_list, md_path_obj.stem)

    # 将md中的摘要以及图片路径替换为视觉模型返回的摘要以及minio的url md_content 、image_summary_dict、image_url_dict
    md_content_replaced = md_content_image_replace(md_content, image_summary_dict, image_url_dict)

    # 将替换后的md持久化到磁盘 并 更新状态
    md_path_replaced_obj: Path = backup_md_content_replaced(md_content_replaced, md_path_obj)

    # 更新状态
    state["md_path"] = str(md_path_replaced_obj)
    state["md_content"] = md_content_replaced
    return state


if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from utils.path_util import PROJECT_ROOT

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
