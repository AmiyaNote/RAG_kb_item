import base64
import json
import logging
import os
import re

from collections import deque
from pathlib import Path
from typing import Tuple, List, Dict, Deque, TypedDict
from pydantic import SecretStr

from langchain_openai import ChatOpenAI
from minio import Minio
from minio.deleteobjects import DeleteObject

from config.lm_config import lm_config
from config.minio_config import minio_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError
from processor.import_processor.state import ImportGraphState
from tool.logger import setup_logging
from utils.minio_utils import get_minio_client
from utils.rate_limit import _apply_api_rate_limit


class NodeMDImg(BaseNode):
    name = "node_md_img"

    # 被引用20次，必须固化结构
    class ImageScanResult(TypedDict):
        """images路径下，图片扫描结果结构定义"""
        img_file: str  # 图片文件名（含后缀）
        img_path: str  # 图片完整路径
        context: Tuple[str, str]  # 图片上下文元组（前文, 后文）

    def process(self, state: ImportGraphState):
        '''
            原代码理解混乱原因：高频使用dict没有固化结构 + 多个方法形参名统一语义不同写法
        '''

        md_content, md_path_obj, images_dir = self._step_1_get_content(state)
        if not images_dir.exists():
            self.logger.info(f"【跳过图片处理】未检测到images_dir文件夹 :{md_path_obj}")
            return state

        imageScanResult: List[NodeMDImg.ImageScanResult] = self._step_2_scan_images(md_content, images_dir)
        if not imageScanResult:
            self.logger.info("【跳过图片处理】存在images_dir，但是images_dir离没有图片")
            return state

        # 调用多模态大模型生成摘要：图片名称+图片摘要
        summaries: Dict[str, str] = self._step_3_generate_summaries(md_path_obj.stem, imageScanResult)

        # 上传图片至MinIO，MD图片路径,替换为摘要
        new_md_content: str = self._step_4_upload_and_replace(md_path_obj.stem, imageScanResult, summaries, md_content)

        new_md_file_name: str = self._step_5_backup_new_md_file(state['md_path'], new_md_content)

        state.update({"md_content": new_md_content,
                      "md_path": new_md_file_name})
        return state

    def _step_1_get_content(self, state: ImportGraphState) -> Tuple[str, Path, Path]:

        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(field_name='md_path', expected_type=str)
        md_path_obj = Path(md_path)

        if not md_path_obj.exists():
            raise FileProcessingError(message=f"MD文件{md_path_obj.name}不存在")

        with open(md_path, "r", encoding="utf-8") as f:
            md_content: str = f.read()
        state["md_content"] = md_content

        images_dir = md_path_obj.parent / "images"

        return md_content, md_path_obj, images_dir

    def _step_2_scan_images(self, md_content: str, images_dir: Path) -> List[ImageScanResult]:

        imageScanResult = []

        for img_file in os.listdir(images_dir):

            file_ext = os.path.splitext(img_file)[1].lower()
            if file_ext not in self.config.image_extensions:
                self.logger.warning(f"图片格式不支持，跳过：{img_file}")
                continue

            # 组装图片完整路径并转成字符串
            img_path = str(images_dir / img_file)

            # 1.3 自定义方法：查找图片在MD中的引用上下文,context = 图片的前100文字，后100文字。
            # context字典，key为pre_text，value为post_text。
            context = self._find_image_content_in_md(md_content, img_file, context_len=100)

            # 过滤MD中未引用的图片
            if not context:
                self.logger.warning(f"图片未在MD中引用，跳过处理：{img_file}")
                continue

            # 1.4 组装待处理图片元数据，取第一个匹配的图片上下文
            imageScanResult.append({
                "img_file": img_file,
                "img_path": img_path,
                "context": context
            })

        return imageScanResult

    def _find_image_content_in_md(self, md_content: str, img_file: str, context_len: int = 100) -> Tuple[str, str] | None:
        """
        查找MD内容中指定图片的所有引用位置，并返回每个位置的上下文文本
        :param md_content: MD文件完整内容
        :param img_file: 图片文件名（含后缀）
        :param context_len: 上下文截取长度，默认前后各100字符
        :return: 每个图片的(上文, 下文)元组，无匹配则返回None
        """

        # 1、定义正则表达式
        # ![描述](images/文件名.扩展名)
        # r"字符串"：不要将其中的特殊符号进行转义
        # re.escape 转义图片文件名中的特殊字符，避免正则语法错误
        # .* 贪婪匹配 .*? 非贪婪匹配
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_file) + r".*?\)")

        # 2、找到1个匹配项即返回，   正则 匹配 str
        match = pattern.search(md_content)
        if not match:
            return None

        # 3、截取匹配位置的上文和下文（防止索引越界）
        start, end = match.span()
        # start前100字符，end后100字符，防止索引越界
        pre_text = md_content[max(0, start - context_len):start]
        post_text = md_content[end:min(len(md_content), end + context_len)]

        # 4、返回上下文元组
        return pre_text, post_text

    def _step_3_generate_summaries(self, md_title: str, imageScanResult: List[ImageScanResult]) -> Dict[
        str, str]:

        summaries = {}

        # 1、外部初始化双端队列，用于API速率限制，跨循环复用
        request_deque = deque()

        per = 0
        for item in imageScanResult:
            img_file = item["img_file"]
            img_path = item["img_path"]
            context = item["context"]

            # 2.1、速率限制，在for里限制速率，可插拔方法，非核心逻辑。 每分钟max_requests次
            '''   真正同时在飞的最大并发可能只有 2-4
                  个请求，只是每个请求 1-3 秒就完成释放，60
                  秒窗口里能轮转出 80 个已完成的时间戳。
            '''
            _apply_api_rate_limit(request_times=request_deque, max_requests=120, window_seconds=60)

            # 2.2、调用大模型生成图片摘要
            summaries[img_file] = self._summarize_image(img_path, md_title, context)
            per += 1
            self.logger.info(f"【图片摘要生成】现在处理第 {per} 张")

        return summaries

    def _summarize_image(self, img_path: str, md_title: str, content: Tuple[str, str]) -> str:

        with open(img_path, "rb") as f:
            base64_image = base64.b64encode(f.read()).decode("utf-8")
        # 1. 将图片转换成base64

        try:
            chat_model = ChatOpenAI(
                model=lm_config.vl_model,
                api_key=SecretStr(lm_config.api_key),
                base_url=lm_config.base_url,
                temperature=lm_config.llm_temperature
            )
            # Langchain，message消息类型
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text",
                         "text": f'这是"{md_title}"文件中的一张图片,'
                                 f'图片上文部分为"{content[0]}",下文部分为"{content[1]}",'
                                 f'请用中文简要总结这张图片的内容,用于 Markdown 图片标题。'},
                        {"type": "image_url",
                         "image_url":
                             {"url": f"data:image/jpeg;base64,{base64_image}"}
                         }
                    ]
                }
            ]
            response = chat_model.invoke(messages)
            resp_content = response.content
            return resp_content.strip().replace("\n", "") if isinstance(resp_content, str) else str(resp_content).strip().replace("\n", "")

        except Exception as e:
            self.logger.error(f"图像总结失败：{img_path}, 错误{e}")
            return "图片描述"

    def _step_4_upload_and_replace(self, md_title: str, imageScanResult: List[ImageScanResult],
                                   summaries: Dict[str, str], md_content: str) -> str:

        # 获取MinIO客户端
        minio_client = get_minio_client()
        if not minio_client:
            raise FileProcessingError(message="MinIO客户端初始化失败")

        # 构造上传目录，去除文件名中的空格
        minio_img_dir = minio_config.img_dir
        upload_dir = f"{minio_img_dir}/{md_title}".replace(" ", "")

        # 步骤1：清理该文档对应的MinIO旧目录
        self._clean_minio_directory(minio_client, upload_dir)

        # 步骤2：批量上传图片至MinIO，获取URL映射
        # urls : dict = { image名，minio url }
        urls = self._upload_images_batch(minio_client, upload_dir, imageScanResult)

        # 步骤3：合并图片摘要和URL，过滤上传失败的图片
        image_info = self._merge_summary_and_url(summaries, urls)

        # 步骤4：替换MD内容中的本地图片引用为MinIO远程引用
        md_content = self._process_md_file(md_content, image_info)

        return md_content

    def _clean_minio_directory(self, minio_client: Minio, prefix: str) -> None:
        """
        幂等性清理：上传前先删除 MinIO 中指定目录下的旧文件。
        防止重名文件导致的内容混淆或垃圾堆积。
        :param minio_client: 初始化完成的MinIO客户端对象
        :param prefix: MinIO目录前缀（要清理的目录路径）
        """
        try:
            objects_to_delete = minio_client.list_objects(minio_config.bucket_name, prefix=prefix, recursive=True)
            # 构造删除列表
            delete_list = [DeleteObject(obj.object_name or "") for obj in objects_to_delete]
            if delete_list:
                errors = minio_client.remove_objects(minio_config.bucket_name, delete_list)
                for error in errors:
                    self.logger.error(f"删除失败：{error}")
        except Exception as e:
            self.logger.error(f"清理minio目录失败：{e}")

    def _upload_images_batch(self, minio_client: Minio, upload_dir: str, imageScanResult: List[ImageScanResult]) -> Dict[
        str, str]:
        """
        批量上传待处理图片至MinIO，返回图片文件名与访问URL的映射关系
        :param minio_client: 初始化完成的MinIO客户端对象
        :param upload_dir: MinIO上传根目录
        :param imageScanResult: 待处理图片列表，元素为(图片文件名, 图片完整路径, 图片上下文)
        :return: 图片URL字典，键：图片文件名，值：MinIO访问URL
        """
        urls = {}
        for item in imageScanResult:
            img_file = item["img_file"]
            img_path = item["img_path"]
            object_name = f"{upload_dir}/{img_file}"
            urls[img_file] = self._upload_to_minio(minio_client, img_path, object_name)
        return urls

    def _upload_to_minio(self, minio_client: Minio, local_path: str, object_name: str) -> str | None:
        """
        将单张本地图片上传至MinIO对象存储，并返回公网可访问URL
        :param minio_client: 初始化完成的MinIO客户端对象
        :param local_path: 图片本地完整路径
        :param object_name: MinIO中要存储的对象名称
        :return: 图片MinIO访问URL（上传失败返回None）
        """
        try:
            # 上传本地文件至MinIO（fput_object：文件流上传，适合大文件）
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,  # MinIO存储桶名（从配置读取）
                object_name=object_name,  # MinIO对象名称
                file_path=local_path,  # 本地文件路径
                # 关键规则：多后缀文件仅拆分最后一个，如test.tar.gz拆分为("test.tar", ".gz")。
                content_type=f"image/{os.path.splitext(local_path)[1][1:]}"
            )

            # 构造MinIO基础访问URL
            base_url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}"

            return f"{base_url}/{object_name}"

        except Exception as e:
            self.logger.error(f"图片上传MinIO失败：{local_path}，错误信息：{str(e)}")

    def _merge_summary_and_url(self, summaries: Dict[str, str], urls: Dict[str, str]) -> Dict[str, Tuple[str, str]]:
        """
        合并图片摘要字典和URL字典，过滤掉上传失败无URL的图片
        （img_name+摘要， img+ minio url  ）合并为 img_name + dict{摘要 + url}
        """
        image_info: Dict[str, Tuple[str, str]] = {}
        for img_file, summary in summaries.items():
            if url := urls.get(img_file):
                image_info[img_file] = (summary, url)
        return image_info

    def _process_md_file(self, md_content: str, image_info: Dict[str, Tuple[str, str]]) -> str:
        """
        核心功能：替换MD内容中的本地图片引用为MinIO远程引用
        替换规则：![原描述](本地路径) → ![图片摘要](MinIO访问URL)
        """

        # 遍历 image_info 字典的每一项：key=图片文件名，value=(摘要, 新URL)
        for img_file, (summary, new_url) in image_info.items():
            # 正则匹配MD图片标签，忽略大小写
            # 正则规则：![任意描述](任意路径+图片文件名+任意后缀)
            # re.escape: 转义图片文件名中的特殊字符，避免正则语法错误
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_file) + r".*?\)")

            # 替换匹配内容：使用新摘要作为图片描述，新URL作为图片路径
            # pattern.sub(替换处文本, 待替换文本)
            # ![USB接口位置](images / usb_ports.png)
            md_content = pattern.sub(lambda m: f"![{summary}]({new_url})", md_content)

        self.logger.info(f"MD文件图片引用替换完成，共替换{len(image_info)}处图片引用")

        return md_content

    def _step_5_backup_new_md_file(self, origin_md_path: str, md_content: str) -> str:
        """
        步骤5：将处理后的MD内容保存为新文件（原文件不变，避免数据丢失），原文件名 + _new.md
        """
        new_md_file_name = os.path.splitext(origin_md_path)[0] + "_new.md"

        with open(new_md_file_name, "w", encoding="utf-8") as f:
            f.write(md_content)
        self.logger.info(f"处理后MD文件已保存，新文件路径：{new_md_file_name}")
        return new_md_file_name

