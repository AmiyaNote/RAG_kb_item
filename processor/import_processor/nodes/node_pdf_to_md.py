import shutil
import time
import zipfile
from pathlib import Path

import requests
import time

from config.mineru_config import mineru_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError, ConfigurationError, \
    PdfConversionError
from processor.import_processor.state import ImportGraphState


class NodePDFToMD(BaseNode):
    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):

        pdf_path_obj, output_dir_obj = self._step_1_validate_paths(state)

        zip_url = self._step_2_upload_and_poll(pdf_path_obj)

        md_path = self._step_3_download_and_extract(zip_url, output_dir_obj, pdf_path_obj.stem)

        state["md_path"] = md_path
        return state

    def _step_1_validate_paths(self, state: ImportGraphState):

        pdf_path = state.get("pdf_path")
        if not pdf_path:
            raise StateFieldError(field_name='pdf_path', expected_type=str)

        file_dir = state.get("file_dir")
        if not file_dir:
            raise StateFieldError(field_name='file_dir', expected_type=str)

        pdf_path_obj = Path(pdf_path)
        file_dir_obj = Path(file_dir)

        if not pdf_path_obj.exists():
            raise FileProcessingError(message=f"PDF文件{pdf_path_obj.name}不存在")

        if not file_dir_obj.exists():
            raise FileProcessingError(message=f"输出目录{file_dir_obj.name}不存在，请自行创建！！！！！")
        else:
            self.logger.info(f"输出目录已存在，直接使用：{file_dir_obj.absolute()}")

        return pdf_path_obj, file_dir_obj

    def _step_2_upload_and_poll(self, pdf_path_obj: Path):

        token = mineru_config.api_token
        url = f"{mineru_config.base_url}/file-urls/batch"
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        data = {
            "files": [
                {"name": pdf_path_obj.name}
            ],
            "model_version": "vlm"
        }
        response = requests.post(url, headers=header, json=data)
        if response.status_code != 200:
            raise PdfConversionError(message=f"获取上传链接响应失败：状态码：{response.status_code}，响应结果：{response}")

        # 校验Mineru业务码
        result = response.json()
        if result.get("code") != 0:
            raise PdfConversionError(f"status_code=200，但是获取上传链接信息失败：返回数据：{result}")

        # （signed_url + batch_id）替换原md_img路径
        signed_url = result["data"]["file_urls"][0]
        batch_id = result["data"]["batch_id"]

        # ======================上面是获取上传链接，下面是上传文件========================

        with open(pdf_path_obj, "rb") as f:
            res_upload = requests.put(signed_url, data=f)
            if res_upload.status_code != 200:
                raise PdfConversionError(f"文件上传失败：状态码：{res_upload.status_code}，响应结果：{res_upload}")

            self.logger.info(f"文件上传成功！:f{pdf_path_obj}")

        # 轮询，用batch_id轮询获取任务结果，不是用的上传的signed_url路径
        poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
        start_time = time.time()  # 记录开始时间
        timeout_seconds = 300  # 最大超时时间
        poll_interval = 3  # 轮询间隔时间

        self.logger.info(f"【任务轮询】设定值：timeout_seconds：{timeout_seconds}s，batch_id：{batch_id}")

        # 根据batch_id轮询任务状态直到成功"done"
        while True:
            # 已消耗时间
            elapsed_time = time.time() - start_time
            if elapsed_time > timeout_seconds:
                raise TimeoutError(f"【任务轮询】超时！任务处理超{timeout_seconds}秒，batch_id：{batch_id}")

            # 轮询代码只有这一段： 短超时10秒，request主动推送异常
            try:
                res_poll = requests.get(url=poll_url, headers=header, timeout=10)
            except Exception as e:
                self.logger.warning(
                    f"【任务轮询】已经耗时{int(elapsed_time)}s，time.sleep{poll_interval}秒后重试：{str(e)}，bactch_id：{batch_id}")
                time.sleep(poll_interval)
                continue

            # 跳出超时循环后
            # 为什么不跳出while True:写方法
            if res_poll.status_code != 200:
                raise PdfConversionError(f"【任务轮询】HTTP请求失败，状态码：{res_poll.status_code}，响应内容：{res_poll}")
            poll_data = res_poll.json()
            if poll_data["code"] != 0:
                raise PdfConversionError(f"【任务轮询】业务错误，返回数据：{poll_data}")

            extract_results = poll_data["data"]["extract_result"]

            result_item = extract_results[0]
            data_state = result_item["state"]

            if data_state == "done":
                full_zip_url = result_item["full_zip_url"]
                self.logger.info(
                    f"【任务轮询】完成！总耗时{int(elapsed_time)}s，返回ZIP包下载链接：{full_zip_url}，bactch_id：{batch_id}")

                return full_zip_url

            elif data_state == "failed":
                err_msg = result_item.get("err_msg", "未知错误，无具体信息")

                raise PdfConversionError(f"【任务轮询】解析任务失败！batch_id：{batch_id}，错误信息：{err_msg}")

    def _step_3_download_and_extract(self, zip_url: str, output_dir_obj: Path, pdf_stem: str) -> str:

        self.logger.info(f"【ZIP下载】开始下载ZIP包：{zip_url} ...")
        response = requests.get(zip_url)
        if response.status_code != 200:
            raise RuntimeError(f"【ZIP下载】ZIP包下载失败：状态码：{response.status_code}，响应结果：{response}")

        # 拼接，只有 Path / str 或 Path / Path 能用， 拼接str / str直接炸
        zip_save_path = output_dir_obj / f"{pdf_stem}_result.zip"
        with open(zip_save_path, "wb") as f:
            f.write(response.content)
        self.logger.info(f"【ZIP下载】ZIP包下载成功：保存路径：{zip_save_path}")

        extract_target_dir = output_dir_obj / pdf_stem
        if extract_target_dir.exists() and any(extract_target_dir.iterdir()):
            shutil.rmtree(extract_target_dir)
            self.logger.info(f"【ZIP解压】已清空旧的解压目录：{extract_target_dir}")
        else:
            self.logger.info(f"【ZIP解压】解压目录为空或不存在，请自行创建路径：{extract_target_dir}")

        # ================================解压ZIP包=========================================
        self.logger.info(f"【ZIP解压】开始解压ZIP包：{output_dir_obj} ...")
        start_time = time.time()
        with zipfile.ZipFile(zip_save_path, "r") as zip_file_obj:
            zip_file_obj.extractall(extract_target_dir)
        elapsed_time = time.time() - start_time
        self.logger.info(f"【ZIP解压】ZIP解压完成，耗时：{elapsed_time:.2f}秒，解压目录：{extract_target_dir}")

        target_md_file = extract_target_dir / "full.md"
        new_md_path = target_md_file.with_name(f"{pdf_stem}.md")
        target_md_file.rename(new_md_path)
        self.logger.info(f"【MD重命名】重命名成功，文件名：{pdf_stem}.md，路径：{new_md_path}")

        return str(new_md_path.absolute())
