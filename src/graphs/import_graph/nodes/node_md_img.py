import base64
import re
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple, TypedDict

from langchain_openai import ChatOpenAI
from minio.deleteobjects import DeleteObject
from pydantic import SecretStr

from src.config.db.minio_config import minio_config
from src.config.vo.lm_config import lm_config
from src.graphs.import_graph.basenode import BaseNode
from src.graphs.import_graph.state import ImportGraphState
from src.observation.exceptions import FileProcessingError, StateFieldError
from src.repositories.minio_repo import get_minio_client
from src.utils.rate_limit import _apply_api_rate_limit


class NodeMDImg(BaseNode):
    name = "node_md_img"

    class ImageScanResult(TypedDict):
        img_file: str
        img_path: str
        context: Tuple[str, str]

    def process(self, state: ImportGraphState):
        md_content, md_path_obj, images_dir = self._step_1_get_content(state)
        if not images_dir.exists():
            self.logger.info(
                "node=%s action=skip reason=no_images_dir md_path=%s images_dir=%s",
                self.name,
                str(md_path_obj),
                str(images_dir),
            )
            return state

        image_scan_result: List[NodeMDImg.ImageScanResult] = self._step_2_scan_images(md_content, images_dir)
        if not image_scan_result:
            self.logger.info(
                "node=%s action=skip reason=no_images md_path=%s images_dir=%s",
                self.name,
                str(md_path_obj),
                str(images_dir),
            )
            return state

        self.logger.info(
            "node=%s action=scan_images md_path=%s images_dir=%s image_count=%s",
            self.name,
            str(md_path_obj),
            str(images_dir),
            len(image_scan_result),
        )
        summaries: Dict[str, str] = self._step_3_generate_summaries(md_path_obj.stem, image_scan_result)
        new_md_content: str = self._step_4_upload_and_replace(md_path_obj.stem, image_scan_result, summaries, md_content)
        new_md_file_name: str = self._step_5_backup_new_md_file(state["md_path"], new_md_content)

        state.update({"md_content": new_md_content, "md_path": new_md_file_name})
        self.logger.info(
            "node=%s action=done md_path=%s new_md_path=%s image_count=%s",
            self.name,
            str(md_path_obj),
            new_md_file_name,
            len(image_scan_result),
        )
        return state

    def _step_1_get_content(self, state: ImportGraphState) -> Tuple[str, Path, Path]:
        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(field_name="md_path", expected_type=str)
        md_path_obj = Path(md_path)

        if not md_path_obj.exists():
            raise FileProcessingError(message=f"MD文件{md_path_obj.name}不存在")

        with open(md_path, "r", encoding="utf-8") as f:
            md_content: str = f.read()
        state["md_content"] = md_content

        images_dir = md_path_obj.parent / "images"
        return md_content, md_path_obj, images_dir

    def _step_2_scan_images(self, md_content: str, images_dir: Path) -> List["NodeMDImg.ImageScanResult"]:
        results: List[NodeMDImg.ImageScanResult] = []
        for img_path in images_dir.iterdir():
            if not img_path.is_file():
                continue
            img_file = img_path.name
            before, after = self._extract_context(md_content, img_file)
            results.append({"img_file": img_file, "img_path": str(img_path), "context": (before, after)})
        return results

    def _extract_context(self, md_content: str, img_file: str) -> Tuple[str, str]:
        pattern = re.escape(img_file)
        m = re.search(pattern, md_content)
        if not m:
            return "", ""
        start = max(0, m.start() - self.config.img_content_length)
        end = min(len(md_content), m.end() + self.config.img_content_length)
        return md_content[start : m.start()], md_content[m.end() : end]

    def _step_3_generate_summaries(self, file_title: str, results: List["NodeMDImg.ImageScanResult"]) -> Dict[str, str]:
        client = ChatOpenAI(
            model=lm_config.vl_model,
            temperature=0.2,
            api_key=lm_config.api_key,
            base_url=lm_config.base_url,
        )

        request_deque: Deque[float] = deque()
        summaries: Dict[str, str] = {}

        for r in results:
            _apply_api_rate_limit(request_times=request_deque, max_requests=120, window_seconds=60)

            with open(r["img_path"], "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")

            prompt = f"请为图片生成一句话摘要（中文，<=30字）。文件：{file_title}。"
            msg = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ]
            res = client.invoke(msg)
            summaries[r["img_file"]] = (res.content or "").strip()

        return summaries

    def _step_4_upload_and_replace(
        self,
        file_title: str,
        results: List["NodeMDImg.ImageScanResult"],
        summaries: Dict[str, str],
        md_content: str,
    ) -> str:
        client = get_minio_client()
        if client is None:
            self.logger.warning("MinIO client 不可用，跳过上传与替换")
            return md_content

        prefix = f"{file_title}/"
        deleted_count = 0
        try:
            objects_to_delete = [
                DeleteObject(o.object_name)
                for o in client.list_objects(minio_config.bucket_name, prefix=prefix, recursive=True)
            ]
            if objects_to_delete:
                deleted_count = len(objects_to_delete)
                client.remove_objects(minio_config.bucket_name, objects_to_delete)
        except Exception:
            pass
        self.logger.info(
            "node=%s action=minio_delete bucket=%s prefix=%s deleted_count=%s",
            self.name,
            minio_config.bucket_name,
            prefix,
            deleted_count,
        )

        new_md = md_content
        uploaded_count = 0
        for r in results:
            obj_name = f"{file_title}/{r['img_file']}"
            client.fput_object(minio_config.bucket_name, obj_name, r["img_path"])
            uploaded_count += 1
            url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}/{obj_name}"
            summary = summaries.get(r["img_file"], "")
            new_md = new_md.replace(r["img_file"], f"{summary}({url})" if summary else url)

        self.logger.info(
            "node=%s action=minio_upload bucket=%s prefix=%s uploaded_count=%s",
            self.name,
            minio_config.bucket_name,
            prefix,
            uploaded_count,
        )
        return new_md

    def _step_5_backup_new_md_file(self, md_path: str, new_md_content: str) -> str:
        md_path_obj = Path(md_path)
        new_md_path = md_path_obj.with_name(f"{md_path_obj.stem}_img.md")
        with open(new_md_path, "w", encoding="utf-8") as f:
            f.write(new_md_content)
        return str(new_md_path)

