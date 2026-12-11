import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Tuple


from knowledge.processor.import_process.base import BaseNode, T, setup_logging
from knowledge.processor.import_process.exceptions import ValidationError, FileProcessingError, PdfConversionError
from knowledge.processor.import_process.state import ImportGraphState


class PdfToMdNode(BaseNode):
    # pdf转md节点
    # 用MinerU 将上传pdf文件转换为MorkDown
    # mineru -p E:\note\万用表RS-12的使用.pdf -o D:\Cache\python_workspace\shopkeeper_brain\knowledge\temp_dir --backend pipeline

    name = "pdf_to_md_node"

    # 方法定义：process 接受 state 参数（类型为ImportGraphState），返回更新后的ImportGraphState。
    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 用MinerU 将上传pdf文件转换为MorkDown
        # :param state:
        #         state = {
        #             "is_pdf_read_enabled": True,
        #             "is_md_read_enabled": False,
        #             "import_file_path":"E:\note\万用表RS-12的使用.pdf",          # Path("E:\note\万用表RS-12的使用.pdf")
        #             "file_dir":"D:\Cache\python_workspace\shopkeeper_brain\\knowledge\temp_dir"
        #         }
        # :return:

        # 1.参数校验
        """
        调用私有方法 _validate_state_inputs_path，传入 state，返回两个 Path 对象：
        import_file_path_obj：PDF 文件路径对象。
        file_dir_path_obj：输出目录路径对象
        该方法会检查路径是否为空、文件是否存在，并自动处理输出目录的默认值。
        """

        import_file_path_obj, file_dir_path_obj = self._validate_state_inputs_path(state)

        # 2.用mineru命令将pdf转换为md
        processed_code, output = self._execute_mineru(import_file_path_obj, file_dir_path_obj)
        if processed_code == 0:
            self.logger.info(f"PDF转MD成功!{import_file_path_obj} - 输出：{file_dir_path_obj}")
        else:
            self.logger.error("PDF转MD失败")

        # 3.获取md文件路径（完整）
        md_path = self._get_md_paths(import_file_path_obj, file_dir_path_obj)

        # 4.修改状态并返回
        state['md_path'] = md_path

        return state

    def _validate_state_inputs_path(self, state: ImportGraphState) -> Tuple[Path, Path]:
        self.log_step("step1", "对状态的路径输入参数做校验")
        # 校验输入参数：文件路径，输出目录
        import_file_path = state.get("import_file_path", "")
        file_dir = state.get("file_dir", "")

        # 校验文件是否存在(非空判断)
        if not import_file_path:
            raise ValidationError("输入文件不存在", self.name)

        import_file_path_obj = Path(import_file_path)

        if not import_file_path_obj.exists():
            raise FileProcessingError("输入文件路径不存在", self.name)

        if not file_dir:
            file_dir = import_file_path_obj.parent  # 如果输出路径不存在，就用输入文件的父路径作为输出路径。

        # 标准输出目录
        file_dir_path_obj = Path(file_dir)
        self.logger.info(f"上传文件的路径:{import_file_path}")
        self.logger.info(f"输出的目录:{file_dir}")

        # 返回 输出文件以及输出目录的标准path
        return import_file_path_obj, file_dir_path_obj

    def _execute_mineru(self, import_file_path_obj, file_dir_path_obj) -> Tuple[int, str]:
        self.log_step("step2", "执行MinerU解析PDF")
        # mineru -p E:\note\万用表RS-12的使用.pdf -o D:\Cache\python_workspace\shopkeeper_brain\knowledge\temp_dir --backend pipeline

        proc = subprocess.Popen(
            args=["mineru",
            "-p",
            str(import_file_path_obj),
            "-o",
            str(file_dir_path_obj),
            "--backend", "pipeline",
            "--source", "local"],
            stdout=subprocess.PIPE,  # 捕获标准输出
            stderr=subprocess.STDOUT,  # 合并错误到标准输出
            text=True,
            encoding="utf-8",
            errors="replace",  # 遇到乱码时替换
            bufsize=1,  # 行缓冲，实时输出
        )

        output_lines = []
        for line in proc.stdout:
            output_lines.append(line)
            self._print_subprocess_line(line.rstrip())

        processed_code = proc.wait()

        return processed_code, "".join(output_lines)

    def _print_subprocess_line(self, line: str):
        """打印子进程输出行"""
        self.logger.info(line)

    def _get_md_paths(self, import_file_path_obj: Path, file_dir_path_obj: Path) -> str:
        """生成md文件路径"""
        file_name = import_file_path_obj.stem  # 不带扩展名

        md_path = file_dir_path_obj / file_name / "auto" / f"{file_name}.md"

        return str(md_path)


# ================================================================== #
#                        测试                                        #
# ================================================================== #
if __name__ == "__main__":
    setup_logging()
    import_file_path = "E:\\note\\万用表RS-12的使用.pdf"
    file_dir = "D:\\Cache\\python_workspace\\shopkeeper_brain\\knowledge\\temp_dir"
    state = {
        "is_pdf_read_enabled": True,
        "is_md_read_enabled": False,
        "import_file_path": import_file_path,
        "file_dir": file_dir
    }

    pdfToMdNode = PdfToMdNode()

    processed_state = pdfToMdNode(state)  # __call__ -> process()

    # entry.process(state)

    print(json.dumps(processed_state, indent=4, ensure_ascii=False))
