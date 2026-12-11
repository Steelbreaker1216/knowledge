import json
from pathlib import Path

from knowledge.processor.import_process.base import BaseNode, T, setup_logging
from knowledge.processor.import_process.exceptions import ValidationError
from knowledge.processor.import_process.state import ImportGraphState


class EntryNode(BaseNode):
    """ 入口节点
        根据上传文件后缀，来决定走哪个分支节点：[.pdf,.md]
    """

    name = "entry_node"

    # 实现父类中继承的方法，每个子节点都需要处理自己那一步任务。任务总体日志、任务执行时间等都由父类方法来管理
    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        处理文件类型的检测
        state: ImportGraphState 该节点之前的节点状态
        return: ImportGraphState 该节点处理之后的节点状态
        """

        self.log_step("step1", "获取文件或目录")
        # 1.获取上传文件以及路径
        import_file_path = state.get("import_file_path", "")
        file_dir = state.get("file_dir", "")

        self.log_step("step2", "校验文件是否存在")
        # 2.判断上传文件是否为空
        # 这行代码是抛出一个自定义验证错误，用于处理 import_file_path 为空的情况。
        # ValidationError：自定义异常类（通常继承自Exception）
        if not import_file_path:
            raise ValidationError(f"import_file_path的值为空", self.name)

        # 3.获取文件后缀，并变成小写
        # path.exists()：检查文件或目录是否存在
        path = Path(import_file_path)
        if not path.exists():
            raise ValidationError(f"文件不存在：{import_file_path}", self.name)
        # 获得上传文件后缀
        suffix = path.suffix.lower()

        # 4.判断文件后缀,不同文件类型做不同状态修改
        self.log_step("step3", "判断文件类型")
        if suffix == ".pdf":
            state['is_pdf_read_enabled'] = True
            state['pdf_path'] = import_file_path
        elif suffix == ".md":
            state['is_md_read_enabled'] = True
            state['md_path'] = import_file_path
        else:
            self.logger.debug(f"不支持的文件类型：{import_file_path} ->类型： {suffix}")
            raise ValidationError(f"不支持的文件类型：{import_file_path} ->类型： {suffix}", self.name)

        # 5.获取文件标题   不带扩展名
        file_title = path.stem  # 不带扩展名的文件名

        # 6.更新状态，并返回状态
        state['file_title'] = file_title
        return state

# ================================================================== #
#                        测试                                        #
# ================================================================== #
if __name__ == "__main__":
    setup_logging()
    import_file_path = "E:\\note\\万用表RS-12的使用.pdf"
    file_dir = "D:\\Cache\\python_workspace\\shopkeeper_brain\\knowledge\\temp_dir"
    state = {
# 这就像是开关——初始时所有开关都是关闭的（False），当检测到对应文件类型时，就打开相应的开关（True），让后续程序知道该执行什么操作！
        "is_pdf_read_enabled": False,
        "is_md_read_enabled": False,
        "import_file_path": import_file_path,
        "file_dir": file_dir
    }

    entry = EntryNode()
    # 调用process方法
    processed_state = entry(state)  # __call__ -> process()

    # entry.process(state)

    # 序列化打印  ensure_ascii:不乱码  indent:空几行
    print(json.dumps(processed_state, indent=4, ensure_ascii=False))
