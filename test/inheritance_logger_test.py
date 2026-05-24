"""
测试继承BaseNode的日志记录功能
验证子类可以通过继承获得日志记录能力
"""
from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState
from tool.logger import setup_logging

# 初始化日志系统
setup_logging()


class LoggerInheritanceTest(BaseNode):
    """测试类：验证继承BaseNode后获得的日志记录能力"""

    name: str = "logger_inheritance_test"
    def bbb(self):
        super().__init__()
        # 使用继承的日志记录功能
        self.logger.info("继承的日志记录功能测试成功")
        self.logger.debug("这是调试信息")
        self.logger.warning("这是警告信息")

    def process(self, state: ImportGraphState) -> ImportGraphState:
        raise NotImplementedError


if __name__ == "__main__":
    print("开始测试继承的日志记录功能...")
    test_instance = LoggerInheritanceTest()
    test_instance.bbb()
    print("继承日志记录功能测试完成")