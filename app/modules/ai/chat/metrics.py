"""对话运行时指标回调。"""

from langchain_core.callbacks import BaseCallbackHandler


class ModelCallCounter(BaseCallbackHandler):
    """统计实际发起的对话模型调用次数（不依赖网关返回 usage_metadata）。"""

    def __init__(self) -> None:
        self.calls = 0

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        self.calls += 1
