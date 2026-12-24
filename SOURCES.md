# 来源与分工

项目初版由 OpenAI Codex 按作品集需求生成，包含实现、测试、课程素材和说明。Git 作者是仓库维护账号。指标来自合成样例，不代表任何企业或真实课程的表现。

- [HKUDS/VideoRAG](https://github.com/HKUDS/VideoRAG) 启发了时间定位问题。这里另写了 CPU 抽帧、双通道证据检索和引用核对流程，没有移植其视频知识图谱或复用其数据。
- [PyAV](https://github.com/PyAV-Org/PyAV) 解码并生成静音演示。[RapidOCR](https://github.com/RapidAI/RapidOCR) 从画面识别文字。样例字幕单独编写，没有语音转写。
- [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 的 [Xenova ONNX 版本](https://huggingface.co/Xenova/bge-small-zh-v1.5) 单独下载，模型权重不入库。推理只用 CPU。
- 可选模型选择器使用[火山方舟 Chat API](https://www.volcengine.com/docs/82379/1494384)。只在明确指定 --live 时发送问题和最多三段文字。
