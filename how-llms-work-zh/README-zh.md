# 大语言模型如何工作（中文版）

基于 [ynarwal/how-llms-work](https://github.com/ynarwal/how-llms-work) 的中文翻译，保留原版交互式可视化与页面结构。

**原文：** https://ynarwal.github.io/how-llms-work/

## 三部分结构

| 部分 | 路径 | 内容 |
| --- | --- | --- |
| 第一部分 | `index.html` | LLM 如何工作（预训练、分词、RAG、安全等） |
| 第二部分 | `how-to-use-llms/index.html` | 如何使用 LLM（搜索、思考模型、代码、智能体等） |
| 第三部分 | `neural-networks/index.html` | 神经网络从零实现（micrograd、反向传播） |

## 本地预览

```bash
cd how-llms-work-zh
python3 -m http.server 8080
```

- 第一部分：http://localhost:8080/
- 第二部分：http://localhost:8080/how-to-use-llms/
- 第三部分：http://localhost:8080/neural-networks/

## 重新生成翻译

```bash
python3 apply_i18n.py                    # 第二、三部分（从 *.orig 应用 replacements.py）
python3 translate_v2.py                  # 第一部分
```

## 说明

- 演示中的英文示例（BPE 分词、Token 采样、代码片段等）部分保留英文，以匹配原版教学意图。
- `transcript.txt` 等附属文件仍为英文原版。
