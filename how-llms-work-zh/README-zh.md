# 大语言模型如何工作（中文版）

基于 [ynarwal/how-llms-work](https://github.com/ynarwal/how-llms-work) 的中文翻译版本，保留原版交互式可视化与页面结构。

**原文：** https://ynarwal.github.io/how-llms-work/

## 本地预览

```bash
cd how-llms-work-zh
python3 -m http.server 8080
```

浏览器打开 http://localhost:8080

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `index.html` | 中文版主页面 |
| `main.js` | 交互逻辑（UI 文案已中文化） |
| `style.css` | 样式（含 Noto Sans SC 中文字体） |
| `index.html.orig` / `main.js.orig` | 英文原版备份 |
| `translate_v2.py` | 翻译脚本，可从原版重新生成 |

## 说明

- 演示中的英文示例（如 BPE 分词、Token 采样、维基百科记忆片段）保留英文，以匹配原版教学意图。
- 第二、三部分（`how-to-use-llms/`、`neural-networks/`）仍为英文原版。
