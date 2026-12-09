# 边缘部署（选修，不设章节）

**结论**：ONNX / TFLite / GGUF 属于部署集成，依赖外部工具链，**不作为课程章节**，也不做验收。
本页只说明"想练的话该接哪些已有内容"，避免路线图上的这一项悬空。

## 为什么不设章节

- 工具链版本漂移快，无法保证 `make smoke` 稳定；
- 与 Step 15（量化）、Step 17（服务）大量重叠，单独开章会重复；
- v1 已明确放弃 ONNX 导出，不承诺跨平台一致性。

## 已有可复用的部分

| 环节 | 现成材料 |
|---|---|
| 量化 | `step15/quant_utils.py`（int8 / NF4）、`quantize_ptq.py` |
| 推理服务 | `step17/server.py`、`bench.py`（p50/p95、吞吐） |
| 端到端验收 | `step23/pipeline.py` + `report.md` |
| 性能口径 | `docs/research/device-parity.md`（同权重 CPU/GPU 数值差） |

## 选修练习（无验收）

1. 用 `torch.onnx.export` 导出 `step23` 的 SFT 模型，对比 PyTorch 与 ONNX Runtime 的延迟；
2. 用 `llama.cpp` 的 `convert_hf_to_gguf.py` 转 int8，记录 CPU 推理 tok/s；
3. 报告三组数字：延迟、内存、与 PyTorch 输出的 top-1 一致率。

## 边界

这些练习的结果受工具链版本影响，**不进入课程评分**，也不写成"跨端一致性 <5%"之类的承诺。
