# Kaggle 上传与运行：页面看到的规则 vs CLI 行为

这份文档记录的是**页面/官方文档的实际说法**，以及它如何约束 `push.sh`。
来源：<https://www.kaggle.com/docs/datasets>（2026-12-07 抓取，`/docs/datasets` 无需登录）。

## 页面上的上传流程

Datasets → **New Dataset** → 填写：

| 字段 | 说明 |
|---|---|
| Title | 数据集名称 |
| URL (slug) | 自动由 Title 生成，可改 |
| 数据来源 | 四选一：本机文件/文件夹（拖拽或选择）、远程 URL、**GitHub 仓库**、Notebook 输出 |
| Sharing | 默认 **Private** |
| Licence | 公开数据集才相关；私有可留空 |

关键一句（原文）：

> "To speed up file/folder uploads, try uploading them as a ZIP archive; the contents
> will be unzipped on our side to make them accessible in Notebooks."

以及：

> "Archives are uncompressed on our side so that their contents are accessible in
> Notebooks without requiring users to unzip them."

## 由此确定的 CLI 规则

1. **`--dir-mode zip` 是必须的**。Kaggle CLI 的默认模式（`skip`）只上传顶层文件，
   **静默丢弃目录**：

   ```
   Skipping folder: step12; use '--dir-mode' to upload folders
   ```

   这正是第一次推送失败的原因——代码没上去，但命令退出码是 0。

2. **不需要在 kernel 里解压**。Kaggle 服务端把归档解开，Notebook 看到的是普通目录树
   （`/kaggle/input/<slug>/step23/...`）。`kernel.py` 里保留的"发现 zip 就解压"只是兜底，
   正常路径不会走到。

3. **UI 登录墙**：`/datasets?new=true` 在无登录态时只显示 `Login / Sign Up`。
   所以"用浏览器点 New Dataset"这一步无法在没有会话的情况下自动化，
   命令行必须走 API（`kaggle datasets create/version`），两者最终落到同一套服务端逻辑。

4. **UI 可以直接挂 GitHub 仓库**（第四种来源）。如果仓库是公开的，
   连 dataset 上传都能省掉——kernel 里 `git clone` 即可。当前选择 dataset 是为了
   不依赖仓库公开与代理。

## 网络事实：上传必须走代理

直连 Kaggle 时，API（`datasets list`）是通的，但**签名上传 URL 的 PUT 请求会挂住**：

| 路径 | 结果 |
|---|---|
| 直连 6 字节文件 | 5 分钟停在 `0%`，进程无 I/O 增长 |
| 经 proxychains4 | `100% [00:01] → Upload successful` |

所以 `push.sh` 支持 `KAGGLE_PROXY=1`，把 CLI 整体包进 `proxychains4 -q`
（本机 SOCKS 在 `127.0.0.1:12334`）。判断依据不是"能不能连"，
而是**上传进度条是否前进**——API 能通不代表 blob 能传。

## 校验方法（不消耗 GPU）

```bash
# 数据集建好后，确认目录树真的在
kaggle datasets files <user>/pytorch-ai-tutor-code | head
```
