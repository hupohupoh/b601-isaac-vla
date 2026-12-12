# GR00T N1.7 的 Cosmos 下载前置条件

核查日期：2026-11-11。此处是操作记录，不代替模型许可原文。

- 官方模型：https://huggingface.co/nvidia/Cosmos-Reason2-2B
- 官方授权流程：https://huggingface.co/docs/hub/models-gated
- 公开 API：https://huggingface.co/api/models/nvidia/Cosmos-Reason2-2B
- 本次公开元数据：`reports/cosmos_access_metadata.json`。

当前 API 返回 `gated: auto`，模型版本为 `9ce19a195e423419c349abfc86fd07178b230561`。这是接受条件后自动授权的模式，不是人工评审队列。当前额外申请字段只有一个复选框，确认接受 NVIDIA Open Model License、已达到使用地法定成年年龄并有权接受协议；没有学校证明、论文或项目说明字段。官方页面说明会按 NVIDIA 隐私政策处理申请信息。

由用户本人登录 Hugging Face，打开模型页，阅读协议、勾选确认并点击 Submit。当前许可列明 no-charge/royalty-free；下载许可与自行承担的算力、网络费用是不同事项。许可包含使用和再分发条件，应以官方原文为准。

授权后的程序下载需要使用获权账号的凭证。不要把 token 写进聊天、Git、命令行参数或报告；通过终端交互认证或受保护的凭证注入配置。没有读取其他项目的既有凭证，也没有代用户接受协议或提交申请。

用户随后反馈已完成网页同意。由于服务器直连 HF 当前失败，实际采用本机项目独立认证工具：`environments/hf-auth/Scripts/hf.exe`（huggingface_hub 0.36.0）。在 PowerShell 设置本项目 `cache/huggingface` 为 `HF_HOME` 后执行 `hf auth login`，由用户在终端交互输入 token。这个缓存目录已被 Git 忽略。由本机下载、通过 SSH 转运权重，A800 不必保存下载 token。

随后实际核验通过：`reports/cosmos_access_check.json` 记录固定版本受限配置文件下载成功、390 bytes 和 SHA256。用户反馈在认证提示中选择了保存 Git 凭证；这是用户的交互选择，不影响当前 SDK 下载，不需要重做登录。项目没有读取或打印原始 token，也没有执行 Git 凭证清理或注销。

官方 GR00T 当前代码不仅加载 Cosmos 的处理器，也构造其骨干权重；基础 GR00T 仓库公开并不足以绕过这项依赖。另有独立网络问题：本机可以访问 HF 元数据，A800 服务器直连 HF 当前失败。账号获权后仍需单独验证下载链路。

等待授权期间继续公开 SmolVLA 的 P0 模型运行核验。任何合成输入前向测试都只证明模型运行，不证明已经适配 B601 或完成抓放。
