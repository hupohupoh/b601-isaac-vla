# 本机中转模型存储

2026-11-11：A800 服务器无法直连 Hugging Face，因此采用本机下载、SCP 转运。

最初使用 C 盘工程默认 `models` 路径，未在大型权重下载前核算完整空间；后续发现 C 盘不足，暂停了本项目全部模型写入，再迁移存储。

- 实际模型目录：`D:\sirui_pj\b601_isaac_vla\models`。
- 后续大型依赖 wheel 的中转目录：`D:\sirui_pj\b601_isaac_vla\cache\wheels`，用于解决服务器 PyPI 速度过低；下载后核对官方 PyPI SHA256，再转运至本项目远端 cache。
- 原逻辑目录：`C:\Users\kiki\Documents\ChatGPT\rebot\sirui_pj\b601_isaac_vla\models`，现在为指向上述目录的 Windows junction。
- 迁移记录：`reports/model_storage.json`。迁移前先核对源目录在当前工程内，目标为不存在的新目录；跨盘移动后逐项核验 27 个文件长度，共 6,494,691,813 bytes。未删除或移动任何其他项目文件。
- 后续下载先检查 `Path.resolve()` 和实际 D 盘空闲空间；权重与 `.incomplete` 文件都必须在 D 盘模型目录内。固定版本完整下载后仍需核验官方长度与 SHA256，部分文件不能作为完成证据。
- 小型终端认证缓存保留在工程 `cache/huggingface`，不复制凭证到 A800。模型及缓存均被 Git 忽略。
- 远端模型目录仍为 `/data/user/wangminghang/sirui_pj/b601_isaac_vla/models`，不受本机 junction 影响。
