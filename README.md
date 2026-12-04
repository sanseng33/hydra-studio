# Hydra Drama Pipeline (`hydra`)

新一代全栈统一 AI 真人短剧制片管线（Single Source of Truth）：

- **零盘符与跨环境同构**：纯 HTTP 与任意云端 Linux GPU 容器（RunPod / AutoDL / Vast / Docker）或本机 Windows ComfyUI 通信（`GET /object_info` 模型路径斜杠自适应 + SHA256 内容寻址 `/upload/image` 音画上传）。
- **Audio-First 帧级对齐内核（Stage 2）**：先调用 T8 合成真实干声并切静音，再递推句级时刻、向上对齐 MiniMax H3 `17k + 5` 潜空间帧网格，组装采样点严格等于 `frames / 24.0` 的 `32kHz` 立体声母轨。
- **Qwen-Image-Edit-2511 9:16 分镜首帧合成层（Stage 3）**：三图融合「场景空镜底板 + 角色 A/B 对应角度净衣高清图」直出同色温首帧并生成全集故事板预览图（`storyboard_sheet.png`），配合最多 2 跳 `carry` 与 CIE LAB 光度/黄偏守卫，根除灰底棚拍首帧坍缩闪光。
- **多槽 FastH3-OmniRef + NAG 原生音画同出单路线（Stage 4）**：全剧单引擎统一 `<Picture 1>`（实景首帧）+ `<Picture 2..3>`（双角色高清特写卡）+ `<Audio 1>: fully_copy`，强制注入 `MiniMaxH3SigmaShift(12.0, 3.0)` 与 `NAGuidance` 注意力负向排斥，消除黄色闪光/闪电伪影、跨镜换脸与闭嘴配音。
- **五维本地质检自愈与母带成片（Stage 5 & 6）**：本地 CIE LAB 黄闪突变检测 + OCR 无字检测 + 512d ArcFace 双人去重匹配 + `48kHz` 零累积漂移母带混音（无损干声回贴 + VO + BGM 自动侧链闪避 + `-14 LUFS` 响度标准化 + 独立 `.srt` 字幕）。

## 核心命令速查

```bash
# 1. 安装基础与开发依赖（如需本地视频合成/OCR/人脸校验可加 --extra media --extra vision）
uv sync --extra dev

# 2. 查看云端/新算力机所需模型清单，或一键导出新 GPU 容器模型拉取脚本
uv run hydra models list
uv run hydra models bootstrap-script --comfy-dir /workspace/ComfyUI > provision_models.sh

# 3. 对任意远程/本地 ComfyUI 算力机执行启动预检（节点校验、斜杠自适应、8步未蒸馏防呆）
uv run hydra preflight --url https://your-gpu-host:8188

# 4a. 从小说/剧本直接通过 LLM 编译 HydraEpisodeSpec v1（需设置 HYDRA_LLM_API_KEY）
uv run hydra compile story_ep1.md -o runs/ep1/episode_spec.json

# 4b. 或将旧版 short-drama-studio 导出的 JSON 包无损清洗升级为 HydraEpisodeSpec v1
uv run hydra import-studio legacy_pack.json -o runs/ep1/episode_spec.json

# 5. 检查求解后的 Audio-First 17k+5 帧数、模态路由与连续性锚点
uv run hydra inspect runs/ep1/episode_spec.json

# 6. 分阶段先跑到 Stage 3（几分钟内产出真实配音 + 全集 9:16 故事板首帧拼图供人工审片）
uv run hydra run runs/ep1/episode_spec.json --run-dir runs/ep1 --url https://your-gpu-host:8188 --until-stage s3_keyframe

# 7. 审片通过后一键续跑 Stage 4–6 直出最终有声成片 MP4 + 独立 SRT（自动复用前序缓存）
uv run hydra run runs/ep1/episode_spec.json --run-dir runs/ep1 --url https://your-gpu-host:8188 --bgm bgm.wav
```
