<div align="center">

# Porgan

**多 DAW 自动 Bus 编组、色彩同步、BPM/调性检测、曲式标记、自动 Gain-Staging、节拍网格静音剪辑与分轨工程生成器**

[![Release](https://img.shields.io/badge/Release-v2.3.0-60CDFF?style=for-the-badge)](https://github.com/Sinh2022/Porgan/releases)
[![Tauri 2.0](https://img.shields.io/badge/Tauri-2.0-24C8DB?style=for-the-badge&logo=tauri&logoColor=white)](https://tauri.app/)
[![WinUI 3](https://img.shields.io/badge/UI-WinUI%203%20Fluent%202-0078D4?style=for-the-badge&logo=windows11&logoColor=white)](https://learn.microsoft.com/windows/apps/winui/winui3/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E9E6B?style=for-the-badge)](../../LICENSE)

[English](../../README.md) · [Tiếng Việt](README.vi.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **简体中文**

<br />

<img src="../images/app-v2-preview.png" alt="Porgan v2.2 — WinUI 3 Fluent Design + Tauri 2.0 Mica" width="880" />

</div>

---

## 简介

**Porgan** 专为混音师与编曲人打造，彻底省去混音前繁琐的轨道分类、编组路由、上色、曲式标记、Gain-Staging 与静音清理工作。只需拖入**已有 DAW 工程**或**分轨 WAV 文件夹**，即可在交互式 **Bus Preview Board** 中预览并微调每条轨道的归属，几秒内导出整洁规范的工程文件。

### 核心特性

- **交互式 Bus 预览面板、自定义 Bus 管理与干净排除轨道 (`×`)**：导出前直观查看各 Bus 分组，支持搜索过滤、拖拽改派、自动隐藏空 Bus、新建自定义 Bus（`+ Add Bus`）、实时重命名和自定义配色，并在整理/新建两种模式下支持点击 **`×`** 直接排除轨道（不会跳转至 Top-Level）。
- **原生 DAW 模板与 9 大类集中设置中心（36 种语言）**：支持从现有 DAW 模板继承路由、Control Room 和 VST/FX 链创建新工程（`engine/core/templates.py`, `DawTemplatesView.tsx`），schema v9 设置中心支持 36 种语言（含 RTL）。
- **13 大乐器 Bus（空组自动清理）**：自动识别并归类至 `DRUM`、`PERCUSSION`、`BASS`、`GUITAR`、`KEY`、`SYNTH`、`STRINGS`、`BRASS`、`WOODWINDS`、`CHOIR`、`WORLD`、`FX` 和 `VOCAL`，自动创建文件夹与编组通道并同步颜色。
- **自动测速 BPM 与调性（Key + Camelot）**：纯 Python DSP 引擎自动识别 WAV 分轨速度与调性，并更新默认速度（`120.0` / `130.0` BPM）工程（支持 `96 kHz` sum-first 重采样）。
- **多轨曲式结构检测、噪声分轨过滤（Module 1）与可选 Hybrid DSP+ML（`v0.5.0`）**：纯 Python A0 DSP（`engine/dsp/structure.py`）在分轨数 `>= 5` 时自动排除 Reference/Full-Mix 与 Reverb/Delay 返回轨并写入原生 Marker。默认关闭的 **`research_only` Hybrid ML** 结合 **`Beat This! small0`**（`engine/dsp/beat_this_onnx.py`）与三输入 **`hybrid_a3_v3_metrical`** ONNX（`engine/dsp/ml_structure.py`）、自适应拍号 **Downbeat-Anchored DP**（`3/4`, `6/8`, `4/4` 等）、软置信度仲裁及空闲时学习手动标记修改的 **Idle Feedback Tracker**（`engine/dsp/feedback_tracker.py`）。
- **AES-256-GCM 内存 Model Vault 与 3FA 验证**：可选研究模型权重在磁盘上加密保存（`model.onnx.enc`），仅在通过 Cloudflare Worker（`services/porgan-auth-worker/`）完成 Email + TOTP + 16 位 Online OTP 验证后才在内存中解密（Windows DPAPI + Ed25519 本地绑定）。
- **8 小节分段自动 Gain-Staging（`-18 LUFS` / `-8 dBFS Peak`）**：基于 ITU-R BS.1770-4 响度测量、FFT K-weighting 与 **Phrase-Safe** 防断音保护，一键完成混音前电平校准。
- **同组对齐 + 节拍网格吸附静音剪辑**：自动切除静音片段，对齐同组乐器切点，吸附至网格并生成 DAW 原生 Fade In/Out。
- **分轨 WAV / AIFF 一键生成 8 种 DAW 工程**：支持多格式转换（`engine/dsp/audio_convert.py`）、自定义输出目录、工程子文件夹及复制 WAV 到 `Audio/`。

---

## 项目目录结构

| 目录 | 说明与主要内容 |
| :--- | :--- |
| [`.github/`](../../.github/) | GitHub 仓库配置、Dependabot 依赖更新规则、Issue 模板与 CI 工作流 |
| [`.github/ISSUE_TEMPLATE/`](../../.github/ISSUE_TEMPLATE/) | 标准化 Bug 反馈（`bug_report.md`）与功能建议（`feature_request.md`）模板 |
| [`.github/workflows/`](../../.github/workflows/) | GitHub Actions 自动化工作流（含 CodeQL 安全扫描 `codeql.yml`） |
| [`apps/`](../../apps/) | 桌面端应用程序根目录 |
| [`apps/desktop/`](../../apps/desktop/) | Tauri 2.0 + WinUI 3 Fluent Design 2 Windows 桌面应用工作区 |
| [`apps/desktop/src/`](../../apps/desktop/src/) | React 19 + TypeScript 前端入口（`App.tsx`、`busCatalog.ts`、`types.ts`、`main.tsx`） |
| [`apps/desktop/src/components/`](../../apps/desktop/src/components/) | 模块化 UI 组件（`BusPreviewBoard`、`ConfigModal`、`GainStageView`、`Sidebar` 等） |
| [`apps/desktop/src/styles/`](../../apps/desktop/src/styles/) | Windows 11 Dark Mica 与 WinUI 3 Fluent Design 2 样式表（`winui3.css`） |
| [`apps/desktop/src-tauri/`](../../apps/desktop/src-tauri/) | Rust / Tauri 2.0 原生外壳工程（`Cargo.toml`、`tauri.conf.json`） |
| [`apps/desktop/src-tauri/src/`](../../apps/desktop/src-tauri/src/) | Rust 后端（`lib.rs`、`main.rs`）：Mica 背景、Sidecar 进程管理、设置持久化与 DAW 启动 |
| [`apps/desktop/src-tauri/capabilities/`](../../apps/desktop/src-tauri/capabilities/) | Tauri 2.0 安全权限声明（`default.json`） |
| [`apps/desktop/src-tauri/icons/`](../../apps/desktop/src-tauri/icons/) | Windows EXE、任务栏及 NSIS 安装包多分辨率图标 |
| [`artifacts/`](../../artifacts/) | ML 清单、校准文件、加密研究模型包（`v0.4.0`, `v0.5.0`）及评估报告（明文 `*.onnx` 已 gitignore） |
| [`assets/`](../../assets/) | 内置 Nuendo/Cubase、FL Studio 工程模板及应用图标 |
| [`docs/`](../../docs/) | 系统架构、编译指南、用户手册、DAW 兼容矩阵、Hybrid ML 报告及多语言文档 |
| [`docs/i18n/`](../../docs/i18n/) | 多语言 README 翻译（Tiếng Việt、日本語、한국어、简体中文） |
| [`docs/images/`](../../docs/images/) | 文档引用的界面预览截图 |
| [`docs/ml/`](../../docs/ml/) | Hybrid DSP+ML 集成与评估报告（[`HYBRID_INTEGRATION_REPORT.md`](../ml/HYBRID_INTEGRATION_REPORT.md)） |
| [`engine/`](../../engine/) | Python 核心 DAW 与音频 DSP 引擎（`cli.py` JSON-Lines Sidecar 入口与 `legacy_gui.py`） |
| [`engine/core/`](../../engine/core/) | 13 类 Bus 分类器、DAW 分发器、工程解析器、分轨生成器、DAW 模板（`templates.py`）与 GitHub 报告器 |
| [`engine/daws/`](../../engine/daws/) | 9 种 DAW 格式原生读写处理器 |
| [`engine/dsp/`](../../engine/dsp/) | 纯 Python DSP（BPM、调性、静音剪辑、曲式＋Module 1 过滤、Gain-Staging、`beat_grid`、`timeline`、`audio_convert`）、可选 Hybrid ML（`beat_this_onnx`、`ml_structure`）、加密 Vault（`ml_vault`）与 Idle Feedback（`feedback_tracker`） |
| [`installer/`](../../installer/) | 传统 WinForms 安装程序源码、图标生成与模板构建脚本 |
| [`scripts/`](../../scripts/) | 可复现的 PowerShell 构建脚本（`build-engine.ps1` 支持 `-IncludeML`/`-IncludeResearchModel`、`build-desktop.ps1`） |
| [`services/porgan-auth-worker/`](../../services/porgan-auth-worker/) | 用于解锁加密 ML 模型的 Cloudflare Worker 3FA 验证服务 |
| [`tests/`](../../tests/) | 自动化测试套件（`test_all.py`、`test_hybrid_ml_integration.py`、`test_vault_crypto_and_flow.py`、`test_feedback_and_downbeat_dp.py`、`test_settings_ts.mjs`、`benchmark_structure.py`） |
| [`tools/ml/`](../../tools/ml/) | 消融实验（`ablate_a0_multitrack.py`）、校准、来源审计、ONNX 导出及 Vault 加密工具 |

---

## 支持的 DAW

Nuendo (`.npr`)、Cubase (`.cpr`)、FL Studio 25 (`.flp`)、Studio One / Bitwig (`.dawproject`)、Ableton Live (`.als`)、REAPER (`.rpp`)、Tracktion Waveform (`.tracktionedit`)、Ardour / Mixbus (`.ardour`)。

## 快速开始与文档

- 前往 [Releases](https://github.com/Sinh2022/Porgan/releases) 下载 **`Porgan_2.3.0_x64-setup.exe`** 安装使用。
- 详细文档：[User Guide](../../docs/USER_GUIDE.md) · [Supported DAWs](../../docs/SUPPORTED_DAWS.md) · [Architecture](../../docs/ARCHITECTURE.md) · [Building](../../docs/BUILDING.md) · [Hybrid ML Report](../ml/HYBRID_INTEGRATION_REPORT.md) · [Security](../../SECURITY.md)
