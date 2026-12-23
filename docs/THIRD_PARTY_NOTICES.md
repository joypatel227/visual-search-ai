# Third-Party Notices & Attribution

This document lists third-party open-source frameworks, Python libraries, Node.js packages, bundled fonts, CLI media tools, and local pretrained model artifacts used in **Visual Search AI**.

> **Project Source License Status**: No repository-wide source-code license (`LICENSE` file) has been applied automatically on behalf of the project author. Select an explicit license (e.g., MIT or Apache-2.0) prior to public release.

## 1. Pretrained AI Model Artifacts (Cached Offline in `storage/models/`)

| Model | Identifier & Pinned Revision | Origin / Citation | License |
|---|---|---|---|
| **OpenAI CLIP ViT-B/32** | `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`) | OpenAI CLIP (Radford et al., 2021), mirrored on Hugging Face Hub | **MIT** |
| **RT-DETR R18vd** | `PekingU/rtdetr_r18vd` (`ac77a11ff0170a41b771c03264987f8ce2b0d753`) | PekingU RT-DETR (Lv et al., 2023), mirrored on Hugging Face Hub | **Apache-2.0** |

## 2. Bundled Frontend Fonts (Zero External Network Requests)

| Font Software | Package | Copyright / Attribution | License |
|---|---|---|---|
| **Inter** | `@fontsource/inter` (`5.2.8`) | Copyright 2016 The Inter Project Authors | **SIL Open Font License v1.1 (OFL-1.1)** |
| **JetBrains Mono** | `@fontsource/jetbrains-mono` (`5.2.8`) | Copyright 2020 The JetBrains Mono Project Authors | **SIL Open Font License v1.1 (OFL-1.1)** |

## 3. Core Backend & ML Python Dependencies

- **FastAPI** (`0.141.1`) — MIT License
- **Starlette** / **Uvicorn** (`0.52.1`) — BSD-3-Clause
- **Pydantic** (`2.12.3`) & **pydantic-settings** (`2.15.0`) — MIT License
- **SQLAlchemy** (`2.0.51`) & **Alembic** (`1.20.1`) — MIT License
- **PyTorch** (`2.13.0+cpu`) — BSD-3-Clause
- **Hugging Face `transformers`** (`5.14.1`), **`huggingface-hub`** (`1.27.0`), **`safetensors`** (`0.8.0`), **`tokenizers`** (`0.22.2`) — Apache-2.0 License
- **NumPy** (`2.2.6`), **Pandas** (`2.3.2`), **Scikit-learn** (`1.7.1`) — BSD-3-Clause
- **Pillow** (`11.3.0`) — HPND / MIT-CMU License
- **Matplotlib** (`3.10.6`, PSF-based) & **Plotly** (`6.3.0`, MIT License) — evaluation/chart utilities
- **OpenCV** (`4.12.0.88`, Apache-2.0), **`psutil`** (`7.0.0`, BSD-3-Clause), **`python-multipart`** (`0.0.32`, Apache-2.0), **`python-dotenv`** (`1.2.2`, BSD-3-Clause)
- **Pytest** (`8.4.2`, MIT), **`httpx`** (`0.28.1`, BSD-3-Clause), **Ruff** (`0.17.8`, MIT)

## 4. Core Frontend Node.js Packages (`frontend/package.json`)

- **Next.js** (`16.5.3`), **React** (`19.2.4`), **React DOM** (`19.2.4`), **Tailwind CSS** (`4.1.18`), **`@tanstack/react-query`** (`5.90.5`), **Zustand** (`5.0.11`), **`@radix-ui/react-*`**, **Recharts** (`3.7.0`), **Zod** (`4.1.12`), **`react-hook-form`** (`7.71.1`), **Motion** (`12.23.24`), **`clsx`**, **`tailwind-merge`** — MIT License
- **Lucide Icons** (`lucide-react` `0.560.0`) — ISC License
- **Vitest** (`3.2.7`), **TypeScript** (`5.9.3`, Apache-2.0), **ESLint** (`9.39.0`, MIT), Testing Library (`MIT`)

## 5. System & Media Binaries

- **SQLite** (bundled with Python `3.13.7`, FTS5 compiled) — Public Domain Dedication
- **FFmpeg & FFprobe** (`9.0.1-full_build` by Gyan.dev) — Invoked cleanly via external subprocesses (`shell=False`, local `file` protocol whitelist); check your installed distribution build (`LGPL v2.1+` / `GPL v3+`) when redistributing binaries.

