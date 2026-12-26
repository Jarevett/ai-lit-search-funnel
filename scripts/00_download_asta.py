# -*- coding: utf-8 -*-
"""下载公开真实数据集：Asta Interaction Dataset (AI2, allenai/asta-user-interactions)

数据来源
--------
- Hugging Face: https://huggingface.co/datasets/allenai/asta-user-interactions
- 论文: Haddad et al. (2026), "Understanding Usage and Engagement in AI-Powered
  Scientific Research Tools: The Asta Interaction Dataset", arXiv:2602.23335.
- 公开文件覆盖 2025-02-25 至 2025-08-27（UTC）；由 AI2 的 ScholarQA (sqa) 与
  Paper Finder (pf) 两个真实部署的 AI 科研工具的用户 opt-in 交互日志组成。
- 许可: ODC-BY 1.0（数据）；本仓库代码为 MIT。

说明
----
原始 Parquet 共约 630MB，不提交到 Git（见 .gitignore）。运行本脚本下载到 data/real/，
然后用 scripts/01_build_db.py 转为 SQLite 并做后续分析。
国内网络可设置环境变量 HF_ENDPOINT=https://hf-mirror.com 使用镜像。
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "real"
REPO_ID = "allenai/asta-user-interactions"
REVISION = "main"

# 文件名: (字节数, SHA-256) —— 2026-12-26 下载后本地实测
FILES = {
    "optin_queries_anonymized.parquet": (
        49593430,
        "dc4274790a360783c53844b5b54323c8b76671bc7df4840df2d7e6592c018b21",
    ),
    "pf_shown_results_anonymized.parquet": (
        496908465,
        "86d8d2ac1165694b9475406e317c30135db899ba4c2fda24bc2c9b915f71fe15",
    ),
    "s2_link_clicks_anonymized.parquet": (
        7309558,
        "c71352e86ad5dc4ef2e138c4a9ccc6973a599c892d0ac38950dda487c1f38561",
    ),
    "section_expansions_anonymized.parquet": (
        16145242,
        "573e1b890b70645f751183d78d4f279236fb980e9ba42ca8211691890307915f",
    ),
    "report_corpus_ids_anonymized.parquet": (
        41601025,
        "9d58f8df333d354f8e9f312791d1a73c9c33a197053fd95f2f82f283c97f4a37",
    ),
    "report_section_titles_anonymized.parquet": (
        25708010,
        "e961e9cb9ae904d1f953a33214f429fca4ff749b52e660c072c95c13acbbbed8",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid(path: Path, size: int, digest: str) -> bool:
    return path.exists() and path.stat().st_size == size and sha256(path) == digest


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    print(f"source: {endpoint}/datasets/{REPO_ID} (revision={REVISION})")
    print("license: ODC-BY 1.0 | paper: arXiv:2602.23335")
    failed = []
    for name, (size, digest) in FILES.items():
        dst = RAW / name
        if is_valid(dst, size, digest):
            print(f"[skip] {name} ({size/1e6:.1f} MB, sha256 ok)")
            continue
        url = f"{endpoint}/datasets/{REPO_ID}/resolve/{REVISION}/data/{name}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        print(f"[get ] {name} ({size/1e6:.1f} MB) ...", flush=True)
        try:
            with requests.get(url, stream=True, timeout=120, allow_redirects=True) as r:
                r.raise_for_status()
                done = 0
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
                            done += len(chunk)
            if done != size or sha256(tmp) != digest:
                raise RuntimeError(f"checksum/size mismatch: got {done} bytes")
            tmp.replace(dst)
            print(f"[ ok ] {name}")
        except Exception as e:  # noqa: BLE001
            failed.append((name, str(e)))
            print(f"[fail] {name}: {e}", file=sys.stderr)
            if tmp.exists():
                tmp.unlink()
    if failed:
        print("\n失败文件（可重试，或设置 HF_ENDPOINT=https://hf-mirror.com）：", file=sys.stderr)
        for n, e in failed:
            print(f" - {n}: {e}", file=sys.stderr)
        sys.exit(1)
    print("\n全部 6 个 Parquet 校验通过，位于 data/real/。下一步：python scripts/01_build_db.py")


if __name__ == "__main__":
    main()