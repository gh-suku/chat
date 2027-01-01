"""Launch a single-origin local PIXIR Chat UI + FastAPI backend for testing outputs.

Serves the exact zero-build ``web/public`` UI at ``http://127.0.0.1:8000/`` and mounts
the FastAPI inference API at ``/api`` so SSE streaming works with zero CORS/Worker setup.

Examples:
    python scripts/run_local_chat.py
    python scripts/run_local_chat.py --revision v0.1-base --port 8001
    python scripts/run_local_chat.py --model-dir path/to/hf_v0_2_instruct --attn-backend sdpa
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pixir.api.app import APIConfig, create_app  # noqa: E402

DEFAULT_WEB_DIR = REPO_ROOT / "web" / "public"


def build_local_app(
    engine: Any | None,
    *,
    web_dir: Path = DEFAULT_WEB_DIR,
    request_timeout_s: float = 60.0,
) -> FastAPI:
    """Mount ``pixir.api.app`` under ``/api`` and static ``web/public`` at ``/``."""
    resolved_web = Path(web_dir).resolve()
    if not (resolved_web / "index.html").is_file():
        raise FileNotFoundError(f"Expected web UI at {resolved_web / 'index.html'}.")

    api_app = create_app(
        engine=engine,
        cfg=APIConfig(
            cors_origins=("http://127.0.0.1:8000", "http://localhost:8000"),
            backend_shared_secret=None,
            enable_search_endpoint=False,
            request_timeout_s=request_timeout_s,
        ),
    )
    root = FastAPI(title="PIXIR Local Chat", docs_url=None, redoc_url=None)
    root.mount("/api", api_app)
    root.mount("/", StaticFiles(directory=str(resolved_web), html=True), name="web")
    return root


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local PIXIR Chat UI + FastAPI server.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--model-dir", default=None, help="Local HF-format model directory.")
    src.add_argument("--hf-repo", default="Sudhanshuu/pixir-4180k", help="Hugging Face repo ID.")
    parser.add_argument("--revision", default="v0.2-instruct", help="HF tag/revision to load.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--attn-backend", default="manual", choices=("manual", "sdpa"))
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default localhost only).")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--web-dir", type=Path, default=DEFAULT_WEB_DIR)
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import torch
    import uvicorn

    from pixir.inference.engine import PIXIREngine

    args = _parse_args(argv)
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    if args.model_dir:
        print(f"Loading local model from {args.model_dir} (device={args.device}, dtype={args.dtype})...", flush=True)
        engine = PIXIREngine.from_local(args.model_dir, device=args.device, dtype=dtype, version_tag="local")
    else:
        print(
            f"Loading {args.hf_repo} @ {args.revision} from Hugging Face Hub "
            f"(device={args.device}, dtype={args.dtype})...",
            flush=True,
        )
        engine = PIXIREngine.from_hf(args.hf_repo, revision=args.revision, device=args.device, dtype=dtype)

    engine.model.set_attn_backend(args.attn_backend)
    info = engine.health_info()
    print(
        f"Ready: {info['model_name']} @ {info['version']} | device={info['device']} "
        f"| dtype={info['dtype']} | attn={args.attn_backend} | params={info['total_params']}",
        flush=True,
    )
    print(f"Open in browser: http://{args.host}:{args.port}", flush=True)

    app = build_local_app(engine, web_dir=args.web_dir, request_timeout_s=args.timeout)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
