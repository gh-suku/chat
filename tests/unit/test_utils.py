"""Unit tests for PIXIR seed, logging, path resolver, device, and Colab env notebook."""

from __future__ import annotations

import ast
import json
import logging
import os
import random
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import pytest
import torch

from pixir.utils import paths as paths_mod
from pixir.utils.logging import REDACTED, get_logger, redact_secrets
from pixir.utils.paths import (
    DEFAULT_COLAB_DRIVE_DIR,
    detect_device,
    is_colab_env,
    parse_path,
    resolve_workspace_paths,
)
from pixir.utils.seed import MAX_SEED, seed_worker, set_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_NOTEBOOK = REPO_ROOT / "notebooks" / "00_env_check.ipynb"


def _close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


# --- seed.py ---


def test_set_seed_reproducible_across_repeated_draws() -> None:
    assert set_seed(42) == 42
    draw_a = (
        random.random(),
        float(np.random.rand()),
        torch.rand(4).tolist(),
    )
    assert os.environ["PYTHONHASHSEED"] == "42"

    set_seed(42)
    draw_b = (
        random.random(),
        float(np.random.rand()),
        torch.rand(4).tolist(),
    )
    assert draw_a == draw_b

    set_seed(43)
    draw_c = (
        random.random(),
        float(np.random.rand()),
        torch.rand(4).tolist(),
    )
    assert draw_a != draw_c


@pytest.mark.parametrize("boundary_seed", [0, MAX_SEED])
def test_set_seed_boundary_values_valid(boundary_seed: int) -> None:
    assert set_seed(boundary_seed, deterministic=False) == boundary_seed


@pytest.mark.parametrize("bad_seed", [True, False, 1.5, "42", -1, MAX_SEED + 1])
def test_set_seed_rejects_invalid_values(bad_seed: Any) -> None:
    with pytest.raises(ValueError):
        set_seed(bad_seed)


def test_set_seed_sets_cudnn_deterministic_flags() -> None:
    set_seed(7, deterministic=True)
    if hasattr(torch.backends, "cudnn"):
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False


def test_seed_worker_reproducible() -> None:
    torch.manual_seed(1234)
    seed_worker(0)
    a = (random.random(), float(np.random.rand()))

    torch.manual_seed(1234)
    seed_worker(0)
    b = (random.random(), float(np.random.rand()))
    assert a == b


# --- logging.py ---


@pytest.mark.parametrize(
    ("raw", "secret"),
    [
        ("HF token hf_AbCdEfGhIjKlMnOp123456 leaked", "hf_AbCdEfGhIjKlMnOp123456"),
        ("GH ghp_1234567890abcdef1234567890abcdef", "ghp_1234567890abcdef1234567890abcdef"),
        ("Key sk-abcdefghijklmnop123456", "sk-abcdefghijklmnop123456"),
        ("Header Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"),
        ('{"api_key": "super_secret_value"}', "super_secret_value"),
        ("password=my_secret_pw step=10", "my_secret_pw"),
        ("hf_token=tok_xyz_987654321", "tok_xyz_987654321"),
    ],
)
def test_redact_secrets_masks_tokens_and_keeps_metrics(raw: str, secret: str) -> None:
    sanitized = redact_secrets(raw)
    assert secret not in sanitized
    assert REDACTED in sanitized


def test_redact_secrets_preserves_normal_training_log() -> None:
    line = "step=100 loss=2.3415 lr=3.0e-4 tokens_per_sec=1420.5"
    assert redact_secrets(line) == line


def test_logger_redacts_text_json_traceback_and_env_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_secret = "env_secret_value_abc987"
    monkeypatch.setenv("PIXIR_API_SHARED_SECRET", env_secret)

    # JSON format + % args + exception traceback + file write
    json_log_path = tmp_path / "logs" / "train.jsonl"
    json_logger = get_logger(
        "pixir.test.json",
        level="DEBUG",
        log_file=json_log_path,
        json_format=True,
        extra_secrets=("literal_extra_secret",),
    )
    try:
        json_logger.info("tok=%s extra=%s env=%s", "hf_MockToken987654321", "literal_extra_secret", env_secret)
        try:
            raise RuntimeError(f"boom with api_key=my_exc_secret_123 and {env_secret}")
        except RuntimeError:
            json_logger.exception("caught error")
    finally:
        _close_logger(json_logger)

    lines = json_log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert "hf_MockToken987654321" not in lines[0]
    assert "literal_extra_secret" not in lines[0]
    assert env_secret not in lines[0]
    assert first["message"].count(REDACTED) >= 2
    assert "my_exc_secret_123" not in second["exception"]
    assert env_secret not in second["exception"]
    assert REDACTED in second["exception"]

    # Text format
    text_log_path = tmp_path / "text.log"
    text_logger = get_logger("pixir.test.text", level="INFO", log_file=text_log_path, json_format=False)
    try:
        text_logger.info("Bearer abcdef1234567890")
    finally:
        _close_logger(text_logger)
    text_out = text_log_path.read_text(encoding="utf-8")
    assert "abcdef1234567890" not in text_out
    assert "Bearer [REDACTED]" in text_out


def test_logger_does_not_duplicate_handlers_and_disables_propagate(tmp_path: Path) -> None:
    log_path = tmp_path / "dedup.log"
    log1 = get_logger("pixir.test.dedup", log_file=log_path)
    log2 = get_logger("pixir.test.dedup", log_file=log_path)
    try:
        assert log1 is log2
        assert log2.propagate is False
        assert len(log2.handlers) == 2  # 1 console + 1 file
        log2.info("single line")
    finally:
        _close_logger(log2)
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 1


@pytest.mark.parametrize("bad_level", ["VERBOSE", True, 3.14])
def test_logger_rejects_invalid_level(bad_level: Any) -> None:
    with pytest.raises(ValueError):
        get_logger("pixir.test.bad", level=bad_level)


def test_logger_respects_env_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIXIR_LOG_LEVEL", "warning")
    logger = get_logger("pixir.test.env_level")
    try:
        assert logger.level == logging.WARNING
    finally:
        _close_logger(logger)


# --- paths.py ---


@pytest.mark.parametrize(
    ("raw", "expected_cls"),
    [
        (r"C:\GitHub\chat", PureWindowsPath),
        ("D:/projects/pixir", PureWindowsPath),
        (r"\\server\share\pixir", PureWindowsPath),
        ("/content/drive/MyDrive/chatPixir", PurePosixPath),
        ("/tmp/pixir", PurePosixPath),
    ],
)
def test_parse_path_handles_windows_and_posix(raw: str, expected_cls: type) -> None:
    parsed = parse_path(raw)
    assert isinstance(parsed, expected_cls)


@pytest.mark.parametrize("bad_path", ["", "   ", 123])
def test_parse_path_rejects_invalid_input(bad_path: Any) -> None:
    with pytest.raises(ValueError):
        parse_path(bad_path)


def test_is_colab_env_detection_and_validation() -> None:
    assert is_colab_env({}) is False
    assert is_colab_env({"PIXIR_ENV": "local"}) is False
    assert is_colab_env({"PIXIR_ENV": "colab"}) is True
    assert is_colab_env({"COLAB_RELEASE_TAG": "release-2027"}) is True
    assert is_colab_env({"COLAB_GPU": "0"}) is True
    with pytest.raises(ValueError, match="Unsupported PIXIR_ENV"):
        is_colab_env({"PIXIR_ENV": "mars"})


def test_resolve_workspace_paths_precedence_and_cross_platform() -> None:
    # Default local Windows
    loc = resolve_workspace_paths(repo_root=r"C:\GitHub\chat", env={})
    assert loc.mode == "local"
    assert isinstance(loc.checkpoints_dir, PureWindowsPath)
    assert loc.checkpoints_dir == PureWindowsPath(r"C:\GitHub\chat\checkpoints")

    # Local PIXIR_WORKSPACE_DIR override
    ws = resolve_workspace_paths(
        repo_root=r"C:\GitHub\chat",
        env={"PIXIR_WORKSPACE_DIR": r"D:\pixir_runs"},
    )
    assert ws.mode == "local"
    assert ws.workspace_root == PureWindowsPath(r"D:\pixir_runs")
    assert ws.logs_dir == PureWindowsPath(r"D:\pixir_runs\logs")

    # Colab default uses chatPixir Drive folder
    colab = resolve_workspace_paths(
        repo_root="/content/chat",
        env={"COLAB_RELEASE_TAG": "release-test"},
    )
    assert colab.mode == "colab"
    assert DEFAULT_COLAB_DRIVE_DIR == "/content/drive/MyDrive/chatPixir"
    assert isinstance(colab.workspace_root, PurePosixPath)
    assert colab.data_dir == PurePosixPath("/content/drive/MyDrive/chatPixir/data")
    assert colab.checkpoints_dir == PurePosixPath("/content/drive/MyDrive/chatPixir/checkpoints")
    assert colab.artifacts_dir == PurePosixPath("/content/drive/MyDrive/chatPixir/artifacts")
    assert colab.logs_dir == PurePosixPath("/content/drive/MyDrive/chatPixir/logs")

    # PIXIR_DRIVE_DIR overrides Colab default; explicit drive_dir beats PIXIR_DRIVE_DIR
    env_drive = resolve_workspace_paths(
        repo_root="/content/chat",
        env={"PIXIR_DRIVE_DIR": "/content/drive/MyDrive/custom"},
    )
    assert env_drive.mode == "colab"
    assert env_drive.workspace_root == PurePosixPath("/content/drive/MyDrive/custom")

    explicit = resolve_workspace_paths(
        repo_root="/content/chat",
        drive_dir="/content/drive/MyDrive/explicit",
        env={"PIXIR_DRIVE_DIR": "/content/drive/MyDrive/custom"},
    )
    assert explicit.mode == "colab"
    assert explicit.workspace_root == PurePosixPath("/content/drive/MyDrive/explicit")


def test_workspace_paths_ensure_exists(tmp_path: Path) -> None:
    ws = resolve_workspace_paths(repo_root=tmp_path, env={})
    ws.ensure_exists()
    for subdir in ("data", "checkpoints", "artifacts", "logs"):
        assert (tmp_path / subdir).is_dir()


def test_detect_device_cpu_auto_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu_info = detect_device("cpu")
    assert cpu_info.device == "cpu"
    assert cpu_info.device_name == "CPU"
    assert cpu_info.torch_version == str(torch.__version__)

    auto_info = detect_device("auto")
    assert auto_info.device in {"cpu", "cuda", "mps"}

    with pytest.raises(ValueError, match="Unsupported device preference"):
        detect_device("tpu")

    monkeypatch.setattr(paths_mod.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        detect_device("cuda")


# --- notebooks/00_env_check.ipynb regression test (Fixes #0009 / #0010) ---


def test_env_check_notebook_schema_drive_and_sys_path_guard() -> None:
    nb = json.loads(ENV_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5

    ids = [cell["id"] for cell in nb["cells"]]
    assert len(ids) == len(set(ids))

    code_cells = {
        cell["id"]: "".join(cell["source"])
        for cell in nb["cells"]
        if cell["cell_type"] == "code"
    }
    for cell_id, source in code_cells.items():
        cleaned = "\n".join(ln for ln in source.splitlines() if not ln.lstrip().startswith("!"))
        ast.parse(cleaned, filename=cell_id)

    assert "/content/drive/MyDrive/chatPixir" in code_cells["pixir-01-mount-drive"]
    for cell_id in ("pixir-03-install-deps", "pixir-04-verify-env-gpu"):
        assert "sys.path.insert" in code_cells[cell_id]
        assert "invalidate_caches" in code_cells[cell_id]
