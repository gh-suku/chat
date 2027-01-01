"""Cross-platform local/Google Drive workspace resolver and device detection."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

try:
    import torch
except ImportError:  # pragma: no cover - optional fallback for minimal environments
    torch = None  # type: ignore[assignment]

DEFAULT_COLAB_DRIVE_DIR = "/content/drive/MyDrive/chatPixir"
_WINDOWS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_VALID_ENVS = {"", "local", "colab", "test", "prod", "production"}
_VALID_DEVICE_PREFS = {"auto", "cpu", "cuda", "mps"}


@dataclass(frozen=True)
class WorkspacePaths:
    """Resolved workspace directories for local or Google Colab/Drive runs."""

    mode: str
    repo_root: PurePath
    workspace_root: PurePath

    @property
    def data_dir(self) -> PurePath:
        return self.workspace_root / "data"

    @property
    def checkpoints_dir(self) -> PurePath:
        return self.workspace_root / "checkpoints"

    @property
    def artifacts_dir(self) -> PurePath:
        return self.workspace_root / "artifacts"

    @property
    def logs_dir(self) -> PurePath:
        return self.workspace_root / "logs"

    def ensure_exists(self) -> None:
        """Create workspace output subdirectories on the local filesystem."""
        for directory in (
            self.data_dir,
            self.checkpoints_dir,
            self.artifacts_dir,
            self.logs_dir,
        ):
            Path(str(directory)).mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DeviceInfo:
    """Detected PyTorch compute device summary."""

    device: str
    cuda_available: bool
    mps_available: bool
    device_name: str
    total_memory_mb: float | None
    torch_version: str | None


def parse_path(raw: str | PurePath, platform_name: str | None = None) -> PurePath:
    """Parse a path string into ``PureWindowsPath`` or ``PurePosixPath``.

    Explicit Windows drive/UNC paths (e.g. ``C:\\GitHub\\chat``) always become
    ``PureWindowsPath`` and leading-slash paths (e.g. ``/content/drive/...``)
    always become ``PurePosixPath``, regardless of the host OS.
    """
    if isinstance(raw, PurePath):
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"Path must be a str or PurePath, got {type(raw).__name__}.")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Path must be a non-empty string.")
    if _WINDOWS_PATH_RE.match(cleaned):
        return PureWindowsPath(cleaned)
    if cleaned.startswith("/"):
        return PurePosixPath(cleaned)
    os_name = platform_name if platform_name is not None else os.name
    if os_name == "nt":
        return PureWindowsPath(cleaned)
    return PurePosixPath(cleaned)


def is_colab_env(env: Mapping[str, str] | None = None) -> bool:
    """Return True if environment variables indicate a Google Colab runtime."""
    active_env = os.environ if env is None else env
    pixir_env = active_env.get("PIXIR_ENV", "").strip().lower()
    if pixir_env not in _VALID_ENVS:
        raise ValueError(
            f"Unsupported PIXIR_ENV value {pixir_env!r}; expected one of {sorted(_VALID_ENVS - {''})}."
        )
    return (
        pixir_env == "colab"
        or "COLAB_RELEASE_TAG" in active_env
        or "COLAB_GPU" in active_env
    )


def resolve_workspace_paths(
    repo_root: str | PurePath | None = None,
    drive_dir: str | PurePath | None = None,
    env: Mapping[str, str] | None = None,
    platform_name: str | None = None,
) -> WorkspacePaths:
    """Resolve repo and artifact/checkpoint paths for local or Colab/Drive mode.

    Precedence for ``workspace_root``:
    1. Explicit ``drive_dir`` argument (switches mode to ``"colab"``).
    2. ``PIXIR_DRIVE_DIR`` env var (switches mode to ``"colab"``).
    3. If running in Colab (``is_colab_env``), ``DEFAULT_COLAB_DRIVE_DIR``.
    4. ``PIXIR_WORKSPACE_DIR`` env var (local mode).
    5. ``repo_root`` (local mode).
    """
    active_env = os.environ if env is None else env
    in_colab = is_colab_env(active_env)

    default_repo_root = Path(__file__).resolve().parents[3]
    parsed_repo = (
        parse_path(default_repo_root, platform_name=platform_name)
        if repo_root is None
        else parse_path(repo_root, platform_name=platform_name)
    )

    env_drive = active_env.get("PIXIR_DRIVE_DIR", "").strip()
    env_workspace = active_env.get("PIXIR_WORKSPACE_DIR", "").strip()

    if drive_dir is not None:
        return WorkspacePaths(
            mode="colab",
            repo_root=parsed_repo,
            workspace_root=parse_path(drive_dir, platform_name=platform_name),
        )
    if env_drive:
        return WorkspacePaths(
            mode="colab",
            repo_root=parsed_repo,
            workspace_root=parse_path(env_drive, platform_name=platform_name),
        )
    if in_colab:
        return WorkspacePaths(
            mode="colab",
            repo_root=parsed_repo,
            workspace_root=PurePosixPath(DEFAULT_COLAB_DRIVE_DIR),
        )
    if env_workspace:
        return WorkspacePaths(
            mode="local",
            repo_root=parsed_repo,
            workspace_root=parse_path(env_workspace, platform_name=platform_name),
        )
    return WorkspacePaths(
        mode="local",
        repo_root=parsed_repo,
        workspace_root=parsed_repo,
    )


def detect_device(prefer: str = "auto") -> DeviceInfo:
    """Detect the active PyTorch compute device (CUDA, MPS, or CPU)."""
    choice = prefer.strip().lower()
    if choice not in _VALID_DEVICE_PREFS:
        raise ValueError(
            f"Unsupported device preference {prefer!r}; expected one of {sorted(_VALID_DEVICE_PREFS)}."
        )

    if torch is None:
        if choice != "auto" and choice != "cpu":
            raise RuntimeError(f"Requested device {choice!r}, but PyTorch is not installed.")
        return DeviceInfo(
            device="cpu",
            cuda_available=False,
            mps_available=False,
            device_name="CPU",
            total_memory_mb=None,
            torch_version=None,
        )

    cuda_avail = bool(torch.cuda.is_available())
    mps_backend = getattr(torch.backends, "mps", None)
    mps_avail = bool(mps_backend is not None and mps_backend.is_available())
    torch_ver = str(torch.__version__)

    if choice == "cuda":
        if not cuda_avail:
            raise RuntimeError("Requested device 'cuda', but CUDA is not available.")
        selected = "cuda"
    elif choice == "mps":
        if not mps_avail:
            raise RuntimeError("Requested device 'mps', but MPS is not available.")
        selected = "mps"
    elif choice == "cpu":
        selected = "cpu"
    else:
        if cuda_avail:
            selected = "cuda"
        elif mps_avail:
            selected = "mps"
        else:
            selected = "cpu"

    if selected == "cuda":
        props = torch.cuda.get_device_properties(0)
        name = str(props.name)
        mem_mb: float | None = round(props.total_memory / (1024**2), 2)
    elif selected == "mps":
        name = "Apple MPS"
        mem_mb = None
    else:
        name = "CPU"
        mem_mb = None

    return DeviceInfo(
        device=selected,
        cuda_available=cuda_avail,
        mps_available=mps_avail,
        device_name=name,
        total_memory_mb=mem_mb,
        torch_version=torch_ver,
    )
