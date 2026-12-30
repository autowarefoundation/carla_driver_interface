"""``carla-driver-interface alpasim run``: a policy in alpasim, from one driver file.

``build-image`` and ``wizard-config`` are the steps; this runs them all, from a YAML
file that lives with the policy and says what the run needs::

    policy: my_policy.driver:MyPolicy
    install: [./my_policy]

It sets up alpasim, downloads the file's ``files`` (weights, say), builds the policy's
image, writes the wizard's ``driver=<name>`` config and starts the wizard. alpasim is
not on PyPI, and its wizard mounts its own source tree into the containers it starts,
so it cannot be a dependency: the command keeps a checkout of a fixed commit instead,
made on first use.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from .alpasim import (
    DEFAULT_BASE_IMAGE,
    ImageSpec,
    WizardDriverConfig,
    build_image,
    default_context_dir,
    write_wizard_config,
)

__all__ = [
    "ALPASIM_COMMIT",
    "DEFAULT_SCENE",
    "DriverFile",
    "RemoteFile",
    "RunError",
    "fetch",
    "load_driver_file",
    "prepare_alpasim",
    "run",
]

logger = logging.getLogger(__name__)

ALPASIM_REPO = "https://github.com/NVlabs/alpasim.git"
#: The alpasim revision the generated config is tested against.
ALPASIM_COMMIT = "affc2eab209fa43bdfa2f26c0f8d437922d78a68"
#: alpasim's own default scene.
DEFAULT_SCENE = "clipgt-01d503d4-449b-46fc-8d78-9085e70d3554"

_TOOLS = ("git", "uv", "cargo", "docker")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class RunError(Exception):
    """A step of the run failed; the message says which, in one line."""


@dataclass
class RemoteFile:
    """A file to download once and mount into the policy's container."""

    url: str
    sha256: str


@dataclass
class DriverFile:
    """What it takes to run one policy in alpasim. Local paths are relative to the file."""

    #: ``package.module:Class``, a ``BaseDriver``.
    policy: str
    policy_args: Dict[str, Any] = field(default_factory=dict)
    #: pip requirements of the image. One that starts with ``.`` or ``/`` is a local
    #: project directory or wheel.
    install: List[str] = field(default_factory=list)
    #: Debian packages of the image.
    apt: List[str] = field(default_factory=list)
    base_image: str = DEFAULT_BASE_IMAGE
    #: ``HOST:CONTAINER[:ro]``, for code that is not a pip package, say.
    mounts: List[str] = field(default_factory=list)
    environment: Dict[str, str] = field(default_factory=dict)
    #: Downloads, weights say, by their path in the container.
    files: Dict[str, RemoteFile] = field(default_factory=dict)
    #: alpasim's ``runtime`` settings: the cameras to render, the time the ego follows
    #: the recording before the policy drives, ...
    runtime: Dict[str, Any] = field(default_factory=dict)
    scenes: List[str] = field(default_factory=lambda: [DEFAULT_SCENE])


def _expect(value: Any, kind: type, what: str) -> Any:
    if not isinstance(value, kind):
        raise ValueError(f"{what} must be a {kind.__name__}, not {value!r}")
    return value


def _strings(value: Any, what: str) -> List[str]:
    for item in _expect(value, list, what):
        _expect(item, str, f"an item of {what}")
    return list(value)


def parse_driver_file(data: Any) -> DriverFile:
    """A :class:`DriverFile` from the YAML document *data*; ``ValueError`` if it is not one."""
    _expect(data, dict, "the driver file")
    unknown = sorted(set(data) - {f.name for f in fields(DriverFile)})
    if unknown:
        raise ValueError(f"unknown keys: {', '.join(unknown)}")
    if "policy" not in data:
        raise ValueError("policy is missing")
    files = {}
    for target, remote in _expect(data.get("files", {}), dict, "files").items():
        _expect(remote, dict, f"files[{target!r}]")
        if set(remote) != {"url", "sha256"}:
            raise ValueError(
                f"files[{target!r}] must have url and sha256, and only them"
            )
        if not _SHA256.fullmatch(str(remote["sha256"])):
            raise ValueError(f"files[{target!r}].sha256 is not a SHA-256 in hex")
        files[target] = RemoteFile(url=str(remote["url"]), sha256=remote["sha256"])
    environment = _expect(data.get("environment", {}), dict, "environment")
    scenes = _strings(data.get("scenes", [DEFAULT_SCENE]), "scenes")
    if not scenes:
        raise ValueError("scenes is empty")
    return DriverFile(
        policy=_expect(data["policy"], str, "policy"),
        policy_args=dict(_expect(data.get("policy_args", {}), dict, "policy_args")),
        install=_strings(data.get("install", []), "install"),
        apt=_strings(data.get("apt", []), "apt"),
        base_image=_expect(
            data.get("base_image", DEFAULT_BASE_IMAGE), str, "base_image"
        ),
        mounts=_strings(data.get("mounts", []), "mounts"),
        environment={str(k): str(v) for k, v in environment.items()},
        files=files,
        runtime=dict(_expect(data.get("runtime", {}), dict, "runtime")),
        scenes=scenes,
    )


def load_driver_file(path: Path) -> DriverFile:
    """Read *path*, with its local paths made absolute. ``ValueError`` if it is bad."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(str(exc)) from exc
    driver = parse_driver_file(data)
    base = Path(path).resolve().parent
    driver.install = [
        str((base / item).resolve()) if item.startswith((".", "/")) else item
        for item in driver.install
    ]
    mounts = []
    for mount in driver.mounts:
        host, separator, container = mount.partition(":")
        if not separator or not container.startswith("/"):
            raise ValueError(f"mount {mount!r} is not HOST:CONTAINER[:ro]")
        mounts.append(f"{(base / Path(host).expanduser()).resolve()}:{container}")
    driver.mounts = mounts
    return driver


def cache_dir() -> Path:
    """Where the alpasim checkout and the downloads are kept."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "carla-driver-interface" / "alpasim"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(remote: RemoteFile, cache: Path) -> Path:
    """The local copy of *remote*, downloaded unless *cache* has it already."""
    target = cache / remote.sha256
    if target.is_file():
        return target
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"{remote.sha256}.{os.getpid()}.part"
    logger.info("downloading %s", remote.url)
    try:
        with urllib.request.urlopen(remote.url) as source, partial.open("wb") as sink:
            shutil.copyfileobj(source, sink, 1 << 20)
        found = _sha256(partial)
        if found != remote.sha256:
            raise RunError(
                f"{remote.url} has SHA-256 {found}, expected {remote.sha256}"
            )
        partial.replace(target)
    except OSError as exc:
        raise RunError(f"cannot download {remote.url}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
    return target


def _run(command: List[str], cwd: Optional[Path] = None) -> None:
    env = dict(os.environ)
    # alpasim's scripts install into the active environment, which must be its own.
    env.pop("VIRTUAL_ENV", None)
    # Its LFS files are test data; the scenes come from Hugging Face.
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    try:
        subprocess.run(command, cwd=cwd, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise RunError(f"{command[0]} failed (exit status {exc.returncode})") from exc


def prepare_alpasim(root: Path) -> None:
    """Clone and set up alpasim at *root*. A checkout already there is kept as it is."""
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--no-checkout", ALPASIM_REPO, str(root)])
        _run(["git", "checkout", "--quiet", ALPASIM_COMMIT], cwd=root)
    if not (root / ".venv" / "bin" / "alpasim_wizard").exists():
        # The script refuses to be executed, and reports most failures as warnings.
        _run(["bash", "-c", "source ./setup_local_env.sh"], cwd=root)
        if not (root / ".venv" / "bin" / "alpasim_wizard").exists():
            raise RunError(f"alpasim's setup_local_env.sh failed in {root}, see above")


def check_host() -> None:
    """Fail if a tool, Docker or the Hugging Face token the run needs is missing."""
    missing = [tool for tool in _TOOLS if shutil.which(tool) is None]
    if missing:
        raise RunError(f"not installed: {', '.join(missing)}")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        raise RunError("docker does not answer: is it running, and may you use it?")
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    if not os.environ.get("HF_TOKEN") and not (Path(home) / "token").is_file():
        raise RunError(
            "set HF_TOKEN to the token of an account with access to "
            "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec, which holds the scenes"
        )


def driver_name(path: Path) -> str:
    """The wizard's ``driver=<name>`` for the driver file at *path*."""
    return re.sub(r"\W", "_", Path(path).stem)


def run(
    driver: DriverFile,
    name: str,
    *,
    output: Optional[Path] = None,
    scenes: Sequence[str] = (),
    overrides: Sequence[str] = (),
    alpasim_root: Optional[Path] = None,
    carla_driver_interface: Optional[str] = None,
) -> Path:
    """Run *driver* in alpasim as ``driver=<name>``; returns the run's directory."""
    if output is None:
        time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output = Path("outputs") / "alpasim" / name / time
    output = output.expanduser().resolve()
    cache = cache_dir()
    root = alpasim_root or cache / f"checkout-{ALPASIM_COMMIT[:12]}"
    root = root.expanduser().resolve()

    check_host()
    prepare_alpasim(root)
    files = {
        target: fetch(remote, cache / "files")
        for target, remote in driver.files.items()
    }
    # An image name is lower case.
    image = f"alpasim-driver-{name.lower()}:latest"
    try:
        build_image(
            ImageSpec(
                policy=driver.policy,
                install=driver.install,
                carla_driver_interface=carla_driver_interface,
                base_image=driver.base_image,
                apt_packages=driver.apt,
                # Mounted code is not there yet when the image is built.
                check_policy=not driver.mounts,
            ),
            image,
            default_context_dir(image),
        )
    except subprocess.CalledProcessError as exc:
        raise RunError(f"docker build failed (exit status {exc.returncode})") from exc
    config = output / "driver-config-group"
    write_wizard_config(
        WizardDriverConfig(
            name=name,
            image=image,
            policy=driver.policy,
            policy_args=driver.policy_args,
            volumes=[
                *driver.mounts,
                *(f"{host}:{path}:ro" for path, host in files.items()),
            ],
            environment=driver.environment,
            runtime=driver.runtime,
        ),
        config,
    )
    _run(
        [
            "uv",
            "run",
            "alpasim_wizard",
            "deploy=local",
            "topology=1gpu",
            f"driver={name}",
            f"hydra.searchpath=[file://{config}]",
            f"scenes.scene_ids=[{','.join(scenes or driver.scenes)}]",
            f"wizard.log_dir={output}",
            *overrides,
        ],
        cwd=root,
    )
    return output
