"""``alpasim run``: the driver file, and what it hands Docker and alpasim's wizard."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

from carla_driver_interface import alpasim_run, cli

FULL = """
policy: my_policy.driver:MyPolicy
policy_args: {checkpoint: /weights/a.pt, speed: 5}
install: [./my_policy, torch==2.7.1]
mounts: ["src:/opt/src:ro"]
environment: {PYTHONPATH: /opt/src}
runtime:
  simulation_config: {force_gt_duration_us: 7000000}
scenes: [scene-a]
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_local_paths_are_relative_to_the_file(tmp_path: Path) -> None:
    driver = alpasim_run.load_driver_file(_write(tmp_path / "d.yaml", FULL))
    assert driver.install == [str(tmp_path / "my_policy"), "torch==2.7.1"]
    assert driver.mounts == [f"{tmp_path}/src:/opt/src:ro"]
    assert driver.scenes == ["scene-a"]


def test_the_default_scene_is_alpasims(tmp_path: Path) -> None:
    driver = alpasim_run.load_driver_file(_write(tmp_path / "d.yaml", "policy: a:B"))
    assert driver.scenes == [alpasim_run.DEFAULT_SCENE]


@pytest.mark.parametrize(
    "text",
    [
        "install: [a]",
        "policy: a:B\npolcy_args: {}",
        "policy: a:B\nmounts: [src]",
        "policy: a:B\nscenes: []",
        "policy: a:B\ninstall: a",
        "policy: a:B\nfiles: {/w: {url: x, sha256: abc}}",
        "policy: [a",
        "",
    ],
)
def test_a_bad_file_is_a_usage_error(
    tmp_path: Path, text: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "d.yaml", text)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["alpasim", "run", str(path)])
    assert stopped.value.code == 2
    assert str(path) in capsys.readouterr().err


def test_a_download_is_checked_and_kept(tmp_path: Path) -> None:
    source = _write(tmp_path / "weights", "abc")
    good = alpasim_run.RemoteFile(
        url=source.as_uri(), sha256=hashlib.sha256(b"abc").hexdigest()
    )
    cached = alpasim_run.fetch(good, tmp_path / "cache")
    assert cached.read_text() == "abc"
    source.unlink()
    assert alpasim_run.fetch(good, tmp_path / "cache") == cached


def test_a_download_with_another_digest_is_refused(tmp_path: Path) -> None:
    source = _write(tmp_path / "weights", "abc")
    bad = alpasim_run.RemoteFile(url=source.as_uri(), sha256="0" * 64)
    with pytest.raises(alpasim_run.RunError, match="SHA-256"):
        alpasim_run.fetch(bad, tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir()) == []


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Dict[str, Any]:
    """Run without Docker or alpasim, recording what each was asked."""
    seen: Dict[str, Any] = {}
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(alpasim_run, "check_host", lambda: None)
    monkeypatch.setattr(
        alpasim_run, "prepare_alpasim", lambda root: seen.update(root=root)
    )
    monkeypatch.setattr(
        alpasim_run,
        "build_image",
        lambda spec, tag, context: seen.update(spec=spec, tag=tag),
    )
    monkeypatch.setattr(
        alpasim_run,
        "_run",
        lambda command, cwd=None: seen.update(command=command, cwd=cwd),
    )
    return seen


def test_a_run(
    tmp_path: Path, ran: Dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "My-Driver.yaml", FULL)
    out = tmp_path / "out"
    arguments = ["alpasim", "run", str(path), "eval.enabled=0", "-o", str(out)]
    arguments += ["--policy-arg", "speed=8", "--carla-driver-interface", "/src/cdi"]
    assert cli.main(arguments) == 0
    assert capsys.readouterr().out.strip() == str(out)

    assert ran["root"] == (
        tmp_path
        / "cache"
        / "carla-driver-interface"
        / "alpasim"
        / f"checkout-{alpasim_run.ALPASIM_COMMIT[:12]}"
    )
    assert ran["tag"] == "alpasim-driver-my_driver:latest"
    assert ran["spec"].check_policy is False, "mounted code is not in the image"
    assert ran["spec"].requirement_for_self() == "/src/cdi"
    command = ran["command"]
    assert ran["cwd"] == ran["root"]
    assert command[:3] == ["uv", "run", "alpasim_wizard"]
    assert "driver=My_Driver" in command
    assert "scenes.scene_ids=[scene-a]" in command
    assert f"wizard.log_dir={out}" in command
    assert command[-1] == "eval.enabled=0"

    group = out / "driver-config-group" / "driver"
    assert yaml.safe_load((group / "My_Driver.yaml").read_text())["policy_args"] == {
        "checkpoint": "/weights/a.pt",
        "speed": 8,
    }
    text = (group / "My_Driver_service.yaml").read_text()
    assert text.startswith("# @package _global_\n")
    document = yaml.safe_load(text)
    service = document["services"]["driver"]
    assert f"{tmp_path}/src:/opt/src:ro" in service["volumes"]
    assert "PYTHONPATH=/opt/src" in service["environments"]
    assert "--mode alpasim" in service["command"][0]
    assert document["runtime"] == {
        "simulation_config": {"force_gt_duration_us": 7000000}
    }


def test_a_files_download_is_mounted(tmp_path: Path, ran: Dict[str, Any]) -> None:
    weights = _write(tmp_path / "w.pt", "abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    path = _write(
        tmp_path / "d.yaml",
        "policy: a:B\nfiles:\n  /weights/a.pt:\n"
        f"    url: {weights.as_uri()}\n    sha256: {digest}\n",
    )
    out = tmp_path / "out"
    assert cli.main(["alpasim", "run", str(path), "-o", str(out), "--scene", "x"]) == 0
    assert "scenes.scene_ids=[x]" in ran["command"]
    service = out / "driver-config-group" / "driver" / "d_service.yaml"
    volumes = yaml.safe_load(service.read_text())["services"]["driver"]["volumes"]
    assert any(v.endswith(f"/files/{digest}:/weights/a.pt:ro") for v in volumes)


def test_an_override_must_be_key_value(
    tmp_path: Path, ran: Dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "d.yaml", "policy: a:B")
    with pytest.raises(SystemExit) as stopped:
        cli.main(["alpasim", "run", str(path), "oops"])
    assert stopped.value.code == 2
    assert "'oops'" in capsys.readouterr().err
    assert "command" not in ran


def test_other_commands_still_refuse_extra_arguments() -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(["demo", "key=value"])
    assert stopped.value.code == 2


def test_a_missing_tool_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    path = _write(tmp_path / "d.yaml", "policy: a:B")
    assert cli.main(["alpasim", "run", str(path), "-o", str(tmp_path / "o")]) == 1
    assert "not installed: git, uv, cargo, docker" in capsys.readouterr().err


def test_runtime_settings_merge_over_the_cameras() -> None:
    from carla_driver_interface.alpasim import CameraOverride, WizardDriverConfig

    config = WizardDriverConfig(
        name="d",
        image="i",
        cameras=[CameraOverride("cam", 640, 480)],
        runtime={"simulation_config": {"force_gt_duration_us": 7}},
    )
    service = yaml.safe_load(config.files()["driver/d_service.yaml"])
    simulation = service["runtime"]["simulation_config"]
    assert simulation["force_gt_duration_us"] == 7
    assert simulation["cameras"][0]["logical_id"] == "cam"
