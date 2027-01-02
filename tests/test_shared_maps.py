"""MapFiles.shared: a map set read once per process, and handed to every servicer on it."""

from __future__ import annotations

import os
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
from test_drivable_extent import _write_set

from carla_driver_interface import hdmap
from carla_driver_interface.driver import BaseDriver, DriveContext, DriveResult
from carla_driver_interface.hdmap import MapFiles, shared_maps_size
from carla_driver_interface.protocol import CarlaRendererData
from carla_driver_interface.service import EgodriverServicer


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Path]]:
    """An empty cache, no size set, and each Lanelet2 parse counted."""
    monkeypatch.delenv(hdmap.SHARED_MAPS_ENV, raising=False)
    hdmap._shared_maps.clear()
    yield _parses(monkeypatch)
    hdmap._shared_maps.clear()


def _parses(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    parsed: list[Path] = []
    read = hdmap._GivenLanelet2.__init__

    def counting(self: hdmap._GivenLanelet2, path: Path) -> None:
        parsed.append(path)
        read(self, path)

    monkeypatch.setattr(hdmap._GivenLanelet2, "__init__", counting)
    return parsed


def _driver(map_dir: Path) -> BaseDriver:
    class _OnTheMap(BaseDriver):
        name = "on-the-map"

        def drive(self, ctx: DriveContext) -> DriveResult:
            raise NotImplementedError

    _OnTheMap.map_dir = str(map_dir)
    return _OnTheMap()


def _step(map_id: str) -> CarlaRendererData:
    return CarlaRendererData(map_id=map_id)


def test_servicers_on_one_map_share_one_parse(
    tmp_path: Path, _fresh: list[Path]
) -> None:
    _write_set(tmp_path / "Track-a")
    first = EgodriverServicer(_driver(tmp_path))
    second = EgodriverServicer(_driver(tmp_path))
    opened = first._map(_step("Track-a"))
    assert opened is not None
    assert second._map(_step("Track-a")) is opened
    # Each servicer's later steps reuse it too.
    assert first._map(_step("Track-a")) is opened
    assert len(_fresh) == 1


def test_different_maps_are_read_each(tmp_path: Path, _fresh: list[Path]) -> None:
    _write_set(tmp_path / "Track-a")
    _write_set(tmp_path / "Track-b")
    a = MapFiles.shared(tmp_path, "Track-a")
    b = MapFiles.shared(tmp_path, "Track-b")
    assert a is not b
    assert a.directory.name == "Track-a" and b.directory.name == "Track-b"
    assert len(_fresh) == 2


def test_a_set_written_again_is_read_again(tmp_path: Path, _fresh: list[Path]) -> None:
    directory = _write_set(tmp_path / "Track-a")
    first = MapFiles.shared(tmp_path, "Track-a")
    osm = directory / "lanelet2_map.osm"
    stat = osm.stat()
    os.utime(osm, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert MapFiles.shared(tmp_path, "Track-a") is not first
    assert len(_fresh) == 2


def test_the_least_recently_used_map_is_let_go(
    tmp_path: Path, _fresh: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(hdmap.SHARED_MAPS_ENV, "2")
    for name in ("Track-a", "Track-b", "Track-c"):
        _write_set(tmp_path / name)
    a = MapFiles.shared(tmp_path, "Track-a")
    MapFiles.shared(tmp_path, "Track-b")
    assert MapFiles.shared(tmp_path, "Track-a") is a  # a is now the most recent
    MapFiles.shared(tmp_path, "Track-c")  # lets b go, not a
    assert len(hdmap._shared_maps) == 2
    assert MapFiles.shared(tmp_path, "Track-a") is a
    assert len(_fresh) == 3
    MapFiles.shared(tmp_path, "Track-b")
    assert len(_fresh) == 4


def test_size_zero_keeps_none(
    tmp_path: Path, _fresh: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(hdmap.SHARED_MAPS_ENV, "0")
    _write_set(tmp_path / "Track-a")
    assert MapFiles.shared(tmp_path, "Track-a") is not MapFiles.shared(
        tmp_path, "Track-a"
    )
    assert len(hdmap._shared_maps) == 0
    assert len(_fresh) == 2


@pytest.mark.parametrize("text", ["-1", "two"])
def test_a_size_that_is_no_count_is_refused(
    text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(hdmap.SHARED_MAPS_ENV, text)
    with pytest.raises(ValueError, match=hdmap.SHARED_MAPS_ENV):
        shared_maps_size()


def test_the_default_size_is_small(monkeypatch: pytest.MonkeyPatch) -> None:
    assert shared_maps_size() == hdmap.DEFAULT_SHARED_MAPS == 2


def test_a_failed_open_is_not_kept(tmp_path: Path, _fresh: list[Path]) -> None:
    with pytest.raises(FileNotFoundError, match="map_dir"):
        MapFiles.shared(tmp_path, "Track-a")
    with pytest.raises(ValueError, match="driver.map_formats"):
        _write_set(tmp_path / "Track-b")
        MapFiles.shared(tmp_path, "Track-b", "clipgt")
    # A map that does not parse raises, and the next ask reads it again.
    directory = _write_set(tmp_path / "Track-c")
    osm = directory / "lanelet2_map.osm"
    good = osm.read_text()
    osm.write_text("<osm>")
    with pytest.raises(ET.ParseError):
        MapFiles.shared(tmp_path, "Track-c")
    assert len(hdmap._shared_maps) == 0
    osm.write_text(good)
    assert MapFiles.shared(tmp_path, "Track-c").map_id
    assert len(hdmap._shared_maps) == 1


def test_threads_asking_at_once_share_one_parse(
    tmp_path: Path, _fresh: list[Path]
) -> None:
    _write_set(tmp_path / "Track-a")
    start = threading.Barrier(4)
    got: list[MapFiles] = []

    def ask() -> None:
        start.wait()
        got.append(MapFiles.shared(tmp_path, "Track-a"))

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(got) == 4 and all(m is got[0] for m in got)
    assert len(_fresh) == 1


def test_a_converted_maps_lanelets_are_read_once_across_threads(
    tmp_path: Path, _fresh: list[Path]
) -> None:
    """A map roadgen converted reads its lanelets on the first drivable_extent."""
    _write_set(tmp_path / "Track-a", provided=False)
    shared = MapFiles.shared(tmp_path, "Track-a")
    assert len(_fresh) == 0
    start = threading.Barrier(4)

    def ask() -> None:
        start.wait()
        shared.drivable_extent(np.array([[50.0, 1.0]]), np.array([0.0]))

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(_fresh) == 1
