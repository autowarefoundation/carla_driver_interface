"""A peer on newer protos is named in a warning (protocol.warn_newer_fields)."""

from __future__ import annotations

import logging

import grpc
import pytest

from carla_driver_interface import protocol
from carla_driver_interface.driver import BaseDriver, DriveContext, DriveResult
from carla_driver_interface.protocol import (
    CarlaRendererData,
    DriveRequest,
    TrafficLight,
    TrafficLightArrow,
    newer_fields,
    unpack_renderer_data,
    warn_newer_fields,
)
from carla_driver_interface.service import EgodriverServicer


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, value: int) -> bytes:
    """A varint field *number* on the wire."""
    return _varint(number << 3) + _varint(value)


def _nested(number: int, payload: bytes) -> bytes:
    """A length-delimited field *number* on the wire."""
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(protocol, "_checked_newer", set())


def test_known_fields_are_not_newer() -> None:
    data = CarlaRendererData(
        map_id="m",
        ego_traffic_light_green_arrows=[TrafficLightArrow.TRAFFIC_LIGHT_ARROW_RIGHT],
    )
    data.traffic_lights.add(
        opendrive_id="1",
        green_arrows=[
            TrafficLightArrow.TRAFFIC_LIGHT_ARROW_LEFT,
            TrafficLightArrow.TRAFFIC_LIGHT_ARROW_STRAIGHT,
        ],
    )
    assert newer_fields(CarlaRendererData.FromString(data.SerializeToString())) == []


def test_fields_a_newer_peer_adds_are_named_where_they_are() -> None:
    light = TrafficLight(opendrive_id="1").SerializeToString() + _field(50, 1)
    payload = _nested(11, b"m") + _nested(12, light) + _field(99, 7)
    data = CarlaRendererData.FromString(payload)
    assert newer_fields(data) == [
        "CarlaRendererData.99",
        "CarlaRendererData.traffic_lights.50",
    ]


def test_the_runtime_is_warned_about_once_per_message_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    payload = _nested(11, b"m") + _field(99, 7)
    with caplog.at_level(logging.WARNING, logger=protocol.__name__):
        first = unpack_renderer_data(payload)
        unpack_renderer_data(payload)
    assert first is not None and first.map_id == "m"
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 1
    assert "the runtime sends fields" in warnings[0]
    assert "CarlaRendererData.99" in warnings[0]
    assert "upgrade carla-driver-interface" in warnings[0]


def test_a_payload_of_known_fields_is_passed_over(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = CarlaRendererData(
        map_id="m",
        ego_traffic_light_green_arrows=[TrafficLightArrow.TRAFFIC_LIGHT_ARROW_RIGHT],
    )
    with caplog.at_level(logging.WARNING, logger=protocol.__name__):
        assert unpack_renderer_data(data.SerializeToString()) == data
    assert caplog.records == []
    # Checked again on the next drive: a newer field may come later.
    assert "carla_driver.v0.CarlaRendererData" not in protocol._checked_newer


def test_a_message_without_its_payload_is_warned_about_once() -> None:
    request = DriveRequest.FromString(_nested(1, b"s") + _field(77, 1))
    assert warn_newer_fields(request, "the runtime") == ["DriveRequest.77"]
    assert warn_newer_fields(request, "the runtime") == []


class _Still(BaseDriver):
    name = "still"

    def drive(self, ctx: DriveContext) -> DriveResult:
        return DriveResult()


class _Aborted(Exception):
    pass


class _Context:
    def invocation_metadata(self) -> tuple:
        return ()

    def abort(self, code: grpc.StatusCode, details: str) -> None:
        raise _Aborted(code, details)


def test_the_servicer_warns_about_a_request_of_newer_protos(
    caplog: pytest.LogCaptureFixture,
) -> None:
    servicer = EgodriverServicer(_Still())
    request = DriveRequest.FromString(_nested(1, b"nobody") + _field(77, 1))
    with caplog.at_level(logging.WARNING, logger=protocol.__name__):
        with pytest.raises(_Aborted):
            servicer.drive(request, _Context())  # type: ignore[arg-type]
    assert any("DriveRequest.77" in r.getMessage() for r in caplog.records)
