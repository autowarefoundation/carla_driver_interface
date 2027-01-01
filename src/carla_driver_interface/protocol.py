"""Single import window for the wire contract.

Message and service classes come from the vendored, generated ``_proto`` modules;
this module re-exports the ones either end of the contract uses, together with the
codec for the CARLA payloads that ride in alpasim's two free-form ``bytes`` fields:

* ``DriveRequest.renderer_data`` (runtime to policy): ``CarlaRendererData``
* ``DriveResponse.DebugInfo.unstructured_debug_info`` (policy to runtime):
  ``CarlaDriveDebugInfo``

and for the LiDAR sweeps ``CarlaRendererData.lidar`` carries packed.

Unpacking never raises: those fields are free-form by definition, so a peer may
legitimately put something else there, and an unparseable payload means "no CARLA
data", not "the rollout is broken".
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
from typing import TYPE_CHECKING, Any, Optional, Type, TypeVar

import numpy as np
from google.protobuf.message import DecodeError, Message
from google.protobuf.unknown_fields import UnknownFieldSet
from numpy.typing import NDArray

# The generated modules themselves are public too, for code that works with them
# directly (a runtime building requests field by field, say).
from ._proto import (
    carla_driver_pb2,
    common_pb2,
    egodriver_pb2,
    sensorsim_pb2,
)

if TYPE_CHECKING:
    from ._proto import carla_driver_pb2_grpc, egodriver_pb2_grpc

logger = logging.getLogger(__name__)

# -- alpasim messages ----------------------------------------------------------
AABB = common_pb2.AABB
DynamicState = common_pb2.DynamicState
Empty = common_pb2.Empty
Pose = common_pb2.Pose
PoseAtTime = common_pb2.PoseAtTime
Quat = common_pb2.Quat
SessionRequestStatus = common_pb2.SessionRequestStatus
Trajectory = common_pb2.Trajectory
Vec3 = common_pb2.Vec3
VersionId = common_pb2.VersionId

DriveRequest = egodriver_pb2.DriveRequest
DriveResponse = egodriver_pb2.DriveResponse
DriveSessionCloseRequest = egodriver_pb2.DriveSessionCloseRequest
DriveSessionRequest = egodriver_pb2.DriveSessionRequest
GroundTruth = egodriver_pb2.GroundTruth
GroundTruthRequest = egodriver_pb2.GroundTruthRequest
RolloutCameraImage = egodriver_pb2.RolloutCameraImage
RolloutEgoTrajectory = egodriver_pb2.RolloutEgoTrajectory
Route = egodriver_pb2.Route
RouteRequest = egodriver_pb2.RouteRequest

AvailableCamerasReturn = sensorsim_pb2.AvailableCamerasReturn
#: The nested camera message is deeply namespaced upstream.
AvailableCamera = sensorsim_pb2.AvailableCamerasReturn.AvailableCamera
CameraSpec = sensorsim_pb2.CameraSpec
ImageFormat = sensorsim_pb2.ImageFormat
OpenCVPinholeCameraParam = sensorsim_pb2.OpenCVPinholeCameraParam
ShutterType = sensorsim_pb2.ShutterType


# -- CARLA extension messages --------------------------------------------------
CarlaActorState = carla_driver_pb2.CarlaActorState
CarlaDriveDebugInfo = carla_driver_pb2.CarlaDriveDebugInfo
CarlaDriveResponse = carla_driver_pb2.CarlaDriveResponse
CarlaRendererData = carla_driver_pb2.CarlaRendererData
CarlaWeather = carla_driver_pb2.CarlaWeather
LidarSweep = carla_driver_pb2.LidarSweep
StopPoint = carla_driver_pb2.StopPoint
TrafficLight = carla_driver_pb2.TrafficLight
TrafficLightArrow = carla_driver_pb2.TrafficLightArrow
TrafficLightState = carla_driver_pb2.TrafficLightState
VehicleCommand = carla_driver_pb2.VehicleCommand
VehicleCommandRequest = carla_driver_pb2.VehicleCommandRequest


# -- gRPC services ---------------------------------------------------------------
# The generated ``*_pb2_grpc`` modules import grpc, which not every platform has
# (Pyodide has no grpcio). Only a server, a client or an in-process channel needs
# them, so they and the names taken from them resolve on first use
# (:func:`__getattr__`): the messages, the codecs, ``driver`` and ``geometry``
# import without grpc.
if TYPE_CHECKING:
    EgodriverServiceServicer = egodriver_pb2_grpc.EgodriverServiceServicer
    EgodriverServiceStub = egodriver_pb2_grpc.EgodriverServiceStub
    add_EgodriverServiceServicer_to_server = (
        egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server
    )
    CarlaVehicleServiceServicer = carla_driver_pb2_grpc.CarlaVehicleServiceServicer
    CarlaVehicleServiceStub = carla_driver_pb2_grpc.CarlaVehicleServiceStub
    add_CarlaVehicleServiceServicer_to_server = (
        carla_driver_pb2_grpc.add_CarlaVehicleServiceServicer_to_server
    )

#: Lazily resolved names: name -> (generated gRPC module, attribute or ``None``
#: for the module itself).
_GRPC_NAMES: dict[str, tuple[str, Optional[str]]] = {
    "egodriver_pb2_grpc": ("egodriver_pb2_grpc", None),
    "carla_driver_pb2_grpc": ("carla_driver_pb2_grpc", None),
    "EgodriverServiceServicer": ("egodriver_pb2_grpc", "EgodriverServiceServicer"),
    "EgodriverServiceStub": ("egodriver_pb2_grpc", "EgodriverServiceStub"),
    "add_EgodriverServiceServicer_to_server": (
        "egodriver_pb2_grpc",
        "add_EgodriverServiceServicer_to_server",
    ),
    "CarlaVehicleServiceServicer": (
        "carla_driver_pb2_grpc",
        "CarlaVehicleServiceServicer",
    ),
    "CarlaVehicleServiceStub": ("carla_driver_pb2_grpc", "CarlaVehicleServiceStub"),
    "add_CarlaVehicleServiceServicer_to_server": (
        "carla_driver_pb2_grpc",
        "add_CarlaVehicleServiceServicer_to_server",
    ),
}


def __getattr__(name: str) -> Any:
    """Resolve the gRPC service names on first use (PEP 562)."""
    entry = _GRPC_NAMES.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = entry
    try:
        module = importlib.import_module(f"{__package__}._proto.{module_name}")
    except ImportError as exc:
        raise ImportError(
            f"carla_driver_interface.protocol.{name} needs grpcio, which is not "
            "installed on this platform; only the gRPC server, client and "
            "in-process channel use it"
        ) from exc
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value


#: NVlabs/alpasim revision the contract was vendored from (proto/README.md).
ALPASIM_REV = "8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d"

#: ``alpasim_grpc``'s package version at :data:`ALPASIM_REV`, which upstream reports
#: as its API version (``alpasim_grpc.API_VERSION_MESSAGE``).
ALPASIM_API_VERSION = common_pb2.VersionId.APIVersion(major=0, minor=57, patch=0)

#: The service this package speaks; asserted by the tests so it never forks.
EGODRIVER_SERVICE_FULL_NAME = "egodriver.EgodriverService"

#: alpasim submits whole camera frames as single unary messages, so gRPC's default
#: 4 MiB limit truncates anything much above 1080p. Both ends must agree -- a client
#: that can send more than the server accepts fails with RESOURCE_EXHAUSTED -- so the
#: number lives here, once.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


def channel_options() -> list[tuple[str, int]]:
    """gRPC options for every channel and server speaking this contract."""
    return [
        ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ]


_M = TypeVar("_M", bound=Message)

#: ``LidarSweep.points_xyzi`` is ``[N, 4]``: x, y, z, intensity.
LIDAR_POINT_COLUMNS = 4

#: The wire byte order of the packed LiDAR points, stated rather than left to the host.
_LIDAR_WIRE_DTYPE = np.dtype("<f4")


def pack_renderer_data(data: carla_driver_pb2.CarlaRendererData) -> bytes:
    """Serialize for ``DriveRequest.renderer_data``."""
    return data.SerializeToString()


def unpack_renderer_data(
    payload: bytes,
) -> Optional[carla_driver_pb2.CarlaRendererData]:
    """Parse ``DriveRequest.renderer_data``; ``None`` if absent or foreign."""
    return _unpack(
        payload, carla_driver_pb2.CarlaRendererData, "renderer_data", "the runtime"
    )


def pack_debug_info(debug: carla_driver_pb2.CarlaDriveDebugInfo) -> bytes:
    """Serialize for ``DriveResponse.DebugInfo.unstructured_debug_info``."""
    return debug.SerializeToString()


def unpack_debug_info(payload: bytes) -> Optional[carla_driver_pb2.CarlaDriveDebugInfo]:
    """Parse a policy's debug payload; ``None`` if absent or foreign."""
    return _unpack(
        payload,
        carla_driver_pb2.CarlaDriveDebugInfo,
        "unstructured_debug_info",
        "the policy",
    )


def newer_fields(message: Message) -> list[str]:
    """The fields of *message* this package's protos do not know, as paths.

    A peer built on newer protos -- a later carla-driver-interface, or an
    alpasim past :data:`ALPASIM_REV` -- sends fields this package has no
    definition for; the parser keeps them aside, and nothing reads them. Each is
    ``<message>.<field path>.<number>``, the number the wire gave it, e.g.
    ``CarlaRendererData.traffic_lights.4``. Empty when it knows them all.
    """
    found: set[str] = set()
    _newer_fields(message, message.DESCRIPTOR.name, found)
    return sorted(found)


def _newer_fields(message: Message, path: str, found: set[str]) -> None:
    for entry in UnknownFieldSet(message):
        found.add(f"{path}.{entry.field_number}")
    for field, value in message.ListFields():
        if field.message_type is None:
            continue
        name = f"{path}.{field.name}"
        if field.message_type.GetOptions().map_entry:
            # A map of messages holds them as its values; one of scalars, none.
            entry_value = field.message_type.fields_by_name["value"]
            value = value.values() if entry_value.message_type else ()
        elif isinstance(value, Message):
            value = (value,)
        for item in value:
            _newer_fields(item, name, found)


#: The message types :func:`warn_newer_fields` is done with: it warned about
#: one, or found its payload's extra bytes were not fields it lacks.
_checked_newer: set[str] = set()


def warn_newer_fields(
    message: Message, peer: str, payload: Optional[bytes] = None
) -> list[str]:
    """Warn once per message type that *peer* sent fields of newer protos.

    *peer* names the sender in the warning, e.g. ``"the runtime"``. With the
    *payload* *message* was parsed from, a message whose known fields make up
    all of it is passed over without looking into it (the walk of
    :func:`newer_fields` costs milliseconds on a world's traffic lights). Returns
    the fields warned about, empty when it does not warn.
    """
    kind = message.DESCRIPTOR.full_name
    if kind in _checked_newer:
        return []
    if payload is not None:
        known = type(message).FromString(payload)
        known.DiscardUnknownFields()
        if known.ByteSize() == len(payload):
            return []
    fields = newer_fields(message)
    if payload is not None or fields:
        _checked_newer.add(kind)
    if fields:
        logger.warning(
            "%s sends fields this carla-driver-interface %s does not know: %s. "
            "It speaks newer protos, and what those fields carry is ignored; "
            "upgrade carla-driver-interface on this side to read them.",
            peer,
            _package_version(),
            ", ".join(fields),
        )
    return fields


def _package_version() -> str:
    try:
        return importlib.metadata.version("carla-driver-interface")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "(not installed)"


def _unpack(
    payload: bytes, message_type: Type[_M], field: str, peer: str
) -> Optional[_M]:
    if not payload:
        return None
    message = message_type()
    try:
        message.ParseFromString(payload)
    except (DecodeError, UnicodeDecodeError):
        logger.debug("%s is not a %s; ignoring", field, message_type.__name__)
        return None
    warn_newer_fields(message, peer, payload)
    return message


def pack_lidar_sweep(
    logical_id: str,
    timestamp_us: int,
    points_xyzi_in_rig: NDArray[np.floating],
    rig_to_lidar: common_pb2.Pose,
) -> carla_driver_pb2.LidarSweep:
    """Build one ``LidarSweep`` from ``[N, 4]`` rig-frame points."""
    points = np.ascontiguousarray(points_xyzi_in_rig, dtype=_LIDAR_WIRE_DTYPE)
    if points.ndim != 2 or points.shape[1] != LIDAR_POINT_COLUMNS:
        raise ValueError(
            f"LiDAR points must be [N, {LIDAR_POINT_COLUMNS}] (x, y, z, intensity); "
            f"got shape {points.shape}"
        )
    return carla_driver_pb2.LidarSweep(
        logical_id=logical_id,
        timestamp_us=int(timestamp_us),
        rig_to_lidar=rig_to_lidar,
        num_points=int(points.shape[0]),
        points_xyzi=points.tobytes(),
    )


def unpack_lidar_points(sweep: carla_driver_pb2.LidarSweep) -> NDArray[np.float32]:
    """The sweep's points as a writable ``[N, 4]`` float32 array, rig frame."""
    return decode_lidar_points(
        sweep.logical_id, int(sweep.num_points), sweep.points_xyzi
    )


def decode_lidar_points(
    logical_id: str, num_points: int, points_xyzi: bytes
) -> NDArray[np.float32]:
    """Packed ``points_xyzi`` as a writable ``[N, 4]`` float32 array.

    Raises rather than truncating when ``num_points`` and the payload disagree:
    unlike the outer ``renderer_data`` bytes, a sweep that parsed as one is ours,
    and a short buffer means it was corrupted, not that it belongs to a peer.
    """
    expected = num_points * LIDAR_POINT_COLUMNS * _LIDAR_WIRE_DTYPE.itemsize
    if len(points_xyzi) != expected:
        raise ValueError(
            f"LiDAR sweep {logical_id!r} declares {num_points} points "
            f"({expected} bytes) but carries {len(points_xyzi)} bytes"
        )
    flat = np.frombuffer(points_xyzi, dtype=_LIDAR_WIRE_DTYPE)
    return flat.reshape(-1, LIDAR_POINT_COLUMNS).astype(np.float32, copy=True)
