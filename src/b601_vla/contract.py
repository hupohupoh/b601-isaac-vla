"""Standard-library validation for P0 records, never an actuator interface.

Joint names in the checked-in contract are logical placeholders. P0 recording
is permitted with an unvalidated asset mapping, while the explicit actuation
gate rejects it. Passing that gate only validates metadata, not physical safety.

state[k] is actual feedback before action[k], an absolute effective target for
the following control interval. JSON cannot encode a float32 storage dtype;
the future dataset exporter must enforce the declared dtype when writing arrays.
"""

import json
import math
from pathlib import Path
import re


class ContractError(ValueError):
    """A contract, record, or split manifest violates the frozen P0 schema."""


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _mapping(value, name):
    _require(isinstance(value, dict), f"{name} must be an object")
    return value


def _text(value, name):
    _require(isinstance(value, str) and bool(value.strip()), f"{name} must be a nonempty string")


def _number(value, name):
    _require(type(value) in (int, float), f"{name} must be numeric, not boolean")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    _require(finite, f"{name} must be finite")
    return value


def load_contract(path):
    """Load a JSON contract and validate recording semantics without enabling motion."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            contract = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ContractError(f"Cannot load contract: {exc}") from exc
    validate_contract(contract)
    return contract


def validate_contract(contract, *, for_actuation=False):
    """Validate schema; require verified asset metadata for an actuation request."""
    _mapping(contract, "contract")
    _require(contract.get("schema_version") == "1.0", "schema_version must be 1.0")
    _require(contract.get("robot") == "b601_dm", "robot must be b601_dm")
    _require(contract.get("logical_joint_order") == [f"joint_{i}" for i in range(1, 7)], "logical_joint_order must be joint_1 through joint_6")
    _require(contract.get("joint_unit") == "rad", "joint_unit must be rad")
    _require(contract.get("alignment") == "observe_then_apply", "alignment must be observe_then_apply")
    _require(type(contract.get("mapping_validated")) is bool, "mapping_validated must be boolean")
    for name in ("state", "action"):
        spec = _mapping(contract.get(name), name)
        _require(spec.get("shape") == [7], f"{name}.shape must be [7]")
        _require(spec.get("dtype") == "float32", f"{name}.dtype must be float32")
    _require(contract["action"].get("mode") == "absolute_effective_target", "action must use absolute effective targets")
    gripper = _mapping(contract.get("gripper"), "gripper")
    _require(_number(gripper.get("closed"), "gripper.closed") == 0.0, "gripper.closed must be 0")
    _require(_number(gripper.get("open"), "gripper.open") == 1.0, "gripper.open must be 1")
    _require(_number(contract.get("control_hz"), "control_hz") > 0, "control_hz must be positive")
    cameras = _mapping(contract.get("cameras"), "cameras")
    _require(bool(cameras), "At least one camera is required")
    for name, camera in cameras.items():
        _text(name, "camera name")
        _mapping(camera, f"cameras.{name}")
        _require(camera.get("color") == "RGB", f"cameras.{name}.color must be RGB")
        for field in ("width", "height"):
            value = camera.get(field)
            _require(type(value) is int and value > 0, f"cameras.{name}.{field} must be a positive integer")
    names = contract.get("asset_joint_names")
    if names is not None:
        _require(isinstance(names, list) and len(names) == 6, "asset_joint_names must contain six ordered names")
        for name in names:
            _text(name, "asset joint name")
        _require(len(set(names)) == 6, "asset_joint_names must be unique")
    asset_sha = contract.get("asset_sha256")
    if asset_sha is not None:
        _require(isinstance(asset_sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", asset_sha) is not None, "asset_sha256 must be a SHA-256 hex digest")
    if for_actuation:
        _require(contract["mapping_validated"] is True and names is not None and asset_sha is not None, "Actuation requires a verified asset mapping, six asset joint names, and an asset hash")


def validate_record(record, contract, *, expected_episode_id=None, previous_record=None):
    """Validate a paired observation/action record; reject stale episode/sequence.

    Supply expected_episode_id from the active session, not from the response.
    Supply previous_record only within that episode; reset it when an episode
    changes. This validates metadata, not image file bytes or rendered physics.
    """
    validate_contract(contract)
    _mapping(record, "record")
    episode = record.get("episode_id")
    _text(episode, "episode_id")
    if expected_episode_id is not None:
        _require(episode == expected_episode_id, "Stale or wrong episode_id")
    seq = record.get("observation_seq")
    _require(type(seq) is int and seq >= 0, "observation_seq must be a nonnegative integer")
    timestamp = _number(record.get("sim_time_s"), "sim_time_s")
    _require(timestamp >= 0, "sim_time_s must be nonnegative")
    for name in ("state", "action"):
        vector = record.get(name)
        _require(isinstance(vector, list) and len(vector) == 7, f"{name} must contain seven values")
        for index, value in enumerate(vector):
            _number(value, f"{name}[{index}]")
        _require(0 <= vector[6] <= 1, f"{name} gripper must be in [0,1]")
    images = _mapping(record.get("images"), "images")
    _require(set(images) == set(contract["cameras"]), "images must match the configured camera set")
    for name, image in images.items():
        _mapping(image, f"images.{name}")
        _text(image.get("path"), f"images.{name}.path")
        _require(image.get("color") == "RGB", f"images.{name}.color must be RGB")
        capture = _number(image.get("capture_time_s"), f"images.{name}.capture_time_s")
        _require(0 <= capture <= timestamp, "Image capture must not be negative or later than observation")
    if previous_record is not None:
        # Validate the previous record too, so invalid history cannot bypass checks.
        validate_record(previous_record, contract, expected_episode_id=episode)
        _require(seq > previous_record["observation_seq"], "Stale or duplicate observation_seq")
        _require(timestamp > previous_record["sim_time_s"], "sim_time_s must strictly increase")
        for name, image in images.items():
            _require(image["capture_time_s"] >= previous_record["images"][name]["capture_time_s"], "Image timestamps must not decrease")


def validate_split_groups(episodes):
    """Reject duplicate episodes and shared trajectory sources across splits.

    Callers must preserve source_group_id across all replay/augmentation children.
    A different random seed or episode identifier does not create a new source.
    """
    _require(isinstance(episodes, list), "episodes must be a list")
    groups = {}
    seen = set()
    for episode in episodes:
        _mapping(episode, "episode")
        episode_id = episode.get("episode_id")
        group = episode.get("source_group_id")
        split = episode.get("split")
        _text(episode_id, "episode_id")
        _text(group, "source_group_id")
        _require(split in ("train", "validation", "test"), "Unknown split")
        _require(episode_id not in seen, "Duplicate episode_id")
        seen.add(episode_id)
        _require(group not in groups or groups[group] == split, f"Source group {group!r} leaks across splits")
        groups[group] = split
