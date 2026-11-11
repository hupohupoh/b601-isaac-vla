"""CPU-only contract tests; run with unittest discovery from the project root."""

import copy
import importlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    contract_module = importlib.import_module("b601_vla.contract")
except ModuleNotFoundError:
    contract_module = None


def example_record():
    return {
        "episode_id": "ep-001",
        "observation_seq": 0,
        "sim_time_s": 0.0,
        "state": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 1.0],
        "action": [0.2, -0.1, 0.4, -0.3, 0.6, -0.5, 0.0],
        "images": {"front": {"path": "frames/000000.png", "color": "RGB", "capture_time_s": 0.0}},
    }


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(contract_module, "The P0 contract implementation is missing")
        self.api = contract_module
        self.contract = self.api.load_contract(ROOT / "configs" / "data_contract.json")

    def test_p0_contract_loads_without_allowing_actuation(self):
        self.assertEqual(self.contract["schema_version"], "1.0")
        self.assertEqual(self.contract["logical_joint_order"], [f"joint_{i}" for i in range(1, 7)])
        self.assertIsNone(self.contract["asset_joint_names"])
        self.assertIsNone(self.contract["asset_sha256"])
        self.assertIs(self.contract["mapping_validated"], False)
        self.api.validate_contract(self.contract)
        with self.assertRaises(self.api.ContractError):
            self.api.validate_contract(self.contract, for_actuation=True)

    def test_validated_asset_mapping_can_pass_actuation_gate(self):
        self.contract.update(asset_sha256="a" * 64, asset_joint_names=[f"asset_{i}" for i in range(6)], mapping_validated=True)
        self.api.validate_contract(self.contract, for_actuation=True)

    def test_validated_flag_alone_is_insufficient(self):
        self.contract["mapping_validated"] = True
        with self.assertRaises(self.api.ContractError):
            self.api.validate_contract(self.contract, for_actuation=True)

    def test_contract_rejects_wrong_units_modes_dimensions_and_color(self):
        for field, value in (("joint_unit", "deg"), ("schema_version", "2.0")):
            with self.subTest(field=field):
                changed = copy.deepcopy(self.contract)
                changed[field] = value
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_contract(changed)
        for section, field, value in (("state", "shape", [6]), ("action", "mode", "requested_target"), ("action", "dtype", "float64"), ("gripper", "closed", 1.0)):
            with self.subTest(section=section, field=field):
                changed = copy.deepcopy(self.contract)
                changed[section][field] = value
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_contract(changed)
        self.contract["cameras"]["front"]["color"] = "BGR"
        with self.assertRaises(self.api.ContractError):
            self.api.validate_contract(self.contract)

    def test_canonical_record_json_round_trip(self):
        record = json.loads(json.dumps(example_record(), allow_nan=False))
        self.api.validate_record(record, self.contract, expected_episode_id="ep-001")

    def test_wrong_dimensions_are_rejected(self):
        for field in ("state", "action"):
            for count in (6, 8):
                with self.subTest(field=field, count=count):
                    record = example_record()
                    record[field] = [0.0] * count
                    with self.assertRaises(self.api.ContractError):
                        self.api.validate_record(record, self.contract)

    def test_nonfinite_and_boolean_vector_values_are_rejected(self):
        for field in ("state", "action"):
            for value in (float("nan"), float("inf"), -float("inf"), True, "0.1"):
                with self.subTest(field=field, value=value):
                    record = example_record()
                    record[field][0] = value
                    with self.assertRaises(self.api.ContractError):
                        self.api.validate_record(record, self.contract)

    def test_gripper_range_is_checked_for_state_and_action(self):
        for field in ("state", "action"):
            for value in (-0.01, 1.01):
                with self.subTest(field=field, value=value):
                    record = example_record()
                    record[field][-1] = value
                    with self.assertRaises(self.api.ContractError):
                        self.api.validate_record(record, self.contract)

    def test_gripper_endpoints_are_valid(self):
        self.api.validate_record(example_record(), self.contract)

    def test_wrong_episode_action_is_rejected(self):
        with self.assertRaises(self.api.ContractError):
            self.api.validate_record(example_record(), self.contract, expected_episode_id="new-episode")

    def test_old_or_duplicate_sequence_is_rejected(self):
        previous = example_record()
        previous["observation_seq"] = 4
        for seq in (3, 4, True, -1, 1.5):
            with self.subTest(seq=seq):
                record = example_record()
                record.update(observation_seq=seq, sim_time_s=1.0)
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_record(record, self.contract, previous_record=previous)

    def test_previous_episode_cannot_be_reused(self):
        previous = example_record()
        previous["episode_id"] = "old-episode"
        with self.assertRaises(self.api.ContractError):
            self.api.validate_record(example_record(), self.contract, previous_record=previous)

    def test_time_must_increase_with_sequence(self):
        previous = example_record()
        previous["sim_time_s"] = 1.0
        for timestamp in (0.5, 1.0, float("nan"), True, -0.1):
            with self.subTest(timestamp=timestamp):
                record = example_record()
                record.update(observation_seq=1, sim_time_s=timestamp)
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_record(record, self.contract, previous_record=previous)

    def test_valid_next_record_is_accepted(self):
        previous = example_record()
        record = example_record()
        record.update(observation_seq=1, sim_time_s=1 / 30)
        record["images"]["front"]["capture_time_s"] = 1 / 30
        self.api.validate_record(record, self.contract, previous_record=previous)

    def test_missing_camera_and_future_image_are_rejected(self):
        record = example_record()
        record["images"] = {}
        with self.assertRaises(self.api.ContractError):
            self.api.validate_record(record, self.contract)
        record = example_record()
        record["images"]["front"]["capture_time_s"] = 0.5
        with self.assertRaises(self.api.ContractError):
            self.api.validate_record(record, self.contract)

    def test_split_groups_accept_independent_sources(self):
        episodes = [
            {"episode_id": "a", "source_group_id": "source-a", "split": "train"},
            {"episode_id": "b", "source_group_id": "source-a", "split": "train"},
            {"episode_id": "c", "source_group_id": "source-c", "split": "test"},
        ]
        self.api.validate_split_groups(episodes)

    def test_split_leakage_rejected_even_with_distinct_episode_ids(self):
        for other_split in ("validation", "test"):
            with self.subTest(split=other_split):
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_split_groups([
                        {"episode_id": "a", "source_group_id": "same-expert-trajectory", "split": "train"},
                        {"episode_id": "replay-a", "source_group_id": "same-expert-trajectory", "split": other_split},
                    ])

    def test_missing_source_unknown_split_and_duplicate_episode_rejected(self):
        for episodes in (
            [{"episode_id": "a", "split": "train"}],
            [{"episode_id": "a", "source_group_id": "g", "split": "dev"}],
            [{"episode_id": "a", "source_group_id": "g", "split": "train"}] * 2,
        ):
            with self.subTest(episodes=episodes):
                with self.assertRaises(self.api.ContractError):
                    self.api.validate_split_groups(episodes)


if __name__ == "__main__":
    unittest.main()
