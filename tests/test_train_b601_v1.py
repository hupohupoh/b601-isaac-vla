"""CPU/mocked contract tests for the real native-loop training adapter."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "scripts/train_b601_v1.py"


def load_adapter():
    if not PATH.exists():
        return None
    spec = importlib.util.spec_from_file_location("b601_training_adapter_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TASKS = [
    {"task_id": 1, "task_index": 0, "task": "Original author task A", "source_id": 1},
    {"task_id": 2, "task_index": 1, "task": "Original author task B", "source_id": 2},
]
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": [7], "names": None},
    "action": {"dtype": "float32", "shape": [7], "names": None},
    "observation.images.external": {"dtype": "video", "shape": [4, 5, 3], "names": ["height", "width", "channels"]},
    "observation.images.wrist": {"dtype": "video", "shape": [4, 5, 3], "names": ["height", "width", "channels"]},
}


class TinyDataset:
    def __init__(self, episodes):
        self.episodes = episodes
        self.hf_dataset = {
            "episode_index": np.repeat(episodes, 3),
            "task_index": np.repeat([0, 1], 3),
            "task_id": np.repeat([1, 2], 3),
            "source_id": np.repeat([1, 2], 3),
            "source_episode_index": np.repeat([0, 1], 3),
            "action": np.arange(42, dtype=np.float32).reshape(6, 7),
            "observation.state": np.arange(42, dtype=np.float32).reshape(6, 7) / 10,
        }
        stats = {key: {"mean": np.zeros(7), "std": np.ones(7)} for key in ("action", "observation.state")}
        self.meta = types.SimpleNamespace(features=FEATURES, stats=stats, camera_keys=["observation.images.external", "observation.images.wrist"])
        self.num_frames = 6
        self.num_episodes = 2
        self.image_transforms = None

    def __len__(self):
        return 6

    def __getitem__(self, index):
        end = 2 if index < 3 else 5
        positions = np.arange(index, index + 50)
        result = {key: value[index] for key, value in self.hf_dataset.items() if key not in ("action",)}
        result["action"] = self.hf_dataset["action"][np.minimum(positions, end)]
        result["action_is_pad"] = positions > end
        result["task"] = TASKS[int(result["task_index"])]["task"]
        for key in self.meta.camera_keys:
            result[key] = np.zeros((3, 4, 5), dtype=np.float32)
        return result


class FakeTrainConfig(types.SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.accelerator = types.SimpleNamespace(mixed_precision="no", gradient_accumulation=types.SimpleNamespace(steps=1))
        self.job = types.SimpleNamespace(is_remote=False)

    def validate(self):
        if self.output_dir.exists():
            raise FileExistsError(self.output_dir)

    def to_dict(self):
        return vars(self)


class TrainingAdapterTests(unittest.TestCase):
    def setUp(self):
        self.api = load_adapter()
        self.assertIsNotNone(self.api, "Native weighted training adapter has not been implemented")
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.release = self.project / "datasets/b601_dataset_v1"
        self.base = self.project / "models/SmolVLA-base"
        self.vlm = self.project / "models/SmolVLM2-500M-Video-Instruct"
        self.base.mkdir(parents=True)
        self.vlm.mkdir(parents=True)
        self.release.mkdir(parents=True)
        raw = {"type": "smolvla", "device": "cpu", "max_state_dim": 32, "max_action_dim": 32,
               "prefix_length": 0, "pad_language_to": "max_length", "num_expert_layers": 0,
               "chunk_size": 50, "n_action_steps": 50, "n_obs_steps": 1,
               "input_features": {"observation.state": {"type": "STATE", "shape": [6]}, **{f"observation.images.base{i}": {"type": "VISUAL", "shape": [3, 4, 5]} for i in range(3)}},
               "output_features": {"action": {"type": "ACTION", "shape": [6]}}}
        (self.base / "config.json").write_text(json.dumps(raw), encoding="utf-8")
        (self.base / "model.safetensors").write_bytes(b"Mock weight; never loaded")
        for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"):
            (self.vlm / name).write_text("{}", encoding="utf-8")
        self.train = TinyDataset([0, 1])
        self.val = TinyDataset([2, 3])
        self.sampler = types.SimpleNamespace(weights=np.full(6, 1 / 6), num_samples=6)
        manifest = {"root": self.release, "info": {"fps": 30, "features": FEATURES, "total_episodes": 4, "total_frames": 12},
                    "tasks": TASKS, "sources": [{"source_id": 1}, {"source_id": 2}],
                    "splits": {"train_episode_indices": [0, 1], "val_episode_indices": [2, 3]},
                    "sampling": {"mode": "source_then_task", "source_weights": {"1": 1, "2": 1}, "task_weights": {"1": 1, "2": 1}}}
        self.helper = types.SimpleNamespace(
            read_release_config=mock.Mock(return_value=manifest),
            load_training_dataset=mock.Mock(return_value=(self.train, self.sampler)),
            _new_official_dataset=mock.Mock(return_value=self.val),
            validate_row_identifiers=lambda columns, tasks: {key: list(columns[key]) for key in ("task_index", "task_id", "source_id", "episode_index", "source_episode_index")},
            MODEL_INPUT_KEYS=("observation.state", "action", "observation.images.external", "observation.images.wrist"),
        )
        self.loader_calls = []

        def dataloader(dataset, **kwargs):
            item = types.SimpleNamespace(dataset=dataset, kwargs=kwargs)
            self.loader_calls.append(item)
            return item

        self.policy = types.SimpleNamespace(to=mock.Mock())
        self.policy.to.return_value = self.policy
        self.policy_class = types.SimpleNamespace(from_pretrained=mock.Mock(return_value=self.policy))
        self.apis = types.SimpleNamespace(
            decode_smol_config=lambda data: types.SimpleNamespace(**data),
            TrainPipelineConfig=FakeTrainConfig,
            DatasetConfig=lambda **kwargs: types.SimpleNamespace(**kwargs),
            TrackioConfig=lambda **kwargs: types.SimpleNamespace(**kwargs),
            make_pre_post_processors=mock.Mock(return_value=("fresh_pre", "fresh_post")),
            policy_class=self.policy_class,
            torch=types.SimpleNamespace(utils=types.SimpleNamespace(data=types.SimpleNamespace(DataLoader=dataloader))),
        )

    def arguments(self, *extra):
        return self.api.parse_args(["--project-root", str(self.project), "--run-name", "test-run", "--check-only", *extra])

    def prepare(self):
        with mock.patch.dict(os.environ):
            return self.api.prepare(self.arguments(), apis=self.apis, helper=self.helper)

    def test_cli_rejects_nonpositive_huge_steps_and_unsafe_run_names(self):
        for options in (("--steps", "0"), ("--steps", "100001"), ("--batch-size", "0"), ("--eval-freq", "-1"), ("--save-freq", "0"), ("--run-name", "../outside")):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.arguments(*options)

    def test_only_one_full_gpu_uuid_can_authorize_training(self):
        good = "GPU-12345678-1234-1234-1234-123456789abc"
        self.assertEqual(self.api.require_single_gpu_uuid(good), good)
        for value in ("", "0", "cpu", "GPU-idle", good + "," + good, "MIG-" + good, " " + good):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.api.require_single_gpu_uuid(value)

    def test_prepare_keeps_base_architecture_but_replaces_seven_dimensional_features(self):
        ctx = self.prepare()
        policy = ctx.cfg.policy
        self.assertEqual(policy.input_features["observation.state"]["shape"], [7])
        self.assertEqual(policy.output_features["action"]["shape"], [7])
        self.assertEqual(set(policy.input_features), {"observation.state", "observation.images.external", "observation.images.wrist"})
        self.assertEqual((policy.max_state_dim, policy.max_action_dim), (32, 32))
        self.assertEqual((policy.prefix_length, policy.pad_language_to, policy.num_expert_layers), (0, "max_length", 0))
        self.assertEqual(policy.vlm_model_name, str(self.vlm))
        self.assertFalse(policy.load_vlm_weights)
        self.assertFalse(policy.push_to_hub)
        self.assertFalse(ctx.cfg.trackio.enable)
        self.assertEqual(policy.device, "cpu")
        self.policy_class.from_pretrained.assert_not_called()

    def test_manifest_factory_never_resplits_and_uses_training_stats_for_val(self):
        ctx = self.prepare()
        native = types.SimpleNamespace(make_train_eval_datasets=mock.Mock(), make_dataloaders=mock.Mock(), make_policy=mock.Mock(), make_pre_post_processors=mock.Mock())
        hooks = self.api.build_hooks(native, ctx)
        self.assertEqual(hooks["make_train_eval_datasets"](ctx.cfg), (self.train, self.val))
        native.make_train_eval_datasets.assert_not_called()
        self.assertEqual(self.helper._new_official_dataset.call_args.kwargs["episodes"], [2, 3])
        self.assertEqual(self.helper.load_training_dataset.call_args.kwargs["delta_timestamps"]["action"], [i / 30 for i in range(50)])
        self.assertIs(self.val.meta.stats, self.train.meta.stats)

    def test_strict_loader_and_fresh_processors_are_callable_cpu_preflight_interfaces(self):
        ctx = self.prepare()
        self.assertIs(ctx.model_loader(), self.policy)
        kwargs = self.policy_class.from_pretrained.call_args.kwargs
        self.assertTrue(kwargs["strict"])
        self.assertTrue(kwargs["local_files_only"])
        self.assertIs(kwargs["config"], ctx.cfg.policy)
        self.assertEqual(ctx.processor_factory(), ("fresh_pre", "fresh_post"))
        proc = self.apis.make_pre_post_processors.call_args.kwargs
        self.assertIsNone(proc["pretrained_path"])
        self.assertIs(proc["dataset_stats"], self.train.meta.stats)

    def test_balanced_eval_is_fixed_by_source_and_task_and_uses_no_random_sampler(self):
        ctx = self.prepare()
        selected = list(ctx.val_indices)
        self.assertEqual(len(selected), 40)
        self.assertEqual([int(self.val.hf_dataset["source_id"][i]) for i in selected].count(1), 20)
        self.assertEqual([int(self.val.hf_dataset["source_id"][i]) for i in selected].count(2), 20)
        self.assertEqual(selected, list(self.prepare().val_indices))

    def test_dataloader_hook_matches_training_identity_not_equality_and_restores_api(self):
        ctx = self.prepare()
        original_loader = self.apis.torch.utils.data.DataLoader
        clone = TinyDataset([0, 1])
        clone.__class__ = type("EqualDataset", (TinyDataset,), {"__eq__": lambda self, other: True})

        def native_loaders(cfg, dataset, eval_dataset, step, parallel_dims):
            self.assertEqual(cfg.max_eval_samples, 0, "Native automatic val subsampling must be bypassed")
            return tuple(self.apis.torch.utils.data.DataLoader(item, batch_size=4, shuffle=True, sampler="native") for item in (dataset, eval_dataset, clone))

        native = types.SimpleNamespace(make_dataloaders=native_loaders)
        hooks = self.api.build_hooks(native, ctx)
        loaders = hooks["make_dataloaders"](ctx.cfg, self.train, self.val, 0, types.SimpleNamespace(dp_world_size=1))
        self.assertIs(loaders[0].kwargs["sampler"], self.sampler)
        self.assertFalse(loaders[0].kwargs["shuffle"])
        self.assertEqual(list(loaders[1].kwargs["sampler"]), list(ctx.val_indices))
        self.assertFalse(loaders[1].kwargs["shuffle"])
        self.assertEqual(loaders[2].kwargs["sampler"], "native")
        self.assertTrue(loaders[2].kwargs["shuffle"])
        self.assertIs(self.apis.torch.utils.data.DataLoader, original_loader)
        self.assertEqual(ctx.cfg.max_eval_samples, 40)
        self.assertEqual(set(loaders[0].dataset[0]), set(self.helper.MODEL_INPUT_KEYS) | {"task", "action_is_pad"})

    def test_hook_install_restores_all_native_functions_after_failure(self):
        ctx = self.prepare()
        originals = {name: mock.Mock(name=name) for name in ("make_train_eval_datasets", "make_dataloaders", "make_policy", "make_pre_post_processors")}
        native = types.SimpleNamespace(**originals)
        with self.assertRaises(RuntimeError):
            with self.api.install_training_hooks(native, ctx):
                self.assertIsNot(native.make_policy, originals["make_policy"])
                raise RuntimeError("test restoration")
        for name, original in originals.items():
            self.assertIs(getattr(native, name), original)

    def test_shift_check_verifies_zero_based_delta_and_padding_without_relabeling(self):
        ctx = self.prepare()
        checked = self.api.check_context(ctx)
        self.assertTrue(checked["shift"]["passed"])
        self.assertEqual(checked["shift"]["delta_timestamps"], [i / 30 for i in range(50)])
        self.assertEqual(checked["policy_loader_plan"]["strict"], True)
        self.assertFalse(checked["large_model_constructed"])
        self.policy_class.from_pretrained.assert_not_called()

    def test_resume_loads_checkpoint_weights_not_base_and_saved_processors(self):
        ctx = self.prepare()
        ctx.cfg.resume = True
        ctx.cfg.checkpoint_path = self.project / 'outputs/train/old/checkpoints/002000'
        ctx.resume_step = 2000
        self.api.strict_policy(ctx)
        self.assertEqual(self.policy_class.from_pretrained.call_args.args[0],
            str(ctx.cfg.checkpoint_path / 'pretrained_model'))
        native = types.SimpleNamespace(make_dataloaders=mock.Mock())
        hook = self.api.build_hooks(native, ctx)['make_pre_post_processors']
        hook(ctx.cfg.policy, pretrained_path=ctx.cfg.checkpoint_path / 'pretrained_model',
             preprocessor_overrides={'device_processor': {'device': 'cuda'}})
        kwargs = self.apis.make_pre_post_processors.call_args.kwargs
        self.assertEqual(kwargs['pretrained_path'], str(ctx.cfg.checkpoint_path / 'pretrained_model'))
        self.assertNotIn('dataset_stats', kwargs)

    def test_resume_verifier_accepts_accelerated_scheduler_wrapper(self):
        ctx = self.prepare()
        ctx.cfg.resume = True
        ctx.resume_step = 2000
        names = ('make_train_eval_datasets', 'make_dataloaders', 'make_policy', 'make_pre_post_processors', 'resume_after_prepare')
        native = types.SimpleNamespace(**{k: mock.Mock() for k in names})
        restore = native.resume_after_prepare
        opt = types.SimpleNamespace(state={0: {'step': types.SimpleNamespace(item=lambda: 2000)}},
                                    param_groups=[{'lr': 6.631457847577869e-05}])
        scheduler = types.SimpleNamespace(scheduler=types.SimpleNamespace(last_epoch=2000))
        with self.api.install_training_hooks(native, ctx), contextlib.redirect_stdout(io.StringIO()):
            native.resume_after_prepare(ctx.cfg, None, self.policy, opt, scheduler)
        restore.assert_called_once()
        self.assertIs(native.resume_after_prepare, restore)

    def test_check_only_never_imports_native_train_or_constructs_policy(self):
        args = ["--project-root", str(self.project), "--run-name", "test-run", "--check-only"]
        with mock.patch.object(self.api, "_load_apis", return_value=self.apis), mock.patch.object(self.api, "_load_release_helper", return_value=self.helper), mock.patch.object(self.api, "_import_native_train") as native, contextlib.redirect_stdout(io.StringIO()), mock.patch.dict(os.environ):
            self.assertEqual(self.api.main(args), 0)
        native.assert_not_called()
        self.policy_class.from_pretrained.assert_not_called()
        plans = list((self.project / "reports/training_plans").glob("*.json"))
        self.assertTrue(plans)


if __name__ == "__main__":
    unittest.main()
