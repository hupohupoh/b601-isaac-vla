# VLA P0 environment

Remote project: `/data/user/wangminghang/sirui_pj/b601_isaac_vla`.
Only the coordinating agent runs CUDA work through `scripts/gpu_guard.py`.

## Fixed upstream versions

| Component | Fixed version |
|---|---|
| NVIDIA Isaac-GR00T source | `3b49067943eb1ab2eb2203b93d461c4390c78da3` |
| GR00T N1.7 base model | `nvidia/GR00T-N1.7-3B`, revision `373d34e2723d928870157d07dc216a19a624b5bb` |
| GR00T Python | Existing Python 3.12.13 interpreter, new isolated `environments/groot-py312` |
| GR00T CUDA packages | `torch==2.9.0+cu128`, `torchvision==0.24.0+cu128`, `triton==3.5.0` |
| LeRobot source | `45a0756dfda4010eef6c0bfb2a95c5dd23c03fc6` |
| SmolVLA model | `lerobot/smolvla_base`, revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` |
| SmolVLM configuration/tokenizer | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, revision `7b375e1b73b11138ff12fe22c8f2822d8fe03467` |

Both model environments have `include-system-site-packages=false`. The old
`sirui_pj/.venv` inherits `mjlab` packages and is deliberately unused. The existing
`miniconda3/envs/default/bin/python` supplies Python and the standard library; its
packages and configuration are unchanged.

## Installation and downloads

`UV_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, and `TMPDIR` point into this project.
Downloads use at most four concurrent transfers per installer, later reduced to
two per installer; numerical/build work uses two CPU threads. Installation
commands hide all CUDA devices. No driver, system package, CUDA toolkit, shared
environment, or shared HOME cache is modified.

GR00T's complete root dependency list also includes DeepSpeed, ONNX and TensorRT.
P0 uses an explicitly recorded inference subset preserving upstream version
constraints, omitting those training/deployment tools. This subset is not a full
upstream `uv sync` environment. The first subset attempt stopped because the
official `flash-attn==2.8.3` cp312/cu12/torch2.9 wheel URL timed out. See
`logs/vla_install_inference.log`; no alternate version was selected.
The same official wheel subsequently downloaded on the local computer
(253,780,426 bytes), transferred to `cache/wheels`, and is used for the retry in
`logs/vla_install_inference_retry.log`.

GR00T's base repository is public and ungated: all files total 6,927,377,348 bytes,
of which two safetensor shards total 6,910,499,416 bytes. Model metadata alone does
not establish that all weights are downloaded; check `reports/vla_setup.json` and
actual file sizes.

GR00T model construction additionally calls `from_pretrained` for
`nvidia/Cosmos-Reason2-2B`, covering both backbone weights and processor files.
That repository is gated (`auto`), revision
`9ce19a195e423419c349abfc86fd07178b230561`. Anonymous access to its processor file
initially returned HTTP 401. The user subsequently accepted the model license and
authenticated in the project-specific HF directory. The coordinator verified
access and the complete fixed-revision Cosmos model on both computers. This
authorization is no longer a blocker. The agent does not inspect existing
credentials. The coordinating agent owns the authentication tooling; the
incomplete `environments/hf-tools` directory is unused.

Remote HF HTTPS connections timed out, while GitHub source clones and the
official PyTorch wheel index worked. Public model files are therefore downloaded
on the local computer and transferred with SCP. SmolVLA's model tensor file is
906,712,520 bytes. SmolVLM's public processor and tokenizer files suffice when the
documented `load_vlm_weights=False` option is used before strictly loading the
complete official SmolVLA checkpoint; this avoids a redundant backbone download.

## Smoke-test meaning and launch

`scripts/vla_model_smoke.py` defaults to CPU-only metadata inspection and does not
import torch. `--execute` requires a single GPU UUID in `CUDA_VISIBLE_DEVICES`.
Only the coordinator may use that option, through the guard after dependency and
weight verification. The script is offline, caps the PyTorch allocator at 20%,
sets two CPU threads, strictly loads official weights, and makes one action
prediction with three synthetic camera images and native six-dimensional state.
Its JSON includes dimensions, finite output, timing and peak allocator memory.
It does not send actions to any robot or simulator.

The checkpoint has six native state/action dimensions. B601-DM needs six arm
joints plus a gripper, real normalization statistics and a task-specific
configuration. A successful synthetic SmolVLA prediction does not validate that
seven-dimensional B601 interface or demonstrate a successful physical task.

The GR00T B601 example uses `NEW_EMBODIMENT` and a fine-tuned checkpoint, with
relative arm actions and an absolute gripper target. Its base processor has no
`NEW_EMBODIMENT` modality/statistics entry, and the official policy explicitly
rejects that combination. Do not manufacture statistics to run a claimed B601
zero-shot baseline.

After the coordinator confirms the environment is ready, the guarded command is:

```bash
P=/data/user/wangminghang/sirui_pj/b601_isaac_vla
python3 "$P/scripts/gpu_guard.py" \
  --samples 3 --interval 3 --timeout 180 \
  --report "$P/reports/vla_guard.json" -- \
  "$P/environments/smolvla-py312/bin/python" \
  "$P/scripts/vla_model_smoke.py" --execute \
  --project-root "$P" --output "$P/reports/vla_model_smoke.json"
```

This command is documentation, not evidence that a model run has happened.
The coordinator chooses a currently idle GPU UUID; no persistent GPU index is
assumed. CPU boundary tests are in `tests/test_vla_model_smoke.py`.

## Observed SmolVLA P0 result

The coordinator subsequently ran this command through the GPU guard. The guard
passed and the child exited with code 0 in 31.552 seconds. Strict checkpoint
loading took 21.632 seconds; one prediction took 1.082 seconds and returned a
finite `(1, 6)` action. Peak PyTorch allocation was 1,271,962,624 bytes and peak
reservation was 1,317,011,456 bytes. See `reports/vla_guard.json` and
`reports/vla_model_smoke.json` for the original evidence.

The environment contains 77 mutually compatible installed packages (`uv pip
check`, exit 0), including LeRobot 0.7.1 at the fixed source SHA,
Transformers 5.22.2, Hugging Face Hub 2.4.0 and NumPy 2.2.6. The package freeze is
`environments/smolvla-freeze.txt`. The setup agent's CPU import/configuration
check explicitly reported `torch.cuda.is_initialized() == False`.

This establishes an actual pretrained model forward on the A800. It establishes
neither B601-DM adaptation nor a physical grasp/place result. The SmolVLA
environment is frozen after that passing run.

GR00T public weight downloads were paused by the coordinator for local storage
migration. Both download processes exited and both partial files were confirmed
closed. Local `models` now resolves through a junction to
`D:\sirui_pj\b601_isaac_vla\models`; every resumed large download checked that
resolved destination before opening a write handle. The preserved partials were
resumed using HTTP Range only after the server confirmed HTTP 206 and the exact
start offset and total length. Both shards then completed and matched the
official HF LFS SHA-256 values, recorded in `reports/groot_weight_integrity.json`.
Their transfer to the remote project is a separate step; local completion is not
evidence that the remote model can load. The initial SCP transfer was replaced
with direct official CDN transfer after short network probes: the HF frontend
was unreachable from the server, while `us.aws.cdn.hf.co` supported exact HTTP
Range resumes at about 20 MB/s. Temporary public CDN URLs were obtained from the
official metadata API without a token, passed only in memory through SSH stdin,
and never logged or saved. Both complete remote shards matched the original
official LFS hashes; evidence is in `reports/groot_cdn_*.json`.

## Native GR00T smoke

`scripts/groot_model_smoke.py` reads the original base processor and statistics,
selecting `oxe_droid_relative_eef_relative_joint`. Its state has 9 EEF values,
1 gripper value and 7 joint values, totaling 17; the two cameras each use the
checkpoint's two-frame history and the action horizon is 40. Synthetic EEF
translation and joints use checkpoint means; the rotation is a valid identity
rotation. This is a DROID runtime check, with no B601 claims.

The default command only inspects JSON and does not import torch. Execution
requires the coordinator's single GPU UUID, complete GR00T shards and a complete
4,877,470,304-byte Cosmos tensor file. The first guarded attempt used a fixed
project HF cache snapshot but failed before prediction: Transformers 4.57.3's
tokenizer Mistral regex check attempted a model metadata lookup for the remote
repository name even with offline mode enabled. That attempt is preserved in
`reports/groot_model_smoke_attempt1.json` and `reports/groot_guard_attempt1.*`.

The passing attempt uses a small derived runtime view under
`models/groot-runtime/GR00T-N1.7-3B`. It changes exactly two official parameters:
`config.model_name` and `processor_kwargs.model_name`, both pointing to the local
alias `models/groot-runtime/nvidia/Cosmos-Reason2-2B`. The alias resolves to the
same complete fixed-revision Cosmos directory. Its `nvidia/Cosmos-Reason2`
substring is retained because the upstream backbone factory uses that substring
to select its Qwen implementation. A local directory also lets the tokenizer
skip the unnecessary remote metadata lookup. Full CPU-only offline processor
loading passed with CUDA uninitialized before the GPU retry.

Original checkpoint metadata, hyperparameters, embodiment, statistics and weights
remain unchanged. Only two derived JSON files are written; the weight/statistics
files are links to the originals. Exact semantic differences, original/derived
hashes and resolved paths are recorded in `reports/groot_runtime_view.json`.
Neither the upstream code nor dependency versions were patched.

The script enforces offline HF access, two CPU threads, the 20% PyTorch allocator
limit and one prediction. Upstream `get_action(strict=True)` checks observation
and action keys, dtypes, batch and horizon; the wrapper additionally verifies
exact native action widths and finiteness. Seven CPU boundary tests cover the
native metadata contract, rejection of missing statistics and `NEW_EMBODIMENT`,
the GPU UUID gate, incomplete Cosmos weights, invalid action width and the
two-field-only metadata redirection. All HF access stays offline; optional
Albumentations update checks and WandB logging are disabled. Triton, Torch
Inductor, CUDA, XDG and temporary caches point into this project.

## Observed GR00T P0 result

The coordinator's retry passed its GPU guard with exit code 0 in 25.085 seconds.
Loading took 15.872 seconds and exactly one prediction took 1.876 seconds. The
native DROID actions were finite with shapes `(1, 40, 9)`, `(1, 40, 1)` and
`(1, 40, 7)`, passing upstream strict validation and native width checks. Peak
PyTorch allocation was 6,467,034,112 bytes and reservation was 6,530,531,328 bytes,
within the unchanged 20% allocator limit. Evidence is in
`reports/groot_model_smoke.json` and `reports/groot_guard.json`.

The inference subset and editable source installation exited successfully; CPU
imports of the model registry and policy plus real configuration parsing passed
with `torch.cuda.is_initialized() == False`. Actual dependency versions are in
`configs/dependencies/groot-inference.txt` and
`configs/dependencies/smolvla.txt`; source and model revisions are in
`configs/dependencies/vla-sources.json`. DeepSpeed, ONNX and TensorRT remain
outside this P0 inference profile. Real video decoding and training dependencies
must be validated when those stages start.

A nonfatal missing kernel-cache-directory warning was addressed by creating
`cache/xdg/torch/kernels` inside the project. No extra GPU run was performed for
that directory creation. The final setup record preserves all installation and
GPU attempts in `reports/vla_setup.json`; no setup-owned background download or
installer remained at the final process audit.

Both model results establish native synthetic runtime forwards. Neither is a
B601-DM adapted policy or evidence of successful physical grasping and placing.

## Official references

- [Fixed GR00T dependencies](https://github.com/NVIDIA/Isaac-GR00T/blob/3b49067943eb1ab2eb2203b93d461c4390c78da3/pyproject.toml)
- [Fixed B601-DM example](https://github.com/NVIDIA/Isaac-GR00T/tree/3b49067943eb1ab2eb2203b93d461c4390c78da3/examples/rebot-arm-dm)
- [GR00T model](https://huggingface.co/nvidia/GR00T-N1.7-3B)
- [Cosmos access and license](https://huggingface.co/nvidia/Cosmos-Reason2-2B)
- [Fixed LeRobot source](https://github.com/huggingface/lerobot/tree/45a0756dfda4010eef6c0bfb2a95c5dd23c03fc6)
- [SmolVLA model](https://huggingface.co/lerobot/smolvla_base)
