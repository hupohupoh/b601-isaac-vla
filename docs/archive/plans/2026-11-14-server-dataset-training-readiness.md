# Uploaded dataset verification and training readiness

User asks to check the completed upload, determine whether training should start and give usable instructions. Retain prior cleanup intent while keeping unrelated sirui_pj/leaphand/right_5000 files untouched.

1. Verify the uploaded10.94GB archive against its knownSHA; extract safely under the existing B601 project's datasets directory and validate package hashes.
2. Check the existing isolated SmolVLA Python3.12 environment, offline dataset reader, train/val isolation, weighted sampler and seven-dimensional features. Do not modify the frozen model environment or shared packages.
3. Prepare a concrete training entry point preserving original text, train-only statistics, equal-source/task sampling, offline pretrained VLM resolution, checkpoint and processor persistence. Prefer the official training loop and APIs.
4. CPU-only preprocessing/shape checks are authorized. Only the coordinating agent can run GPU work; all existing GPU processes are foreign to this task, even when utilization is0. No training starts on an occupied card.
5. Deploy the launcher/config and produce separate preflight, short-training and full-training commands through the existing occupancy guard. Publish actual checks and limitations. No real robot or simulator control.
