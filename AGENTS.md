# B601 Isaac VLA project boundaries

- Work only in this project directory and its named local artifact storage `D:\sirui_pj\b601_isaac_vla` (models and wheel staging). The local `models` junction points to that storage's `models` directory. Remote mirror: `/data/user/wangminghang/sirui_pj/b601_isaac_vla`.
- Do not modify sibling projects, shared Python installations, GPU drivers or system packages.
- Only the coordinating agent may launch GPU work. Recheck occupancy immediately before each run; select an idle GPU by UUID, never assume a persistent index.
- Never kill, pause, reset, reconfigure or signal another user's job. Our advisory locks do not reserve a GPU against external jobs.
- GPU smoke tests must be bounded, use low CPU thread counts and write logs here. If another compute job appears on the selected GPU, stop only our child process group.
- Local Isaac must run through the existing `F:\isaacsim\env_isaacsim\Scripts\python.exe` without changing that installation.
- P0 evidence is not task success. Synthetic frames and fake model outputs are not physical demonstrations.
- No real-arm connections, motor enable, calibration, or changes to the existing Nano console in phase 1.
- School HPC testing is authorized at `/share/home/2242211591/sirui_pj/b601_isaac_vla`. Submit GPU work through Slurm using the user's existing container. Never run Isaac on the login node, modify the existing container/other projects, or select a GPU outside the allocation. Do not record the supplied SSH password.
