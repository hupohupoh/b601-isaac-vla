"""冒烟 gate：确认 1:1:1 采样真的生效，否则拒绝启动全长训练。

硬 gate（任一不过 => FAIL）：
  1) 日志里出现 "[sampler] ... replacing native ..." —— train loader 的采样器被替换
  2) 真实 batch 的任务配比落在 [0.29, 0.38]（原生采样会是 0.20/0.64/0.16，必然出界）
  3) 没有 OutOfMemoryError
  4) 进度走到 30/30
软提示（只打印）：首 loss 是否与 B 组基线 0.297 不同
"""
import ast, re, sys

path = sys.argv[1]
txt = open(path, errors="ignore").read()
flat = txt.replace("\r", "\n")
ok = True

print("=== smoke log:", path)

line = re.search(r"\[sampler\] train loader:[^\n]*", txt)
if line:
    print("[1] sampler 注入: OK ->", line.group(0).strip())
else:
    print("[1] sampler 注入: MISSING（训练仍走原生 EpisodeAwareSampler）")
    ok = False

ms = re.findall(r"\[mix\] batches=(\d+) frames=(\d+) share=(\{[^}]*\})", txt)
if not ms:
    print("[2] 任务配比日志: MISSING")
    ok = False
else:
    batches, frames, share = ms[-1]
    d = ast.literal_eval(share)
    print(f"[2] 任务配比: batches={batches} frames={frames}  (判据 0.29 <= x <= 0.38)")
    bad = False
    for k, v in sorted(d.items(), key=lambda kv: str(kv[0])):
        flag = "OK" if 0.29 <= v <= 0.38 else "OUT-OF-RANGE"
        if flag != "OK":
            bad = True
        print(f"     {k[:58]:58s} {v:.4f}  {flag}")
    if bad:
        ok = False

n_oom = txt.count("OutOfMemoryError")
print(f"[3] OutOfMemoryError count = {n_oom}")
if n_oom:
    ok = False

steps = re.findall(r"\| *(\d+)/(\d+) \[", flat)
if steps and steps[-1][0] == steps[-1][1]:
    print(f"[4] 进度 = {steps[-1][0]}/{steps[-1][1]}  完整")
else:
    print(f"[4] 进度 = {steps[-1] if steps else '未采到'}  !! 未跑完")
    ok = False

losses = re.findall(r"loss:([0-9.]+)", flat)
print(f"[5] 训练 loss 序列前 4 个 = {losses[:4]}  (B 组基线首值 0.297，仅供参考)")
if losses and abs(float(losses[0]) - 0.297) <= 0.005:
    print("     提示: 首 loss 与 B 组几乎相同，虽有配比证据，但建议人工再核一次")

print("VERDICT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
