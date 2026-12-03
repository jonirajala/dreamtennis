"""Training loops for the Dreamer 4 phases (Algorithm 1). Each phase loads the previous phase's weights from the
run directory and saves its own: tokenizer.pt, dynamics.pt, agent.pt, imagination.pt. Metrics go to metrics.jsonl.
"""
import json
import math
import re
import shutil
import time

import torch
import yaml

from dreamtennis.agent import AgentHeads, Imagination, build_dynamics, build_tokenizer, encoded, phase2_losses
from dreamtennis.data import Prefetch, Windows, encode_pack, to_device
from dreamtennis.dynamics import shortcut_loss
from dreamtennis.losses import LossNorm
from dreamtennis.transformer import Transformer

PHASES = ("tokenizer", "dynamics", "agent", "imagination")
# The held-out loss terms that decide when a phase has stopped improving (train(until_flat=True)). The agent phase is
# judged on the imitation loss: its video loss was already flat when the dynamics phase ended, and the reward loss
# is a few events per batch. Imagination training has no held-out loss that measures play.
FLAT_TERMS = {"tokenizer": ("mse", "lpips"), "dynamics": ("video",), "agent": ("policy",)}


def decay_start(cfg, steps):
    """The update at which a "wsd" schedule starts decaying (None for "constant")."""
    t = cfg["train"]
    return round(steps * (1 - t["decay_fraction"])) if t["schedule"] == "wsd" else None


def lr_factor(cfg, steps, step):
    """Learning-rate multiplier for update `step` of a run of `steps` updates: linear warm-up, then constant, or with
    "wsd" (warmup-stable-decay) a linear decay to 0 over the last `decay_fraction` of the run."""
    factor = min(1.0, (step + 1) / cfg["train"]["warmup"])
    start = decay_start(cfg, steps)
    if start is not None and step >= start:
        factor *= (steps - step) / max(steps - start, 1)
    return factor


def optimizer(params, cfg, plan):
    """plan["total"]: the run's length, which the schedule reads at every update (until_flat shortens it)."""
    t = cfg["train"]
    opt = torch.optim.AdamW(params, lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))),
                            weight_decay=t["weight_decay"], fused=params[0].is_cuda)  # fused: same maths, one kernel
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_factor(cfg, plan["total"], step))


def load_optimizer(opt, saved):
    """Load a saved optimizer state, keeping this optimizer's fused setting (a state saved without it would turn it
    off; with it, its step counts are moved to the GPU as the fused kernel needs)."""
    for group in saved["param_groups"]:
        group["fused"] = opt.defaults["fused"]
    opt.load_state_dict(saved)


def batch_length(cfg, step):
    """Alternate short and long batches (Dreamer 4, section 3.4)."""
    short, long = cfg["train"]["lengths"]
    return long if step % cfg["train"]["long_every"] == cfg["train"]["long_every"] - 1 else short


def load(run, name, module, device, new=()):
    """Load saved weights; only parameters named in `new` may be missing (they start fresh)."""
    missing, unexpected = module.load_state_dict(torch.load(run / f"{name}.pt", map_location=device)["model"],
                                                 strict=False)
    if unexpected or set(missing) != set(new):
        raise RuntimeError(f"{name}.pt does not match: missing {missing}, unexpected {unexpected}")
    return module.to(device)


@torch.no_grad()
def set_latent_scale(run, pack_dir, device, n=64, seed=0):
    """Once the tokenizer is trained: put tokenizer.latent_scale into the run's config, 1 / the spread of its latents
    over n random training windows, so the dynamics sees latents of unit spread. A run that has one keeps it (its
    cached latents and dynamics depend on it). The line is inserted into the config text, so its comments stay."""
    path = run / "dreamer.yaml"
    cfg = yaml.safe_load(path.read_text())
    if "latent_scale" in cfg["tokenizer"]:
        return cfg
    tok = load(run, "tokenizer", build_tokenizer(cfg), device).eval()
    frames = Windows(pack_dir, seed=seed).sample(n, cfg["tokenizer"]["context"], device)["frames"]
    std = float(torch.cat([tok.encode(frames[i:i + 8]) for i in range(0, n, 8)]).std())
    scale = round(1 / std, 3)
    why = f"1 / the latents' std ({std:.3f}) over {n} {pack_dir.name} windows"
    text, n_found = re.subn(r"^tokenizer:\n", f"tokenizer:\n  latent_scale: {scale}  # set_latent_scale: {why}\n",
                            path.read_text(), count=1, flags=re.M)
    assert n_found == 1, "no top-level tokenizer section"
    path.write_text(text)
    return yaml.safe_load(path.read_text())


def cached_latents(cfg, run, pack_dir, device):
    """run/latents_<pack>.npy: the pack encoded once by this run's (finished) tokenizer; made on first use. Its scale
    and the pack's size are kept next to it (latents_<pack>.json) and must match, or the dynamics would train on
    latents of one scale and run on another, or on those of an older pack of the same name."""
    out = run / f"latents_{pack_dir.name}.npy"
    meta = out.with_suffix(".json")
    want = {"latent_scale": cfg["tokenizer"]["latent_scale"],
            "frames": json.loads((pack_dir / "meta.json").read_text())["frames"]}
    if out.exists():
        if json.loads(meta.read_text()) != want:
            raise ValueError(f"{out} was encoded as {meta.read_text()}, the run and pack now say {want}")
        return out
    tok = load(run, "tokenizer", build_tokenizer(cfg), device).eval()
    if device.type == "cuda":
        compile_blocks({"tokenizer": tok})
    encode_pack(tok, pack_dir, out, device)
    meta.write_text(json.dumps(want))
    return out


def build(cfg, run, phase, device):
    """The modules a phase trains or needs, with earlier phases' weights loaded."""
    tok = build_tokenizer(cfg)
    if phase == "tokenizer":
        return {"tokenizer": tok.to(device)}
    tok = load(run, "tokenizer", tok, device).eval().requires_grad_(False)
    if phase == "dynamics":
        return {"tokenizer": tok, "dynamics": build_dynamics(cfg).to(device)}
    dyn = build_dynamics(cfg, tasks=cfg["agent"]["tasks"])
    heads = AgentHeads(cfg)
    if phase == "agent":  # the task embedding is new; everything else continues from phase 1
        dyn = load(run, "dynamics", dyn, device, new=["task_embed.weight"])
        return {"tokenizer": tok, "dynamics": dyn, "heads": heads.to(device)}
    state = torch.load(run / "agent.pt", map_location=device)["model"]
    dyn.load_state_dict(state["dynamics"])
    heads.load_state_dict(state["heads"])
    return {"tokenizer": tok, "imagination": Imagination(cfg, tok, dyn.eval(), heads).to(device)}


def compile_blocks(modules):
    """Compile every transformer block in place (fuses the attention's many small ops; 2-3x faster on GPU).
    In place keeps the parameter names, so checkpoints stay loadable. Static shapes: one graph per shape (space and
    time layers, short and long batches: a handful per phase); with symbolic token counts the fused space attention
    cannot index its mask."""
    torch._dynamo.config.recompile_limit = 64
    for module in modules.values():
        for t in [m for m in module.modules() if isinstance(m, Transformer)]:
            for block in t.blocks:
                block.compile(dynamic=False)


def trainable(phase, modules):
    if phase == "tokenizer":
        return modules["tokenizer"]
    if phase == "dynamics":
        return modules["dynamics"]
    if phase == "agent":
        return torch.nn.ModuleDict({"dynamics": modules["dynamics"], "heads": modules["heads"]})
    im = modules["imagination"]
    return torch.nn.ModuleDict({"policy": im.heads.policy, "value": im.value})


def losses(phase, modules, cfg, batch, lpips):
    if phase == "tokenizer":
        return modules["tokenizer"].losses(batch["frames"], lpips)[0], {}
    if phase == "dynamics":
        z = encoded(modules["tokenizer"], batch)
        separate = torch.rand(z.shape[0], device=z.device) < cfg["dynamics"]["separate_images"]
        parts = {}  # logged: which summand a loss spike comes from
        return {"video": shortcut_loss(modules["dynamics"], z, batch["action_in"], batch["has_action"],
                                       separate=separate, parts=parts)[0]}, parts
    if phase == "agent":
        return phase2_losses(modules["tokenizer"], modules["dynamics"], modules["heads"], batch,
                             cfg["dynamics"]["separate_images"]), {}
    return modules["imagination"].losses(batch)


def save(run, phase, modules, name=None):
    if phase == "agent":
        model = {"dynamics": modules["dynamics"].state_dict(), "heads": modules["heads"].state_dict()}
    elif phase == "imagination":
        im = modules["imagination"]
        model = {"policy": im.heads.policy.state_dict(), "value": im.value.state_dict()}
    else:
        model = modules[phase].state_dict()
    torch.save({"model": model}, run / f"{name or phase}.pt")


@torch.no_grad()
def swap(params, ema):
    """Exchange the trained weights with their running average (in place, both ways)."""
    for p, e in zip(params, ema):
        tmp = p.detach().clone()
        p.copy_(e)
        e.copy_(tmp)


@torch.no_grad()
def validate(phase, modules, cfg, windows, device, lpips, batches):
    """The phase's raw loss terms on held-out data, averaged over `batches` batches. The batches and all noise are
    the same at every call, and the training random state is left untouched (a forked random stream)."""
    B = cfg["train"]["batch"][phase]
    T = cfg["imagination"]["context"] if phase == "imagination" else cfg["train"]["lengths"][0]
    totals = {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
        torch.manual_seed(0)
        for i in range(batches):
            batch = to_device(windows.sample_cpu(B, T, step=i), device)
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                terms, extra = losses(phase, modules, cfg, batch, lpips)
            for k, v in {**terms, **extra}.items():
                totals[f"val_{k}"] = totals.get(f"val_{k}", 0.0) + float(v) / batches
    return totals


def extend(run, phase):
    """Make a finished "wsd" run continue from its state before the decay: train it again with more steps and it decays
    again at its new end. The decayed weights and the metrics logged from the decay on are kept apart, named after the
    run's old step count (<phase>.decayed-<steps>.pt, metrics.decayed-<steps>.jsonl)."""
    start = torch.load(run / f"{phase}.state.stable.pt", weights_only=False)["step"]
    lines = (run / "metrics.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    old = 1 + max(r["step"] for r in rows if r["phase"] == phase)
    later = [r["phase"] == phase and r["step"] >= start for r in rows]
    (run / f"metrics.decayed-{old}.jsonl").write_text("".join(l + "\n" for l, x in zip(lines, later) if x))
    (run / "metrics.jsonl").write_text("".join(l + "\n" for l, x in zip(lines, later) if not x))
    if (run / f"{phase}.pt").exists():
        (run / f"{phase}.pt").rename(run / f"{phase}.decayed-{old}.pt")
    shutil.copy(run / f"{phase}.state.stable.pt", run / f"{phase}.state.pt")
    return start


class Paused(Exception):
    """Training was asked to pause: its state is saved and `resume` continues it."""


class Stuck(Exception):
    """The held-out loss is not below train.start_check[phase] at its update: this start has not begun to learn."""


def train(phase, cfg, windows, run, steps, device, lpips=None, log_every=50, resume=False, checkpoint_minutes=15,
          val_windows=None, val_every=500, val_batches=4, until_flat=False, pause=lambda: False):
    """Train one phase up to `steps` updates in total on windows from `windows` (dreamtennis.data.Windows).

    Every `checkpoint_minutes` and at the end, the full training state (weights, optimizer, schedule, loss
    normalizer, step, random states) goes to run/<phase>.state.pt. With `resume`, training continues from it; with a
    larger `steps` this also extends a finished phase. With the "wsd" schedule the state at the start of the decay
    is also kept (<phase>.state.stable.pt): to extend a decayed run, extend() it and resume with more steps. With
    train.keep_every, the state every that many updates is kept too (<phase>.state.<step>.pt).
    Batch k depends only on (data seed, k), so a resumed run sees the same batches as an uninterrupted one. The
    phase's weights go to run/<phase>.pt at the end. With train.ema (a decay, e.g. 0.9999 as in DiT) an exponential
    moving average of the trained weights is kept too and saved as run/<phase>.ema.pt (diffusion models are usually
    evaluated with it); it does not change training.
    With `val_windows`, the loss on held-out data is computed every `val_every` updates and at the end (val_*).
    With `until_flat` (needs val_windows and the "wsd" schedule), `steps` is only an upper limit: the learning rate
    stays constant until the held-out loss (FLAT_TERMS, their geometric mean) averaged over the last
    train.flat.window validations is not train.flat.min_gain below its average over the window before, judged from
    train.flat.min_updates[phase] on (a loss can stand still for a long time early in training and then fall); the
    decay then starts at once and takes the same share of the run as always (decay_fraction), and the run ends with
    it. Averages, because one validation at the full learning rate is 3-4% off the trend from update to update:
    a rule on single values (the first one here) called runs flat that were still gaining 2% per 25,000 updates.
    With train.start_check[phase] = {updates, term, below}, Stuck is raised if the held-out `term` is not below
    `below` at that update (the tokenizer sometimes stays at the mean picture for tens of thousands of updates,
    depending on its random start; a new seed is the cure).
    When `pause()` turns true, the state is saved after the running update and Paused is raised; a resumed run then
    gives exactly the weights of an uninterrupted one.
    Metrics go to run/metrics.jsonl (scripts/check.py draws them)."""
    modules = build(cfg, run, phase, device)
    model = trainable(phase, modules).train()
    params = [p for p in model.parameters() if p.requires_grad]
    plan = {"total": steps, "scores": [], "flat": not until_flat}  # flat: the length is settled
    opt, sched = optimizer(params, cfg, plan)
    names = {"tokenizer": ["mse", "lpips"], "dynamics": ["video"], "agent": ["video", "policy", "reward"],
             "imagination": ["policy", "value"]}[phase]
    norm = LossNorm(names).to(device)
    state_file, first, state = run / f"{phase}.state.pt", 0, {}
    if resume and state_file.exists():
        state = torch.load(state_file, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        load_optimizer(opt, state["optimizer"])
        sched.load_state_dict(state["schedule"])
        norm.load_state_dict(state["loss_norm"])
        torch.set_rng_state(state["rng"].cpu())  # random states must be CPU tensors, whatever map_location did
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        first = state["step"]
        if until_flat and "plan" in state:
            plan.update(state["plan"])
            plan["total"] = min(plan["total"], steps) if plan["flat"] else steps
    decay = cfg["train"].get("ema")  # none: no average is kept
    ema = None
    if decay is not None:  # resumed with it; a state saved before EMA: the average starts from these weights
        ema = [v.to(device) for v in state["ema"]] if state.get("ema") else [p.detach().clone() for p in params]
    if device.type == "cuda":
        compile_blocks(modules)  # after loading: compiling in place keeps the parameter names

    def checkpoint(step, file=state_file):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "schedule": sched.state_dict(),
                    "loss_norm": norm.state_dict(), "step": step, "ema": ema, "plan": dict(plan), "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}, file)

    weights = {"lpips": cfg["tokenizer"]["lpips_weight"]}
    keep = cfg["train"].get("keep_every")  # also keep the state every this many updates (<phase>.state.<step>.pt)
    B = cfg["train"]["batch"][phase]
    log = open(run / "metrics.jsonl", "a")
    start = last_save = time.time()
    schedule = [(step, cfg["imagination"]["context"] if phase == "imagination" else batch_length(cfg, step))
                for step in range(first, steps)]
    for (step, _), batch in zip(schedule, Prefetch(windows, B, schedule, device)):
        if step >= plan["total"]:
            break
        steps = plan["total"]
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            terms, extra = losses(phase, modules, cfg, batch, lpips)
        terms = {k: v.float() for k, v in terms.items()}
        total = norm(terms, weights)
        opt.zero_grad(set_to_none=True)
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, cfg["train"]["grad_clip"])
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - decay)
        if not until_flat and step + 1 == decay_start(cfg, steps):  # the state before the decay: extend a run from here, then decay again
            checkpoint(step + 1, run / f"{phase}.state.stable.pt")
        if keep and (step + 1) % keep == 0:  # kept states: the best point can be picked afterwards
            checkpoint(step + 1, run / f"{phase}.state.{step + 1}.pt")
        if step % log_every == 0 or step == steps - 1:
            row = {"phase": phase, "step": step, "time": round(time.time() - start, 1), "grad_norm": float(grad),
                   "lr": lr, **{k: float(v.detach()) for k, v in {**terms, **extra}.items()}}
            log.write(json.dumps(row) + "\n")
            log.flush()
        if val_windows is not None and ((step + 1) % val_every == 0 or step == steps - 1):
            held_out = validate(phase, modules, cfg, val_windows, device, lpips, val_batches)
            log.write(json.dumps({"phase": phase, "step": step, **held_out}) + "\n")
            log.flush()
            check = cfg["train"].get("start_check", {}).get(phase)
            value = held_out["val_" + check["term"]] if check else None
            if check and step + 1 == check["updates"] and not value < check["below"]:
                log.close()
                raise Stuck(f"{phase}: held-out {check['term']} {value:.4f} at update {step + 1}, not below "
                            f"{check['below']}")
            flat = cfg["train"].get("flat", {})
            early = step + 1 < flat.get("min_updates", {}).get(phase, 0)  # too early to call a level loss the end
            if not plan["flat"] and step + 1 < decay_start(cfg, steps):
                logs = [math.log(held_out[f"val_{k}"]) for k in FLAT_TERMS[phase] if f"val_{k}" in held_out]
                W = flat["window"]  # (the tokenizer has no lpips term when trained without the net)
                plan["scores"] = (plan["scores"] + [sum(logs) / len(logs)])[-2 * W:]
                before, last = plan["scores"][:-W], plan["scores"][-W:]
                if not early and len(before) == W and sum(last) / W > sum(before) / W + math.log(1 - flat["min_gain"]):
                    plan["scores"] = []  # the state before the decay is saved as not yet flat: extend() searches on
                    checkpoint(step + 1, run / f"{phase}.state.stable.pt")  # the stable part is 1 - decay_fraction
                    plan["flat"] = True
                    plan["total"] = min(steps, max(step + 2, round((step + 1) / (1 - cfg["train"]["decay_fraction"]))))
                    print(f"{phase}: held-out loss flat at update {step + 1}; decaying until {plan['total']}",
                          flush=True)
        if time.time() - last_save > checkpoint_minutes * 60:
            checkpoint(step + 1)
            last_save = time.time()
        if pause() and step + 1 < plan["total"]:
            checkpoint(step + 1)
            log.close()
            raise Paused(f"{phase} paused after update {step + 1}")
    checkpoint(max(first, plan["total"]))
    save(run, phase, modules)
    if ema is not None:
        swap(params, ema)
        save(run, phase, modules, f"{phase}.ema")
        swap(params, ema)
    log.close()
    return modules
