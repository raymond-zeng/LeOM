"""
Evaluate a LeWAM checkpoint on a given list of (episode, start step) pairs, a chunk of envs at a time.

The dataset loader, checkpoint loader, policy builder and world.evaluate call are the ones scripts/eval_lewam.py
uses. This script differs only in where the pairs come from, in running them in chunks (eval_lewam.py puts every
episode in one batch), in saving per-episode successes, and in not writing videos.

Extra inputs are environment variables so the hydra config is left as it is:
  OUT      result JSON (required); finished chunks are kept and skipped on a rerun
  PAIRS    JSON with `episodes` and `starts`; unset = eval_lewam.py's own seeded draw of eval.num_eval pairs
  SUBSET   use only this many of the pairs, a fixed seeded subset (0 = all)
  CHUNK    envs per chunk (default 100); halved on a CUDA out-of-memory error
  MIN_SR   exit nonzero if the success rate (percent) ends below this
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import stable_worldmodel as swm
import stable_worldmodel.data.formats.hdf5  # noqa: F401  registers the HDF5 format
import torch
from omegaconf import DictConfig, OmegaConf

from lewam.eval.build import build_policy
from lewam.eval.episodes import get_dataset, img_transform, sample_eval_episodes
from lewam.eval.loaders import load_lewam


def run_chunk(cfg, model, model_cfg, dataset, episodes, starts) -> list[int]:
    eval_cfg = cfg.eval
    transform = {"pixels": img_transform(eval_cfg.img_size), "goal": img_transform(eval_cfg.img_size)}
    policy = build_policy(eval_cfg, model, model_cfg, cfg.seed, transform, None)
    world_kwargs = OmegaConf.to_container(cfg.world, resolve=True)
    world_kwargs["num_envs"] = len(episodes)
    world = swm.World(**world_kwargs, image_shape=(224, 224))
    world.set_policy(policy)
    try:
        metrics = world.evaluate(
            dataset=dataset, start_steps=list(starts), goal_offset=eval_cfg.goal_offset_steps,
            eval_budget=eval_cfg.eval_budget, episodes_idx=list(episodes),
            callables=OmegaConf.to_container(eval_cfg.callables, resolve=True),
        )
    finally:
        close = getattr(world, "close", None)
        if close is not None:
            close()
    return [int(s) for s in np.asarray(metrics["episode_successes"]).reshape(-1)]


@hydra.main(version_base="1.3", config_path="../configs/eval", config_name="pusht")
def main(cfg: DictConfig):
    out = Path(os.environ["OUT"])
    pairs_path = os.environ.get("PAIRS")
    subset = int(os.environ.get("SUBSET", "0"))
    chunk = int(os.environ.get("CHUNK", "100"))
    min_sr = os.environ.get("MIN_SR")
    eval_cfg = cfg.eval

    dataset = get_dataset(eval_cfg.dataset_name, list(cfg.dataset.keys_to_cache), cfg.cache_dir)
    if pairs_path:
        pairs = json.loads(Path(pairs_path).read_text())
        episodes, starts = np.asarray(pairs["episodes"]), np.asarray(pairs["starts"])
        idx = np.arange(len(episodes))
        if subset and subset < len(idx):
            idx = np.sort(np.random.default_rng(0).permutation(len(idx))[:subset])
        episodes, starts = episodes[idx], starts[idx]
    else:
        episodes, starts, _ = sample_eval_episodes(
            dataset, eval_cfg.num_eval, cfg.seed, eval_cfg.goal_offset_steps,
            random_start=eval_cfg.random_start, min_episode_len=eval_cfg.min_episode_len)
        episodes, starts = np.asarray(episodes), np.asarray(starts)
        idx = np.arange(len(episodes))
    cfg.world.max_episode_steps = 2 * eval_cfg.eval_budget

    meta = dict(
        policy=cfg.policy, mode=eval_cfg.mode, plan_mode=eval_cfg.plan_mode if eval_cfg.mode == "lewam_plan" else "",
        goal_offset=int(eval_cfg.goal_offset_steps), budget=int(eval_cfg.eval_budget), seed=int(cfg.seed),
        exec_actions=int(eval_cfg.exec_actions), pairs=pairs_path or "sample_eval_episodes", subset=subset,
    )
    result = dict(meta=meta, idx=idx.tolist(), episodes=episodes.tolist(), starts=starts.tolist(),
                  episode_successes=[None] * len(idx), wall_s=0.0)
    if out.exists():
        old = json.loads(out.read_text())
        if old.get("meta") == meta and old.get("idx") == result["idx"]:
            result = old
            print(f"[resume] {sum(s is not None for s in result['episode_successes'])} episodes already done", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, model_cfg = load_lewam(cfg.policy, which=cfg.seq_which)
    model = model.to(device).eval().requires_grad_(False)
    print(f"[eval] mode={eval_cfg.mode} offset={eval_cfg.goal_offset_steps} budget={eval_cfg.eval_budget} "
          f"episodes={len(idx)} chunk={chunk} device={device}", flush=True)

    pos = 0
    while pos < len(idx):
        todo = [i for i in range(pos, min(pos + chunk, len(idx))) if result["episode_successes"][i] is None]
        if not todo:
            pos += chunk
            continue
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        try:
            successes = run_chunk(cfg, model, model_cfg, dataset, episodes[todo], starts[todo])
        except torch.OutOfMemoryError:
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[oom] chunk -> {chunk}", flush=True)
            continue
        wall = time.time() - start_time
        for i, success in zip(todo, successes):
            result["episode_successes"][i] = success
        result["wall_s"] += wall
        out.write_text(json.dumps(result))
        done = [s for s in result["episode_successes"] if s is not None]
        peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
        print(f"[chunk] {len(todo)} episodes in {wall:.0f}s, peak {peak:.1f} GB, chunk success "
              f"{100 * np.mean(successes):.1f}%, running {100 * np.mean(done):.1f}% over {len(done)}", flush=True)
        pos += chunk

    rate = 100 * float(np.mean(result["episode_successes"]))
    print(f"==== {eval_cfg.mode} off{eval_cfg.goal_offset_steps}: {rate:.1f}% over {len(idx)} episodes, "
          f"{result['wall_s']:.0f}s ====", flush=True)
    if min_sr is not None and rate < float(min_sr):
        print(f"[gate] {rate:.1f}% is below {min_sr}%", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
