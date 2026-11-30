"""LeRobot's Push-T diffusion policy as a ``policy_features`` harness (``ii policy-features --policy lerobot/diffusion_pusht``).

Needs ``lerobot[diffusion]`` (0.7) and Hugging Face access for the checkpoint and the ``lerobot/pusht`` dataset.

- States: every ``stride``-th frame of ``lerobot/pusht`` with the policy's ``n_obs_steps`` frames of image and agent
  position, through the checkpoint's own pre-processor (normalisation).
- Tokens: the ResNet backbone's last feature map (after the policy's resize and centre crop), one token per cell and
  observation step: ``[b, n_obs_steps * h * w, C]``.
- Direction: the rest of the policy from those tokens (spatial softmax, linear, the U-Net) with a *deterministic*
  DDIM sampler built from the checkpoint's own noise schedule (``num_inference_steps`` steps, eta 0) and a fixed
  starting noise per state, so two edits of one state differ only by the edit. The action chunk is un-normalised
  with the checkpoint's post-processor; the direction is the mean of its first ``lookahead`` target positions minus
  the agent's position, in Push-T pixels.

``check`` compares that sampler with the policy's own DDPM sampling on a few states (median cosine of the push
direction, averaged over draws), so a fast sampler that disagrees with the policy fails gate 0.
"""

from __future__ import annotations

import numpy as np
import torch

SAMPLER_MIN_COS = 0.7


class PushTDiffusion:
    def __init__(self, policy: str = "lerobot/diffusion_pusht", dataset: str = "lerobot/pusht", *, device="cpu",
                 stride: int = 3, max_episodes: int | None = None, inference_steps: int = 10, lookahead: int = 8,
                 seed: int = 0, log=print):
        from diffusers import DDIMScheduler
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.device = torch.device(device)
        self.seed = int(seed)
        self.lookahead = int(lookahead)
        log(f"loading {policy}")
        self.policy = DiffusionPolicy.from_pretrained(policy).to(self.device).eval()
        cfg = self.policy.config
        self.cfg = cfg
        # the checkpoint's processors name cuda; run them on our device (post-processor hands back CPU tensors)
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=policy,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}})
        self.model = self.policy.diffusion
        self.encoder = self.model.rgb_encoder
        if isinstance(self.encoder, torch.nn.ModuleList):
            raise TypeError("one shared RGB encoder expected (use_separate_rgb_encoder_per_camera=False)")
        self.image_keys = list(cfg.image_features)
        if len(self.image_keys) != 1:
            raise ValueError(f"one camera expected, got {self.image_keys}")
        self.sampler = DDIMScheduler.from_config(self.model.noise_scheduler.config)
        self.sampler.set_timesteps(int(inference_steps))
        self.inference_steps = int(inference_steps)

        log(f"loading {dataset}")
        meta_ds = LeRobotDataset(dataset)
        fps = meta_ds.fps
        offsets = [i / fps for i in range(1 - cfg.n_obs_steps, 1)]
        image_key = self.image_keys[0]
        ds = LeRobotDataset(dataset, delta_timestamps={image_key: offsets, "observation.state": offsets})
        images, states, episode = [], [], []
        for i in range(0, len(ds), int(stride)):
            item = ds[i]
            ep = int(item["episode_index"])
            if max_episodes is not None and ep >= max_episodes:
                continue
            images.append(item[image_key])
            states.append(item["observation.state"])
            episode.append(ep)
        self.episode = np.array(episode)
        self.raw_state = torch.stack(states).float()  # [n, n_obs, 2] Push-T pixels
        norm_images, norm_states = [], []
        for s in range(0, len(images), 64):
            batch = {image_key: torch.stack(images[s : s + 64]).float(), "observation.state": self.raw_state[s : s + 64]}
            out = self.pre(batch)
            norm_images.append(out[image_key].float().cpu())
            norm_states.append(out["observation.state"].float().cpu())
        self.images = torch.cat(norm_images)  # [n, n_obs, 3, H, W]
        self.states = torch.cat(norm_states)  # [n, n_obs, 2]
        log(f"{len(self.episode)} states from {len(np.unique(self.episode))} episodes")
        with torch.no_grad():
            fmap = self._fmap(self.images[:1])
        self.fmap_shape = tuple(fmap.shape[1:])  # (C, h, w)

    def info(self) -> dict:
        return {"model": "lerobot/diffusion_pusht", "dataset": "lerobot/pusht", "sampler": f"DDIM {self.inference_steps} steps, eta 0",
                "fmap": list(self.fmap_shape), "n_obs_steps": self.cfg.n_obs_steps, "lookahead": self.lookahead}

    def _fmap(self, images: torch.Tensor) -> torch.Tensor:
        x = images.to(self.device).flatten(0, 1)  # [b * n_obs, 3, H, W]
        enc = self.encoder
        if enc.resize is not None:
            x = enc.resize(x)
        if enc.do_crop:
            x = enc.center_crop(x)
        return enc.backbone(x)

    @torch.no_grad()
    def tokens(self, idx) -> torch.Tensor:
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        fmap = self._fmap(self.images[idx])  # [b * n_obs, C, h, w]
        c = fmap.shape[1]
        return fmap.flatten(2).transpose(1, 2).reshape(len(idx), -1, c).float().cpu()

    def _noise(self, idx) -> torch.Tensor:
        shape = (self.cfg.horizon, self.cfg.action_feature.shape[0])
        rows = []
        for i in np.asarray(idx):
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + int(i))
            rows.append(torch.randn(*shape, generator=g))
        return torch.stack(rows)

    def _cond(self, idx, tokens: torch.Tensor) -> torch.Tensor:
        b = len(idx)
        c, h, w = self.fmap_shape
        n_obs = self.cfg.n_obs_steps
        fmap = tokens.to(self.device).reshape(b * n_obs, h * w, c).transpose(1, 2).reshape(b * n_obs, c, h, w)
        enc = self.encoder
        feat = enc.relu(enc.out(torch.flatten(enc.pool(fmap), start_dim=1)))  # [b * n_obs, F]
        feat = feat.reshape(b, n_obs, -1)
        state = self.states[torch.as_tensor(np.asarray(idx), dtype=torch.long)].to(self.device)
        return torch.cat([state, feat], dim=-1).flatten(start_dim=1)

    def _unnormalise(self, actions: torch.Tensor) -> torch.Tensor:
        b, n, a = actions.shape
        out = self.post(actions.reshape(b * n, a))
        return torch.as_tensor(out).reshape(b, n, a).float().cpu()

    def _push(self, idx, actions: torch.Tensor) -> torch.Tensor:
        agent = self.raw_state[torch.as_tensor(np.asarray(idx), dtype=torch.long), -1]  # [b, 2]
        return actions[:, : self.lookahead].mean(dim=1) - agent

    @torch.no_grad()
    def direction(self, idx, tokens: torch.Tensor) -> torch.Tensor:
        cond = self._cond(idx, tokens)
        sample = self._noise(idx).to(self.device)
        for t in self.sampler.timesteps:
            out = self.model.unet(sample, torch.full(sample.shape[:1], t, dtype=torch.long, device=self.device), global_cond=cond)
            sample = self.sampler.step(out, t, sample).prev_sample
        start = self.cfg.n_obs_steps - 1
        actions = sample[:, start : start + self.cfg.n_action_steps]
        return self._push(idx, self._unnormalise(actions))

    @torch.no_grad()
    def check(self, n_states: int = 16, draws: int = 4, log=print) -> dict:
        """Fast sampler vs the policy's own sampling (DDPM, all steps) on ``n_states`` states."""
        rng = np.random.default_rng(self.seed)
        idx = np.sort(rng.choice(len(self.episode), min(n_states, len(self.episode)), replace=False))
        fast = self.direction(idx, self.tokens(idx))
        batch = {"observation.state": self.states[idx].to(self.device),
                 "observation.images": self.images[idx].unsqueeze(2).to(self.device)}
        own = []
        torch.manual_seed(self.seed)
        for _ in range(draws):
            actions = self.model.generate_actions(batch)
            own.append(self._push(idx, self._unnormalise(actions)))
        own = torch.stack(own).mean(0)
        cos = torch.nn.functional.cosine_similarity(fast, own, dim=-1)
        med = float(cos.median())
        ok = med >= SAMPLER_MIN_COS
        log(f"sampler check: DDIM vs the policy's DDPM push direction, median cos {med:.2f}")
        return {"pass": ok, "sampler_cos_median": med,
                "why": "ok" if ok else f"fast sampler disagrees with the policy (median cos {med:.2f} < {SAMPLER_MIN_COS})"}
