import os
import pickle
from dataclasses import dataclass

import numpy as np
import torch

from agent.device_agent import DeviceAgent
from config.params import get_params
from env.edge_env import EdgeEnv
from env.mec_env import MECEnv
from util.BPSO import CONTENT_SIZE
from util.utils import ObsScaling


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EVAL_EPISODES_FOR_CACHE = 10
DEFAULT_CACHE_CAPACITY_KB = 2048
DEFAULT_POP_SIZE = 20
DEFAULT_MAX_ITER = 30
DEFAULT_INERTIA = 0.4
DEFAULT_C1 = 1.4
DEFAULT_C2 = 1.4


def _resolve_path(path):
    raw_path = str(path).strip()
    if not raw_path:
        return PROJECT_ROOT
    if os.path.isabs(raw_path):
        return os.path.normpath(raw_path)
    return os.path.normpath(os.path.join(PROJECT_ROOT, raw_path))


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _matrix_to_cache_list(cache_layout):
    cache_layout = np.asarray(cache_layout, dtype=int)
    if cache_layout.ndim == 1:
        cache_layout = cache_layout.reshape(1, -1)
    return [np.where(row > 0)[0].astype(int).tolist() for row in cache_layout]


def _build_obs_scaler(params):
    if not params.use_obs_scaling:
        return None

    obs_scaler = ObsScaling()
    scale_path = os.path.join(_resolve_path(params.results_dir), "obs_scales.pkl")
    if os.path.exists(scale_path):
        with open(scale_path, "rb") as f:
            e_mean = pickle.load(f)
            e_std = pickle.load(f)
            d_mean = pickle.load(f)
            d_std = pickle.load(f)
        obs_scaler.mec_running_ms.mean = e_mean
        obs_scaler.mec_running_ms.std = e_std
        obs_scaler.device_dynamic_running_ms.mean = d_mean
        obs_scaler.device_dynamic_running_ms.std = d_std
    return obs_scaler


def _load_policy_state_dicts(best_model_path, device_num, device):
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)

        if isinstance(checkpoint, (list, tuple)):
            state_dicts = list(checkpoint)
        elif isinstance(checkpoint, dict):
            state_dicts = None
            for key in (
                "policy_state_dicts",
                "p_net_states",
                "device_policy_state_dicts",
                "device_policies",
            ):
                if key in checkpoint:
                    state_dicts = list(checkpoint[key])
                    break
            if state_dicts is None:
                if all(f"p_net_{i}" in checkpoint for i in range(device_num)):
                    state_dicts = [checkpoint[f"p_net_{i}"] for i in range(device_num)]
                elif all(f"policy_{i}" in checkpoint for i in range(device_num)):
                    state_dicts = [checkpoint[f"policy_{i}"] for i in range(device_num)]
                elif "state_dict" in checkpoint and device_num == 1:
                    state_dicts = [checkpoint["state_dict"]]
        else:
            state_dicts = None

        if state_dicts is not None and len(state_dicts) == device_num:
            return state_dicts

    legacy_state_dicts = []
    legacy_dir = os.path.dirname(best_model_path)
    for i in range(device_num):
        legacy_path = os.path.join(legacy_dir, f"p_net_params_{i}_1000.pkl")
        if not os.path.exists(legacy_path):
            return None
        legacy_state_dicts.append(torch.load(legacy_path, map_location=device))
    return legacy_state_dicts


@dataclass
class FrozenMAPPOBPSOConfig:
    episodes_per_eval: int = DEFAULT_EVAL_EPISODES_FOR_CACHE
    cache_capacity_kb: int = DEFAULT_CACHE_CAPACITY_KB
    pop_size: int = DEFAULT_POP_SIZE
    max_iter: int = DEFAULT_MAX_ITER
    inertia: float = DEFAULT_INERTIA
    c1: float = DEFAULT_C1
    c2: float = DEFAULT_C2


class FrozenMAPPOBPSO:
    def __init__(self, params, config: FrozenMAPPOBPSOConfig):
        self.params = params
        self.config = config
        self.project_root = PROJECT_ROOT
        self.results_dir = _ensure_dir(_resolve_path(params.results_dir))
        self.weights_dir = _ensure_dir(_resolve_path(params.weights_dir))
        self.best_model_path = os.path.join(self.weights_dir, "mappo_best.pth")

        self.params.evaluate = True
        self.params.eval_mode = "mappo"
        self.params.load_weights = True

        torch.manual_seed(self.params.eval_seed)
        np.random.seed(self.params.eval_seed)

        self.mec_env = MECEnv(self.params)
        self.device_num = self.params.device_num
        self.mec_num = self.params.mec_num
        self.content_dim = int(self.mec_env.device_envs[0].J)
        self.capacity_items = max(0, int(self.config.cache_capacity_kb // CONTENT_SIZE))
        self.obs_scaler = _build_obs_scaler(self.params)

        self.device_agents = [DeviceAgent(i, self.params) for i in range(self.device_num)]
        self._load_and_freeze_policy()

        self.global_best_layout = None
        self.global_best_fitness = -float("inf")

    def _load_and_freeze_policy(self):
        state_dicts = _load_policy_state_dicts(self.best_model_path, self.device_num, self.device_agents[0].device)
        if state_dicts is None:
            raise FileNotFoundError(
                f"找不到可用的 MAPPO 权重文件：{self.best_model_path}，也没有兼容的 p_net_params_*.pkl"
            )

        for agent, state_dict in zip(self.device_agents, state_dicts):
            agent.p_net.load_state_dict(state_dict)
            agent.p_net.eval()
            for param in agent.p_net.parameters():
                param.requires_grad = False

    def _cache_layout_to_cache_list(self, cache_layout):
        cache_layout = np.asarray(cache_layout, dtype=np.int64)
        if cache_layout.ndim == 1:
            cache_layout = cache_layout.reshape(self.mec_num, -1)

        if cache_layout.shape[0] != self.mec_num:
            raise ValueError(f"cache_layout 的行数必须等于 mec_num={self.mec_num}，但得到 {cache_layout.shape[0]}")

        if cache_layout.shape[1] < self.content_dim:
            pad_width = self.content_dim - cache_layout.shape[1]
            cache_layout = np.pad(cache_layout, ((0, 0), (0, pad_width)), mode="constant", constant_values=0)
        elif cache_layout.shape[1] > self.content_dim:
            cache_layout = cache_layout[:, : self.content_dim]

        return _matrix_to_cache_list(cache_layout)

    def _apply_obs_scaling(self, edge_obs, device_obss, evaluate=True):
        if self.obs_scaler is None:
            return edge_obs, device_obss
        return self.obs_scaler(edge_obs, device_obss, evaluate)

    def _reset_episode(self):
        edge_obs, device_obs = self.mec_env.reset()
        device_obss = [(item1[:-2], item2[:-2]) for item1, item2 in device_obs]
        context_id = [[x[-2] for x in group] for group in device_obs]
        edge_obs, device_obss = self._apply_obs_scaling(edge_obs, device_obss, evaluate=True)
        return edge_obs, device_obs, device_obss, context_id

    def run_episode(self, cache_layout):
        seed = 42  # 固定种子
        torch.manual_seed(seed)
        np.random.seed(seed)
        cache_list = self._cache_layout_to_cache_list(cache_layout)
        EdgeEnv.cache_list = cache_list
        if hasattr(self.mec_env.edge_env, "cache_id_list"):
            self.mec_env.edge_env.cache_id_list = cache_list
        self.mec_env.edge_env.cashe_id_list = cache_list

        edge_obs, device_obs, device_obss, context_id = self._reset_episode()
        total_reward = 0.0

        with torch.no_grad():
            for t_id in range(1, self.params.eval_time_slots + 1):
                device_acts = [None for _ in range(self.device_num)]
                for i in range(self.device_num):
                    act, _ = self.device_agents[i].choose_action(
                        device_obss[i],
                        cache_list,
                        context_id[i],
                        evaluate=True,
                    )
                    device_acts[i] = act

                (
                    joint_reward,
                    _device_rewards,
                    _joint_cost,
                    _device_costs,
                    _device_comp_dlys,
                    _device_csum_engys,
                    _device_comp_expns,
                    _device_overtime_nums,
                    next_edge_obs,
                    next_device_obs,
                ) = self.mec_env.step(device_acts, t_id)

                total_reward += float(joint_reward)

                device_obss = [(item1[:-2], item2[:-2]) for item1, item2 in next_device_obs]
                context_id = [[x[-2] for x in group] for group in next_device_obs]
                next_edge_obs, device_obss = self._apply_obs_scaling(next_edge_obs, device_obss, evaluate=True)
                edge_obs = next_edge_obs
                device_obs = next_device_obs
      
        return total_reward

    def evaluate_cache(self, cache_layout):
        episode_returns = []
        for _ in range(self.config.episodes_per_eval):
            episode_returns.append(self.run_episode(cache_layout))
            
        return float(np.mean(episode_returns))

    def _content_popularity_prior(self):
        """计算内容流行度先验分布

        基于 Zipf 分布计算各内容的流行度，并截取至当前内容维度。

        Returns:
            np.ndarray: 形状为 (content_dim,) 的 float64 数组，表示各内容的流行度先验
        """
        device_env = self.mec_env.device_envs[0]
        popularity = device_env.calculate_content_popularity(device_env.J, device_env.zipf_alpha)
        return np.asarray(popularity[: self.content_dim], dtype=np.float64)

    def _random_feasible_layout(self, popularity_prior):
        layout = np.zeros((self.mec_num, self.content_dim), dtype=np.int8)
        if self.capacity_items == 0:
            return layout

        popularity_prior = np.asarray(popularity_prior, dtype=np.float64)
        if popularity_prior.size == 0:
            popularity_prior = np.ones(self.content_dim, dtype=np.float64)
        priority = popularity_prior / (np.sum(popularity_prior) + 1e-12)

        for row_idx in range(self.mec_num):
            k = np.random.randint(0, min(self.capacity_items, self.content_dim) + 1)
            if k == 0:
                continue
            base_k = min(k, self.content_dim)
            top_order = np.argsort(priority)[::-1]
            top_pool = top_order[: max(base_k, 1)]
            chosen = []
            for idx in top_pool:
                if len(chosen) >= k:
                    break
                chosen.append(int(idx))

            if len(chosen) < k:
                remaining = np.setdiff1d(np.arange(self.content_dim), np.array(chosen, dtype=int), assume_unique=False)
                remaining_priority = priority[remaining]
                if np.sum(remaining_priority) <= 0:
                    remaining_probs = None
                else:
                    remaining_probs = remaining_priority / np.sum(remaining_priority)
                extra = np.random.choice(
                    remaining,
                    size=k - len(chosen),
                    replace=False,
                    p=remaining_probs,
                )
                chosen.extend([int(x) for x in np.asarray(extra).tolist()])

            # 随机扰动：以较小概率替换掉少量高优先级内容，增加种群多样性
            if chosen:
                perturb_count = int(np.random.binomial(len(chosen), 0.2))
                if perturb_count > 0:
                    replace_idx = np.random.choice(len(chosen), size=perturb_count, replace=False)
                    available = np.setdiff1d(np.arange(self.content_dim), np.array(chosen, dtype=int), assume_unique=False)
                    if available.size > 0:
                        replace_targets = np.random.choice(available, size=perturb_count, replace=False)
                        for pos, new_item in zip(replace_idx, replace_targets):
                            chosen[pos] = int(new_item)

            layout[row_idx, chosen] = 1
        return self._repair_layout(layout, popularity_prior)

   
    def _repair_layout(self, layout, popularity_prior):
        layout = np.asarray(layout, dtype=np.int8).copy()
        if layout.ndim == 1:
            layout = layout.reshape(self.mec_num, -1)

        max_capacity = min(self.capacity_items, self.content_dim)
        if max_capacity == 0:
            return layout

        for row_idx in range(self.mec_num):
            row = layout[row_idx]
            selected = np.flatnonzero(row > 0)
            
            # ===== 新增：如果缓存太少，强制补全 =====
            if len(selected) < max_capacity:
                need = max_capacity - len(selected)
                available = np.setdiff1d(np.arange(self.content_dim), selected)
                if len(available) > 0:
                    probs = popularity_prior[available] / (np.sum(popularity_prior[available]) + 1e-12)
                    to_add = np.random.choice(
                        available, 
                        size=min(need, len(available)), 
                        replace=False, 
                        p=probs
                    )
                    row[to_add] = 1
                    selected = np.flatnonzero(row > 0)
            
            # ===== 原有逻辑：如果超出容量则删除 =====
            if len(selected) <= self.capacity_items:
                continue

            score = popularity_prior[selected]
            keep_count = self.capacity_items
            keep_idx = selected[np.argsort(score)[::-1][:keep_count]]
            new_row = np.zeros_like(row)
            new_row[keep_idx] = 1
            layout[row_idx] = new_row

        return layout
    def _score_layout(self, layout, popularity_prior):
        layout = self._repair_layout(layout, popularity_prior)
        return self.evaluate_cache(layout)

    def optimize(self):
        popularity_prior = self._content_popularity_prior()
        dim = self.mec_num * self.content_dim

        positions = np.stack([
            self._random_feasible_layout(popularity_prior).reshape(-1)
            for _ in range(self.config.pop_size)
        ])
        velocities = np.random.uniform(-1.0, 1.0, size=(self.config.pop_size, dim))

        pbest_pos = positions.copy()
        pbest_fit = np.array([
            self._score_layout(pos.reshape(self.mec_num, self.content_dim), popularity_prior)
            for pos in positions
        ])

        best_idx = int(np.argmax(pbest_fit))
        gbest_pos = pbest_pos[best_idx].copy()
        gbest_fit = float(pbest_fit[best_idx])

        for iteration in range(self.config.max_iter):
            iter_fit_values = []
            for i in range(self.config.pop_size):
                r1 = np.random.rand(dim)
                r2 = np.random.rand(dim)
                velocities[i] = (
                    self.config.inertia * velocities[i]
                    + self.config.c1 * r1 * (pbest_pos[i] - positions[i])
                    + self.config.c2 * r2 * (gbest_pos - positions[i])
                )
                velocities[i] = np.clip(velocities[i], -4.0, 4.0)
                probs = 1.0 / (1.0 + np.exp(-velocities[i]))
                positions[i] = (np.random.rand(dim) < probs).astype(np.int8)
                candidate = positions[i].reshape(self.mec_num, self.content_dim)
                candidate = self._repair_layout(candidate, popularity_prior)
                positions[i] = candidate.reshape(-1)

                fit = self._score_layout(candidate, popularity_prior)
                iter_fit_values.append(float(fit))
                if fit > pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = positions[i].copy()

            best_idx = int(np.argmax(pbest_fit))
            if pbest_fit[best_idx] > gbest_fit:
                gbest_fit = float(pbest_fit[best_idx])
                gbest_pos = pbest_pos[best_idx].copy()

            iter_mean_fit = float(np.mean(iter_fit_values)) if iter_fit_values else float("nan")
            iter_best_fit = float(np.max(iter_fit_values)) if iter_fit_values else float("nan")
            print(
                f"iteration={iteration + 1}/{self.config.max_iter}, "
                f"iter_mean_fitness={iter_mean_fit:.6f}, "
                f"iter_best_fitness={iter_best_fit:.6f}, "
                f"global_best_fitness={gbest_fit:.6f}"
            )

        best_layout = gbest_pos.reshape(self.mec_num, self.content_dim)
        self.global_best_layout = best_layout
        self.global_best_fitness = gbest_fit
        return best_layout, gbest_fit

    def save_best_cache(self, cache_layout, fitness_value):
        save_path = os.path.join(self.results_dir, "bpso_best_cache.npy")
        np.save(save_path, cache_layout.astype(np.int8))
        meta_path = os.path.join(self.results_dir, "bpso_best_cache_meta.pkl")
        with open(meta_path, "wb") as f:
            pickle.dump(
                {
                    "fitness": float(fitness_value),
                    "mec_num": int(self.mec_num),
                    "content_dim": int(self.content_dim),
                    "capacity_items": int(self.capacity_items),
                    "episodes_per_eval": int(self.config.episodes_per_eval),
                },
                f,
            )
        return save_path


_ENGINE = None


def evaluate_cache(cache_layout):
    if _ENGINE is None:
        raise RuntimeError("evaluate_cache 只能在主程序初始化 FrozenMAPPOBPSO 后使用")
    return _ENGINE.evaluate_cache(cache_layout)


def main():
    params = get_params()
    params.evaluate = True
    params.eval_mode = "mappo"

    config = FrozenMAPPOBPSOConfig()
    engine = FrozenMAPPOBPSO(params, config)

    global _ENGINE
    _ENGINE = engine

    best_layout, best_fitness = engine.optimize()
    save_path = engine.save_best_cache(best_layout, best_fitness)

    cached_ids = _matrix_to_cache_list(best_layout)
    print("\n===== Frozen MAPPO + BPSO 结果 =====")
    print(f"best_fitness: {best_fitness:.6f}")
    print(f"saved_cache: {save_path}")
    print(f"cache_layout_shape: {best_layout.shape}")
    for idx, row in enumerate(cached_ids):
        print(f"server_{idx}: {row}")


if __name__ == "__main__":
    main()