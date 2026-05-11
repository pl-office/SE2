from torch.distributions import Categorical, Normal
import numpy as np
import torch
from network.policy_net import PolicyNet
from util.utils import GetPolicyInputs

class DeviceAgent:
    def __init__(self, agent_id, params):
        self.agent_id = agent_id
        self.device_num = params.device_num
        self.task_num = params.task_num
        self.action_dim = params.action_dim
        self.eval_mode = params.eval_mode
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.p_net = PolicyNet(params).to(self.device)

    def _normalize_context_ids(self, context_id, batch_size: int):
        """Normalize context_id into a python list aligned with batch dimension."""
        if isinstance(context_id, torch.Tensor):
            context_id = context_id.detach().cpu().tolist()
        if isinstance(context_id, np.ndarray):
            context_id = context_id.tolist()

        if isinstance(context_id, (list, tuple)):
            ids = list(context_id)
        else:
            ids = [context_id]

        if batch_size <= 1:
            return [ids[0]] if len(ids) > 0 else [None]

        if len(ids) == batch_size:
            return ids
        if len(ids) == 1:
            return ids * batch_size
        if len(ids) > batch_size:
            return ids[:batch_size]
        return ids + [ids[-1]] * (batch_size - len(ids))

    def _build_allowed_server_mask(self, cache_list, context_id, batch_size: int):
        """Build a (batch_size, action_dim) bool mask of allowed servers per task.

        Rule:
        - If a task's content id exists in cache_list[k], then server k is allowed.
        - If the content id does not exist in any cache_list[*], then all servers are allowed.
        """
        allowed_mask = torch.ones((batch_size, self.action_dim), dtype=torch.bool, device=self.device)
        if cache_list is None:
            return allowed_mask

        context_ids = self._normalize_context_ids(context_id, batch_size)
        mec_slots = min(self.action_dim, len(cache_list))

        for b, cid in enumerate(context_ids):
            matched_servers = []
            for s in range(mec_slots):
                cached_ids = cache_list[s]
                if cached_ids is None:
                    continue
                try:
                    hit = cid in cached_ids
                except Exception:
                    hit = False
                if hit:
                    matched_servers.append(s)

            if matched_servers:
                row_mask = torch.zeros((self.action_dim,), dtype=torch.bool, device=self.device)
                row_mask[matched_servers] = True
                allowed_mask[b] = row_mask

        return allowed_mask

    def _infer_batch_size(self, obs):
        if isinstance(obs, torch.Tensor):
            return obs.shape[0] if obs.dim() > 1 else 1
        obs_array = np.array(obs)
        return obs_array.shape[0] if obs_array.ndim > 1 else 1

    def choose_action(self, obs, cache_list,context_id, evaluate):
        batch_size = self._infer_batch_size(obs)

        if not evaluate or (evaluate and self.eval_mode == "mappo"):
            with torch.no_grad():
                p_inputs = GetPolicyInputs(obs).to(self.device)
                server_logits, ratio_means, ratio_logstds = self.p_net(p_inputs)

            # 基于缓存的服务器可选集合（按任务/批量维度）
            allowed_server_mask = self._build_allowed_server_mask(cache_list, context_id, batch_size)
            masked_server_logits = server_logits.masked_fill(~allowed_server_mask, -1e10)

            # 第一阶段：服务器选择
            server_dist = Categorical(logits=masked_server_logits)
            if evaluate:
                server_action = torch.argmax(masked_server_logits, dim=-1)
            else:
                server_action = server_dist.sample()
            
            server_log_prob = server_dist.log_prob(server_action)

            # 第二阶段：卸载比例
            # 根据选择的服务器，获取对应的均值和标准差
            selected_ratio_mean = ratio_means.gather(1, server_action.unsqueeze(-1)).squeeze(-1)
            selected_ratio_logstd = ratio_logstds.gather(1, server_action.unsqueeze(-1)).squeeze(-1)
            
            ratio_dist = Normal(selected_ratio_mean, torch.exp(selected_ratio_logstd))
            
            if evaluate:
                ratio_action_sample = selected_ratio_mean
            else:
                ratio_action_sample = ratio_dist.sample()
            
            ratio_action_clamped = torch.clamp(ratio_action_sample, 0, 1)
            ratio_log_prob = ratio_dist.log_prob(ratio_action_clamped)

            # 组合动作（支持批量）
            action_matrix = np.zeros((batch_size, self.action_dim), dtype=np.float32)
            row_indices = np.arange(batch_size)
            server_idx = server_action.detach().cpu().numpy()
            ratio_vals = ratio_action_clamped.detach().cpu().numpy()
            action_matrix[row_indices, server_idx] = ratio_vals
            acts = action_matrix.tolist()

            # 组合动作概率
            if evaluate:
                act_logprob = None
            else:
                act_logprob_tensor = server_log_prob + ratio_log_prob
                act_logprob_list = act_logprob_tensor.detach().cpu().numpy().tolist()
                act_logprob = act_logprob_list[0] if batch_size == 1 else act_logprob_list

            act = acts[0] if batch_size == 1 else acts

        elif self.eval_mode == "local_comp":
                acts = [[0.0 for i in range(self.action_dim)] for _ in range(batch_size)]
                act = acts[0] if batch_size == 1 else acts
                act_logprob = None
        elif self.eval_mode == "edge_comp":
                # 选择第一个服务器并完全卸载
                action_matrix = np.zeros((batch_size, self.action_dim), dtype=np.float32)
                action_matrix[:, 0] = 1.0
                acts = action_matrix.tolist()
                act = acts[0] if batch_size == 1 else acts
                act_logprob = None
        else: # random
            action_matrix = np.zeros((batch_size, self.action_dim), dtype=np.float32)
            server_choices = np.random.randint(0, self.action_dim, size=batch_size)
            ratios = np.random.uniform(0, 1, size=batch_size)
            action_matrix[np.arange(batch_size), server_choices] = ratios
            acts = action_matrix.tolist()
            act = acts[0] if batch_size == 1 else acts
            act_logprob = None
            
        return act, act_logprob
    def load_net(self, path):
        self.p_net.load_state_dict(torch.load(path, map_location=self.device))

    def update_net(self, params):
        self.p_net.load_state_dict(params)





