import pickle  # 用于保存和加载模型、数据等
import copy  # 用于深拷贝对象
import numpy as np  # 导入 numpy，常用于数值计算
import torch  # 导入 PyTorch，深度学习框架
from agent.edge_agent import EdgeAgent
from env.device_env import DeviceEnv  # 导入设备环境类

from env.mec_env import MECEnv
from env.edge_env import EdgeEnv
from util.BPSO import enhanced_bpso,generate_contents_from_rho,print_cache_result
from agent.device_agent import DeviceAgent
from util.replay_buffer import ReplayBuffer  # 导入经验回放缓冲区
from util.utils import ObsScaling, RewardScaling  # 导入观测和奖励归一化工具
import pickle  # 再次导入 pickle（重复了，其实只需一次）
import os  # 导入 os，用于文件路径操作


class Rollout:  # 定义 Rollout 类，负责训练和评估流程
    def __init__(self, params):  # 初始化方法，传入参数对象
        self.evaluate = params.evaluate  # 是否为评估模式
        # fix random seed
        if self.evaluate == False:  # 如果是训练模式
            torch.manual_seed(params.train_seed)  # 设置 PyTorch 随机种子
            np.random.seed(params.train_seed)  # 设置 numpy 随机种子
        else:  # 如果是评估模式
            torch.manual_seed(params.eval_seed)
            np.random.seed(params.eval_seed)
        
        self.edge_num = params.mec_num  # edge 设备数量
        self.task_num = params.task_num  # 任务数量
        self.device_num = params.device_num

        # train
        self.train_time_slots = params.train_time_slots  # 训练时隙数
        self.train_freq = params.train_freq  # 训练频率
        self.save_freq = params.save_freq  # 保存频率
        self.results_dir = params.results_dir  # 结果保存目录
        self.weights_dir = params.weights_dir  # 权重保存目录
        self.checkpoint_name = params.checkpoint_name
        self.mec_num = params.mec_num

        # obs scaling
        self.use_obs_scaling = params.use_obs_scaling  # 是否使用观测归一化
        if self.use_obs_scaling:
            self.obs_scaling = ObsScaling()  # 创建观测归一化对象
            if params.load_scales:
                self.load_scales()  # 加载归一化参数
        # reward scaling
        self.use_reward_scaling = params.use_reward_scaling  # 是否使用奖励归一化
        if self.use_reward_scaling:
            self.reward_scaling = RewardScaling()  # 创建奖励归一化对象

        # evaluate
        self.eval_mode = params.eval_mode  # 评估模式
        self.eval_time_slots = params.eval_time_slots  # 评估时隙数
        self.edge_agent = EdgeAgent(params)
        # edge env
        self.mec_env = MECEnv(params)#创建边缘环境
       
        if not self.evaluate:
            self.edge_agent = EdgeAgent(params)  # 创建边缘智能体
            # replay buffer
            self.replay_buffer = ReplayBuffer(params)  # 创建经验回放缓冲区
            self.episodes_since_train = 0
        # edge agents
        self.device_agents = []  # 保存所有 edge 智能体
        for i in range(self.device_num):
            self.device_agents.append(DeviceAgent(i, params))  # 创建并添加 edge 智能体

        # initialize agents' policy networks
        if not self.evaluate:
            for i in range(self.device_num):
                self.device_agents[i].update_net(self.edge_agent.p_nets[i].state_dict())  # 用云端智能体的参数初始化 edge 智能体
        else:
            if self.eval_mode == "mappo":
                for i in range(self.device_num):
                    path = self.weights_dir + "p_net_params_" + str(i) + ".pkl"  # 权重文件路径
                    self.device_agents[i].load_net(path)  # 加载权重

        # criteria
        self.joint_reward = None
        self.device_rewards = None
        self.joint_cost = None
        self.device_costs = None
        self.edge_comp_ql = None
        self.device_comp_qls = None
        self.device_comp_dlys = None
        self.device_csum_engys = None
        self.device_comp_expns = None
        self.device_overtime_nums = None
        self.task_popularity_sum=[]
    def reset(self):  # 重置统计指标
        self.joint_reward = 0
        self.device_rewards = np.zeros([self.device_num], dtype = np.float32)
        self.joint_cost = 0
        self.device_costs = np.zeros([self.device_num], dtype = np.float32)
        self.edge_comp_ql = np.zeros([self.mec_num], dtype = np.float32)
        self.device_comp_qls = np.zeros([self.device_num], dtype = np.float32)
        self.device_comp_dlys = np.zeros([self.device_num], dtype = np.float32)
        self.device_csum_engys = np.zeros([self.device_num], dtype = np.float32)
        self.device_comp_expns = np.zeros([self.device_num], dtype = np.float32)
        self.device_overtime_nums = np.zeros([self.device_num], dtype = np.float32)
    def run(self, e_id):  # 运行一轮训练或评估
        # reset
        self.reset()  # 重置统计指标
        # 检查是否有检查点可以加载（只在训练模式下，且仅第一轮）
        if not self.evaluate and self.use_reward_scaling:
            self.reward_scaling.reset()
        
        # 为每个边缘和设备环境分别 reset，收集初始观测
        edge_obs,device_obs= self.mec_env.reset()
       
        edge_comp_ql = edge_obs # 获取第一个 edge 的计算信息
        device_comp_qls = [device_obs[i][0][0] for i in  range(self.device_num)] # 获取每个 device 的计算信息
        device_obss=[
                    (item1[:-2], item2[:-2]) 
                     for item1, item2 in device_obs
                     ]
        task_popularity=[item[-1] for sub in device_obs for item in sub]
        if e_id==1:
            self.task_popularity_sum=task_popularity
        
        #
        context_id=[[x[-2] for x in group] for group in device_obs]
        #为每个服务器生成缓存列表
        cache_list = [None] * self.mec_num
        EdgeEnv.cache_list = [None] * self.mec_num
        edge_env = self.mec_env.edge_env
        # 确保边缘环境上有按节点存储的缓存槽位
        if not hasattr(edge_env, "cache_id_list"):
            edge_env.cache_id_list = getattr(edge_env, "cashe_id_list", [None] * self.mec_num)
        for i in range(self.mec_num):
            rho, z = generate_contents_from_rho(self.task_popularity_sum)

            # 直接得到：缓存内容编号
            cached_ids, best_fit = enhanced_bpso(rho, z)
            cache_list[i] = cached_ids  # 使用增强BPSO算法生成缓存列表
            # 将第 i 个子列表保存到第 i 个边缘节点“实例”(槽位)
            edge_env.cache_id_list[i] = cached_ids
            EdgeEnv.cache_list[i] = cached_ids  # 兼容旧的类属性读取方式
            #print_cache_result(cached_ids, best_fit, 200, 20480)
        
        # obs scaling
        if self.use_obs_scaling:
            self.obs_scaling(edge_obs,device_obss, self.evaluate)  # 对观测进行归一化

        # rollout
        time_slots = self.train_time_slots + 1 if not self.evaluate else self.eval_time_slots  # 决定时隙数
        self.task_popularity_sum.clear()  # 清空任务流行度总和
        for t_id in range(1, time_slots + 1):
            #print("-------------time slot: " + str(t_id) + "-------------")  # 打印当前时隙

            device_acts = [None for i in range(self.device_num)]  # 初始化动作列表
            device_act_logprobs = [None for i in range(self.device_num)]  # 初始化动作对数概率列表

           
                
            # choose action
            for i in range(self.device_num):
                act, act_logprob = self.device_agents[i].choose_action(device_obss[i],cache_list,context_id[i],
                                                                    evaluate=self.evaluate)  # 选择动作
                device_acts[i] = act  # 保存动作
                device_act_logprobs[i] = act_logprob  # 保存动作对数概率
 
            #step
            joint_reward, device_rewards, \
            joint_cost, device_costs, \
            device_comp_dlys, device_csum_engys, \
            device_comp_expns, device_overtime_nums, \
            next_edge_obs, next_device_obss = self.mec_env.step(device_acts,t_id)  # 执行动作，获得环境反馈

                
            self.average(t_id, joint_reward, device_rewards,
                               joint_cost, device_costs,
                                edge_comp_ql,device_comp_qls,
                               device_comp_dlys, device_csum_engys,
                               device_comp_expns, device_overtime_nums)  # 更新统计指标

            if not self.evaluate:
                if self.use_reward_scaling:
                    joint_reward = self.reward_scaling(joint_reward)  # 奖励归一化

               
            if not self.evaluate: 
                if self.use_reward_scaling: 
                    joint_reward = self.reward_scaling(joint_reward)
                    
           
                # store sampled data
            self.replay_buffer.store(edge_obs, 
                                         device_obss,
                                         device_acts, 
                                         device_act_logprobs, 
                                         joint_reward)
            
            # update computing-queue lengths
            edge_comp_ql = next_edge_obs
            device_comp_qls = [next_device_obss[i][0][0] for i in  range(self.device_num)] 
            # # obs scaling
            # if self.use_obs_scaling:
            #     self.obs_scaling(next_edge_obs, next_device_obss, self.evaluate)
            
            # update obs
            edge_obs = next_edge_obs
            device_obs = next_device_obss
            device_obss=[
                    (item1[:-2], item2[:-2]) 
                     for item1, item2 in device_obs
                     ]
            context_id=[[x[-2] for x in group] for group in device_obs]
            task_popularity=[item[-1] for sub in device_obss for item in sub]
            self.task_popularity_sum.extend(task_popularity)
        if not self.evaluate:
            self.episodes_since_train += 1
            # train
            if self.episodes_since_train >= self.train_freq and self.replay_buffer.is_ready():
                self.edge_agent.train_nets(self.replay_buffer)
                
                for i in range(self.device_num):
                    self.device_agents[i].update_net(self.edge_agent.p_nets[i].state_dict())
                self.episodes_since_train = 0
                        
            # save
            if e_id % self.save_freq == 0:
                self.edge_agent.save_nets(e_id)
                if self.use_obs_scaling:
                    self.save_scales(e_id)
            
        joint_reward = copy.copy(self.joint_reward)
        device_rewards = copy.copy(self.device_rewards)
        joint_cost = copy.copy(self.joint_cost)
        device_costs = copy.copy(self.device_costs)
        edge_comp_ql =  copy.copy(self.edge_comp_ql)
        device_comp_qls = copy.copy(self.device_comp_qls)
        device_comp_dlys = copy.copy(self.device_comp_dlys)
        device_csum_engys = copy.copy(self.device_csum_engys)
        device_comp_expns = copy.copy(self.device_comp_expns)
        device_overtime_nums = copy.copy(self.device_overtime_nums)
                
        return joint_reward, device_rewards, \
               joint_cost, device_costs, \
               edge_comp_ql, device_comp_qls, \
               device_comp_dlys, device_csum_engys, \
               device_comp_expns, device_overtime_nums
    
    def average(self, t_id, joint_reward, device_rewards, 
                            joint_cost, device_costs, 
                            edge_comp_ql, device_comp_qls, 
                            device_comp_dlys, device_csum_engys, 
                            device_comp_expns, device_overtime_nums):
        self.joint_reward += 1 / t_id * (joint_reward - self.joint_reward)
        self.device_rewards += 1 / t_id * (device_rewards - self.device_rewards)
        self.joint_cost += 1 / t_id * (joint_cost - self.joint_cost)
        self.device_costs += 1 / t_id * (device_costs - self.device_costs)
        self.edge_comp_ql += 1 / t_id * (edge_comp_ql - self.edge_comp_ql)
        self.device_comp_qls += 1 / t_id * (device_comp_qls - self.device_comp_qls)
        self.device_comp_dlys += 1 / t_id * (device_comp_dlys - self.device_comp_dlys)
        self.device_csum_engys += 1 / t_id * (device_csum_engys - self.device_csum_engys)
        self.device_comp_expns += 1 / t_id * (device_comp_expns - self.device_comp_expns)
        self.device_overtime_nums += device_overtime_nums
        
    def save_scales(self, e_id):
        path = self.results_dir + "obs_scales_" + str(e_id) + ".pkl"
        with open(path, "wb") as f:
            e_mean = self.obs_scaling.mec_running_ms.mean
            pickle.dump(e_mean, f)
            e_std = self.obs_scaling.mec_running_ms.std
            pickle.dump(e_std, f)
            d_mean = self.obs_scaling.device_dynamic_running_ms.mean
            pickle.dump(d_mean, f)
            d_std = self.obs_scaling.device_dynamic_running_ms.std
            pickle.dump(d_std, f)
        
    def load_scales(self):
        path = self.results_dir + "obs_scales.pkl"
        with open(path, "rb") as f:
            e_mean = pickle.load(f)
            e_std = pickle.load(f)
            d_mean = pickle.load(f)
            d_std = pickle.load(f)
        self.obs_scaling.mec_running_ms.mean = e_mean
        self.obs_scaling.mec_running_ms.std = e_std
        self.obs_scaling.device_dynamic_running_ms.mean = d_mean
        self.obs_scaling.device_dynamic_running_ms.std = d_std

    def get_training_state(self):
        state = {
            "edge_agent": self.edge_agent.get_training_state(),
        }

        if not self.evaluate:
            state["episodes_since_train"] = getattr(self, "episodes_since_train", 0)

        if self.use_obs_scaling:
            state["obs_scaling"] = {
                "mec_n": self.obs_scaling.mec_running_ms.n,
                "mec_mean": self.obs_scaling.mec_running_ms.mean,
                "mec_S": self.obs_scaling.mec_running_ms.S,
                "mec_std": self.obs_scaling.mec_running_ms.std,
                "device_n": self.obs_scaling.device_dynamic_running_ms.n,
                "device_mean": self.obs_scaling.device_dynamic_running_ms.mean,
                "device_S": self.obs_scaling.device_dynamic_running_ms.S,
                "device_std": self.obs_scaling.device_dynamic_running_ms.std,
            }

        if self.use_reward_scaling:
            state["reward_scaling"] = {
                "R": self.reward_scaling.R,
                "n": self.reward_scaling.r_running_ms.n,
                "mean": self.reward_scaling.r_running_ms.mean,
                "S": self.reward_scaling.r_running_ms.S,
                "std": self.reward_scaling.r_running_ms.std,
            }

        return state

    def load_training_state(self, state):
        self.edge_agent.load_training_state(state["edge_agent"])
        for i in range(self.device_num):
            self.device_agents[i].update_net(self.edge_agent.p_nets[i].state_dict())

        if not self.evaluate:
            self.episodes_since_train = int(state.get("episodes_since_train", 0))

        if self.use_obs_scaling and "obs_scaling" in state:
            obs_state = state["obs_scaling"]
            self.obs_scaling.mec_running_ms.n = obs_state.get("mec_n", self.obs_scaling.mec_running_ms.n)
            self.obs_scaling.mec_running_ms.mean = obs_state.get("mec_mean", self.obs_scaling.mec_running_ms.mean)
            self.obs_scaling.mec_running_ms.S = obs_state.get("mec_S", self.obs_scaling.mec_running_ms.S)
            self.obs_scaling.mec_running_ms.std = obs_state.get("mec_std", self.obs_scaling.mec_running_ms.std)

            self.obs_scaling.device_dynamic_running_ms.n = obs_state.get("device_n", self.obs_scaling.device_dynamic_running_ms.n)
            self.obs_scaling.device_dynamic_running_ms.mean = obs_state.get("device_mean", self.obs_scaling.device_dynamic_running_ms.mean)
            self.obs_scaling.device_dynamic_running_ms.S = obs_state.get("device_S", self.obs_scaling.device_dynamic_running_ms.S)
            self.obs_scaling.device_dynamic_running_ms.std = obs_state.get("device_std", self.obs_scaling.device_dynamic_running_ms.std)

        if self.use_reward_scaling and "reward_scaling" in state:
            reward_state = state["reward_scaling"]
            self.reward_scaling.R = reward_state.get("R", self.reward_scaling.R)
            self.reward_scaling.r_running_ms.n = reward_state.get("n", self.reward_scaling.r_running_ms.n)
            self.reward_scaling.r_running_ms.mean = reward_state.get("mean", self.reward_scaling.r_running_ms.mean)
            self.reward_scaling.r_running_ms.S = reward_state.get("S", self.reward_scaling.r_running_ms.S)
            self.reward_scaling.r_running_ms.std = reward_state.get("std", self.reward_scaling.r_running_ms.std)