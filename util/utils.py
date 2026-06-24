import numpy as np
import torch
from config.params import get_params

# params
params = get_params()

'''calculate mean and std dynamically'''
import numpy as np
from config.params import get_params

params = get_params()

class RunningMeanStd:
    # 与原来相同，保持不变
    def __init__(self, shape, epsilon=1e-8):
        self.n = 0
        self.mean = np.zeros(shape)
        self.S = np.zeros(shape)
        self.std = np.ones(shape)
        self.epsilon = epsilon

    def update(self, x):
        x = np.array(x)
        self.n += 1
        if self.n == 1:
            self.mean = x
            self.std = x
        else:
            old_mean = self.mean.copy()
            self.mean = old_mean + (x - old_mean) / self.n
            self.S = self.S + (x - old_mean) * (x - self.mean)
            self.std = np.sqrt(self.S / self.n)

class ObsScaling:
    def __init__(self):
        self.node_num = params.mec_num
        self.device_num = params.device_num          # 设备数量（与节点数可能不同，假设节点数 = device_num）
        self.task_num = params.task_num

        # 动态特征维度：
        # - 设备观测中的动态部分：队列(1) + 到所有节点的SNR(self.node_num)
        self.device_dynamic_dim = self.node_num+1
        # - mec观测中的队列：每个节点一个值，共 self.node_num 个
        self.mec_dim = self.node_num

        # 为 mec 队列（所有节点）创建一个 running stats（形状为 (self.mec_dim,) 或标量？）
        # 方案1：每个节点独立统计 -> 形状 (self.mec_dim,)
        self.mec_running_ms = RunningMeanStd(self.mec_dim)
        # 所有设备的动态特征拼接后的大向量维度
        self.device_dynamic_running_ms = RunningMeanStd(self.task_num*self.device_num * self.device_dynamic_dim)

        # 固定最大值归一化参数
        self.max_data_size = params.max_data_size
        self.max_comp_dens = params.max_comp_dens
        self.max_dly_cons = self.max_data_size * 1e6 * self.max_comp_dens / params.std_comp_freq

    def __call__(self, mec_obs, device_obss, evaluate):
        """
        mec_obs: 一维列表，格式为 [mec_queue_0, mec_queue_1, ..., mec_queue_n]
        device_obss: 三维列表，每个元素是一个扁平列表（设备观测），格式见上文
        [
            [#设备1
                [设备1comp_ql,设备1cgnp_rtos,task1.data_size,task1.comp_dens, task1.dly_cons],#任务1，设备1cgnp_rtos有node_num个值
                [设备1comp_ql,设备1cgnp_rtos,task2.data_size,task2.comp_dens, task2.dly_cons]
                ]
            [#设备2
                [设备2comp_ql,设备2cgnp_rtos,task1.data_size,task1.comp_dens, task1.dly_cons],#任务1，设备2cgnp_rtos有node_num个值
                    [设备2comp_ql,设备2cgnp_rtos,task2.data_size,task2.comp_dens, task2.dly_cons]
                    ]

            
        ]
        evaluate: bool，是否评估模式（不更新统计量）
        """
        # 1. 提取 mec_obs 中的所有队列长度（展平为一维数组）
        mec_queues = mec_obs  # shape (node_num,)

        # 2. 提取所有设备的动态部分（队列+SNR）
        all_device_dynamic = []
        
        for device in device_obss: # 遍历每台设备
            for task_item in device:     # 遍历设备下的每个任务
        # 取 task 前面 2 个元素（comp_ql、cgnp_rtos）
                front_part = task_item[:4]
                all_device_dynamic.extend(front_part)
                
        all_device_dynamic = np.array(all_device_dynamic)#动态数据
        
        

        # 3. 更新统计量（非评估模式）
        if not evaluate:
            self.mec_running_ms.update(mec_queues)
            self.device_dynamic_running_ms.update(all_device_dynamic)

        # 4. 归一化 mec 队列
        norm_mec_queues = (mec_queues - self.mec_running_ms.mean) / (self.mec_running_ms.std + 1e-8)
        # 写回 mec_obs
        for i in range(self.node_num):
            mec_obs[i] = float(norm_mec_queues[i])

        # 5. 归一化设备动态部分
        norm_device_dynamic = (all_device_dynamic - self.device_dynamic_running_ms.mean) / \
                              (self.device_dynamic_running_ms.std + 1e-8)
        # 写回每个设备的动态部分

        for dev_idx, dev_obs in enumerate(device_obss):
            for j in range(self.task_num):
                for k in range(self.device_dynamic_dim):
                    offset = dev_idx * self.task_num
                    dev_obs[j][k] = float(norm_device_dynamic[offset + j])
        
             
        # 6. 任务特征归一化（固定除法）
        for dev_obs in device_obss:
            for row in dev_obs:
                row[-3]/=self.max_data_size
                row[-2]/=self.max_comp_dens
                row[-1]/=self.max_dly_cons
        return mec_obs, device_obss
        
        


                
class RewardScaling():
    def __init__(self):
        # discount factor
        self.gamma = params.gamma
        self.R = 0
        self.r_running_ms = RunningMeanStd(1)

    def __call__(self, reward):
        self.R = self.gamma * self.R + reward
        self.r_running_ms.update(self.R)
        reward = float(reward / (self.r_running_ms.std + 1e-8))
        
        return reward
        
    # reset 'R' when an episode is done 
    def reset(self):  
        self.R = 0
        
def GetValueInputs(device_obss):
    inputs = []
    edge_obss=device_obss[0][0][:3]
    device_obss = [[lst[3:] for lst in block] for block in device_obss]
    inputs += edge_obss
    for i in range(len(device_obss)):
        for j in range(len(device_obss[i])):
           inputs += device_obss[i][j]#共6个任务，每个任务7个观测值,
    inputs = torch.tensor(inputs, dtype = torch.float).reshape([1, -1])
   
    return inputs

def GetPolicyInputs(obs):
    # 假设obs已经是一个批量数据，或者可以转换为批量形式
    if isinstance(obs, list):
        obs = np.array(obs)
    inputs = torch.tensor(obs, dtype=torch.float)
    # 如果obs是单样本，确保有batch维度
    if inputs.dim() == 1:
        inputs = inputs.unsqueeze(0)
    return inputs