
from env.device_env import DeviceEnv
from env.edge_env import EdgeEnv
from network.node_manager import NodeStatusMonitor


class MECEnv():
    def __init__(self, params):
        """
        初始化环境类
        
        参数:
            params: 包含环境配置参数的对象
        """
        self.task_num = params.task_num
        self.device_num = params.device_num
        self.device_num = params.device_num  # device(多接入边缘计算)节点的数量
       
       # edge env
        self.edge_env = EdgeEnv(params)
        # device envs
        self.device_envs = []

        #初始化device环境
        for i in range(self.device_num):
            self.device_envs.append(DeviceEnv(i+1, params))

        # 初始化节点管理器并添加device节点
        self.node_manager=NodeStatusMonitor()  # 创建NodeManager实例
        for device_env in self.device_envs:
            self.node_manager.add_node(device_env)  # 将每个device节点添加到管理器
        # reward
        self.expense_weights = params.expense_weights
        self.energy_weights = params.energy_weights

    def reset(self,task_popularity):
        edge_obs = self.edge_env.reset()
        
      
        device_obss = [None for i in range(self.device_num)]
       
        for i in range(self.device_num):
            device_obss[i] = self.device_envs[i].reset(task_popularity)  # 重置每个device环境的任务列表
            
        return edge_obs, device_obss

    def step(self, acts,task_popularity):
        #node_performance = self.node_manager.get_node_status()
        device_sched_tasks = [None for i in range(self.device_num)]
        for i in range(self.device_num):
            sched_tasks = self.device_envs[i].compute(acts[i],task_popularity)
            device_sched_tasks[i] = sched_tasks
        
        
        
       
        self.edge_env.compute(device_sched_tasks)
        
        
        
        device_rewards = [0 for i in range(self.device_num)]
        device_costs = [0 for i in range(self.device_num)]
        device_comp_dlys = [0 for i in range(self.device_num)]
        device_csum_engys = [0 for i in range(self.device_num)]
        device_comp_expns = [0 for i in range(self.device_num)]
        device_overtime_nums = [0 for i in range(self.device_num)]

        for i in range(self.device_num):
            sched_tasks = device_sched_tasks[i]
            task_num = len(sched_tasks)
            for j in range(task_num):
                task = sched_tasks[j]
               
                comp_dly = max(task.l_comp_dly, task.e_comp_dly)
                device_comp_dlys[i] += 1 / (j + 1) * (comp_dly - device_comp_dlys[i])
                
                csum_engy = task.l_csum_engy + task.e_csum_engy
                device_csum_engys[i] += 1 / (j + 1) * (csum_engy - device_csum_engys[i])
                
                comp_expn = task.comp_expn
                device_comp_expns[i] += 1 / (j + 1) * (comp_expn - device_comp_expns[i])
                
                device_costs[i] += self.energy_weights[i] * csum_engy + \
                                   self.expense_weights[i] * comp_expn
                if comp_dly > task.dly_cons:
                    device_overtime_nums[i] += 1
                    device_rewards[i] += -5000
                norm_csum_engy = task.norm_csum_engy
                norm_comp_expn = task.norm_comp_expn
                #norm_comp_dly = task.norm_comp_dly 
                # device_rewards[i] += -10 * (self.mec_energy_weights[i] *
                #                         csum_engy / norm_csum_engy +
                #                         self.mec_expense_weights[i] *
                #                         total_expn / norm_comp_expn)
                #self.mec_energy_weights=0.8, self.mec_expense_weights=0.2
                device_rewards[i] += -1000 * (self.energy_weights[i] * 
                                                  csum_engy / norm_csum_engy +
                                                  self.expense_weights[i] * 
                                                  comp_expn / norm_comp_expn)
        joint_reward = sum(device_rewards)
        joint_cost= sum(device_costs)

         # next obs
        next_edge_obs = self.edge_env.get_obs()
        next_device_obss = [None for i in range(self.device_num)]
        for i in range(self.device_num):
            next_device_obss[i] = self.device_envs[i].get_obs()

        return joint_reward, device_rewards, \
               joint_cost, device_costs, \
               device_comp_dlys, device_csum_engys, \
               device_comp_expns, device_overtime_nums, \
               next_edge_obs, next_device_obss
