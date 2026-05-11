import copy
import math
import numpy as np

class Task():
    def __init__(self, data_size, comp_dens):
        self.data_size = data_size          # Mb
        self.comp_dens = comp_dens          # Gcycles/bit
        self.dly_cons = None                # 全部在标准频率下的延迟（归一化用）
        '''local subtask'''
        self.l_comp_dly = None
        self.l_csum_engy = None
        '''offloading subtask (aggregated)'''
        self.offl_dz = None                  # 总卸载数据量 (Mb)
        self.trans_time = None              # 最大传输时间（并行传输最晚完成时间）
        self.e_csum_engy = None              # 总传输能耗 (J)
        self.comp_expn = None                # 总服务开销 ($)
        self.e_comp_dly = None              # 边缘计算延迟（由EdgeEnv计算）
        '''new: list of per-node offload details'''
        self.offloads = []                  # 每个元素: (node_id, offl_dz, trans_time, comp_gcycles)
        '''normalization'''
        self.norm_csum_engy = None
        self.norm_comp_expn = None
        self.act=[]
        self.offl_node=None
        self.offl_per_node = [] 
        self.task_popularity=None
        self.content_id=None
        self.cache_flag=None
    def __str__(self):
        return "data_size: " + str(self.data_size) + \
               "\ncomp_dens: " + str(self.comp_dens) + \
               "\ndly_cons: " + str(self.dly_cons) + \
               "\nl_comp_dly: " + str(self.l_comp_dly) + \
               "\nl_csum_engy: " + str(self.l_csum_engy) + \
               "\noffl_data_size: " + str(self.offl_dz) + \
               "\ntrans_time: " + str(self.trans_time) + \
               "\ne_comp_dly: " + str(self.e_comp_dly) + \
               "\ne_csum_engy: " + str(self.e_csum_engy) + \
               "\ncomp_expn: " + str(self.comp_expn) + \
               "\nnorm_csum_engy: " + str(self.norm_csum_engy) + \
               "\nnorm_comp_expn: " + str(self.norm_comp_expn)


class DeviceEnv:
    def __init__(self, env_id, params):
        # 基础参数
        self.env_id = env_id
        self.delta = params.delta
        self.task_num = params.task_num
        self.node_num = params.mec_num          # 边缘节点数量

        # 每个节点的传输相关参数（设备到边缘节点的上行链路）
        self.bandwidths = [params.total_bandwidth / params.device_num ] * self.node_num
        self.trans_powers =params.device_trans_powers[env_id-1]
        self.path_losses = params.device_path_loss[env_id-1] 
        self.channel_gains = [None] * self.node_num
        self.noise_powers = [params.spec_dens * bw for bw in self.bandwidths]

        # 本地计算相关
        self.device_comp_freq = params.device_comp_freqs[env_id-1]
        self.std_comp_freq = params.std_comp_freq
        self.engy_fac = params.device_engy_facs[env_id-1]
        self.data_size_inl = params.data_size_inls
        self.comp_dens_inl = params.comp_dens_inls[env_id-1]
        self.service_price = params.service_price

        # 状态变量
        self.comp_ql = 0                # 本地计算队列 (Gcycles)
        self.sched_tasks = []           # 当前时隙的任务列表
        self.J=100
        self.zipf_alpha=0.56
       
    def reset(self):
        self.comp_ql = 0
        # 初始化每个节点的信道增益
        for j in range(self.node_num):
            self.channel_gains[j] = self.path_losses[j] * np.random.exponential(1)

        self.sched_tasks.clear()
        content_rho = self.calculate_content_popularity(self.J, self.zipf_alpha)
        data_size_sum =[]
        data_task_popularity=[]
        for i in range(self.task_num):
            
        
        # 每个任务 单独计算流行度
            
            data_size = self.data_size_inl
            data_size = data_size * 1024 * 8 * 1e-6   # KB -> Mb
            comp_dens = np.random.uniform(self.comp_dens_inl[0], self.comp_dens_inl[1])
            comp_dens = comp_dens * 1e-9              # cycles/bit -> Gcycles/bit
            task = Task(data_size, comp_dens)
            comp = data_size * 1e6 * comp_dens        # Gcycles
            task.dly_cons = comp / self.std_comp_freq
            task.norm_csum_engy = comp * self.engy_fac
            task.norm_comp_expn = comp * self.service_price
            task.content_id = np.random.choice(range(100), p=content_rho)
            task.task_popularity = content_rho[ task.content_id]
            data_task_popularity.append(task.task_popularity)
            self.sched_tasks.append(task)
        obs = self.get_obs()

        
        return obs

    def get_obs(self):
        # 观测：本地队列 + 每个节点的信噪比 + 每个任务的信息
        comp_ql = copy.copy(self.comp_ql)
        cgnp_rtos = [self.channel_gains[j] / self.noise_powers[j] for j in range(self.node_num)]
        task_msgs = []
        for task in self.sched_tasks:
            task_msgs.append([comp_ql]+cgnp_rtos+[task.data_size, task.comp_dens, task.dly_cons,task.content_id, task.task_popularity])
        return task_msgs
    
    def calculate_content_popularity(self,J, alpha):
        rho = np.zeros(J)
        # 分母：求和 1/k^alpha，k从1到J
        denominator = sum(1.0 / (k ** alpha) for k in range(1, J+1))
        
        # 计算每个内容 j 的流行度
        for j in range(1, J+1):
            rho[j-1] = (1.0 / (j ** alpha)) / denominator
        return rho
    def compute(self, act):
        """
        act: list of list, shape (task_num, node_num)
             act[i][j] 表示任务 i 卸载到节点 j 的比例 (0~1)
             本地比例 = 1 - sum_j act[i][j]
        """
         # 优化：批量初始化各节点的卸载数据量字典
        # 动态确定节点数量（根据 act 的列数）
        num_nodes = len(act[0]) if act else 0
        offl_dzs = {j: {} for j in range(num_nodes)}   # 每个节点一个字典，记录任务索引 -> 卸载数据量

        for i, task in enumerate(self.sched_tasks):
            task.act = act[i]
            for j, rate in enumerate(act[i]):
                # if rate > 0:
                    task.offl_node = j                     # 记录卸载目标节点（注意：会被最后一个卸载任务覆盖）
                    offl_dzs[j][i] = rate * task.data_size # 修复：不再覆盖整个字典，只添加条目

        # 对所有节点的数据按卸载量排序，结果存入字典，键为节点号
        sorted_offl = {
            node: sorted(data.items(), key=lambda x: x[1])
            for node, data in offl_dzs.items()
        }
        
       
        # ------------------------------------------------------------
        # 1. 计算每个节点的传输速率和总容量
        # ------------------------------------------------------------
        trans_rates = []       # Mb/s
        total_trans_dz = []        # Mb
        for j in range(self.node_num):
           

            rate = self.bandwidths[j] * math.log2(1 + self.trans_powers * self.channel_gains[j] / self.noise_powers[j]) * 1e-6
            trans_rates.append(rate)
            total_trans_dz.append(rate * self.delta)#信道容量

        #将卸载剩余数据量添加到队列
        local_comps = {}
        total_offl_dz= [0 for _ in range(self.node_num)]#每个节点上总的卸载数据量
        for key, value in sorted_offl.items():#key为节点，value为(任务id,卸载数据量)
            for task_id, offl_dz in value:
                offl_dz = min(offl_dz, total_trans_dz[key])
                total_trans_dz[key] -= offl_dz
                total_offl_dz[key] += offl_dz
                
                task = self.sched_tasks[task_id]
                task.offl_dz = offl_dz
            #记录每个任务拟卸载到节点0的数据量
                # if offl_dz = 0, there is no need to queue
                if task.offl_dz == 0:
                    task.trans_time = 0
                    task.e_csum_engy = 0
                    task.comp_expn = 0
                    task.e_comp_dly = 0
                else:
                    task.trans_time = total_offl_dz[key] / trans_rates[key]
                    task.e_csum_engy = self.trans_powers * pow(10, -3) * \
                                       task.offl_dz / trans_rates[key]
                    task.comp_expn = task.offl_dz * pow(10, 6) * task.comp_dens * \
                                     self.service_price
                task.offl_per_node.append((key, offl_dz,task.trans_time))
                local_comps[task_id] = (task.data_size - task.offl_dz) * pow(10, 6) * \
                                        task.comp_dens
            
        
       
        local_comps_sorted = sorted(local_comps.items(), key=lambda x: x[1])
        total_local_comp = self.comp_ql
        for task_id, local_comp in local_comps_sorted:
            task = self.sched_tasks[task_id]
            total_local_comp += local_comp
            if local_comp == 0:
                task.l_comp_dly = 0
                task.l_csum_engy = 0
            else:
                task.l_comp_dly = total_local_comp / self.device_comp_freq
                task.l_csum_engy = self.engy_fac * local_comp

        # 更新本地队列长度
        self.comp_ql = max(0, total_local_comp - self.device_comp_freq * self.delta)

        # ------------------------------------------------------------
        # 6. 更新环境：信道增益、生成下一时隙任务
        # ------------------------------------------------------------
        for j in range(self.node_num):
            self.channel_gains[j] = self.path_losses[j] * np.random.exponential(1)

        # 保存当前任务列表（含传输信息）并生成新任务
        sched_tasks = copy.copy(self.sched_tasks)
        self.sched_tasks.clear()
        content_rho = self.calculate_content_popularity(self.J, self.zipf_alpha)
        for i in range(self.task_num):
            data_size = self.data_size_inl
            data_size = data_size * 1024 * 8 * 1e-6
            comp_dens = np.random.uniform(self.comp_dens_inl[0], self.comp_dens_inl[1])
            comp_dens = comp_dens * 1e-9
            task = Task(data_size, comp_dens)
            comp = data_size * 1e6 * comp_dens
            task.dly_cons = comp / self.std_comp_freq
            task.norm_csum_engy = comp * self.engy_fac
            task.norm_comp_expn = comp * self.service_price
            self.sched_tasks.append(task)
            
        
        # 每个任务 单独计算流行度
            task.content_id = np.random.choice(range(100), p=content_rho)
            task.task_popularity = content_rho[ task.content_id]
        return sched_tasks