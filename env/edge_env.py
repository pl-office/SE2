import copy


class EdgeEnv:
    def __init__(self, params):
        self.delta = params.delta
        self.node_num = params.mec_num
        # 每个边缘节点的计算频率 (Gcycles/s)
        self.mec_comp_freqs = params.mec_comp_freqs   # 可扩展为列表
        # 每个节点的计算队列长度 (Gcycles)
        self.comp_qls = [0.0] * self.node_num
        self.cashe_capacity = 2
        self.cashe_id_list = [None] * self.node_num  # 每个节点缓存的内容ID列表
        self.cache_id_list = self.cashe_id_list      # 兼容旧命名

    def _is_cached(self, node_id, content_id):
        cache_lists = getattr(self, "cache_id_list", None)
        if cache_lists is None:
            cache_lists = getattr(self, "cashe_id_list", None)

        if cache_lists is None or node_id >= len(cache_lists):
            return False

        cached_ids = cache_lists[node_id]
        if cached_ids is None:
            return False

        try:
            return content_id in cached_ids
        except TypeError:
            return False

    def reset(self):
        self.comp_qls = [0.0] * self.node_num
        return self.get_obs()

    def get_obs(self):
        return copy.copy(self.comp_qls)

    def compute(self, device_sched_tasks_list):
        """
        参数: device_sched_tasks_list —— list of list of Task
              每个设备返回的 sched_tasks 列表，其中每个 Task 必须包含:
                - offl_per_node: list of (node_id, offl_dz, finish_time)
                - e_comp_dly (将被更新)
        返回值: 更新后的所有任务列表（按原结构返回，每个设备一个列表）
        """
        # 收集所有设备的卸载任务，按节点分组
        node_tasks = [[] for _ in range(self.node_num)]   # node_id -> list of (task, offl_dz, finish_time)

        for device_tasks in device_sched_tasks_list:
            for task in device_tasks:
                if hasattr(task, 'offl_per_node'):
                    for (node_id, offl_dz, finish_time) in task.offl_per_node:
                        if offl_dz > 0:
                            comp_gcycles = offl_dz * 1e6 * task.comp_dens
                            node_tasks[node_id].append((task, comp_gcycles, finish_time))

        # 对每个节点独立进行边缘计算排队（按传输完成时间升序？这里采用先到先服务 + 短作业优先可调整）
        for node_id in range(self.node_num):
            tasks = node_tasks[node_id]
            if not tasks:
                continue
            # 按传输完成时间排序（谁先传完谁先进入计算队列）
            tasks.sort(key=lambda x: x[2])   # 按 finish_time 升序

            # 当前节点的计算队列长度（上一时隙遗留）
            curr_ql = self.comp_qls[node_id]
            # 当前时间（从时隙开始算起）
          

            for (task, comp_gcycles, finish_time) in tasks:
                # 任务到达边缘节点的时刻 = 传输完成时刻
                
                arrival = finish_time
                # 计算队列开始处理该任务的时间 = max(当前队列可用时间, 到达时间)
                start_time = max(curr_ql / self.mec_comp_freqs[node_id], arrival)
                # 边缘计算完成时间
                finish = start_time + comp_gcycles / self.mec_comp_freqs[node_id]
                cached_hit = self._is_cached(node_id, task.content_id)
                if task.trans_time == 0 or cached_hit:
                    # 本地执行或命中缓存时，直接视为边缘侧完成，不再额外累积边缘计算时延
                    task.e_comp_dly = 0
                    task.cache_flag = 1
                else:
                    task.e_comp_dly = finish   # 记录边缘计算延迟（相对于时隙开始的时间）
                    task.cache_flag = 0
                # 更新队列：新队列长度 = 原队列长度 + 本任务计算量 - 本时隙已处理量（简化处理）
                # 更精确：队列长度 = 累积未处理计算量
                # 这里简单累加，最后再减去本时隙可处理量
                curr_ql += comp_gcycles

            # 本时隙边缘节点能处理的计算量 = freq * delta
            processed = self.mec_comp_freqs[node_id] * self.delta
            self.comp_qls[node_id] = max(0, curr_ql - processed)

        # 返回更新后的设备任务列表（原样返回，但 e_comp_dly 已填充）
        return device_sched_tasks_list