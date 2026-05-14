import numpy as np

# ======================
# 模块默认参数
# ======================
DEFAULT_PARAMS = {
    "C": 20480,            # 边缘服务器容量 (KB)
    "pop_size": 30,
    "max_iter": 100,
    "w": 0.8,              # 惯性权重 w_d（论文 Eq.23）
    "c1": 0.7,             # 学习因子 c1
    "c2": 0.7              # 学习因子 c2
}
CONTENT_SIZE = 200        # 内容大小固定 200KB

# ======================
# 1. 内容信息生成
# ======================
def generate_contents_from_rho(external_rho):
    rho = np.array(external_rho, dtype=float)
    num_contents = len(rho)
    z = np.full(num_contents, CONTENT_SIZE, dtype=float)
    return rho, z

# ======================
# 2. 适应度函数（仅评估，不检查约束）
# ======================
def fitness(x, rho):
    return float(np.sum(x * rho))

# ======================
# 3. 修复算子（关键改进）
# ======================
def repair_particle(x, z, C):
    """
    若粒子超容，随机丢弃内容直到满足约束。
    论文使用 fitness=0 惩罚，但在可行域极小时会导致全种群不可行。
    此处增加 repair，将超容粒子强制拉回可行域。
    """
    total_size = np.sum(x * z)
    if total_size <= C + 1e-9:
        return x.copy()
    
    x_new = x.copy()
    cached_idx = np.where(x_new == 1)[0]
    
    # 计算需移除的内容数量（向上取整）
    excess = total_size - C
    num_to_remove = int(np.ceil(excess / CONTENT_SIZE))
    num_to_remove = min(num_to_remove, len(cached_idx))
    
    if num_to_remove > 0:
        # 策略：随机移除。也可改为按流行度从低到高移除。
        remove_idx = np.random.choice(cached_idx, size=num_to_remove, replace=False)
        x_new[remove_idx] = 0
    
    return x_new

# ======================
# 4. 可行初始化（关键改进）
# ======================
def init_feasible_particle(num_contents, C):
    """生成满足容量约束的随机粒子"""
    max_items = int(C // CONTENT_SIZE)
    if max_items <= 0:
        return np.zeros(num_contents, dtype=int)
    
    # 修复：k 不能超过内容总数，否则 np.random.choice 会报错
    upper_bound = min(max_items, num_contents)
    k = np.random.randint(0, upper_bound + 1)
    
    particle = np.zeros(num_contents, dtype=int)
    if k > 0:
        indices = np.random.choice(num_contents, size=k, replace=False)
        particle[indices] = 1
    return particle

# ======================
# 5. 增强 BPSO 核心算法
# ======================
def enhanced_bpso(rho, z,
                  C=DEFAULT_PARAMS["C"],
                  pop_size=DEFAULT_PARAMS["pop_size"],
                  max_iter=DEFAULT_PARAMS["max_iter"],
                  w=DEFAULT_PARAMS["w"],
                  c1=DEFAULT_PARAMS["c1"],
                  c2=DEFAULT_PARAMS["c2"]):

    num_contents = len(rho)
    
    # --- 可行初始化：确保种群落在可行域内 ---
    x = np.array([init_feasible_particle(num_contents, C) for _ in range(pop_size)])
    v = np.random.uniform(-1, 1, (pop_size, num_contents))
    
    pbest = x.copy()
    pbest_fit = np.array([fitness(xi, rho) for xi in x])
    
    gbest_idx = np.argmax(pbest_fit)
    gbest = pbest[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]
    
    for t in range(max_iter):
        for i in range(pop_size):
            # 论文机制：达到全局最优时重新初始化（防早熟）
            if np.isclose(pbest_fit[i], gbest_fit) and gbest_fit > 0:
                x[i] = init_feasible_particle(num_contents, C)
                current_fit = fitness(x[i], rho)
                if current_fit > pbest_fit[i]:
                    pbest[i] = x[i].copy()
                    pbest_fit[i] = current_fit
                continue
            
            # 速度更新（论文 Eq.23）
            r1 = np.random.rand(num_contents)
            r2 = np.random.rand(num_contents)
            v[i] = (w * v[i]
                    + c1 * r1 * (pbest[i] - x[i])
                    + c2 * r2 * (gbest - x[i]))
            
            # Sigmoid 二值化（论文 Eq.36/37）
            sigmoid = 1.0 / (1.0 + np.exp(-v[i]))
            x[i] = np.where(np.random.rand(num_contents) < sigmoid, 1, 0)
            
            # --- 关键：强制修复超容粒子，确保硬约束满足 ---
            x[i] = repair_particle(x[i], z, C)
            
            current_fit = fitness(x[i], rho)
            
            # 更新个体最优
            if current_fit > pbest_fit[i]:
                pbest[i] = x[i].copy()
                pbest_fit[i] = current_fit
        
        # 更新全局最优
        current_gbest_idx = np.argmax(pbest_fit)
        current_gbest_fit = pbest_fit[current_gbest_idx]
        if current_gbest_fit > gbest_fit:
            gbest = pbest[current_gbest_idx].copy()
            gbest_fit = current_gbest_fit
            
    cached_ids = np.where(gbest == 1)[0]
    return cached_ids, gbest_fit

# ======================
# 6. 结果输出
# ======================
def print_cache_result(cached_ids, best_fit, z, C):
    total_size_used = len(cached_ids) * CONTENT_SIZE
    storage_util = total_size_used / C if C > 0 else 0.0
    max_possible = int(C // CONTENT_SIZE)
    
    print("\n===== 增强 BPSO 内容缓存结果 =====")
    print("边缘服务器容量 C：{} KB (理论最大缓存 {} 个内容)".format(C, max_possible))
    print("单个内容大小：{} KB".format(CONTENT_SIZE))
    print("被缓存的内容编号：", cached_ids)
    print("缓存内容数量：", len(cached_ids))
    print("总占用存储：{} KB".format(total_size_used))
    print("存储利用率：{:.2%}".format(storage_util))
    print("总流行度（适应度）：{:.2f}".format(best_fit))
    print("容量是否超限：", total_size_used > C)
    print("==================================\n")