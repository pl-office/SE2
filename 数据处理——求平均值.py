from pathlib import Path
from collections import OrderedDict

# 改成你的文件路径
file_path = Path(r"g:\我的云端硬盘\第二篇代码\main\结果统计\MEC\4-27\1-main_result\visualization_data_3000.txt")

# 最简单的配置：一个字典，键是输出名，值是文件中的标题
categories_config = {
    "Joint Reward (Smoothed)": "Joint Reward (Smoothed)",
    "device Reward (Mean, Smoothed)": "device Reward (Mean, Smoothed)",
    # "device 0 Reward (Smoothed)": "device 0 Reward (Smoothed)",
    # "device 1 Reward (Smoothed)": "device 1 Reward (Smoothed)",
    # "device 2 Reward (Smoothed)": "device 2 Reward (Smoothed)",
    "device Computing Queue Length (Mean, Smoothed)": "device Computing Queue Length (Mean, Smoothed)",
    # "device 0 Computing Queue Length (Smoothed)": "device 0 Computing Queue Length (Smoothed)",
    # "device 1 Computing Queue Length (Smoothed)": "device 1 Computing Queue Length (Smoothed)",
    # "device 2 Computing Queue Length (Smoothed)": "device 2 Computing Queue Length (Smoothed)",
    "device Computation Delay (Mean, Smoothed, ms)": "device Computation Delay (Mean, Smoothed, ms)",
    # "device 0 Computation Delay (Smoothed, s)": "device 0 Computation Delay (Smoothed, s)",
    # "device 1 Computation Delay (Smoothed, s)": "device 1 Computation Delay (Smoothed, s)",
    # "device 2 Computation Delay (Smoothed, s)": "device 2 Computation Delay (Smoothed, s)",
    "device Consumed Energy (Mean, Smoothed, mJ)": "device Consumed Energy (Mean, Smoothed, mJ)",
    # "device 0 Consumed Energy (Smoothed, mJ)": "device 0 Consumed Energy (Smoothed, mJ)",
    # "device 1 Consumed Energy (Smoothed, mJ)": "device 1 Consumed Energy (Smoothed, mJ)",
    # "device 2 Consumed Energy (Smoothed, mJ)": "device 2 Consumed Energy (Smoothed, mJ)",
    "device Overtime Rate (Mean, Smoothed)": "device Overtime Rate (Mean, Smoothed)",
    # "device 0 Overtime Rate (Smoothed)": "device 0 Overtime Rate (Smoothed)",
    # "device 1 Overtime Rate (Smoothed)": "device 1 Overtime Rate (Smoothed)",
    # "device 2 Overtime Rate (Smoothed)": "device 2 Overtime Rate (Smoothed)"
}

# 自动生成所需格式
TARGET_CATEGORIES = OrderedDict({k: [v] for k, v in categories_config.items()})
section_lookup = {v: k for k, v in categories_config.items()}

# 后面的代码完全一样
section_data = OrderedDict()
for output_name in TARGET_CATEGORIES:
    section_data[output_name] = []

current_section = None

for raw in file_path.read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("Episode:") or set(line) == {"="}:
        continue
    if line.endswith(":"):
        current_section = line[:-1].strip()
        current_section = section_lookup.get(current_section)
        continue
    if current_section in section_data:
        try:
            section_data[current_section].append(float(line))
        except:
            pass

print("指定类别数据平均值：")
for name in TARGET_CATEGORIES:
    values = section_data.get(name, [])
    if values:
        avg = sum(values) / len(values)
        print(f"{name}: n={len(values)}, mean={avg:.6f}")
    else:
        print(f"{name}: n=0, mean=NaN")