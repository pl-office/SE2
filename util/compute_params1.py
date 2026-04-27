import math

# 目标位置
adress = [(500, 700), (300, 400), (800, 200)]
# 起点位置
adress1 = [(400, 400), (450, 450), (600, 400)]

# 计算两点之间的距离
def calculate_distance(point1, point2):
    return math.hypot(point1[0] - point2[0], point1[1] - point2[1])

# 路径损耗函数
def path_loss(dis):
    return pow(10, -128.1 / 10) * pow((dis / 1000), -3.76)

# 计算所有起点到所有目标点的路径损耗
print("路径损耗计算结果：")
print("-" * 50)

# 定义目标点名称
target_names = ["Target1(500,700)", "Target2(300,400)", "Target3(800,200)"]

# 保存所有距离和损耗用于后续展示
all_distances = []
all_losses = []

for i, start_point in enumerate(adress1):
    print(f"\n起点{i+1} ({start_point[0]}, {start_point[1]}) 到:")
    
    distances = []
    losses = []
    for j, target_point in enumerate(adress):
        distance = calculate_distance(start_point, target_point)
        loss = path_loss(distance)
        distances.append(distance)
        losses.append(loss)
        
        print(f"  {target_names[j]}:")
        print(f"    距离: {distance:.2f} 米")
        print(f"    路径损耗: {loss:.6e}")
    
    all_distances.append(distances)
    all_losses.append(losses)

print("\n" + "=" * 50)
print("路径损耗矩阵总结:")
print("-" * 50)

# 以矩阵形式展示结果
header = "起点/目标点\t"
for name in target_names:
    header += f"{name:^20}\t"
print(header)

for i, start_point in enumerate(adress1):
    row = f"起点{i+1}({start_point[0]},{start_point[1]})\t"
    for loss in all_losses[i]:
        row += f"{loss:>20.3e}\t"
    print(row)

print("\n" + "=" * 50)
print("距离矩阵（米）:")
print("-" * 50)

header2 = "起点/目标点\t"
for name in target_names:
    header2 += f"{name:^20}\t"
print(header2)

for i, start_point in enumerate(adress1):
    row = f"起点{i+1}({start_point[0]},{start_point[1]})\t"
    for distance in all_distances[i]:
        row += f"{distance:>20.2f}\t"
    print(row)