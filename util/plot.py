import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# 定义坐标点
points = [(500, 700), (300, 400), (800, 200)]
circle_radius = 200

# 分离x和y坐标
x_coords = [point[0] for point in points]
y_coords = [point[1] for point in points]

# 创建图形
fig, ax = plt.subplots(figsize=(12, 10))

# 1. 绘制三角形区域
# 填充三角形区域
triangle = plt.Polygon(points, color='lightblue', alpha=0.6, label='三角形区域')
ax.add_patch(triangle)

# 绘制三角形边界
x_coords_closed = x_coords + [x_coords[0]]
y_coords_closed = y_coords + [y_coords[0]]
ax.plot(x_coords_closed, y_coords_closed, 'b-', linewidth=2, label='三角形边界')

# 2. 绘制坐标点
ax.scatter(x_coords, y_coords, color='red', s=150, zorder=5, label='坐标点')

# 3. 在每个坐标点绘制半径为200的圆
for i, (x, y) in enumerate(points):
    # 绘制圆
    circle = Circle((x, y), circle_radius, color='orange', alpha=0.3, 
                   linewidth=2, linestyle='--', label=f'点{i+1}的圆' if i==0 else "")
    ax.add_patch(circle)
    
    # 标出圆心
    ax.annotate(f'中心({x}, {y})', (x, y), textcoords="offset points", 
               xytext=(0, 15), ha='center', fontsize=10, fontweight='bold')
    
    # 显示圆的半径
    ax.annotate(f'半径={circle_radius}', (x, y), textcoords="offset points", 
               xytext=(0, -20), ha='center', fontsize=9)

# 4. 计算坐标范围，确保所有图形都可见
# 找出所有圆的最小和最大坐标
min_x = min([p[0] - circle_radius for p in points])
max_x = max([p[0] + circle_radius for p in points])
min_y = min([p[1] - circle_radius for p in points])
max_y = max([p[1] + circle_radius for p in points])

# 设置坐标轴范围，留出一些边距
margin = 50
ax.set_xlim(min_x - margin, max_x + margin)
ax.set_ylim(min_y - margin, max_y + margin)

# 5. 添加图例
ax.legend(loc='upper right', fontsize=10)

# 6. 设置图形属性
ax.set_xlabel('X 坐标', fontsize=12)
ax.set_ylabel('Y 坐标', fontsize=12)
ax.set_title('坐标点、三角形区域和半径200的圆', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_aspect('equal', adjustable='datalim')  # 保持比例一致

# 7. 添加额外的信息
info_text = f"""坐标点: {points}
三角形面积: {0.5*abs((x_coords[0]*(y_coords[1]-y_coords[2]) + 
                    x_coords[1]*(y_coords[2]-y_coords[0]) + 
                    x_coords[2]*(y_coords[0]-y_coords[1]))):.2f}
圆半径: {circle_radius}"""
ax.text(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=10,
        verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# 保存图像
plt.tight_layout()
plt.savefig('coordinates_with_circles.png', dpi=300, bbox_inches='tight')
plt.show()

print("图形已生成并保存为 'coordinates_with_circles.png'")