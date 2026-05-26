"""
省赛 A 题优化求解模板 — 路径/调度/分配类问题
提炼自 2019 华为杯 F 题一等奖第一名代码 (qssxbhxy/2019GMCM)

核心 pipeline:
  数据加载 → 距离/代价矩阵 → 约束剪枝 → 0-1整数规划 → 求解器求解 → 可视化

适用题型:
  - 路径规划（航迹/运输/投送）
  - 资源分配与调度
  - 多约束最短路径
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. 数据加载
# ============================================================

def load_points(filepath, id_col=0, x_col=1, y_col=2, z_col=3,
                attr_col=4, has_header=True, encoding='utf-8'):
    """
    加载空间点数据。返回 (coordinates, attributes)
      coordinates: (N, 3) 数组 [x, y, z]
      attributes:  (N,)   数组  0=类型A, 1=类型B, 2=起点, 3=终点 等
    """
    if filepath.endswith('.xlsx') or filepath.endswith('.xls'):
        df = pd.read_excel(filepath)
    else:
        df = pd.read_csv(filepath, encoding=encoding)

    rows = df.values
    if has_header:
        rows = rows[1:]

    coords = rows[:, [x_col, y_col, z_col]].astype(float)
    attrs = rows[:, attr_col].astype(int).tolist()

    # 标记起点和终点
    attrs[0] = 2
    attrs[-1] = 3

    return coords, np.array(attrs)


# ============================================================
# 2. 距离矩阵
# ============================================================

def build_distance_matrix(coords):
    """计算所有点对之间的欧式距离"""
    N = len(coords)
    D = np.zeros((N, N))
    for i in range(N):
        diff = coords[i] - coords
        D[i] = np.sqrt((diff ** 2).sum(axis=1))
    return D


# ============================================================
# 3. 约束剪枝 —— 大幅缩减问题规模
# ============================================================

def prune_edges(D, attrs, constraints, delta=0.001):
    """
    根据题设约束删除不可行边。

    constraints = {
        'max_dist_A': 25,      # 到类型A点的最远距离（用 delta 换算）
        'max_dist_B': 20,      # 到类型B点的最远距离
        'max_to_end': 30,      # 到终点的最远距离
        'self_loop': False,
    }

    返回:
      valid_mask: (N, N) bool 数组，True 表示保留该边
      edge_list:  [(i, j), ...] 合法边列表
    """
    N = len(D)
    valid_mask = np.ones((N, N), dtype=bool)

    max_A = constraints.get('max_dist_A', float('inf'))
    max_B = constraints.get('max_dist_B', float('inf'))
    max_end = constraints.get('max_to_end', float('inf'))

    # 对中间点到各类点的距离约束
    A_nodes = np.where(attrs == 0)[0]
    B_nodes = np.where(attrs == 1)[0]

    for i in range(1, N - 1):
        for j in A_nodes:
            if D[i, j] > max_A / delta:
                valid_mask[i, j] = False
        for j in B_nodes:
            if D[i, j] > max_B / delta:
                valid_mask[i, j] = False

    # 到终点的约束
    end = N - 1
    for i in range(N - 1):
        if D[i, end] > max_end / delta:
            valid_mask[i, end] = False

    # 去掉自环
    np.fill_diagonal(valid_mask, False)

    # 起点不能作为入度（按需）
    valid_mask[:, 0] = False

    edge_list = [(i, j) for i in range(N) for j in range(N) if valid_mask[i, j]]
    print(f"剪枝前边数: {N * N}, 剪枝后: {len(edge_list)}")
    return valid_mask, edge_list


# ============================================================
# 4. 0-1 整数规划建模（Gurobi）
# ============================================================

def solve_with_gurobi(D, attrs, valid_mask, edge_list,
                      alpha_params, beta_params, delta, theta):
    """
    用 Gurobi 求解 0-1 整数规划最短路径。

    alpha_params: (alpha1, alpha2) 针对类型1点的约束
    beta_params:  (beta1, beta2)  针对类型0点的约束
    delta:        误差累积系数
    theta:        终点误差容忍度

    返回:
      path: 节点序列（list of int）
      obj_val: 目标函数值
    """
    from gurobipy import Model, GRB, tupledict

    N = len(D)
    alpha1, alpha2 = alpha_params
    beta1, beta2 = beta_params
    M = 10000  # Big-M

    model = Model("optimization")

    # 决策变量
    x = model.addVars(N, N, vtype=GRB.BINARY, name='x')
    h = model.addVars(N, vtype=GRB.CONTINUOUS, name="h")
    v = model.addVars(N, vtype=GRB.CONTINUOUS, name="v")

    # 剪枝约束
    for i in range(N):
        for j in range(N):
            if not valid_mask[i, j]:
                model.addConstr(x[i, j] == 0)

    # 出入度约束: 起点出1入0，中间点出入平衡，终点入1出0
    for i in range(N):
        out_deg = sum(x[i, j] for (a, j) in edge_list if a == i)
        in_deg = sum(x[j, i] for (j, b) in edge_list if b == i)
        if i == 0:
            model.addConstr(out_deg == 1)
            model.addConstr(in_deg == 0)
        elif i == N - 1:
            model.addConstr(out_deg == 0)
            model.addConstr(in_deg == 1)
        else:
            model.addConstr(out_deg == in_deg)

    # 误差累积约束
    for (i, j) in edge_list:
        # 类型=1的点：h 为垂直误差，对其触发的约束
        model.addConstr(
            attrs[i] * h[i] + delta * D[i, j] - h[j] <= M - M * x[i, j])
        # 类型=0的点：v 为水平误差
        model.addConstr(
            (1 - attrs[i]) * v[i] + delta * D[i, j] - v[j] <= M - M * x[i, j])

    # 误差上下界
    for i in range(N):
        if i == 0:
            model.addConstr(h[i] == 0)
            model.addConstr(v[i] == 0)
        elif i == N - 1:
            model.addConstr(h[i] <= theta)
            model.addConstr(v[i] <= theta)
        else:
            if attrs[i] == 1:
                model.addConstr(h[i] <= alpha2)
                model.addConstr(v[i] <= alpha1)
            else:
                model.addConstr(h[i] <= beta2)
                model.addConstr(v[i] <= beta1)

    # 目标函数: 总距离 + 罚项
    dict_D = tupledict({(i, j): D[i, j] for i in range(N) for j in range(N)})
    model.setObjective(dict_D.prod(x) + M * x.sum(), GRB.MINIMIZE)

    model.setParam('OutputFlag', 0)
    model.optimize()

    # 提取路径
    path = [0]
    current = 0
    while current != N - 1:
        for j in range(N):
            if x[current, j].x > 0.5:
                path.append(j)
                current = j
                break

    print(f"目标值: {model.objVal:.2f}, 路径长度: {len(path)} 个节点")
    return path, model.objVal


# ============================================================
# 5. pulp 备选（无需商业求解器）
# ============================================================

def solve_with_pulp(D, attrs, valid_mask, edge_list,
                    alpha_params, beta_params, delta, theta):
    """
    用 pulp (CBC) 求解器，免费可用但速度慢于 Gurobi。
    适用小规模问题 (N < 200)。
    """
    import pulp

    N = len(D)
    alpha1, alpha2 = alpha_params
    beta1, beta2 = beta_params
    M = 10000

    prob = pulp.LpProblem("optimization", pulp.LpMinimize)

    # 变量
    x = {}
    for (i, j) in edge_list:
        x[i, j] = pulp.LpVariable(f"x_{i}_{j}", cat='Binary')

    h = [pulp.LpVariable(f"h_{i}", lowBound=0) for i in range(N)]
    v = [pulp.LpVariable(f"v_{i}", lowBound=0) for i in range(N)]

    # 出入度约束
    for i in range(N):
        out_deg = pulp.lpSum([x.get((i, j), 0) for j in range(N) if valid_mask[i, j]])
        in_deg = pulp.lpSum([x.get((j, i), 0) for j in range(N) if valid_mask[j, i]])
        if i == 0:
            prob += out_deg == 1
            prob += in_deg == 0
        elif i == N - 1:
            prob += out_deg == 0
            prob += in_deg == 1
        else:
            prob += out_deg == in_deg

    # 误差约束 + 误差上下界
    for (i, j) in edge_list:
        prob += attrs[i] * h[i] + delta * D[i, j] - h[j] <= M * (1 - x[i, j])
        prob += (1 - attrs[i]) * v[i] + delta * D[i, j] - v[j] <= M * (1 - x[i, j])

    for i in range(N):
        if i == 0:
            prob += h[i] == 0
            prob += v[i] == 0
        elif i == N - 1:
            prob += h[i] <= theta
            prob += v[i] <= theta
        else:
            if attrs[i] == 1:
                prob += h[i] <= alpha2
                prob += v[i] <= alpha1
            else:
                prob += h[i] <= beta2
                prob += v[i] <= beta1

    # 目标
    obj = pulp.lpSum([D[i, j] * x[i, j] for (i, j) in edge_list]) + M * pulp.lpSum(x.values())
    prob += obj

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    # 提取路径
    path = [0]
    current = 0
    while current != N - 1:
        for j in range(N):
            if valid_mask[current, j] and pulp.value(x.get((current, j), 0)) > 0.5:
                path.append(j)
                current = j
                break

    obj_val = pulp.value(prob.objective)
    print(f"目标值: {obj_val:.2f}, 路径长度: {len(path)} 个节点")
    return path, obj_val


# ============================================================
# 6. 改进 Dijkstra（带约束，免求解器）
# ============================================================

def solve_with_dijkstra(D, attrs, valid_mask, alpha_params, beta_params, delta, theta):
    """
    带约束的改进 Dijkstra —— 不需要任何求解器。
    核心：在松弛步骤中检查误差约束，剪掉不满足约束的路径。

    适用：单一起终点的最短路径，约束可用增量方式检查。

    来源：yzq131/MathModel-Pretrain + zhenhua-chen1
    """
    N = len(D)
    alpha1, alpha2 = alpha_params
    beta1, beta2 = beta_params

    # 初始化
    dist = [float('inf')] * N
    dist[0] = 0
    h_err = [float('inf')] * N
    h_err[0] = 0
    v_err = [float('inf')] * N
    v_err[0] = 0
    pre = [-1] * N
    visited = [False] * N

    for _ in range(N):
        # 找未访问中距离最小的
        u = -1
        min_d = float('inf')
        for i in range(N):
            if not visited[i] and dist[i] < min_d:
                min_d = dist[i]
                u = i
        if u == -1:
            break
        visited[u] = True

        for v in range(N):
            if not valid_mask[u, v] or visited[v]:
                continue
            d = D[u, v]
            nh = h_err[u] + d * delta
            nv = v_err[u] + d * delta

            # 检查约束
            if attrs[v] == 0:  # 类型 A 点
                if nh >= beta2 or nv >= beta1:
                    continue
                new_h = 0  # 校正清零
                new_v = nv
            elif attrs[v] == 1:  # 类型 B 点
                if nh >= alpha2 or nv >= alpha1:
                    continue
                new_h = nh
                new_v = 0
            elif attrs[v] == 3:  # 终点
                if nh >= theta or nv >= theta:
                    continue
                new_h = nh
                new_v = nv
            else:
                continue

            new_dist = dist[u] + d
            if new_dist < dist[v]:
                dist[v] = new_dist
                h_err[v] = new_h
                v_err[v] = new_v
                pre[v] = u

    # 回溯路径
    if pre[N - 1] == -1:
        print("未找到可行路径")
        return [], float('inf')

    path = []
    cur = N - 1
    while cur != -1:
        path.append(cur)
        cur = pre[cur]
    path.reverse()

    print(f"总距离: {dist[N - 1]:.2f}, 路径长度: {len(path)} 个节点")
    return path, dist[N - 1]


# ============================================================
# 7. 3D 可视化
# ============================================================

def plot_path_3d(coords, attrs, path, title="最优路径"):
    """绘制空间点和路径"""
    N = len(coords)
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    for i in range(N):
        if i == 0:
            ax.scatter(*coords[i], c='red', s=50, marker='^', label='起点')
        elif i == N - 1:
            ax.scatter(*coords[i], c='green', s=50, marker='s', label='终点')
        elif attrs[i] == 0:
            ax.scatter(*coords[i], c='blue', s=5, marker='.')
        elif attrs[i] == 1:
            ax.scatter(*coords[i], c='orange', s=5, marker='.')

    for k in range(len(path) - 1):
        i, j = path[k], path[k + 1]
        ax.plot([coords[i, 0], coords[j, 0]],
                [coords[i, 1], coords[j, 1]],
                [coords[i, 2], coords[j, 2]], 'k-', linewidth=1.5)

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.show()
    return fig


# ============================================================
# 8. 一键求解
# ============================================================

def auto_solve(filepath, method='auto',
               constraints=None, alpha_params=(25, 15),
               beta_params=(20, 25), delta=0.001, theta=30,
               **kwargs):
    """
    一键求解优化问题。

    参数:
      filepath:       数据文件路径
      method:         'gurobi' / 'pulp' / 'dijkstra' / 'auto'
                       auto 优先 Gurobi，不可用则 pulp
      constraints:    剪枝参数 dict，见 prune_edges()
      alpha_params:   (alpha1, alpha2)
      beta_params:    (beta1, beta2)
      delta:          误差系数
      theta:          终点容忍度
      **kwargs:       传给 load_points() 的列索引参数

    返回:
      path, obj_val, coords, attrs
    """
    # 1. 加载
    coords, attrs = load_points(filepath, **kwargs)
    N = len(coords)
    print(f"加载 {N} 个数据点")

    # 2. 距离矩阵
    D = build_distance_matrix(coords)

    # 3. 剪枝
    if constraints is None:
        constraints = {
            'max_dist_A': min(alpha_params) if alpha_params else 25,
            'max_dist_B': min(beta_params) if beta_params else 20,
            'max_to_end': theta,
        }
    valid_mask, edge_list = prune_edges(D, attrs, constraints, delta)

    # 4. 求解
    if method == 'auto':
        try:
            import gurobipy
            method = 'gurobi'
        except ImportError:
            method = 'pulp'

    if method == 'gurobi':
        path, obj = solve_with_gurobi(D, attrs, valid_mask, edge_list,
                                      alpha_params, beta_params, delta, theta)
    elif method == 'pulp':
        path, obj = solve_with_pulp(D, attrs, valid_mask, edge_list,
                                    alpha_params, beta_params, delta, theta)
    elif method == 'dijkstra':
        path, obj = solve_with_dijkstra(D, attrs, valid_mask,
                                        alpha_params, beta_params, delta, theta)
    else:
        raise ValueError(f"未知方法: {method}")

    # 5. 可视化
    if path:
        plot_path_3d(coords, attrs, path)

    return path, obj, coords, attrs


# ============================================================
# 示例
# ============================================================
if __name__ == "__main__":
    print("优化模板已就绪。使用 auto_solve() 一键求解。")
    print()
    print("三档求解器：")
    print("  Gurobi  → 商业求解器，N≤2000 可在分钟内得全局最优")
    print("  pulp    → 免费 CBC，N≤200 适用，大问题慢")
    print("  Dijkstra → 无需求解器，N 任意但仅限简单约束")
    print()
    print("用法示例:")
    print("  path, obj, coords, attrs = auto_solve('附件.xlsx',")
    print("      alpha_params=(25, 15), beta_params=(20, 25),")
    print("      delta=0.001, theta=30)")
