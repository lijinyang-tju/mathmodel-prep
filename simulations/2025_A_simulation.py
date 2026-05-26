"""
2025 年河北省研究生数学建模竞赛 A 题模拟
基于图论的复杂网络分析与可视化建模

数据: 5000 用户社交网络 + 100 研究者合作网络
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from scipy import stats, sparse
from sklearn import metrics, cluster
from sklearn.preprocessing import MinMaxScaler
import warnings, json, os
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

OUT = "output"
os.makedirs(OUT, exist_ok=True)

# ============================================================
# Step 1: 生成仿真数据
# ============================================================
print("=" * 60)
print("Step 1: 生成仿真数据")
print("=" * 60)

np.random.seed(42)

# 1a. 社交网络: Barabasi-Albert (无标度) + 随机化部分连边 (小世界)
N_USERS = 5000
m0 = 5      # 初始节点
m = 3       # 每步新增边数
p_rewire = 0.05  # 重连概率引入小世界特征

G_social = nx.barabasi_albert_graph(N_USERS, m, seed=42).to_directed()

# 添加反向边使有向
for u, v in list(G_social.edges()):
    if np.random.random() < 0.3:
        G_social.add_edge(v, u)

# 生成互动类型和时间
np.random.seed(42)
edges_data = []
months = np.arange(1, 13)
node_list = list(G_social.nodes())

for (u, v) in G_social.edges():
    n_interactions = np.random.randint(1, 20)
    for _ in range(n_interactions):
        month = np.random.choice(months)
        edges_data.append([
            u, v,
            np.random.randint(0, 10),    # 点赞
            np.random.randint(0, 5),     # 评论
            np.random.randint(0, 3),     # 转发
            f"2025-{month:02d}-{np.random.randint(1,29):02d}",
        ])

df_social = pd.DataFrame(edges_data, columns=['user_from','user_to','likes','comments','shares','date'])
df_social.to_csv(f"{OUT}/attachment1_social_5000.csv", index=False)
print(f"附件1: {len(df_social)} 条互动记录, {N_USERS} 用户, {G_social.number_of_edges()} 条边")

# 1b. 研究者合作网络
N_RESEARCHERS = 100
G_research = nx.barabasi_albert_graph(N_RESEARCHERS, 2, seed=123)

research_edges = []
for (u, v) in G_research.edges():
    research_edges.append([u, v, np.random.randint(1, 10)])

df_research = pd.DataFrame(research_edges, columns=['researcher_from','researcher_to','joint_papers'])
df_research.to_csv(f"{OUT}/attachment2_research_100.csv", index=False)
print(f"附件2: {len(df_research)} 条合作记录, {N_RESEARCHERS} 研究者")

# ============================================================
# Step 2: 问题 1.1 网络拓扑特性分析
# ============================================================
print("\n" + "=" * 60)
print("Step 2: 问题 1.1 网络拓扑特性分析")
print("=" * 60)

G = nx.DiGraph()
for _, row in df_social.iterrows():
    u, v = int(row['user_from']), int(row['user_to'])
    w = row['likes'] + row['comments'] * 2 + row['shares'] * 3
    if G.has_edge(u, v):
        G[u][v]['weight'] += w
    else:
        G.add_edge(u, v, weight=w)

G_u = G.to_undirected()

# 指标计算
n_nodes = G.number_of_nodes()
n_edges = G.number_of_edges()
density = nx.density(G)
avg_clustering = nx.average_clustering(G_u)

# 平均路径长度（采样法加速）
largest_cc = max(nx.weakly_connected_components(G), key=len)
G_lcc = G.subgraph(largest_cc)
sample_nodes = np.random.choice(list(G_lcc.nodes()), min(500, len(G_lcc)), replace=False)
lengths = []
for s in sample_nodes[:50]:
    try:
        l = nx.single_source_shortest_path_length(G_lcc, s)
        lengths.extend(l.values())
    except:
        pass
avg_path = np.mean(lengths) if lengths else 0

# 度分布
in_degrees = [d for _, d in G.in_degree()]
out_degrees = [d for _, d in G.out_degree()]
total_degrees = [d for _, d in G.degree()]

# 小世界检验
n_rand = 3
C_rand_list, L_rand_list = [], []
G_u_simple = nx.Graph(G_u)
for _ in range(n_rand):
    G_rand = nx.gnm_random_graph(n_nodes, G_u_simple.number_of_edges(), seed=np.random.randint(9999))
    C_rand_list.append(nx.average_clustering(G_rand))
    largest = max(nx.connected_components(G_rand), key=len)
    G_rand_lcc = G_rand.subgraph(largest)
    L_rand_list.append(nx.average_shortest_path_length(G_rand_lcc))

C_rand, L_rand = np.mean(C_rand_list), np.mean(L_rand_list)
sigma = (avg_clustering / C_rand) / (avg_path / L_rand)

# 无标度检验: 幂律拟合
degree_counts = np.bincount(total_degrees)
degree_vals = np.nonzero(degree_counts)[0]
degree_freq = degree_counts[degree_vals].astype(float)

# 截断到有足够样本的范围
mask = (degree_vals >= 3) & (degree_vals <= np.percentile(total_degrees, 95))
log_x, log_y = np.log(degree_vals[mask]), np.log(degree_freq[mask] / degree_freq[mask].sum())
slope, intercept, r, p, _ = stats.linregress(log_x, log_y)

results_1_1 = {
    '节点数': n_nodes, '边数': n_edges, '密度': f"{density:.6f}",
    '平均聚类系数': f"{avg_clustering:.4f}",
    '平均路径长度': f"{avg_path:.2f}",
    'C_actual/C_random': f"{avg_clustering/C_rand:.2f}",
    'L_actual/L_random': f"{avg_path/L_rand:.2f}",
    '小世界系数σ': f"{sigma:.2f}",
    '幂律指数γ': f"{-slope:.2f}",
    'R²': f"{r**2:.3f}",
    '是否小世界': '是 (σ>1)' if sigma > 1 else '否',
    '是否无标度': '是 (幂律分布)' if abs(r) > 0.7 else '否',
}
print(json.dumps(results_1_1, indent=2, ensure_ascii=True))

# 图: 度分布 + 小世界检验
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(total_degrees, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0].set_xlabel('度'); axes[0].set_ylabel('频数'); axes[0].set_title('度分布')

axes[1].loglog(degree_vals[mask], degree_freq[mask], 'o', markersize=3, alpha=0.5, color='steelblue')
axes[1].loglog(degree_vals[mask], np.exp(intercept) * degree_vals[mask]**slope, 'r-', linewidth=2)
axes[1].set_xlabel('k'); axes[1].set_ylabel('P(k)'); axes[1].set_title(f'幂律拟合 γ={-slope:.2f} R²={r**2:.3f}')

# 小世界: C/L vs random
x_vals = [0, 1]; axes[2].bar([0], [avg_clustering/C_rand], color='steelblue', label='C/C_rand')
axes[2].bar([1], [avg_path/L_rand], color='coral', label='L/L_rand')
axes[2].axhline(y=1, color='gray', linestyle='--')
axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(['C/C_rand', 'L/L_rand'])
axes[2].set_ylabel('比值'); axes[2].set_title(f'小世界检验 σ={sigma:.2f}')
axes[2].legend()

plt.tight_layout(); plt.savefig(f"{OUT}/fig_1_1_topology.png", dpi=150); plt.close()
print("→ fig_1_1_topology.png")

# ============================================================
# Step 3: 问题 1.2 用户影响力评估
# ============================================================
print("\n" + "=" * 60)
print("Step 3: 问题 1.2 用户影响力评估")
print("=" * 60)

# 4 种中心性
degree_cent = nx.degree_centrality(G)
between_cent = nx.betweenness_centrality(G_u, k=min(100, len(G_u)))  # 采样加速
try:
    eigen_cent = nx.eigenvector_centrality(G_u, max_iter=500, tol=1e-4)  # 幂迭代，不用numpy
except:
    eigen_cent = nx.katz_centrality(G_u, max_iter=500, tol=1e-4)  # 回退
pagerank = nx.pagerank(G, alpha=0.85, max_iter=100)

df_influence = pd.DataFrame({
    'user_id': list(G.nodes()),
    '度中心性': [degree_cent[n] for n in G.nodes()],
    '介数中心性': [between_cent.get(n, 0) for n in G.nodes()],
    '特征向量中心性': [eigen_cent.get(n, 0) for n in G.nodes()],
    'PageRank': [pagerank[n] for n in G.nodes()],
})

# 综合评分 (熵权法)
X = df_influence[['度中心性','介数中心性','特征向量中心性','PageRank']].values
X_norm = MinMaxScaler().fit_transform(X)
P = X_norm / (X_norm.sum(axis=0) + 1e-10)
e = -np.sum(P * np.log(P + 1e-10), axis=0) / np.log(len(X))
w = (1 - e) / np.sum(1 - e)
df_influence['综合得分'] = X_norm @ w

df_influence = df_influence.sort_values('综合得分', ascending=False).reset_index(drop=True)
top5pct = df_influence.head(max(1, int(len(df_influence) * 0.05)))
df_influence.to_csv(f"{OUT}/influence_scores.csv", index=False)

print(f"影响力权重: 度={w[0]:.3f}, 介数={w[1]:.3f}, 特征向量={w[2]:.3f}, PageRank={w[3]:.3f}")
print(f"Top 5% 用户 ({len(top5pct)} 人): 得分范围 [{top5pct['综合得分'].min():.4f}, {top5pct['综合得分'].max():.4f}]")

# 互动类型贡献权重
interaction_data = df_social.groupby(['user_from', 'user_to']).agg({
    'likes': 'sum', 'comments': 'sum', 'shares': 'sum'
}).reset_index()
corr_matrix = interaction_data[['likes','comments','shares']].corrwith(
    pd.Series([degree_cent.get(u, 0) for u in interaction_data['user_from']])
)
print(f"互动类型与度中心性相关: {corr_matrix.to_dict()}")

# 可视化: top 30 影响力 + 中心性散点
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
top30 = df_influence.head(30)
axes[0].bar(range(30), top30['综合得分'], color='steelblue')
axes[0].set_xlabel('排名'); axes[0].set_ylabel('综合得分'); axes[0].set_title('Top 30 影响力用户')
scatter = axes[1].scatter(df_influence['度中心性'], df_influence['PageRank'],
                          c=df_influence['综合得分'], cmap='YlOrRd', s=5, alpha=0.6)
axes[1].set_xlabel('度中心性'); axes[1].set_ylabel('PageRank'); axes[1].set_title('中心性关系')
plt.colorbar(scatter, ax=axes[1], label='综合得分')
plt.tight_layout(); plt.savefig(f"{OUT}/fig_1_2_influence.png", dpi=150); plt.close()
print("→ fig_1_2_influence.png")

# ============================================================
# Step 4: 问题 1.3 社区检测 + 演化预测
# ============================================================
print("\n" + "=" * 60)
print("Step 4: 问题 1.3 社区检测与演化预测")
print("=" * 60)

# 社区检测 (3 种方法)
results_community = {}

# Louvain
try:
    import community as community_louvain
    partition = community_louvain.best_partition(G_u)
    louvain_labels = [partition[n] for n in G_u.nodes()]
    n_louvain = len(set(partition.values()))
    mod_louvain = community_louvain.modularity(partition, G_u)
    HAVE_LOUVAIN = True
    results_community['Louvain'] = {'n_communities': n_louvain, 'modularity': mod_louvain}
    print(f"Louvain: {n_louvain} 社区, 模块度={mod_louvain:.4f}")
except ImportError:
    louvain_labels = [0] * G_u.number_of_nodes()
    n_louvain = 8
    HAVE_LOUVAIN = False
    print("Louvain not installed, using n_louvain=8 as fallback")

# 标签传播
try:
    from networkx.algorithms.community import label_propagation_communities
    lp_communities = list(label_propagation_communities(G_u))
    lp_labels = np.zeros(G_u.number_of_nodes(), dtype=int)
    for i, comm in enumerate(lp_communities):
        for node in comm:
            lp_labels[node] = i
    n_lp = len(lp_communities)
    mod_lp = nx.algorithms.community.modularity(G_u, lp_communities)
    results_community['标签传播'] = {'n_communities': n_lp, 'modularity': mod_lp}
    print(f"标签传播: {n_lp} 社区, 模块度={mod_lp:.4f}")
except:
    lp_labels = np.zeros(G_u.number_of_nodes(), dtype=int)
    results_community['标签传播'] = {'error': 'failed'}

# 谱聚类 (仅在500节点子图上运行，全图5000节点稠密矩阵太大)
try:
    sample_nodes_spec = list(np.random.choice(list(G_u.nodes()), min(500, len(G_u)), replace=False))
    G_sub = G_u.subgraph(sample_nodes_spec)
    n_clusters = min(n_louvain, len(G_sub) - 1)
    adj = nx.adjacency_matrix(G_sub).toarray()
    spec_labels_sub = cluster.SpectralClustering(n_clusters=n_clusters, affinity='precomputed',
                                                  random_state=42).fit_predict(adj)
    mod_spec = nx.algorithms.community.modularity(G_sub,
                [set(np.array(sample_nodes_spec)[np.where(spec_labels_sub == i)[0]]) for i in range(n_clusters)])
    results_community['谱聚类'] = {'n_communities': n_clusters, 'modularity': mod_spec,
                                    'note': f'基于{len(sample_nodes_spec)}节点子图'}
    print(f"谱聚类: {n_clusters} 社区, 模块度={mod_spec:.4f} (子图)")
except Exception as e:
    results_community['谱聚类'] = {'error': str(e)}
    print(f"谱聚类失败: {e}")


# 时空演化: 按月分析
monthly_stats = []
for month in range(1, 13):
    df_month = df_social[df_social['date'].str.contains(f'-{month:02d}-')]
    G_m = nx.DiGraph()
    for _, row in df_month.iterrows():
        u, v = int(row['user_from']), int(row['user_to'])
        w = row['likes'] + row['comments'] * 2 + row['shares'] * 3
        G_m.add_edge(u, v, weight=w)
    G_m_u = G_m.to_undirected()
    if G_m.number_of_nodes() > 10:
        cc = max(nx.connected_components(G_m_u), key=len)
        G_m_lcc = G_m_u.subgraph(cc)
        try:
            if HAVE_LOUVAIN:
                part = community_louvain.best_partition(G_m_lcc)
                monthly_stats.append({
                    'month': month, 'n_nodes': G_m.number_of_nodes(),
                    'n_edges': G_m.number_of_edges(),
                    'density': nx.density(G_m),
                    'avg_clustering': nx.average_clustering(G_m_u),
                    'n_communities': len(set(part.values())),
                    'modularity': community_louvain.modularity(part, G_m_lcc),
                })
            else:
                monthly_stats.append({'month': month, 'n_nodes': G_m.number_of_nodes(),
                                      'n_edges': G_m.number_of_edges(),
                                      'density': nx.density(G_m),
                                      'avg_clustering': nx.average_clustering(G_m_u)})
        except:
            monthly_stats.append({'month': month, 'n_nodes': G_m.number_of_nodes(),
                                  'n_edges': G_m.number_of_edges(), 'density': nx.density(G_m)})

df_monthly = pd.DataFrame(monthly_stats)
df_monthly.to_csv(f"{OUT}/monthly_evolution.csv", index=False)

# 预测未来2月
pred_target = 'density'
x_months = df_monthly['month'].values.reshape(-1, 1)
y_vals = df_monthly[pred_target].values

from sklearn.linear_model import LinearRegression
model_pred = LinearRegression().fit(x_months, y_vals)
future_months = np.array([13, 14]).reshape(-1, 1)
density_pred = model_pred.predict(future_months)
print(f"未来2月 {pred_target} 预测: month13={density_pred[0]:.6f}, month14={density_pred[1]:.6f}")

# 图: 社区对比 + 月度演化
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 社区检测对比
methods = list(results_community.keys())
mods = [results_community[m].get('modularity', 0) for m in methods]
counts = [results_community[m].get('n_communities', 0) for m in methods]
x = np.arange(len(methods))
axes[0, 0].bar(x - 0.2, mods, 0.35, color='steelblue', label='模块度')
axes[0, 1].bar(x - 0.2, counts, 0.35, color='coral', label='社区数')
axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(methods)
axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(methods)
axes[0, 0].set_title('社区检测模块度对比'); axes[0, 1].set_title('社区数量对比')

# 月度演化
axes[1, 0].plot(df_monthly['month'], df_monthly['density'], 'o-', color='steelblue')
axes[1, 0].plot([13, 14], density_pred, 's--', color='coral', label='预测')
axes[1, 0].set_xlabel('月份'); axes[1, 0].set_ylabel('网络密度')
axes[1, 0].set_title('密度月度演化'); axes[1, 0].legend()
axes[1, 0].axvline(x=12, color='gray', linestyle=':', alpha=0.5)

axes[1, 1].plot(df_monthly['month'], df_monthly['avg_clustering'], 'o-', color='coral')
axes[1, 1].set_xlabel('月份'); axes[1, 1].set_ylabel('平均聚类系数')
axes[1, 1].set_title('聚类系数月度演化')

plt.tight_layout(); plt.savefig(f"{OUT}/fig_1_3_community.png", dpi=150); plt.close()
print("→ fig_1_3_community.png")

# ============================================================
# Step 5: 问题 2.1 + 2.2 图布局算法
# ============================================================
print("\n" + "=" * 60)
print("Step 5: 问题 2.1 + 2.2 图布局算法")
print("=" * 60)

# 在研究者网络上演示（100 节点，可视化效果好）
G_r = nx.Graph()
for _, row in df_research.iterrows():
    u, v = int(row['researcher_from']), int(row['researcher_to'])
    G_r.add_edge(u, v, weight=row['joint_papers'])

# 5.1a 圆形布局（手写，不用 networkx）
def circular_layout_manual(G):
    n, r = len(G), 1.0
    pos = {}
    for i, node in enumerate(sorted(G.nodes())):
        theta = 2 * np.pi * i / n
        pos[node] = np.array([r * np.cos(theta), r * np.sin(theta)])
    return pos

# 5.1b 分层布局（BFS 分层）
def layered_layout_manual(G, start_node=0):
    pos = {}
    visited = {}
    queue = [(start_node, 0)]
    visited[start_node] = 0
    while queue:
        node, layer = queue.pop(0)
        for nb in G.neighbors(node):
            if nb not in visited:
                visited[nb] = layer + 1
                queue.append((nb, layer + 1))
    for n in G.nodes():
        if n not in visited:
            visited[n] = -1
    layers = {}
    for node, layer in visited.items():
        layers.setdefault(layer, []).append(node)
    for layer, nodes in layers.items():
        n_nodes = len(nodes)
        for i, node in enumerate(sorted(nodes)):
            theta = 2 * np.pi * i / max(n_nodes, 1)
            pos[node] = np.array([layer * 2, theta * 3])
    return pos

# 5.1c 力导向布局 (networkx)
pos_spring = nx.spring_layout(G_r, seed=42, iterations=100)

# 5.2 混合布局（圆形+分层，50/50 权重）
# 取子图演示
def hybrid_layout(G, pos1, pos2, alpha=0.5):
    return {n: alpha * pos1[n] + (1 - alpha) * pos2[n] for n in G.nodes()
            if n in pos1 and n in pos2}

pos_circular = circular_layout_manual(G_r)
pos_layered = layered_layout_manual(G_r)
pos_hybrid = {n: 0.5 * pos_circular.get(n, np.zeros(2)) + 0.5 * pos_layered.get(n, np.zeros(2))
              for n in G_r.nodes()}

# 美观性评估
def aesthetic_metrics(G, pos):
    n = len(pos)
    edge_crossings = 0
    edges = list(G.edges())
    for i in range(len(edges)):
        (a1, a2) = edges[i]
        if a1 not in pos or a2 not in pos: continue
        for j in range(i + 1, min(i+500, len(edges))):
            (b1, b2) = edges[j]
            if b1 not in pos or b2 not in pos: continue
            if a1 in (b1, b2) or a2 in (b1, b2): continue
            # 线段相交检测
            def ccw(A, B, C):
                return (C[1]-A[1])*(B[0]-A[0]) > (B[1]-A[1])*(C[0]-A[0])
            A, B = pos[a1], pos[a2]
            C, D = pos[b1], pos[b2]
            try:
                if ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D):
                    edge_crossings += 1
            except:
                pass

    distances = np.array([np.linalg.norm(pos[u] - pos[v]) for u, v in G.edges() if u in pos and v in pos])
    positions_array = np.array([p for p in pos.values()])
    centroid = positions_array.mean(axis=0)
    centroid_distances = np.linalg.norm(positions_array - centroid, axis=1)
    return {
        '边交叉数（估计）': edge_crossings,
        '边长标准差': f"{distances.std():.4f}",
        '边长均值': f"{distances.mean():.4f}",
        '节点分布均匀性(CV)': f"{centroid_distances.std()/centroid_distances.mean():.4f}",
    }

metrics = {}
for name, pos in [('圆形布局', pos_circular), ('分层布局', pos_layered),
                   ('力导向', pos_spring), ('混合布局', pos_hybrid)]:
    metrics[name] = aesthetic_metrics(G_r, pos)
    print(f"{name}: {metrics[name]}")

# 可视化 4 种布局
fig, axes = plt.subplots(2, 2, figsize=(14, 14))
layouts = [('圆形布局', pos_circular), ('分层布局', pos_layered),
           ('力导向布局', pos_spring), ('混合布局', pos_hybrid)]
for ax, (name, pos) in zip(axes.flat, layouts):
    valid_pos = {n: pos[n] for n in G_r.nodes() if n in pos}
    nx.draw(G_r, pos=valid_pos, ax=ax, node_size=30, node_color='steelblue',
            edge_color='gray', width=0.3, alpha=0.7, with_labels=False)
    ax.set_title(name)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_2_layouts.png", dpi=150); plt.close()
print("→ fig_2_layouts.png")

# 美观性柱状图
fig, ax = plt.subplots(figsize=(8, 5))
edge_x_labels = list(metrics.keys())
edge_x_vals = [metrics[m]['边交叉数（估计）'] for m in edge_x_labels]
ax.bar(edge_x_labels, edge_x_vals, color=['steelblue','coral','gold','darkgreen'])
ax.set_ylabel('边交叉数（估计）'); ax.set_title('四种布局美观性对比')
ax.tick_params(axis='x', rotation=15)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_2_aesthetics.png", dpi=150); plt.close()
print("→ fig_2_aesthetics.png")

# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 60)
print("全部步骤完成！")
print(f"输出目录: {OUT}/")
print("=" * 60)
