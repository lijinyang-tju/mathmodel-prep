"""
数学建模常用模型代码 snippets
覆盖：数据处理、优化、图论、时序、聚类、分类、降维、微分方程、可视化、灵敏度分析
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, optimize, integrate, interpolate
from sklearn import preprocessing, decomposition, cluster, metrics
import warnings
warnings.filterwarnings('ignore')

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

sns.set_style("whitegrid")

# ============================================================
# 1. 数据预处理
# ============================================================

def load_and_inspect(filepath, **kwargs):
    """加载数据并打印基本信息"""
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath, **kwargs)
    elif filepath.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(filepath, **kwargs)
    else:
        raise ValueError("不支持的文件格式")
    print(f"形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"缺失值:\n{df.isnull().sum()}")
    print(f"数据类型:\n{df.dtypes}")
    print(f"描述统计:\n{df.describe()}")
    return df


def handle_missing(df, strategy='drop', fill_value=None):
    """缺失值处理：drop(删行)/mean(均值)/median(中位数)/mode(众数)/value(指定值)"""
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if strategy == 'drop':
            df = df.dropna(subset=[col])
        elif strategy == 'mean' and df[col].dtype in ('float64', 'int64'):
            df[col] = df[col].fillna(df[col].mean())
        elif strategy == 'median' and df[col].dtype in ('float64', 'int64'):
            df[col] = df[col].fillna(df[col].median())
        elif strategy == 'mode':
            df[col] = df[col].fillna(df[col].mode()[0])
        elif strategy == 'value' and fill_value is not None:
            df[col] = df[col].fillna(fill_value)
    return df


def detect_outliers_iqr(df, col, k=1.5):
    """IQR 法检测异常值，返回异常值索引和掩码"""
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - k * IQR, Q3 + k * IQR
    mask = (df[col] >= lower) & (df[col] <= upper)
    outlier_idx = df[~mask].index.tolist()
    print(f"列 '{col}': 下界={lower:.3f}, 上界={upper:.3f}, 异常值={len(outlier_idx)}个")
    return outlier_idx, mask


def normalize_data(df, method='minmax', cols=None):
    """归一化：minmax / zscore / robust"""
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df.copy()
    if method == 'minmax':
        scaler = preprocessing.MinMaxScaler()
    elif method == 'zscore':
        scaler = preprocessing.StandardScaler()
    elif method == 'robust':
        scaler = preprocessing.RobustScaler()
    else:
        raise ValueError(f"未知方法: {method}")
    df[cols] = scaler.fit_transform(df[cols])
    return df, scaler


def encode_categorical(df, cols=None):
    """分类变量编码：LabelEncoder 或 OneHot"""
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    for col in cols:
        if df[col].nunique() <= 10:
            # 低基数用 OneHot
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        else:
            # 高基数用 Label
            df[col] = preprocessing.LabelEncoder().fit_transform(df[col])
    return df


# ============================================================
# 2. 优化模型
# ============================================================

def solve_linear_programming(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None):
    """
    线性规划: min c·x  s.t. A_ub·x <= b_ub, A_eq·x == b_eq, x in bounds
    返回 (最优解, 最优值, 状态)
    """
    result = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    return result.x, result.fun, result.success


def solve_integer_programming(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None):
    """
    整数规划（借助 pulp）
    variables: 0=连续, 1=整数, 2=二进制
    """
    import pulp
    n = len(c)
    prob = pulp.LpProblem("IP", pulp.LpMinimize)
    if bounds is None:
        bounds = [(0, None)] * n
    x = [pulp.LpVariable(f"x{i}", lowBound=bounds[i][0], upBound=bounds[i][1],
                         cat='Integer') for i in range(n)]
    prob += pulp.lpSum([c[i] * x[i] for i in range(n)])
    if A_ub is not None:
        for i in range(len(A_ub)):
            prob += pulp.lpSum([A_ub[i][j] * x[j] for j in range(n)]) <= b_ub[i]
    if A_eq is not None:
        for i in range(len(A_eq)):
            prob += pulp.lpSum([A_eq[i][j] * x[j] for j in range(n)]) == b_eq[i]
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    return [pulp.value(x[i]) for i in range(n)], pulp.value(prob.objective), prob.status


def nsga2_multi_objective(fitness_fn, n_vars, n_obj, bounds, pop_size=100, n_gen=200):
    """
    多目标优化（简化版 NSGA-II 非支配排序 + 拥挤度）
    返回 Pareto 前沿
    """
    # 初始化种群
    pop = np.random.uniform(
        low=[b[0] for b in bounds],
        high=[b[1] for b in bounds],
        size=(pop_size, n_vars)
    )

    def dominates(a, b):
        """a 支配 b？"""
        return all(a[i] <= b[i] for i in range(n_obj)) and any(a[i] < b[i] for i in range(n_obj))

    for gen in range(n_gen):
        # 评估
        fitness = np.array([fitness_fn(ind) for ind in pop])

        # 非支配排序（简化）
        fronts = []
        dominated_by = {i: 0 for i in range(pop_size)}
        for i in range(pop_size):
            for j in range(pop_size):
                if i != j and dominates(fitness[j], fitness[i]):
                    dominated_by[i] += 1
        front_0 = [i for i, d in dominated_by.items() if d == 0]
        fronts.append(front_0)

        # 选择（锦标赛）
        new_pop = []
        for _ in range(pop_size):
            a, b = np.random.choice(pop_size, 2, replace=False)
            winner = a if dominates(fitness[a], fitness[b]) else b
            new_pop.append(pop[winner])
        # 交叉
        new_pop = np.array(new_pop)
        for i in range(0, pop_size - 1, 2):
            if np.random.random() < 0.9:
                alpha = np.random.random(n_vars)
                child1 = alpha * new_pop[i] + (1 - alpha) * new_pop[i + 1]
                child2 = (1 - alpha) * new_pop[i] + alpha * new_pop[i + 1]
                new_pop[i], new_pop[i + 1] = child1, child2
        # 变异
        for i in range(pop_size):
            if np.random.random() < 0.1:
                j = np.random.randint(n_vars)
                new_pop[i, j] += np.random.normal(0, (bounds[j][1] - bounds[j][0]) * 0.1)
                new_pop[i, j] = np.clip(new_pop[i, j], bounds[j][0], bounds[j][1])
        pop = new_pop

    fitness = np.array([fitness_fn(ind) for ind in pop])
    # 返回 Pareto 前沿
    pareto = []
    for i in range(pop_size):
        dominated = False
        for j in range(pop_size):
            if i != j and dominates(fitness[j], fitness[i]):
                dominated = True
                break
        if not dominated:
            pareto.append((pop[i], fitness[i]))
    return pareto


# ============================================================
# 3. 图论与网络分析
# ============================================================

def graph_centrality_analysis(G):
    """计算图的各项中心性指标，返回 DataFrame"""
    import networkx as nx
    result = pd.DataFrame()
    result['节点'] = list(G.nodes())
    result['度中心性'] = [nx.degree_centrality(G)[n] for n in G.nodes()]
    try:
        result['介数中心性'] = [nx.betweenness_centrality(G, k=min(100, len(G)))[n] for n in G.nodes()]
    except:
        result['介数中心性'] = np.nan
    try:
        result['紧密中心性'] = [nx.closeness_centrality(G)[n] for n in G.nodes()]
    except:
        result['紧密中心性'] = np.nan
    try:
        # PageRank 需要强连通或有向图
        pr = nx.pagerank(G, alpha=0.85)
        result['PageRank'] = [pr[n] for n in G.nodes()]
    except:
        result['PageRank'] = np.nan
    result['特征向量中心性'] = [nx.eigenvector_centrality_numpy(G) if hasattr(nx, 'eigenvector_centrality_numpy')
                                else np.nan for n in G.nodes()]
    return result


def community_detection_compare(G):
    """对比多种社区检测算法"""
    import networkx as nx
    from networkx.algorithms import community
    results = {}

    # Louvain (需 python-louvain)
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G.to_undirected() if G.is_directed() else G)
        n_communities = len(set(partition.values()))
        modularity = community_louvain.modularity(partition, G.to_undirected() if G.is_directed() else G)
        results['Louvain'] = {'n_communities': n_communities, 'modularity': modularity}
    except ImportError:
        pass

    # 标签传播
    try:
        lp = list(community.label_propagation_communities(
            G.to_undirected() if G.is_directed() else G))
        results['标签传播'] = {'n_communities': len(lp),
                               'modularity': community.modularity(
                                   G.to_undirected() if G.is_directed() else G, lp)}
    except:
        pass

    # Girvan-Newman（小图适用）
    if len(G) <= 500:
        try:
            comp = community.girvan_newman(G.to_undirected() if G.is_directed() else G)
            gn_communities = list(next(comp))
            results['Girvan-Newman'] = {'n_communities': len(gn_communities), 'modularity': np.nan}
        except:
            pass

    return results


def small_world_test(G, n_rand=20):
    """检验小世界特性：比较实际网络与随机网络的 C 和 L"""
    import networkx as nx
    C_actual = nx.average_clustering(G.to_undirected() if G.is_directed() else G)
    if nx.is_connected(G.to_undirected() if G.is_directed() else G):
        L_actual = nx.average_shortest_path_length(G)
    else:
        largest_cc = max(nx.connected_components(G.to_undirected() if G.is_directed() else G), key=len)
        sub = G.subgraph(largest_cc)
        L_actual = nx.average_shortest_path_length(sub)

    C_rand_list, L_rand_list = [], []
    for _ in range(n_rand):
        G_rand = nx.gnm_random_graph(len(G), G.number_of_edges())
        C_rand_list.append(nx.average_clustering(G_rand))
        if nx.is_connected(G_rand):
            L_rand_list.append(nx.average_shortest_path_length(G_rand))
        else:
            largest = max(nx.connected_components(G_rand), key=len)
            L_rand_list.append(nx.average_shortest_path_length(G_rand.subgraph(largest)))

    C_rand = np.mean(C_rand_list)
    L_rand = np.mean(L_rand_list)

    sigma = (C_actual / C_rand) / (L_actual / L_rand)
    print(f"C_actual/C_rand = {C_actual:.4f}/{C_rand:.4f} = {C_actual/C_rand:.2f}")
    print(f"L_actual/L_rand = {L_actual:.4f}/{L_rand:.4f} = {L_actual/L_rand:.2f}")
    print(f"小世界系数 σ = {sigma:.2f} {'(>1 → 小世界)' if sigma > 1 else ''}")
    return sigma


# ============================================================
# 4. 时间序列分析
# ============================================================

def arima_forecast(series, order=(1, 1, 1), forecast_steps=10, plot=True):
    """ARIMA 建模与预测"""
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller

    # ADF 平稳性检验
    adf_result = adfuller(series.dropna())
    print(f"ADF 统计量: {adf_result[0]:.4f}, p值: {adf_result[1]:.4f}")

    model = ARIMA(series, order=order)
    fitted = model.fit()
    print(fitted.summary())

    forecast = fitted.forecast(steps=forecast_steps)

    if plot:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(series.index, series.values, label='实际值', color='steelblue')
        future_idx = range(len(series), len(series) + forecast_steps)
        ax.plot(future_idx, forecast, label='预测值', color='coral', linestyle='--')
        conf = fitted.get_forecast(forecast_steps).conf_int()
        ax.fill_between(future_idx, conf[:, 0], conf[:, 1], alpha=0.2, color='coral')
        ax.legend()
        ax.set_title('ARIMA 预测')
        plt.tight_layout()
        plt.show()

    return fitted, forecast


def lstm_time_series(X, y, lookback=10, epochs=100, forecast_steps=10, plot=True):
    """
    LSTM 时间序列预测
    X: (n_samples,) 或 (n_samples, n_features) 一维或多维序列
    """
    import torch
    import torch.nn as nn

    X = np.array(X).reshape(-1, 1) if X.ndim == 1 else np.array(X)

    # 构建滑动窗口
    def create_sequences(data, lb):
        xs, ys = [], []
        for i in range(len(data) - lb):
            xs.append(data[i:i + lb])
            ys.append(data[i + lb])
        return np.array(xs), np.array(ys)

    X_seq, y_seq = create_sequences(X, lookback)

    # 归一化
    x_scaler = preprocessing.MinMaxScaler()
    y_scaler = preprocessing.MinMaxScaler()
    n_samples, lb, n_feat = X_seq.shape
    X_scaled = x_scaler.fit_transform(X_seq.reshape(-1, n_feat)).reshape(n_samples, lb, n_feat)
    y_scaled = y_scaler.fit_transform(y_seq.reshape(-1, 1))

    # 转 tensor
    X_t = torch.FloatTensor(X_scaled)
    y_t = torch.FloatTensor(y_scaled)

    # 模型
    class LSTMModel(nn.Module):
        def __init__(self, input_size, hidden_size=64, num_layers=2):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    model = LSTMModel(n_feat)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()

    # 迭代预测
    model.eval()
    last_seq = torch.FloatTensor(X_scaled[-1:])
    preds = []
    with torch.no_grad():
        for _ in range(forecast_steps):
            p = model(last_seq)
            preds.append(p.item())
            # 滑动窗口
            last_seq = torch.cat([last_seq[:, 1:, :],
                                  p.view(1, 1, -1).repeat(1, 1, n_feat)], dim=1)

    preds = y_scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()

    if plot:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(range(len(y_seq)), y_seq, label='实际值', color='steelblue')
        ax.plot(range(len(y_seq), len(y_seq) + forecast_steps), preds,
                label='预测值', color='coral', linestyle='--')
        ax.legend()
        ax.set_title('LSTM 预测')
        plt.tight_layout()
        plt.show()

    return model, preds


# ============================================================
# 5. 聚类分析
# ============================================================

def cluster_analysis(X, n_clusters_range=range(2, 9), plot=True):
    """综合聚类分析：KMeans、层次聚类、DBSCAN，含肘部法则和轮廓系数"""
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    from sklearn.metrics import silhouette_score, calinski_harabasz_score

    n_samples = len(X)
    results = {}

    # --- KMeans 选 K ---
    inertias = []
    sil_scores = []
    for k in n_clusters_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X, labels))

    best_k = list(n_clusters_range)[np.argmax(sil_scores)]
    print(f"最佳 K = {best_k} (轮廓系数 = {max(sil_scores):.4f})")

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(list(n_clusters_range), inertias, 'o-', color='steelblue')
        axes[0].set_xlabel('K'); axes[0].set_ylabel('Inertia'); axes[0].set_title('肘部法则')
        axes[1].plot(list(n_clusters_range), sil_scores, 'o-', color='coral')
        axes[1].set_xlabel('K'); axes[1].set_ylabel('轮廓系数'); axes[1].set_title('轮廓系数')
        plt.tight_layout(); plt.show()

    # --- 各方法聚类 ---
    # KMeans
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    results['KMeans'] = km.fit_predict(X)

    # 层次聚类
    agg = AgglomerativeClustering(n_clusters=best_k)
    results['层次聚类'] = agg.fit_predict(X)

    # DBSCAN
    if n_samples >= 10:
        # 自动选 eps：k-dist 图
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=min(5, n_samples - 1))
        nn.fit(X)
        dist, _ = nn.kneighbors(X)
        eps = np.percentile(dist[:, -1], 90)
        db = DBSCAN(eps=eps, min_samples=min(5, n_samples // 20))
        results['DBSCAN'] = db.fit_predict(X)
        print(f"DBSCAN: eps={eps:.3f}, 簇数={len(set(results['DBSCAN'])) - (1 if -1 in results['DBSCAN'] else 0)}")

    # --- 降维可视化 ---
    if plot and X.shape[1] > 2:
        from sklearn.decomposition import PCA
        X_2d = PCA(n_components=2).fit_transform(X)
        fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
        if len(results) == 1:
            axes = [axes]
        for ax, (name, labels) in zip(axes, results.items()):
            scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='tab10', s=10, alpha=0.7)
            ax.set_title(name)
            plt.colorbar(scatter, ax=ax)
        plt.tight_layout(); plt.show()

    return results, best_k


# ============================================================
# 6. 分类模型
# ============================================================

def classification_benchmark(X_train, X_test, y_train, y_test, plot=True):
    """
    多分类器基准对比：LR, SVM, RF, XGBoost, MLP
    返回 DataFrame 对比表
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix

    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'SVM': SVC(probability=True),
        'RandomForest': RandomForestClassifier(n_estimators=100),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=100),
        'MLP': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500),
    }

    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = XGBClassifier(eval_metric='logloss', verbosity=0)
    except:
        pass

    results = []
    multiclass = len(np.unique(y_train)) > 2
    avg = 'macro' if multiclass else 'binary'

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

        row = {'模型': name, '准确率': accuracy_score(y_test, y_pred),
               'F1': f1_score(y_test, y_pred, average=avg),
               '精确率': precision_score(y_test, y_pred, average=avg),
               '召回率': recall_score(y_test, y_pred, average=avg)}
        if not multiclass and y_proba is not None:
            row['AUC'] = roc_auc_score(y_test, y_proba[:, 1])
        results.append(row)

    df = pd.DataFrame(results).sort_values('F1', ascending=False)

    if plot:
        fig, ax = plt.subplots(figsize=(8, 4))
        df_plot = df.set_index('模型')[['准确率', 'F1', '精确率', '召回率']]
        df_plot.plot(kind='bar', ax=ax, colormap='Set2')
        ax.set_ylabel('分数'); ax.set_title('分类器性能对比')
        ax.legend(loc='lower right')
        plt.xticks(rotation=30); plt.tight_layout(); plt.show()

    return df


# ============================================================
# 7. 降维
# ============================================================

def dimensionality_reduction(X, n_components=2, plot=True):
    """PCA + t-SNE 降维可视化"""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    pca = PCA(n_components=min(n_components, X.shape[1]))
    X_pca = pca.fit_transform(X)
    print(f"PCA 解释方差比: {pca.explained_variance_ratio_}")
    print(f"累计解释方差: {np.cumsum(pca.explained_variance_ratio_)}")

    X_tsne = None
    if X.shape[0] <= 5000 and X.shape[1] > 2:
        try:
            X_tsne = TSNE(n_components=2, random_state=42).fit_transform(X)
        except:
            pass

    if plot:
        n_cols = 3 if X_tsne is not None else 2
        fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
        if n_cols == 2:
            axes = [axes[0], axes[1], None]

        # 碎石图
        axes[0].plot(range(1, len(pca.explained_variance_ratio_) + 1),
                     np.cumsum(pca.explained_variance_ratio_), 'o-', color='steelblue')
        axes[0].axhline(y=0.85, color='gray', linestyle='--', label='85%')
        axes[0].set_xlabel('主成分数'); axes[0].set_ylabel('累计解释方差'); axes[0].set_title('PCA 碎石图')
        axes[0].legend()

        # PCA 散点
        if n_components == 2:
            axes[1].scatter(X_pca[:, 0], X_pca[:, 1], s=10, alpha=0.6, color='steelblue')
            axes[1].set_xlabel('PC1'); axes[1].set_ylabel('PC2'); axes[1].set_title('PCA 投影')

        # t-SNE
        if X_tsne is not None and axes[2] is not None:
            axes[2].scatter(X_tsne[:, 0], X_tsne[:, 1], s=10, alpha=0.6, color='coral')
            axes[2].set_xlabel('t-SNE1'); axes[2].set_ylabel('t-SNE2'); axes[2].set_title('t-SNE')

        plt.tight_layout(); plt.show()

    return X_pca, X_tsne


# ============================================================
# 8. 微分方程数值求解
# ============================================================

def solve_ode(f, y0, t_span, t_eval=None, method='RK45'):
    """常微分方程初值问题: dy/dt = f(t, y), y(t0) = y0"""
    from scipy.integrate import solve_ivp
    sol = solve_ivp(f, t_span, y0, method=method, t_eval=t_eval, rtol=1e-6)
    return sol.t, sol.y


def solve_pde_heat_1d(a, L, T, nx=50, nt=200, plot=True):
    """
    一维热传导方程: u_t = a*u_xx, x∈[0,L], t∈[0,T]
    边界: u(0,t)=u(L,t)=0, 初值: u(x,0)=sin(pi*x/L)
    """
    dx = L / (nx - 1)
    dt = T / nt
    x = np.linspace(0, L, nx)
    r = a * dt / dx**2
    assert r < 0.5, f"稳定性条件不满足: r={r:.3f} >= 0.5"

    u = np.sin(np.pi * x / L)  # 初值
    u[0] = u[-1] = 0

    u_history = [u.copy()]
    for _ in range(nt):
        u_new = u.copy()
        for i in range(1, nx - 1):
            u_new[i] = u[i] + r * (u[i + 1] - 2 * u[i] + u[i - 1])
        u = u_new
        u_history.append(u.copy())

    u_history = np.array(u_history)

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        # 若干时刻的曲线
        times = np.linspace(0, nt, 5, dtype=int)
        for t_idx in times:
            axes[0].plot(x, u_history[t_idx], label=f't={t_idx*dt:.2f}')
        axes[0].set_xlabel('x'); axes[0].set_ylabel('u'); axes[0].legend(); axes[0].set_title('不同时刻温度分布')

        # 热力图
        im = axes[1].contourf(x, np.linspace(0, T, nt + 1), u_history, levels=20, cmap='hot')
        axes[1].set_xlabel('x'); axes[1].set_ylabel('t'); axes[1].set_title('温度演化')
        plt.colorbar(im, ax=axes[1])
        plt.tight_layout(); plt.show()

    return x, np.linspace(0, T, nt + 1), u_history


# ============================================================
# 9. 可视化工具箱
# ============================================================

def plot_correlation_heatmap(df, figsize=(10, 8)):
    """相关性热力图"""
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title('特征相关性热力图')
    plt.tight_layout()
    return fig


def plot_radar_chart(categories, values_dict, title='雷达图'):
    """多组数据雷达图对比"""
    n = len(categories)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    for label, values in values_dict.items():
        v = values + values[:1]
        ax.fill(angles, v, alpha=0.15)
        ax.plot(angles, v, 'o-', linewidth=2, label=label)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_title(title, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    return fig


# ============================================================
# 10. 灵敏度分析
# ============================================================

def sensitivity_analysis(model_fn, param_ranges, base_params=None, n_samples=50, method='one_at_a_time'):
    """
    灵敏度分析
    model_fn(params_dict) → float
    param_ranges: {name: (low, high)}
    返回 DataFrame 含各参数的影响
    """
    results = {}

    if method == 'one_at_a_time':
        if base_params is None:
            base_params = {k: (v[0] + v[1]) / 2 for k, v in param_ranges.items()}
        for param, (low, high) in param_ranges.items():
            values = np.linspace(low, high, n_samples)
            outputs = []
            for val in values:
                p = base_params.copy()
                p[param] = val
                outputs.append(model_fn(p))
            results[param] = {'values': values, 'outputs': outputs}
            # 计算灵敏度指标
            rel_change = (np.max(outputs) - np.min(outputs)) / (np.mean(outputs) + 1e-10)
            print(f"参数 {param}: 相对变化 {rel_change:.2%}")

    elif method == 'sobol':
        # Sobol 全局灵敏度（简化版，随机采样）
        param_names = list(param_ranges.keys())
        for param_name in param_names:
            low, high = param_ranges[param_name]
            samples = np.random.uniform(low, high, n_samples)
            outputs = []
            for val in samples:
                p = {}
                for n in param_names:
                    l, h = param_ranges[n]
                    p[n] = np.random.uniform(l, h)
                p[param_name] = val
                outputs.append(model_fn(p))
            results[param_name] = {'values': samples, 'outputs': outputs}

    return results


def plot_sensitivity(results, param_name=None):
    """绘制灵敏度分析结果"""
    if param_name:
        r = results[param_name]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(r['values'], r['outputs'], 'o-', color='steelblue', markersize=3)
        ax.set_xlabel(param_name); ax.set_ylabel('输出'); ax.set_title(f'{param_name} 灵敏度')
        plt.tight_layout()
    else:
        n = len(results)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        axes = axes.flatten() if n > 1 else [axes]
        for ax, (name, r) in zip(axes, results.items()):
            ax.plot(r['values'], r['outputs'], 'o-', color='steelblue', markersize=3)
            ax.set_xlabel(name); ax.set_ylabel('输出')
        for ax in axes[n:]:
            ax.set_visible(False)
        plt.tight_layout()
    return fig


# ============================================================
# 11. 综合评价模型
# ============================================================

def entropy_weight_method(X):
    """熵权法计算指标权重"""
    X = np.array(X)
    # 归一化（正向指标）
    X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-10)
    # 计算熵值
    P = X_norm / (X_norm.sum(axis=0) + 1e-10)
    e = -np.sum(P * np.log(P + 1e-10), axis=0) / np.log(len(X))
    # 权重
    w = (1 - e) / np.sum(1 - e)
    # 得分
    scores = X_norm @ w
    return w, scores


def topsis(X, weights=None, beneficial=None):
    """TOPSIS 综合评价"""
    X = np.array(X)
    if weights is None:
        weights = np.ones(X.shape[1]) / X.shape[1]
    if beneficial is None:
        beneficial = np.ones(X.shape[1])

    # 归一化
    X_norm = X / np.sqrt((X**2).sum(axis=0))

    # 加权
    X_weighted = X_norm * weights

    # 正负理想解
    best = np.zeros(X.shape[1])
    worst = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        if beneficial[j]:
            best[j] = X_weighted[:, j].max()
            worst[j] = X_weighted[:, j].min()
        else:
            best[j] = X_weighted[:, j].min()
            worst[j] = X_weighted[:, j].max()

    # 距离
    d_best = np.sqrt(((X_weighted - best)**2).sum(axis=1))
    d_worst = np.sqrt(((X_weighted - worst)**2).sum(axis=1))

    # 贴近度
    C = d_worst / (d_best + d_worst)
    return C


# ============================================================
# 12. 插值与拟合
# ============================================================

def interpolate_1d(x, y, x_new, method='cubic'):
    """一维插值：linear/cubic/spline"""
    if method == 'spline':
        f = interpolate.UnivariateSpline(x, y, s=0)
    else:
        f = interpolate.interp1d(x, y, kind=method)
    return f(x_new)


def curve_fit(func, xdata, ydata, p0=None):
    """非线性拟合"""
    popt, pcov = optimize.curve_fit(func, xdata, ydata, p0=p0, maxfev=10000)
    perr = np.sqrt(np.diag(pcov))
    y_pred = func(xdata, *popt)
    r2 = 1 - np.sum((ydata - y_pred)**2) / np.sum((ydata - ydata.mean())**2)
    print(f"R² = {r2:.4f}")
    print(f"参数: {popt}")
    print(f"参数标准差: {perr}")
    return popt, pcov, r2


# ============================================================
# 主入口（示例用途）
# ============================================================
if __name__ == "__main__":
    print("数学建模代码 snippets 已加载。")
    print("可直接调用以下模块：")
    print("  数据处理: load_and_inspect, handle_missing, detect_outliers_iqr, normalize_data")
    print("  优化模型: solve_linear_programming, solve_integer_programming, nsga2_multi_objective")
    print("  图论分析: graph_centrality_analysis, community_detection_compare, small_world_test")
    print("  时间序列: arima_forecast, lstm_time_series")
    print("  聚类分析: cluster_analysis")
    print("  分类模型: classification_benchmark")
    print("  降维:     dimensionality_reduction")
    print("  微分方程: solve_ode, solve_pde_heat_1d")
    print("  综合评价: entropy_weight_method, topsis")
    print("  灵敏度:   sensitivity_analysis, plot_sensitivity")
