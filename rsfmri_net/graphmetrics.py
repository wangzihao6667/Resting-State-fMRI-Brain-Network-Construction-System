"""图论指标: 全局与节点水平的脑网络拓扑属性.

术语与公式(与 Bullmore & Sporns 2009、Rubinov & Sporns 2010 一致):

* **度** ``k_i``       —— 节点 i 相连的边数;
* **节点强度** ``s_i`` —— 相连边的权重之和;
* **聚类系数** ``C``   —— 网络局部聚集程度(节点水平为邻居间实际连接/可能连接);
* **特征路径长度** ``L`` —— 任意两节点最短路径长度的平均;
* **全局效率** ``E_glob``  —— 最短路径长度倒数的平均;
* **局部效率** ``E_loc``;
* **小世界性** ``sigma``   —— ``(C/C_rand) / (L/L_rand)``, 其中零模型为
  保持度分布的随机图(Maslov-Sneppen 重连); ``sigma > 1`` 说明同时具备
  高聚类与短路径, 即小世界拓扑;
* **模块度** ``Q`` 与 **参与系数** —— 刻画社团结构与枢纽节点。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import networkx as nx


# --------------------------------------------------------------------------
# 构图
# --------------------------------------------------------------------------
def build_graph(A: np.ndarray, W: np.ndarray | None = None,
                names: list | None = None) -> nx.Graph:
    """由二值邻接矩阵构建无向图, 边权取 ``W`` (通常是 Fisher-z)。"""
    n = A.shape[0]
    names = names or [str(i) for i in range(n)]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    iu = np.triu_indices(n, 1)
    for a, b in zip(*iu):
        if A[a, b]:
            w = float(W[a, b]) if W is not None else 1.0
            G.add_edge(int(a), int(b), weight=w)
    nx.set_node_attributes(G, dict(enumerate(names)), "name")
    return G


# --------------------------------------------------------------------------
# 节点水平指标
# --------------------------------------------------------------------------
def nodal_metrics(A: np.ndarray, W: np.ndarray, G: nx.Graph,
                  modules: list | None = None) -> dict:
    """计算节点水平的度、强度、聚类系数、介数中心性等.

    注意: 强度与参与系数只在 **阈值内连边** 上求和(``|W| * A``), 否则未保留
    的负相关会把强度拉成负值, 参与系数也会失去意义。
    """
    n = A.shape[0]
    A = np.asarray(A)
    k = A.sum(axis=1).astype(float)
    Wp = np.abs(np.asarray(W, float)) * A
    s = Wp.sum(axis=1).astype(float)

    # 加权聚类系数(Onnela et al. 2005 的形式: 几何平均权重)
    cc = np.zeros(n)
    for i in range(n):
        nb = np.where(A[i] > 0)[0]
        ki = len(nb)
        if ki < 2:
            cc[i] = 0.0
            continue
        num = 0.0
        for a in range(ki):
            for b in range(a + 1, ki):
                j, h = nb[a], nb[b]
                if A[j, h]:
                    wij, wih, wjh = W[i, j], W[i, h], W[j, h]
                    if min(wij, wih, wjh) <= 0:
                        w = 0.0
                    else:
                        w = (wij * wih * wjh) ** (1 / 3) / max(wij, wih, wjh)
                    num += w
        cc[i] = 2.0 * num / (ki * (ki - 1))

    out = {"degree": k, "strength": s, "clustering": cc}
    if G.number_of_edges() > 0:
        bt = nx.betweenness_centrality(G, normalized=True)
        out["betweenness"] = np.array([bt[i] for i in range(n)])
    else:
        out["betweenness"] = np.zeros(n)

    if modules is not None and len(modules) > 0:
        mod_of = {}
        for mi, grp in enumerate(modules):
            for node in grp:
                mod_of[int(node)] = mi
        mi = np.array([mod_of.get(i, -1) for i in range(n)])
        # 参与系数: 1 - sum_m (s_im / s_i)^2
        pc = np.zeros(n)
        for i in range(n):
            if s[i] <= 0:
                continue
            tot = 0.0
            for m in range(len(modules)):
                idx = (mi == m) & (A[i] > 0)
                tot += (Wp[i][idx].sum() / s[i]) ** 2
            pc[i] = 1.0 - tot
        out["participation"] = pc
        # 模块内度 z 分数
        z = np.zeros(n)
        for m in range(len(modules)):
            idx = np.where(mi == m)[0]
            if len(idx) < 2:
                continue
            km = k[idx]
            sd = km.std()
            z[idx] = (km - km.mean()) / sd if sd > 1e-9 else 0.0
        out["within_module_z"] = z
        out["module"] = mi
    return out


# --------------------------------------------------------------------------
# 全局指标
# --------------------------------------------------------------------------
def global_metrics(A: np.ndarray, W: np.ndarray, names: list | None = None,
                   n_rand: int = 10, seed: int = 0) -> dict:
    """全局网络指标(含小世界性, 需随机零模型)。"""
    G = build_graph(A, W)
    n = G.number_of_nodes()
    e = G.number_of_edges()
    out = {"n_nodes": n, "n_edges": e,
           "density": float(e / (n * (n - 1) / 2)) if n > 1 else 0.0,
           "mean_degree": float(2 * e / n) if n else 0.0,
           "mean_strength": float(W.sum(axis=1).mean()) if n else 0.0}
    if e == 0:
        out.update({"clustering": 0.0, "path_length": np.nan,
                    "global_efficiency": 0.0, "local_efficiency": 0.0,
                    "sigma": np.nan, "modularity": 0.0,
                    "assortativity": np.nan, "transitivity": 0.0})
        return out

    out["clustering"] = float(nx.average_clustering(G))
    out["transitivity"] = float(nx.transitivity(G))
    out["global_efficiency"] = float(nx.global_efficiency(G))
    out["local_efficiency"] = float(nx.local_efficiency(G))
    if nx.is_connected(G):
        out["path_length"] = float(nx.average_shortest_path_length(G))
    else:
        # 不连通时用简化的路径长度(只统计存在的对)
        tot, cnt = 0.0, 0
        for comp in nx.connected_components(G):
            if len(comp) < 2:
                continue
            sub = G.subgraph(comp)
            L = nx.average_shortest_path_length(sub)
            tot += L * len(comp) * (len(comp) - 1)
            cnt += len(comp) * (len(comp) - 1)
        out["path_length"] = float(tot / cnt) if cnt else np.nan
    try:
        out["assortativity"] = float(nx.degree_assortativity_coefficient(G))
    except Exception:
        out["assortativity"] = np.nan

    # ---- 模块度 ----
    try:
        comms = list(nx.community.greedy_modularity_communities(G, weight="weight"))
        out["modularity"] = float(nx.community.modularity(G, comms, weight="weight"))
        out["n_modules"] = len(comms)
        out["_communities"] = comms
    except Exception:
        out["modularity"] = 0.0
        out["n_modules"] = 0
        out["_communities"] = []

    # ---- 小世界性 sigma ----
    if n_rand > 0 and n <= 400:
        rng = np.random.default_rng(seed)
        Cs, Ls = [], []
        for _ in range(n_rand):
            try:
                Gr = nx.random_reference(G, niter=3, connectivity=True, seed=int(rng.integers(1e6)))
            except Exception:
                break
            Cs.append(nx.average_clustering(Gr))
            if nx.is_connected(Gr):
                Ls.append(nx.average_shortest_path_length(Gr))
        if Cs and Ls:
            C = out["clustering"]
            L = out["path_length"]
            gamma = C / max(np.mean(Cs), 1e-12)
            lam = L / max(np.mean(Ls), 1e-12)
            out["gamma"] = float(gamma)
            out["lambda"] = float(lam)
            out["sigma"] = float(gamma / max(lam, 1e-12))
            out["C_random"] = float(np.mean(Cs))
            out["L_random"] = float(np.mean(Ls))
        else:
            out["sigma"] = np.nan
    else:
        out["sigma"] = np.nan
    return out


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------
@dataclass
class NetworkResult:
    """一个被试的完整网络分析结果。"""

    name: str
    R: np.ndarray                       # 相关系数矩阵
    Z: np.ndarray                       # Fisher-z
    A: np.ndarray                       # 二值邻接
    thr_info: dict
    ids: list
    names: list
    glob: dict = field(default_factory=dict)
    nodal: dict = field(default_factory=dict)
    communities: list = field(default_factory=list)
    reliability: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return int(self.R.shape[0])


def score_density_curve(R: np.ndarray, W: np.ndarray | None = None,
                        densities=None, seed: int = 0,
                        n_rand: int = 5) -> dict:
    """在多个网络密度上计算全局指标, 用于"阈值敏感性"分析.

    这是脑网络研究中的标准做法: 报告指标随密度变化的曲线, 说明结论
    不依赖于某个特定的阈值。
    """
    from .connectivity import threshold_matrix

    densities = densities if densities is not None else [0.05, 0.10, 0.15, 0.20,
                                                        0.25, 0.30]
    rows = []
    for d in densities:
        A, info = threshold_matrix(R, "proportional", d, use_abs=False)
        g = global_metrics(A, W if W is not None else np.abs(R), n_rand=n_rand,
                           seed=seed)
        rows.append({"density": d, **{k: v for k, v in g.items()
                                      if not k.startswith("_")}})
    return rows
