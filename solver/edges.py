"""解く 5  置いて確かめる … 向かい合う 2 本の辺が合うかどうかの点数（小さいほど合う）。

出っ張りとへこみのすべての組について、形のずれと、ふちの色の差を測り、形 1 : 色 2 の重みで足す。
"""
import numpy as np

from extract import BLANK, TAB

NO_FIT = 30.0                 # 組めない組（出っ張りどうし、へこみどうし、平らな辺、同じピースの辺）の点数
W_SHAPE, W_COLOR = 1.0, 2.0   # 形と色の重み
W_LIGHT = 0.4                 # 色の差のうち、明るさの重み（明るさは、場所による照明の違いを受けやすいので軽めに見る）


def shape_and_color(pieces):
    """出っ張り × へこみ のすべての組の、形のずれと色の差。戻り値は（辺の種類、出っ張りの番号、へこみの番号、形、色）"""
    edges = [e for p in pieces for e in p["edges"]]
    types = np.array([e["type"] for e in edges])
    tabs, blanks = np.where(types == TAB)[0], np.where(types == BLANK)[0]
    # 形: へこみを 180 度回して、出っ張りに重ねる（辺の中点を合わせる）。点どうしの距離の、平均と最大を見る
    ca = np.stack([edges[i]["curve"] - [edges[i]["L"] / 2, 0] for i in tabs])
    cb = np.stack([-(edges[j]["curve"] - [edges[j]["L"] / 2, 0])[::-1] for j in blanks])
    la, lb = np.array([edges[i]["L"] for i in tabs]), np.array([edges[j]["L"] for j in blanks])
    lm = 0.5 * (la[:, None] + lb[None, :])
    d = np.linalg.norm(ca[:, None] - cb[None], axis=3)
    shape = (d.mean(2) + 0.5 * d.max(2)) / lm + np.abs(la[:, None] - lb[None, :]) / lm
    # 色: ふちのすぐ内側の色（Lab）を、同じ位置どうしで比べる。明るさは、辺全体のずれを引いてから比べる
    xa = np.stack([edges[i]["colors"] for i in tabs])
    xb = np.stack([edges[j]["colors"][::-1] for j in blanks])
    color = np.zeros((len(tabs), len(blanks)))
    for t in range(len(tabs)):
        df = xa[t][None] - xb
        dl = df[..., 0] - np.median(df[..., 0], axis=1, keepdims=True)
        color[t] = np.sqrt((W_LIGHT * dl) ** 2 + df[..., 1] ** 2 + df[..., 2] ** 2).mean(1)
    return types, tabs, blanks, shape, color


def usual(m):
    """合う組のふつうの値（行ごと・列ごとの最小値の中央値）で割って、形と色の大きさをそろえる"""
    return m / max(0.5 * (np.median(m.min(1)) + np.median(m.min(0))), 1e-6)


def fit_scores(pieces):
    """すべての辺どうしの点数。fit[ピース a の番号 × 4 + 辺, ピース b の番号 × 4 + 辺]。合う組でおよそ 2"""
    types, tabs, blanks, shape, color = shape_and_color(pieces)
    fit = np.full((len(types), len(types)), NO_FIT)
    c = np.minimum((W_SHAPE * usual(shape) + W_COLOR * usual(color)) * 2.0 / (W_SHAPE + W_COLOR), NO_FIT * 0.5)
    fit[np.ix_(tabs, blanks)] = c
    fit[np.ix_(blanks, tabs)] = c.T
    return fit, types.reshape(-1, 4)
