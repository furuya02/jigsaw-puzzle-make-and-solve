"""完成図を見ながら、人と同じ手順でジグソーパズルを解く。

  python solver/solve.py <バラした画像> <完成図> <answer.json> [--llm]

  準備（解く 1・2）    ピースを取り出して、角と辺を調べる … extract.py（結果は保存して使い回す）
  解く 3  作戦を立てる          完成図を見て、手を付ける順番を決める … llm.py（--llm を付けたとき）
  解く 4  候補を選ぶ            次に埋めるマスを決め、完成図に色が近い順にピースを並べる
  解く 5  置いて確かめる        置いてみて、合わなければ回す。だめなら机に戻す … 辺の点数は edges.py
  解く 6  行き詰まったら、隣を外す
  解く 7  最後に見直す
  解く 8  確かめて、振り返る    … llm.py（--llm を付けたとき）
"""
import json
import math
import os
import pickle
import sys
import time

import cv2
import numpy as np

from edges import fit_scores
from extract import FLAT, extract

S, IN = 48, 12            # ピースを S×S のマスの形に直し、内側の IN〜S-IN の色を完成図と比べる
NEAR_RATIO = 1.8          # 完成図との色の差が「そのマスでいちばん近いピースの何倍まで」なら、候補にするか
NEAR_FLOOR = 14.0         # ただし、色の差がこの値以下なら、いつでも候補にする
FIT_OK = 6.0              # 隣との辺の点数がこれ以下なら、形が合っていると見なす（合う組でおよそ 2）
FIT_MAX = 12.0            # 辺 1 本の点数の上限
FLAT_PENALTY = 8.0        # 平らな辺が外周に来ていない（または、外周に平らでない辺が来ている）ときの罰
COLOR_WEIGHT = 0.2        # 点数に足す、完成図との色の差の重み
MAX_UNDO = 2              # 行き詰まったときに隣を外す回数の上限（1 マスにつき）
MAX_REVIEW = 10           # 見直しをくり返す回数の上限
SIDES = ((-1, 0), (0, 1), (1, 0), (0, -1))   # 上・右・下・左。ピースの辺の番号も、この順（時計回り）


def grid_size(n, aspect):
    """枚数と完成図の縦横比から、縦横のマス数を決める"""
    cands = [(r, c) for r in range(2, 60) for c in range(2, 60) if n <= r * c <= n * 1.25 + 2]
    return min(cands, key=lambda rc: (round(abs(np.log(rc[1] / rc[0] / aspect)) / 0.05), rc[0] * rc[1] - n))


def piece_colors(img, mask, pieces):
    """ピースを 4 つの向きでマスの形に直し、内側の色（Lab）を 6×6 にまとめる。ピースの外は重み 0"""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    square = np.float32([(0, 0), (S, 0), (S, S), (0, S)])
    colors, weight = np.zeros((len(pieces), 4, 6, 6, 3), np.float32), np.zeros((len(pieces), 4, 6, 6), np.float32)
    for i, p in enumerate(pieces):
        for k in range(4):
            M = cv2.getPerspectiveTransform(np.float32(np.roll(p["corners"], -k, 0)), square)
            colors[i, k] = cv2.resize(cv2.warpPerspective(lab, M, (S, S))[IN:S - IN, IN:S - IN], (6, 6), interpolation=cv2.INTER_AREA)
            weight[i, k] = cv2.resize((cv2.warpPerspective(mask, M, (S, S))[IN:S - IN, IN:S - IN] > 0).astype(np.float32), (6, 6), interpolation=cv2.INTER_AREA)
    return colors, weight


def picture_colors(picture, rows, cols):
    """完成図を縦横のマスに分け、マスごとの内側の色（Lab）を 6×6 にまとめる"""
    h, w = picture.shape[:2]
    cw = min(w, h * cols // rows)
    ch = cw * rows // cols
    picture = picture[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw]
    lab = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(picture, (cols * S, rows * S), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1)
    out = np.zeros((rows, cols, 6, 6, 3), np.float32)
    for r in range(rows):
        for c in range(cols):
            out[r, c] = cv2.resize(lab[r * S + IN:(r + 1) * S - IN, c * S + IN:(c + 1) * S - IN], (6, 6), interpolation=cv2.INTER_AREA)
    return out


def color_diff(colors, weight, picture):
    """完成図との色の差。戻り値は [ピース, 向き, 行, 列]。明るさは、全体のずれを引いて軽めに見る"""
    d = colors[:, :, None, None] - picture[None, None]
    w = weight[:, :, None, None]
    total = np.maximum(w.sum((-1, -2)), 1)
    light = (d[..., 0] * w).sum((-1, -2)) / total
    dist = np.sqrt((0.5 * (d[..., 0] - light[..., None, None])) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    return (dist * w).sum((-1, -2)) / total + 0.25 * np.abs(light)


class Solver:
    def __init__(self, img, picture, pieces, mask):
        self.img, self.picture, self.pieces = img, picture, pieces
        self.n = len(pieces)
        self.rows, self.cols = grid_size(self.n, picture.shape[1] / picture.shape[0])
        self.fit, self.types = fit_scores(pieces)                       # 辺どうしの点数、辺の種類
        self.flats = (self.types == FLAT).sum(1)                        # ピースごとの平らな辺の数（角 2、外周 1、内側 0）
        self.diff = color_diff(*piece_colors(img, mask, pieces), picture_colors(picture, self.rows, self.cols))
        nearest = self.diff.reshape(-1, self.rows, self.cols).min(0)    # マスごとの、いちばん近いピースの色の差
        self.near = self.diff <= np.maximum(nearest * NEAR_RATIO, NEAR_FLOOR)[None, None]   # 色が近いと見なせる（ピース, 向き, マス）
        self.board, self.where = {}, {}                                 # マス → (ピース, 向き)、ピース → マス
        self.steps, self.notes, self.banned = [], [], set()             # 手順（置く・回す・戻す）、画面のログに出す説明、外したことのある置き方
        self.plan, self.rank = [], {(r, c): 0 for r in range(self.rows) for c in range(self.cols)}

    # ---------------------------------------------------------------- 共通の道具
    def walls(self, cell):
        """マスの上・右・下・左が、外周かどうか"""
        return [not (0 <= cell[0] + dr < self.rows and 0 <= cell[1] + dc < self.cols) for dr, dc in SIDES]

    def neighbors(self, cell):
        return [(cell[0] + dr, cell[1] + dc) for dr, dc in SIDES if (cell[0] + dr, cell[1] + dc) in self.board]

    def turns(self, cell, p):
        """平らな辺が外周に来る向きだけを、完成図に色が近い順に"""
        w = self.walls(cell)
        ks = [k for k in range(4) if all(w[side] == (self.types[p, (k + side) % 4] == FLAT) for side in range(4))]
        return sorted(ks, key=lambda k: self.diff[p, k, cell[0], cell[1]])

    def score(self, cell, p, k):
        """マスにピース p を向き k で置いたときの点数（小さいほど良い）と、隣との辺の点数のうち、いちばん悪いもの"""
        total, count, penalty, worst = 0.0, 0, 0.0, 0.0
        for side, (dr, dc) in enumerate(SIDES):
            q = (cell[0] + dr, cell[1] + dc)
            if self.walls(cell)[side] != (self.types[p, (k + side) % 4] == FLAT):
                penalty += FLAT_PENALTY
            if q in self.board and self.board[q][0] != p:  # 見直しでは、置いてあるピース自身を別のマスの候補として試すことがある
                p2, k2 = self.board[q]
                e = min(self.fit[p * 4 + (k + side) % 4, p2 * 4 + (k2 + side + 2) % 4], FIT_MAX)
                total, count, worst = total + e, count + 1, max(worst, e)
        return (total / count if count else 0.0) + penalty + COLOR_WEIGHT * self.diff[p, k, cell[0], cell[1]], worst

    def place(self, cell, p, k, op="place"):
        self.board[cell], self.where[p] = (p, k), cell
        self.steps.append((op, cell, p, k))

    def remove(self, cell):
        p, k = self.board.pop(cell)
        del self.where[p]
        self.steps.append(("remove", cell, p, k))
        return p, k

    def note(self, text, at=None):
        self.notes.append((len(self.steps) if at is None else at, text))

    @staticmethod
    def name(cell):
        return f"マス ({cell[0] + 1},{cell[1] + 1})"

    # ---------------------------------------------------------------- 解く 3  作戦を立てる
    def make_plan(self, llm):
        """LLM に完成図を見せて、手を付ける順番を決めてもらう。マスごとに、何番目の手順に入るかを求めておく"""
        self.plan = llm.plan(self.picture, self.rows, self.cols)
        for (r, c) in self.rank:
            x, y = (c + 0.5) / self.cols, (r + 0.5) / self.rows
            self.rank[r, c] = next((i for i, st in enumerate(self.plan)
                                    if (any(self.walls((r, c))) if st["area"] == "frame" else st["x0"] <= x <= st["x1"] and st["y0"] <= y <= st["y1"])), len(self.plan))

    # ---------------------------------------------------------------- 解く 4  候補を選ぶ
    def next_cell(self):
        """次に埋めるマス: 置いたピースや外周に、いちばん多く囲まれている空きマス。作戦があれば、いまの手順の範囲の中から"""
        empty = [cell for cell in self.rank if cell not in self.board]
        empty = [cell for cell in empty if self.rank[cell] == min(self.rank[e] for e in empty)]
        return max(empty, key=lambda q: (2 * len(self.neighbors(q)) + sum(self.walls(q)), -q[0], -q[1]))

    def candidates(self, cell):
        """候補: 平らな辺の数がマスに合うピースを、完成図のそのマスに色が近い順に。色が明らかに違うピースは入れない"""
        r, c = cell
        pool = [(p, self.turns(cell, p)) for p in range(self.n) if p not in self.where and self.flats[p] == sum(self.walls(cell))]
        pool = sorted((self.diff[p, ks[0], r, c], p, ks) for p, ks in pool if ks)
        return [(p, ks) for _, p, ks in pool if self.near[p, ks[0], r, c]]

    # ---------------------------------------------------------------- 解く 5  置いて確かめる
    def try_piece(self, cell, p, ks):
        """ピースを置いてみる。隣と形が合い、完成図の色とも合えば決まり。合わなければ回す。どの向きでも合わなければ机に戻す"""
        for k in ks:
            if (cell, p, k) in self.banned:
                continue
            self.place(cell, p, k, "rotate" if cell in self.board else "place")
            if self.score(cell, p, k)[1] <= FIT_OK and self.near[p, k, cell[0], cell[1]]:
                return True
        if cell in self.board:
            self.remove(cell)
        return False

    # ---------------------------------------------------------------- 解く 4〜6  空きマスが無くなるまで、くり返す
    def fill(self):
        undo, now = {}, -1
        while len(self.where) < self.n:
            cell = self.next_cell()
            if self.plan and self.rank[cell] != now and self.rank[cell] < len(self.plan):
                now = self.rank[cell]
                self.note(f"作戦の {now + 1} 番目「{self.plan[now]['name']}」に取りかかる")
            if any(self.try_piece(cell, p, ks) for p, ks in self.candidates(cell)):
                continue
            # 解く 6  行き詰まったら、隣を外す: 隣に置いたピースがまちがっているかもしれないので、いちばん合っていない 1 枚を外す
            near = self.neighbors(cell)
            if near and undo.get(cell, 0) < MAX_UNDO:
                undo[cell] = undo.get(cell, 0) + 1
                worst = max(near, key=lambda q: self.score(q, *self.board[q])[0])
                self.note(f"{self.name(cell)} に合うピースが無い。隣の {self.name(worst)} がまちがいかもしれないので外す")
                self.banned.add((worst, *self.remove(worst)))
                continue
            # それでも無ければ、点数がいちばん良いピースを置いておく（見直しで確かめる）
            self.note(f"{self.name(cell)} に合うピースが無い。いちばんましなピースを置いておく（見直しで確かめる）")
            self.place(cell, *min((self.score(cell, p, k)[0], p, k) for p in range(self.n) if p not in self.where for k in range(4))[1:])

    # ---------------------------------------------------------------- 解く 7  最後に見直す
    def best_for(self, cell, pool):
        """そのマスにいちばん合うピースと向き。平らな辺の数が合うピースが無ければ、数を問わずに選ぶ"""
        cand = [(self.score(cell, p, k)[0], p, k) for p in pool if self.flats[p] == sum(self.walls(cell)) for k in self.turns(cell, p)]
        return sorted(cand or [(self.score(cell, p, k)[0], p, k) for p in pool for k in range(4)])

    def review(self):
        """すべてのマスで、いま置いてあるピースより合うピースや向きが無いかを確かめる。あれば外して、迷いの少ないマスから入れ直す"""
        self.note("見直し: すべてのマスで、もっと合うピースや向きが無いかを確かめる")
        for _ in range(MAX_REVIEW):
            doubt = set()
            for cell, (p, k) in list(self.board.items()):
                sc, q, k2 = self.best_for(cell, range(self.n))[0]
                if (q, k2) != (p, k) and sc < self.score(cell, p, k)[0] - 1e-6:
                    doubt |= {cell, self.where[q]}                      # このマスと、合うピースがいま置いてあるマス
            if not doubt:
                break
            before, mark = {cell: self.board[cell] for cell in doubt}, len(self.steps)
            self.note(f"見直し: もっと合うピースや向きが見つかったマスが {len(doubt)} か所。外して入れ直す")
            pool = [self.remove(cell)[0] for cell in doubt]
            todo = set(doubt)
            while todo:  # 1 位と 2 位の点数の差がいちばん大きい（=迷いの少ない）マスから入れ直す
                gap, cell, best = max(((c[1][0] - c[0][0] if len(c) > 1 else 99.0), cell, c[0])
                                      for cell in todo for c in [self.best_for(cell, [p for p in pool if p not in self.where])])
                self.place(cell, *best[1:])
                todo.discard(cell)
            same = {cell for cell in doubt if self.board[cell] == before[cell]}
            self.steps[mark:] = [st for st in self.steps[mark:] if st[1] not in same]  # 同じ場所に戻ったピースは、動かさなかったことにする
            if len(same) == len(doubt):
                break

    # ---------------------------------------------------------------- 解く 8  確かめて、振り返る
    def assembled(self, size=48):
        """組み上がった絵（ピースをマスの形に直して並べたもの）"""
        out = np.zeros((self.rows * size, self.cols * size, 3), np.uint8)
        square = np.float32([(0, 0), (size, 0), (size, size), (0, size)])
        for (r, c), (p, k) in self.board.items():
            M = cv2.getPerspectiveTransform(np.float32(np.roll(self.pieces[p]["corners"], -k, 0)), square)
            out[r * size:(r + 1) * size, c * size:(c + 1) * size] = cv2.warpPerspective(self.img, M, (size, size))
        return out

    def record(self, seconds):
        """実況役に渡す記録: 作戦の手順ごとの、マスの数、試した枚数、回した回数、戻した回数"""
        count = lambda cells, op: sum(st[0] == op and st[1] in cells for st in self.steps)
        groups = [(st["name"], {q for q in self.rank if self.rank[q] == i}) for i, st in enumerate(self.plan)]
        groups.append(("その他", {q for q in self.rank if self.rank[q] == len(self.plan)}))
        return dict(pieces=self.n, seconds=seconds,
                    steps=[dict(name=name, cells=len(cells), tried=count(cells, "place"), turned=count(cells, "rotate"), returned=count(cells, "remove"))
                           for name, cells in groups if cells])

    # ---------------------------------------------------------------- 結果
    def entry(self, cell, p, k):
        """ピース 1 枚の置き方。x, y は画像の中の位置、rot は完成形の向きにするために反時計回りに回す角度（度）"""
        pc = self.pieces[p]
        # 上にする辺の外向きが、画面の真上を向くように回す角度（4 本の辺の平均）
        a = np.radians([90.0 - 90.0 * d - math.degrees(math.atan2(-e["out"][1], e["out"][0])) for d, e in enumerate(np.roll(pc["edges"], -k))])
        rot = np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360
        return dict(p=int(p), x=round(pc["x"], 2), y=round(pc["y"], 2), row=cell[0], col=cell[1], rot=round(float(rot), 2))

    def answer(self):
        # shapes は、画面でピースを動かすための、輪郭と、マスの中心に合わせる点（4 つの角の平均）
        shapes = [dict(ax=round(float(pc["corners"][:, 0].mean()), 1), ay=round(float(pc["corners"][:, 1].mean()), 1),
                       poly=cv2.approxPolyDP(pc["contour"].astype(np.float32), 0.8, True).reshape(-1, 2).round(1).tolist()) for pc in self.pieces]
        side = float(np.median([np.linalg.norm(pc["corners"] - np.roll(pc["corners"], -1, 0), axis=1).mean() for pc in self.pieces]))
        return dict(rows=self.rows, cols=self.cols, side=round(side, 1), shapes=shapes,
                    pieces=[self.entry(cell, p, k) for cell, (p, k) in self.board.items()],
                    steps=[dict(op=op, **self.entry(cell, p, k)) for op, cell, p, k in self.steps],
                    notes=[dict(at=at, text=text) for at, text in self.notes])


def solve(img, picture, pieces, mask, llm=None):
    """戻り値は（解答、並べるのにかかった秒数）。秒数は、LLM の返事を待った時間を除いたもの"""
    start, wait = time.time(), 0.0
    s = Solver(img, picture, pieces, mask)
    if llm:
        t = time.time()
        s.make_plan(llm)
        wait += time.time() - t
    s.fill()
    s.review()
    seconds = round(time.time() - start - wait, 2)
    ans = s.answer()
    if llm:
        t = time.time()
        check = llm.verify(s.assembled(), picture)
        record = s.record(seconds)
        ans["llm"] = dict(plan=s.plan, verify=check, commentary=llm.commentary(picture, record), record=record, seconds=round(wait + time.time() - t, 1))
    return ans, seconds


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1])
    cache = sys.argv[1] + ".pieces.pkl"  # 準備（解く 1・2）の結果。同じ画像では使い回す
    if not os.path.exists(cache):
        pickle.dump(extract(img), open(cache, "wb"))
    llm = None
    if "--llm" in sys.argv:  # 解く 3 と 8 を LLM に任せる（Amazon Bedrock を呼ぶ。AWS の認証情報が必要）
        try:
            import llm
        except Exception as e:
            sys.exit(f"Amazon Bedrock のモデルを使えません（pip install \"anthropic[bedrock]\" と、AWS の認証情報が必要です）: {e}")
    ans, seconds = solve(img, cv2.imread(sys.argv[2]), *pickle.load(open(cache, "rb")), llm=llm)
    json.dump(ans, open(sys.argv[3], "w"))
    print(json.dumps(dict(pieces=len(ans["pieces"]), rows=ans["rows"], cols=ans["cols"], seconds=seconds,
                          tried=sum(st["op"] == "place" for st in ans["steps"]), turned=sum(st["op"] == "rotate" for st in ans["steps"]),
                          returned=sum(st["op"] == "remove" for st in ans["steps"]))))
