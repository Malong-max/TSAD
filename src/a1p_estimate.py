"""用回传的 json 在本机估算 A1'（逐视角残差差距），不需要模型与原图。

为什么要它：docs/thin_absolute.md 的 A1' 要求
    resid_i = 实测(edge-thin)_i - 对照(edge-thin)_i
对照用该视角自己的 amp_keep 做全图均匀衰减。正式实现 thin_perc.ctrl_gap
需要 GT 图与掩膜（都在 12GB 机器上），本机只有两份 json：
  thinperc_*.json  逐视角 recall / amp_keep（实测）
  thinthr_*.json   逐视角 ctrl[k] 的 thin/edge recall（k 取 5 档）
故本脚本在 ctrl 的 5 档 k 上对每个视角单独插值，取该视角自己的 amp_keep。

与正式 ctrl_gap 的差别（须随结果一起报）：
  1 k 落在 [0.90,1.00] 之外时是线性**外推**，逐视角标记 n_extrap。
  2 ctrl 曲线只有 5 个节点，插值误差未量化。
  3 量化口径：B 表若是 2026-10-07 之前跑的则为截断版，对照差距偏小
    0.006~0.010，残差据此虚高同样的量（见 thin_absolute.md 的限制 2）。
正式值仍须在 12GB 机器上跑 thin_perc.py 的 ctrl_gap。

视角顺序校验：thinthr 的 ctrl 无 name 字段，只能按索引与 thinperc 对齐。
用 k=1.0 须为 1.0000（信度上界）+ 两份 json 视角数一致 两条做校验。
"""
import os
import sys
import json
import glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "a1p_estimate.json")
THR_A1P = 0.03     # A1' 残差均值门槛，照抄 thin_absolute.md，不重标定
D5_MAX = 0.50      # 可解释比例上限，只对下一批生效，此处只报不判


def signrank(x):
    """配对 Wilcoxon 的正态近似 z（与 thin_perc 口径一致）。"""
    x = np.asarray([v for v in x if abs(v) > 1e-12], float)
    n = len(x)
    if n < 6:
        return float("nan")
    r = np.argsort(np.argsort(np.abs(x))) + 1.0
    w = r[x > 0].sum()
    mu = n * (n + 1) / 4.0
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    return float((w - mu) / sd) if sd > 0 else float("nan")


def interp_ctrl(ks, vals, k):
    """在 ctrl 的 k 节点上线性插值/外推。ks 降序。返回 (值, 是否外推)。"""
    ks = np.asarray(ks, float)
    vals = np.asarray(vals, float)
    o = np.argsort(ks)
    ks, vals = ks[o], vals[o]
    ext = bool(k < ks[0] - 1e-9 or k > ks[-1] + 1e-9)
    if k <= ks[0]:
        s = (vals[1] - vals[0]) / (ks[1] - ks[0])
        return float(vals[0] + (k - ks[0]) * s), ext
    if k >= ks[-1]:
        return float(vals[-1]), ext
    return float(np.interp(k, ks, vals)), ext


def load_scene(tag):
    p1 = os.path.join(RES, "thinperc_%s.json" % tag)
    p2 = os.path.join(RES, "thinthr_%s.json" % tag)
    if not (os.path.exists(p1) and os.path.exists(p2)):
        return None
    d1 = json.load(open(p1, encoding="utf-8"))
    d2 = json.load(open(p2, encoding="utf-8"))
    it = sorted(d1["res"].keys())[-1]
    pv = d1["res"][it]["per_view"]
    ctrl = d2["res"][sorted(d2["res"].keys())[-1]]["ctrl"]
    return pv, ctrl


def run_scene(tag):
    got = load_scene(tag)
    if got is None:
        return None
    pv, ctrl = got
    kkeys = sorted(ctrl.keys(), key=lambda s: -float(s))
    ks = [float(s) for s in kkeys]
    # 校验 1：视角数一致
    n0 = len(pv)
    bad = [k for k in ctrl if len(ctrl[k]) != n0]
    # 校验 2：k=1.0 的信度上界
    top = ctrl[[k for k in ctrl if abs(float(k) - 1.0) < 1e-9][0]]
    ub = max(abs(r["thin"] - 1.0) for r in top), \
        max(abs(r["edge"] - 1.0) for r in top)

    rows = []
    for i, v in enumerate(pv):
        kt = v["thin"]["amp_keep"]
        ke = v["edge"]["amp_keep"]
        ct, e1 = interp_ctrl(ks, [ctrl[s][i]["thin"] for s in kkeys], kt)
        ce, e2 = interp_ctrl(ks, [ctrl[s][i]["edge"] for s in kkeys], ke)
        gap = v["edge"]["recall"] - v["thin"]["recall"]
        cgap = ce - ct
        rows.append(dict(name=v["name"], gap=gap, ctrl_gap=cgap,
                         resid=gap - cgap, k_thin=kt, k_edge=ke,
                         extrap=bool(e1 or e2)))
    r = np.array([x["resid"] for x in rows])
    g = np.array([x["gap"] for x in rows])
    c = np.array([x["ctrl_gap"] for x in rows])
    z = signrank(r)
    expl = float(c.mean() / g.mean()) if g.mean() != 0 else float("nan")
    return dict(
        tag=tag, n=n0, n_extrap=int(sum(x["extrap"] for x in rows)),
        ub_dev=[round(float(ub[0]), 6), round(float(ub[1]), 6)],
        shape_mismatch=bad,
        gap_mean=float(g.mean()), ctrl_mean=float(c.mean()),
        resid_mean=float(r.mean()), resid_sd=float(r.std(ddof=1)),
        resid_z=z, expl_ratio=expl,
        a1p_pass=bool(abs(z) > 1.96 and r.mean() >= THR_A1P),
        d5_pass=bool(expl <= D5_MAX),
        per_view=rows)


def main():
    tags = sorted(set(
        os.path.basename(p)[len("thinperc_"):-len(".json")]
        for p in glob.glob(os.path.join(RES, "thinperc_*.json"))))
    out = []
    for t in tags:
        r = run_scene(t)
        if r:
            out.append(r)
    out.sort(key=lambda r: -r["resid_mean"])
    hdr = ("%-14s %4s %7s %8s %8s %7s %7s %7s %6s %4s %5s"
           % ("场景", "n", "实测差距", "对照差距", "残差均值",
              "残差sd", "z", "可解释", "外推", "A1'", "D5"))
    print(hdr)
    print("-" * len(hdr))
    for r in out:
        print("%-14s %4d %8.4f %8.4f %8.4f %7.4f %7.2f %6.1f%% %5d/%d %4s %5s"
              % (r["tag"].replace("sc_", "").replace("_R0", ""), r["n"],
                 r["gap_mean"], r["ctrl_mean"], r["resid_mean"],
                 r["resid_sd"], r["resid_z"], r["expl_ratio"] * 100,
                 r["n_extrap"], r["n"],
                 "PASS" if r["a1p_pass"] else "FAIL",
                 "过" if r["d5_pass"] else "不过"))
    print()
    print("校验（两条都须干净，否则按索引对齐的假设不成立）：")
    for r in out:
        print("  %-14s 视角数不一致的k档=%s  k=1.0最大偏差 thin/edge=%s"
              % (r["tag"], r["shape_mismatch"] or "无", r["ub_dev"]))
    np_pass = [r["tag"] for r in out if r["a1p_pass"]]
    print()
    print("A1' 估算通过 %d/%d 场景：%s" % (len(np_pass), len(out), np_pass))
    print("同时满足 D5(可解释<=50%%)：%s"
          % [r["tag"] for r in out if r["a1p_pass"] and r["d5_pass"]])
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("落盘:", OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
