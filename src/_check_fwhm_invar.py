"""检查 fwhm_swell 对乘性对比度衰减的不变性（A1' 混杂项的免疫性验证）。

动机：docs/thin_absolute.md 的 A1' 显示 recall 的 edge-thin 差距有 25%~96%
可由"纯对比度衰减、零结构误差"造出来，判据判的是混杂项。
fwhm 的定义是 base=两端均值、amp=peak-base、half=base+amp/2，
对 I'=k*I 有 base'=k*base、half'=k*half，跌破条件 p<half 两侧同乘 k 后不变
=> 连续域内 fwhm 严格不变。本脚本测量化(uint8 rint)带来的实际偏差。

三组对照（跑前写死）：
  阴性 N：纯乘性衰减 k=0.9/0.8/0.7/0.6，fwhm_swell 须 ≈1（|偏差|<0.01）
  阳性 P：高斯模糊 sigma=0.5/1.0/2.0，fwhm_swell 须显著 >1（单调递增）
  混合 M：衰减+模糊，swell 须与同 sigma 的纯模糊一致（衰减不污染 sigma 估计）
对比项 R：同条件下 amp_keep 与 recall 的变化，证明它们**不**免疫。
"""
import sys
import os
import json
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ridge_profile as RP

OUT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results", "fwhm_invar.json")


def synth(width=2, n=12, h=256, w=256, bg=110, amp=30):
    """灰底 + n 条等距亮线，线宽 width px。返回 float32 [0,1] 与脊点。"""
    img = np.full((h, w), float(bg), np.float32)
    xs = np.linspace(20, w - 20, n).astype(int)
    for x in xs:
        img[:, x:x + width] = bg + amp
    pts, vx, vy = [], [], []
    for x in xs:
        cx = x + (width - 1) / 2.0
        for y in range(20, h - 20, 8):
            pts.append((y, cx))
            vx.append(1.0)
            vy.append(0.0)
    return (img / 255.0, np.array(pts, np.float32),
            np.array(vx, np.float32), np.array(vy, np.float32))


def quant(img):
    """按 thin_perc 的口径走一遍 uint8 rint 量化。"""
    return np.rint(np.clip(img, 0, 1) * 255.0).astype(np.uint8).astype(
        np.float32) / 255.0


def measure(gt, rd, pts, vx, vy):
    sign = np.ones(len(pts), np.float32)
    pg = RP.sample_profiles(gt, pts, vx, vy)
    pr = RP.sample_profiles(rd, pts, vx, vy)
    ag, fg, _ = RP.peak_and_fwhm(pg, sign)
    ar, fr, _ = RP.peak_and_fwhm(pr, sign)
    ok = (fg > 1e-6) & (ag > 1e-6)
    return dict(n=int(ok.sum()),
                fwhm_gt=float(np.median(fg[ok])),
                fwhm_rd=float(np.median(fr[ok])),
                swell=float(np.median(fr[ok] / fg[ok])),
                amp_keep=float(np.median(ar[ok] / ag[ok])))


def run_width(width):
    gt, pts, vx, vy = synth(width=width)
    gtq = quant(gt)
    rows = []

    def add(tag, rd):
        r = measure(gtq, quant(rd), pts, vx, vy)
        r["case"] = tag
        rows.append(r)
        return r

    add("ref", gt)
    for k in (0.9, 0.8, 0.7, 0.6):
        add("N_atten_k%.1f" % k, gt * k)
    for s in (0.5, 1.0, 2.0):
        add("P_blur_s%.1f" % s, cv2.GaussianBlur(gt, (0, 0), s))
    for s in (0.5, 1.0, 2.0):
        add("M_k0.7_blur_s%.1f" % s,
            cv2.GaussianBlur(gt, (0, 0), s) * 0.7)
    return rows


def main():
    res = {}
    for width in (2, 3, 5):
        res["w%d" % width] = run_width(width)
    # 判据
    verdict = {}
    for key, rows in res.items():
        d = {r["case"]: r for r in rows}
        n_dev = max(abs(d["N_atten_k%.1f" % k]["swell"] - 1.0)
                    for k in (0.9, 0.8, 0.7, 0.6))
        p_sw = [d["P_blur_s%.1f" % s]["swell"] for s in (0.5, 1.0, 2.0)]
        m_dev = max(abs(d["M_k0.7_blur_s%.1f" % s]["swell"] - p_sw[i])
                    for i, s in enumerate((0.5, 1.0, 2.0)))
        verdict[key] = dict(
            N_max_dev=round(n_dev, 5), N_pass=bool(n_dev < 0.01),
            P_swell=[round(v, 4) for v in p_sw],
            P_pass=bool(p_sw[0] > 1.01 and p_sw[0] < p_sw[1] < p_sw[2]),
            M_max_dev=round(m_dev, 5), M_pass=bool(m_dev < 0.02),
            amp_keep_atten=[round(d["N_atten_k%.1f" % k]["amp_keep"], 4)
                            for k in (0.9, 0.8, 0.7, 0.6)])
    out = dict(detail=res, verdict=verdict)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    for key, v in verdict.items():
        print("=== %s ===" % key)
        print("  N 阴性(纯衰减) 最大swell偏差 %.5f  %s"
              % (v["N_max_dev"], "PASS" if v["N_pass"] else "FAIL"))
        print("     同条件 amp_keep: %s  <- 对比项，不免疫则远离1"
              % v["amp_keep_atten"])
        print("  P 阳性(模糊) swell %s  %s"
              % (v["P_swell"], "PASS" if v["P_pass"] else "FAIL"))
        print("  M 混合 与纯模糊最大差 %.5f  %s"
              % (v["M_max_dev"], "PASS" if v["M_pass"] else "FAIL"))
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
