# -*- coding: utf-8 -*-
"""
批量仿真（200天×5车=1000辆），使用“带惩罚的 L1 代价函数”进行 JIT 调度。
- 每日 Avg / P50 / P90 统计并画图、导出 CSV
- 导出每车完整调度日志 dispatch_log.csv
- 尽量减少 Mapbox 调用：优先 routes_cache.json；支持 OFFLINE_ONLY（来自 batch_settings.py）

依赖：numpy, pandas, matplotlib
首轮（需要构建缓存时）：requests
"""

import os, json, time, random
from typing import List, Tuple, Optional, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 读取本地设置（不要求命令行环境变量）
try:
    import batch_settings as BS
    MAPBOX_TOKEN = getattr(BS, "MAPBOX_TOKEN", "").strip()
    OFFLINE_ONLY = bool(getattr(BS, "OFFLINE_ONLY", False))
except Exception:
    # 若没有配置文件，再回退到环境变量（可选）
    MAPBOX_TOKEN = os.environ.get("MAPBOX_TOKEN", "").strip()
    OFFLINE_ONLY = os.environ.get("OFFLINE_ONLY", "").strip() == "1"

from model import TransportModelMulti, haversine
import config_sim as C

# -----------------------
# 基本配置（从 config_sim 兜底）
# -----------------------
SIM_DAYS         = 200
TRUCKS_PER_DAY   = 5
SPEED_KMH        = getattr(C, "SPEED_KMH_DEFAULT", 60.0)
DAY_SECONDS      = getattr(C, "DAY_SECONDS", 24*3600)
WORK_START       = getattr(C, "WORK_WINDOW_START_S", 9*3600)
WORK_END         = getattr(C, "WORK_WINDOW_END_S", 18*3600)
UNLOAD_MIN_S     = getattr(C, "UNLOAD_MIN_S", 600)
UNLOAD_MAX_S     = getattr(C, "UNLOAD_MAX_S", 1800)
SF_MIN           = getattr(C, "SPEED_VARIATION_MIN", 0.9)
SF_MAX           = getattr(C, "SPEED_VARIATION_MAX", 1.1)

# 代价/调度相关
ETA_NOISE_FRAC   = getattr(C, "ETA_NOISE_FRAC", 0.10)   # σ = frac * τ
Z_EARLY          = getattr(C, "Z_EARLY", 0.30)          # T' = T - Z * σ
EARLY_SLACK_S    = getattr(C, "EARLY_SLACK_S", 60.0)    # “明显过早”的阈值（秒）
SPEED_TUNE_MIN   = getattr(C, "SPEED_TUNE_MIN", 0.90)
SPEED_TUNE_MAX   = getattr(C, "SPEED_TUNE_MAX", 1.10)
SPEED_TUNE_STEPS = getattr(C, "SPEED_TUNE_STEPS", 5)
W_EARLY          = getattr(C, "W_EARLY", 2.0)
W_SPEED          = getattr(C, "W_SPEED", 0.2)

# 韦竣坐标（与你后端一致）
WP_LON, WP_LAT = C.POI_WAYPOINT["lon"], C.POI_WAYPOINT["lat"]

ROUTE_CACHE_PATH = "routes_cache.json"

# -----------------------
# 工具：路线长度（米）
# -----------------------
def route_length(coords: List[Tuple[float,float]]) -> float:
    if not coords or len(coords) < 2: return 0.0
    total = 0.0
    for i in range(len(coords)-1):
        l1,a1 = coords[i]; l2,a2 = coords[i+1]
        total += haversine(l1,a1,l2,a2)
    return total

# -----------------------
# 路线构建/缓存（尽量少调 Mapbox）
# -----------------------
def load_routes_from_cache() -> Optional[Dict]:
    if not os.path.exists(ROUTE_CACHE_PATH):
        return None
    with open(ROUTE_CACHE_PATH, "r", encoding="utf-8") as f:
        print("[routes] 使用缓存 routes_cache.json")
        return json.load(f)

def save_routes_to_cache(data: Dict):
    with open(ROUTE_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print("[routes] 已缓存至 routes_cache.json")

def build_all_routes_online() -> Dict:
    if not MAPBOX_TOKEN:
        raise RuntimeError("未在 batch_settings.py 中设置 MAPBOX_TOKEN，无法在线构建路线。")
    import requests  # 仅在线构建时才导入

    def mapbox_directions(coords: List[Tuple[float, float]]) -> Optional[Dict]:
        path = ";".join([f"{lon:.6f},{lat:.6f}" for lon,lat in coords])
        url = f"https://api.mapbox.com/directions/v5/mapbox/driving-traffic/{path}"
        params = dict(geometries="geojson", overview="full", access_token=MAPBOX_TOKEN)
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        j = r.json()
        if not j.get("routes"):
            return None
        return j["routes"][0]["geometry"]

    # 尝试从本地后端拿 POIs；失败就用占位（请替换为你真实起终点）
    try:
        r = requests.get("http://127.0.0.1:5000/pois", timeout=3)
        d = r.json()
        assert d.get("ok")
        pois = d["pois"]
        start_lon, start_lat = float(pois[0]["lon"]), float(pois[0]["lat"])
        end_lon, end_lat     = float(pois[2]["lon"]), float(pois[2]["lat"])
    except Exception:
        start_lon, start_lat = 113.0820, 22.5730   # TODO: 换成你的“江门江盛科技产业园”
        end_lon,   end_lat   = 114.2372, 22.3067   # TODO: 换成你的“蓝田北巴士总站休憩处”

    wp_lon, wp_lat = WP_LON, WP_LAT

    print("[routes] 在线构建：主路线")
    base = mapbox_directions([(start_lon,start_lat),(wp_lon,wp_lat),(end_lon,end_lat)])

    HZMB_ZHUHAI = (113.577903, 22.207450)
    print("[routes] 在线构建：HZMB（江门→珠海口岸→韦竣）")
    leg0_hzmb = mapbox_directions([(start_lon,start_lat), HZMB_ZHUHAI, (wp_lon,wp_lat)])

    # 5 条香港段 via（与你前端一致）
    TL_TUNNEL    = (114.0608,   22.3950)
    TSING_SHA    = (114.175822, 22.375839)
    TM_ROAD      = (114.0159,   22.3625)
    CHING_CHEUNG = (114.144664, 22.340210)
    LUNG_CHEUNG  = (114.1800,   22.3436)
    CWB_RD       = (114.20981,  22.33391)
    SAU_MAU_PING = (114.232064, 22.319586)
    LIN_TAK      = (114.234744, 22.310360)
    KWONG_TIN    = (114.2412,   22.3025)
    ON_TIN_ST    = (114.2353,   22.3075)
    TSUEN_WAN    = (114.11329,  22.37137)
    W_KOW_CORR   = (114.1628,   22.3207)
    E_KOW_CORR   = (114.1875,   22.315556)
    KTBYPASS     = (114.213056, 22.316111)
    LEI_YUE_MUN  = (114.234722, 22.303889)
    KO_CHIU      = (114.240371, 22.295205)

    via_sets = [
        [TL_TUNNEL, TSING_SHA],  # 1) 青朗 → 青沙
        [TM_ROAD, LUNG_CHEUNG],  # 2) 屯门 → 龙翔
        [TL_TUNNEL, LUNG_CHEUNG],# 3) 青朗 → 龙翔
        [TM_ROAD, TSUEN_WAN, CHING_CHEUNG, LUNG_CHEUNG, CWB_RD, SAU_MAU_PING, LIN_TAK, KWONG_TIN, ON_TIN_ST], # 4)
        [TSUEN_WAN, W_KOW_CORR, E_KOW_CORR, KTBYPASS, LEI_YUE_MUN, KO_CHIU, KWONG_TIN, ON_TIN_ST]              # 5)
    ]
    alts = []
    for i, via in enumerate(via_sets, 1):
        print(f"[routes] 在线构建：HK 备选 {i}")
        try:
            g = mapbox_directions([(wp_lon,wp_lat), *via, (end_lon,end_lat)])
            if g: alts.append(g)
        except Exception:
            pass

    data = dict(
        base_full=base["coordinates"],
        leg0_hzmb=(leg0_hzmb["coordinates"] if leg0_hzmb else None),
        leg1_alts=[g["coordinates"] for g in alts]
    )
    return data

def load_or_build_routes() -> Dict:
    # 先尝试缓存
    data = load_routes_from_cache()
    if data is not None:
        return data
    # 强制离线则报错
    if OFFLINE_ONLY:
        raise RuntimeError("OFFLINE_ONLY=True 且缺少 routes_cache.json，无法运行。请先把 OFFLINE_ONLY 设为 False 以联网构建缓存。")
    # 在线构建一次并缓存
    print("[routes] 缓存缺失，尝试在线构建...")
    data = build_all_routes_online()
    save_routes_to_cache(data)
    return data

# -----------------------
# 代价函数 & 组合搜索
# -----------------------
def speed_grid():
    if SPEED_TUNE_STEPS <= 2:
        return [SPEED_TUNE_MIN, SPEED_TUNE_MAX]
    step = (SPEED_TUNE_MAX - SPEED_TUNE_MIN) / (SPEED_TUNE_STEPS - 1)
    return [SPEED_TUNE_MIN + i*step for i in range(SPEED_TUNE_STEPS)]

def choose_best_plan_for_ready(
    ready: List[dict],
    leg1_lengths_m: List[float],
    now: float, T_free: float,
    v_base: float
):
    """
    代价：| (now+τ) - T' | + W_early * max(0, T_free - (now+τ)) + W_speed*(sm-1)^2
    其中 T' = T_free - Z_EARLY * σ, σ = ETA_NOISE_FRAC * τ
    返回：(idx_ready, route_idx, speed_mult, tau, cost, early_seconds)
    """
    if not ready: return None
    tunes = speed_grid()
    best, best_cost = None, 1e18

    for i, tr in enumerate(ready):
        sf = tr["sf"]
        for ridx, L in enumerate(leg1_lengths_m):
            if L <= 1.0: 
                continue
            for sm in tunes:
                v = max(0.1, v_base * max(0.1, sf * sm))
                tau = L / v
                sigma = ETA_NOISE_FRAC * tau
                T_prime = T_free - Z_EARLY * sigma
                eta = now + tau
                early = max(0.0, T_free - eta)
                cost = abs(eta - T_prime) + W_EARLY * early + W_SPEED * (sm - 1.0)**2
                if cost < best_cost:
                    best_cost = cost
                    best = (i, ridx, sm, tau, cost, early)
    return best

# -----------------------
# 主过程：事件驱动批量仿真
# -----------------------
def run_batch_cost():
    routes = load_or_build_routes()

    # 用模型保证 base_full 的切分点与 wp 精准一致
    M = TransportModelMulti()
    M.set_routes(
        base_full=routes["base_full"],
        leg0_hzmb=routes["leg0_hzmb"],
        leg1_alts=routes["leg1_alts"],
    )
    leg0_options = M.leg0_options
    leg1_options = M.leg1_options
    assert leg0_options and leg1_options

    # 预计算长度（米），后续不再遍历坐标
    leg0_lengths_m = [route_length(r) for r in leg0_options]
    leg1_lengths_m = [route_length(r) for r in leg1_options]

    v_base = SPEED_KMH * 1000.0 / 3600.0
    rng = random.Random(42)

    # 生成所有车：出发时间、到达韦竣 arr_wp（leg0 随机主/HZMB）
    trucks_all = []
    uid = 1
    for day in range(SIM_DAYS):
        ts = sorted(rng.uniform(WORK_START, WORK_END) for _ in range(TRUCKS_PER_DAY))
        for t in ts:
            depart = day*DAY_SECONDS + int(t)
            unload = int(rng.uniform(UNLOAD_MIN_S, UNLOAD_MAX_S))
            sf = rng.uniform(SF_MIN, SF_MAX)
            k = rng.randrange(len(leg0_options))
            L0 = leg0_lengths_m[k]
            tt0 = L0 / max(0.1, v_base*sf)
            arr_wp = depart + tt0
            trucks_all.append(dict(
                id=uid, day=day, depart=depart, sf=sf, unload=unload, arr_wp=arr_wp, leg0_idx=k
            ))
            uid += 1

    # 事件驱动调度
    trucks_all.sort(key=lambda x: (x["arr_wp"], x["id"]))
    not_arrived = trucks_all[:]   # 未到达
    ready: List[dict] = []        # 已到达韦竣
    dispatched: List[dict] = []   # 已发（含决策与 cost）

    now = not_arrived[0]["arr_wp"] if not_arrived else 0.0
    T_free = now  # 服务台“预测空闲时间”

    while ready or not_arrived:
        # 1) 拉入所有 arr_wp <= now 的车辆
        while not_arrived and not_arrived[0]["arr_wp"] <= now + 1e-9:
            ready.append(not_arrived.pop(0))

        if not ready:
            if not_arrived:
                now = max(now, not_arrived[0]["arr_wp"])
                continue
            else:
                break

        # 2) 搜索 ready 集合里的最优（车,路线,速度）组合
        plan = choose_best_plan_for_ready(ready, leg1_lengths_m, now, T_free, v_base)
        if plan is None:
            if not_arrived:
                now = max(now, not_arrived[0]["arr_wp"])
                continue
            else:
                break

        idx_ready, ridx, sm, tau, cost, early = plan

        # 3) 若明显过早（early > EARLY_SLACK_S），本轮暂缓，等待下一事件
        if early > EARLY_SLACK_S:
            if not_arrived:
                now = max(now, not_arrived[0]["arr_wp"])
                continue
            else:
                # 没新到达就把 now 向前推，避免停滞（用“最慢方案”估一个下界）
                tau_max = 0.0
                for tr in ready:
                    Lmax = max(leg1_lengths_m) if leg1_lengths_m else 0.0
                    vmin = max(0.1, v_base * max(0.1, tr["sf"] * SPEED_TUNE_MIN))
                    tau_max = max(tau_max, (Lmax / vmin) if Lmax>0 else 0.0)
                now = max(now, (T_free - EARLY_SLACK_S) - tau_max + 1.0)
                continue

        # 4) 发车：记录决策，更新服务台窗口
        tr = ready.pop(idx_ready)
        eta = now + tau
        start_service = max(eta, T_free)
        finish = start_service + tr["unload"]
        T_free = finish

        tr.update(dict(
            route_idx=ridx, speed_mult=sm, tau=tau,
            decision_time=now, eta=eta,
            start_service=start_service, finish=finish,
            cost=cost, early_seconds=early
        ))
        dispatched.append(tr)

        # 同一 now 若还有 ready 则继续循环

    # 统计：每日 Avg / P50 / P90
    per_day_costs: Dict[int, List[float]] = {}
    for tr in dispatched:
        per_day_costs.setdefault(tr["day"], []).append(tr["cost"])

    rows = []
    for d in range(SIM_DAYS):
        arr = per_day_costs.get(d, [])
        n = len(arr)
        if n:
            arr_np = np.array(arr, dtype=float)
            avg = float(arr_np.mean())
            p50 = float(np.percentile(arr_np, 50))
            p90 = float(np.percentile(arr_np, 90))
        else:
            avg = p50 = p90 = 0.0
        rows.append(dict(day=d+1, n=n, avg_cost=avg, p50_cost=p50, p90_cost=p90))

    df = pd.DataFrame(rows)
    df.to_csv("cost_per_day.csv", index=False, encoding="utf-8-sig")
    print("已保存 cost_per_day.csv")

    # 画图：Avg / P50 / P90
    plt.figure(figsize=(10,4))
    plt.plot(df["day"].values, df["avg_cost"].values, marker="o", label="Avg")
    plt.plot(df["day"].values, df["p50_cost"].values, marker="s", label="P50")
    plt.plot(df["day"].values, df["p90_cost"].values, marker="^", label="P90")
    plt.xlabel("Day")
    plt.ylabel("Daily Cost")
    plt.title("Daily Scheduling Cost (Avg / P50 / P90)")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("cost_per_day.png", dpi=160)
    print("已保存 cost_per_day.png")

    # 导出每车完整日志
    log_cols = ["id","day","depart","arr_wp","decision_time","route_idx","speed_mult","tau",
                "eta","start_service","finish","unload","sf","leg0_idx","cost","early_seconds"]
    log_df = pd.DataFrame([{k: tr.get(k, None) for k in log_cols} for tr in dispatched])
    log_df.sort_values(["day","id"], inplace=True)
    log_df.to_csv("dispatch_log.csv", index=False, encoding="utf-8-sig")
    print("已保存 dispatch_log.csv")

    return df, log_df


if __name__ == "__main__":
    t0 = time.time()
    df, log_df = run_batch_cost()
    print(df.head())
    print(f"Done in {time.time()-t0:.2f}s")
