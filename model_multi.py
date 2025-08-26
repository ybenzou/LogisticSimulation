from mesa import Agent, Model
from mesa.time import BaseScheduler
from typing import List, Tuple, Optional, Dict
import math, random

from config_sim import (
    SPEED_KMH_DEFAULT, DT_S_DEFAULT,
    SIM_DAYS, TRUCKS_PER_DAY, DAY_SECONDS, SIM_START_EPOCH_S,
    WORK_WINDOW_START_S, WORK_WINDOW_END_S,
    UNLOAD_MIN_S, UNLOAD_MAX_S,
    WP_CAPACITY,
    SPEED_VARIATION_MIN, SPEED_VARIATION_MAX,
    POI_WAYPOINT
)

Coord = Tuple[float, float]  # (lon, lat)


# ------------------------
#   几何与插值工具
# ------------------------
def haversine(lon1, lat1, lon2, lat2) -> float:
    R = 6371000.0
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlmb/2)**2
    return 2 * R * math.asin(math.sqrt(a))

def bearing_deg(lon1, lat1, lon2, lat2) -> float:
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dlmb = math.radians(lon2 - lon1)
    y = math.sin(dlmb) * math.cos(phi2)
    x = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dlmb)
    brng = math.degrees(math.atan2(y, x))
    return (brng + 360.0) % 360.0

def seg_lengths_and_total(coords: List[Coord]):
    segs = []; total = 0.0
    for i in range(len(coords)-1):
        d = haversine(coords[i][0], coords[i][1], coords[i+1][0], coords[i+1][1])
        segs.append(d); total += d
    return segs, total

def interp_on_polyline(coords: List[Coord], segs: List[float], dist_m: float) -> Tuple[Coord, float]:
    """在 polyline 上按距离插值，返回 (lon,lat) 与该段的朝向。"""
    if not coords or len(coords) < 2:
        return ((coords[0] if coords else (0.0, 0.0)), 0.0)
    total = sum(segs) if segs else 0.0
    if dist_m <= 1e-6:
        p0, p1 = coords[0], coords[1]
        return p0, bearing_deg(p0[0], p0[1], p1[0], p1[1])
    if dist_m >= total - 1e-6:
        pn1, pn = coords[-2], coords[-1]
        return pn, bearing_deg(pn1[0], pn1[1], pn[0], pn[1])
    d = dist_m
    for i, sl in enumerate(segs):
        if d > sl:
            d -= sl; continue
        l1,a1 = coords[i]; l2,a2 = coords[i+1]
        f = d / max(sl, 1e-6)
        lon = l1 + (l2 - l1) * f; lat = a1 + (a2 - a1) * f
        br = bearing_deg(l1, a1, l2, a2)
        return (lon, lat), br
    pn1, pn = coords[-2], coords[-1]
    return pn, bearing_deg(pn1[0], pn1[1], pn[0], pn[1])


# ------------------------
#         Agent
# ------------------------
class TruckAgent(Agent):
    """
    两段路线：leg0（江门→韦竣） & leg1（韦竣→蓝田）
    流程：scheduled → leg0_enroute → wp_wait → leg1_enroute → unloading → done
    """
    def __init__(self, unique_id, model, depart_time_s: int, unload_time_s: int, speed_factor: float,
                 leg0: List[Coord], leg1: List[Coord], wp_coord: Coord):
        super().__init__(unique_id, model)
        self.leg0 = leg0
        self.leg1 = leg1
        self.wp_coord = wp_coord

        self.segs0, self.len0 = seg_lengths_and_total(leg0)
        self.segs1, self.len1 = seg_lengths_and_total(leg1)

        self.depart_time_s = depart_time_s
        self.unload_time_s = unload_time_s
        self.unload_left_s = unload_time_s

        self.status: str = "scheduled"
        self.speed_factor = speed_factor

        # 当前阶段的进度（米）
        self.dist0 = 0.0
        self.dist1 = 0.0

        # 韦竣等待元数据
        self.wp_arrived_at: Optional[float] = None
        self.wp_in_slot: bool = False

        # —— 新增：韦竣→蓝田阶段的速度微调（由调度器决定） —— #
        self.leg1_speed_mult: float = 1.0

    def advance0(self, dist_m: float):
        self.dist0 = min(self.len0, max(0.0, self.dist0 + dist_m))

    def advance1(self, dist_m: float):
        self.dist1 = min(self.len1, max(0.0, self.dist1 + dist_m))

    def get_state(self) -> Dict:
        if self.status == "scheduled":
            return {"status": "scheduled"}

        if self.status == "leg0_enroute":
            pos, br = interp_on_polyline(self.leg0, self.segs0, self.dist0)
            prog = (self.dist0) / max(self.len0 + self.len1, 1e-6)
            return {"status":"enroute","lon":pos[0],"lat":pos[1],"bearing":br,"progress":prog}

        if self.status == "wp_wait":
            lon, lat = self.wp_coord
            br = 0.0
            prog = self.len0 / max(self.len0 + self.len1, 1e-6)
            return {"status":"waiting","lon":lon,"lat":lat,"bearing":br,"progress":prog}

        if self.status == "leg1_enroute":
            pos, br = interp_on_polyline(self.leg1, self.segs1, self.dist1)
            prog = (self.len0 + self.dist1) / max(self.len0 + self.len1, 1e-6)
            return {"status":"enroute","lon":pos[0],"lat":pos[1],"bearing":br,"progress":prog}

        if self.status in ("unloading","done"):
            lon, lat = self.leg1[-1]
            br = 0.0
            prog = 1.0
            return {"status": self.status, "lon": lon, "lat": lat, "bearing": br, "progress": prog}

        return {"status": self.status}


# ------------------------
#         Model
# ------------------------
class TransportModelMulti(Model):
    def __init__(self):
        super().__init__()
        self.schedule = BaseScheduler(self)
        self.speed_kmh: float = SPEED_KMH_DEFAULT
        self.dt_s: float = DT_S_DEFAULT

        # 路线集合
        self.leg0_options: List[List[Coord]] = []  # [leg0_base, leg0_hzmb?]
        self.leg1_options: List[List[Coord]] = []  # [leg1_base, ...alts]
        self.wp_coord: Coord = (POI_WAYPOINT["lon"], POI_WAYPOINT["lat"])

        self.agents: List[TruckAgent] = []
        self.sim_time_s: float = SIM_START_EPOCH_S

    # ---- 工具（带兜底配置） ----
    def _cfg(self, name, default):
        """从 config_sim 取参数；不存在则用默认值。"""
        try:
            from config_sim import __dict__ as C
            return C.get(name, default)
        except Exception:
            return default

    def _route_total_len(self, coords: List[Coord]) -> float:
        if not coords or len(coords) < 2: return 0.0
        total = 0.0
        for i in range(len(coords)-1):
            l1,a1 = coords[i]; l2,a2 = coords[i+1]
            total += haversine(l1,a1,l2,a2)
        return total

    def _predict_leg1_tt(self, ag: "TruckAgent", leg1: List[Coord], speed_mult: float, v_base: float) -> float:
        """预测从韦竣到蓝田的旅行时间（秒）"""
        L = self._route_total_len(leg1)
        v = max(0.1, v_base * max(0.1, ag.speed_factor * speed_mult))  # 防 0
        return L / v

    def _current_pipeline_free_time(self) -> float:
        """
        预测服务台的“可用时间” T_free：把已承诺车辆（unloading + leg1_enroute）按 ETA 排队模拟。
        - unloading: 其服务剩余时间 = unload_left_s
        - enroute:   到达后服务时间 = 该车的 unload_time_s
        """
        now = self.sim_time_s
        # 收集已承诺的入场任务 (eta, service_time)
        jobs: List[Tuple[float, float]] = []

        v_base = self.speed_kmh * 1000.0 / 3600.0
        for a in self.agents:
            if a.status == "unloading":
                eta = now  # 已经在台面上
                svc = max(0.0, a.unload_left_s)
                jobs.append((eta, svc))
            elif a.status == "leg1_enroute":
                # 预测剩余旅行时间 + 到站后卸货时间
                L_left = max(0.0, a.len1 - a.dist1)
                v_mps = v_base * a.speed_factor * getattr(a, "leg1_speed_mult", 1.0)
                tt = L_left / max(v_mps, 0.1)
                eta = now + tt
                svc = float(a.unload_time_s)
                jobs.append((eta, svc))

        # 按 ETA 排序并模拟先到先服务
        jobs.sort(key=lambda x: x[0])
        t_free = now
        for eta, svc in jobs:
            start = max(eta, t_free)
            t_free = start + svc
        return t_free

    def _choose_leg1_plan(self, candidates: List["TruckAgent"], v_base: float) -> Optional[Tuple["TruckAgent", List[Coord], float, float]]:
        """
        从候选车中选择一个（车、路线、速度调整）组合。
        返回 (agent, leg1_coords, speed_mult, eta_abs_time) 或 None
        启发式：贪心 + 离散速度搜索 + 路线枚举 + 分位修正的 JIT 代价最小化。
        """
        if not candidates or not self.leg1_options:
            return None

        # —— 目标时间改为“管道空闲时间” —— #
        T_target = self._current_pipeline_free_time()

        SPEED_TUNE_MIN   = self._cfg("SPEED_TUNE_MIN", 0.90)
        SPEED_TUNE_MAX   = self._cfg("SPEED_TUNE_MAX", 1.10)
        SPEED_TUNE_STEPS = max(2, int(self._cfg("SPEED_TUNE_STEPS", 5)))
        ETA_NOISE_FRAC   = self._cfg("ETA_NOISE_FRAC", 0.10)
        Z_EARLY          = self._cfg("Z_EARLY", 0.30)
        W_EARLY          = self._cfg("W_EARLY", 2.0)
        W_SPEED          = self._cfg("W_SPEED", 0.2)

        if SPEED_TUNE_STEPS <= 2:
            tunes = [SPEED_TUNE_MIN, SPEED_TUNE_MAX]
        else:
            step = (SPEED_TUNE_MAX - SPEED_TUNE_MIN) / (SPEED_TUNE_STEPS - 1)
            tunes = [SPEED_TUNE_MIN + i*step for i in range(SPEED_TUNE_STEPS)]

        best = None
        best_cost = float("inf")

        for ag in candidates:
            for leg1 in self.leg1_options:
                L = self._route_total_len(leg1)
                if L <= 1.0:
                    continue
                for sm in tunes:
                    tau = self._predict_leg1_tt(ag, leg1, sm, v_base)  # 旅行时间
                    sigma = ETA_NOISE_FRAC * tau
                    T_prime = T_target - Z_EARLY * sigma  # 分位修正

                    eta = self.sim_time_s + tau
                    early_pen = max(0.0, T_target - eta)  # 若早到，等在工地口的秒数
                    cost = abs(eta - T_prime) + W_EARLY * early_pen + W_SPEED * (sm - 1.0)**2

                    if cost < best_cost:
                        best_cost = cost
                        best = (ag, leg1, sm, eta)

        return best

    # ---- 主路线切分 ----
    def _split_base(self, full: List[Coord]) -> Tuple[List[Coord], List[Coord]]:
        """将主路线切分为 leg0_base & leg1_base（按离韦竣最近的顶点切），并把切点对齐 wp 坐标。"""
        if len(full) < 3:
            return full[:], full[:]
        tx, ty = self.wp_coord
        best_i, best_d = 1, float("inf")
        for i, (lx, ly) in enumerate(full):
            d = haversine(lx, ly, tx, ty)
            if d < best_d:
                best_d = d; best_i = i
        best_i = max(1, min(best_i, len(full)-2))
        leg0 = full[:best_i+1]
        leg1 = full[best_i:]
        leg0[-1] = (tx, ty)
        leg1[0]  = (tx, ty)
        return leg0, leg1

    def set_routes(self, base_full: List[Coord], leg0_hzmb: Optional[List[Coord]]=None, leg1_alts: Optional[List[List[Coord]]]=None):
        leg0_base, leg1_base = self._split_base(base_full)
        self.leg0_options = [leg0_base]
        if leg0_hzmb and len(leg0_hzmb) >= 2:
            if leg0_hzmb[-1] != self.wp_coord:
                leg0_hzmb = leg0_hzmb[:-1] + [self.wp_coord]
            self.leg0_options.append(leg0_hzmb)

        self.leg1_options = [leg1_base]
        if leg1_alts:
            for alt in leg1_alts:
                if alt and len(alt) >= 2:
                    if alt[0] != self.wp_coord:
                        alt = [self.wp_coord] + alt[1:]
                    self.leg1_options.append(alt)

    def set_params(self, speed_kmh: Optional[float]=None, dt_s: Optional[float]=None):
        if speed_kmh is not None and speed_kmh > 0: self.speed_kmh = speed_kmh
        if dt_s is not None and dt_s > 0: self.dt_s = dt_s

    # ---- 生成排程 ----
    def build_schedule(self):
        self.agents.clear(); self.schedule = BaseScheduler(self); self.sim_time_s = SIM_START_EPOCH_S
        uid = 1
        for day in range(SIM_DAYS):
            # 在 09:00–18:00 窗口内采样 TRUCKS_PER_DAY 个出车时间
            ts = sorted(random.uniform(WORK_WINDOW_START_S, WORK_WINDOW_END_S) for _ in range(TRUCKS_PER_DAY))
            for t in ts:
                depart = int(day * DAY_SECONDS + t)
                unload = int(random.uniform(UNLOAD_MIN_S, UNLOAD_MAX_S))
                sf = random.uniform(SPEED_VARIATION_MIN, SPEED_VARIATION_MAX)

                leg0 = random.choice(self.leg0_options) if self.leg0_options else []
                leg1 = random.choice(self.leg1_options) if self.leg1_options else []

                ag = TruckAgent(uid, self, depart, unload, sf, leg0, leg1, self.wp_coord)
                self.agents.append(ag); self.schedule.add(ag); uid += 1

    # ---- 主循环 ----
    def step(self):
        self.sim_time_s += self.dt_s
        v_base = self.speed_kmh * 1000.0 / 3600.0

        # 1) 车辆自身推进
        for ag in self.agents:
            if ag.status == "scheduled" and self.sim_time_s >= ag.depart_time_s:
                ag.status = "leg0_enroute"

            if ag.status == "leg0_enroute":
                ag.advance0(v_base * ag.speed_factor * self.dt_s)
                if ag.dist0 >= ag.len0 - 1e-6:
                    ag.dist0 = ag.len0
                    ag.status = "wp_wait"
                    ag.wp_arrived_at = self.sim_time_s
                    ag.wp_in_slot = False  # 由下面的分配逻辑决定

            elif ag.status == "leg1_enroute":
                v_mps = v_base * ag.speed_factor * getattr(ag, "leg1_speed_mult", 1.0)
                ag.advance1(v_mps * self.dt_s)
                if ag.dist1 >= ag.len1 - 1e-6:
                    ag.dist1 = ag.len1
                    ag.status = "unloading"

            elif ag.status == "unloading":
                ag.unload_left_s -= self.dt_s
                if ag.unload_left_s <= 0:
                    ag.status = "done"

        # 2) 韦竣停车位分配
        waiting = [a for a in self.agents if a.status == "wp_wait"]
        waiting.sort(key=lambda a: (a.wp_arrived_at if a.wp_arrived_at is not None else 1e18, a.unique_id))
        for i, ag in enumerate(waiting):
            ag.wp_in_slot = (i < WP_CAPACITY)

        # 3) 管道式放行：允许“多辆在途”，但要控制到站等待不超过阈值
        candidates = [a for a in self.agents if a.status == "wp_wait" and a.wp_in_slot]
        candidates.sort(key=lambda a: (a.wp_arrived_at if a.wp_arrived_at is not None else 1e18, a.unique_id))

        if candidates:
            plan = self._choose_leg1_plan(candidates, v_base)
            if plan is not None:
                ag, leg1, sm, eta = plan
                T_free = self._current_pipeline_free_time()

                EARLY_SLACK_S     = self._cfg("EARLY_SLACK_S", 60.0)     # “刚好/稍早到”的容忍
                MAX_QUEUE_EARLY_S = self._cfg("MAX_QUEUE_EARLY_S", 15*60.0)  # 允许到站等待上限（秒）

                # 两种可接受情形：
                # A) 几乎 JIT：eta ≥ T_free - EARLY_SLACK_S
                # B) 提前到也行，但等待 ≤ MAX_QUEUE_EARLY_S（满足你提出的“可继续发车”）
                if (eta >= T_free - EARLY_SLACK_S) or ((T_free - eta) <= MAX_QUEUE_EARLY_S):
                    ag.leg1 = leg1[:]
                    ag.segs1, ag.len1 = seg_lengths_and_total(ag.leg1)
                    ag.leg1_speed_mult = sm
                    ag.status = "leg1_enroute"
                    ag.wp_in_slot = False
                # 否则：过早，先别放，下一步再评估

        self.schedule.step()

    # ---- 前端读取状态 ----
    def snapshot(self) -> Dict:
        trucks = []
        for ag in self.agents:
            st = ag.get_state()
            st.update({
                "id": ag.unique_id,
                "depart_time_s": ag.depart_time_s,
                "unload_time_s": ag.unload_time_s,
                "speed_factor": ag.speed_factor,
            })
            trucks.append(st)
        return {
            "sim_time_s": self.sim_time_s,
            "speed_kmh": self.speed_kmh,
            "dt_s": self.dt_s,
            "trucks": trucks
        }
