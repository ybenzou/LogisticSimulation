# ==== 模拟全局参数（可按需修改） ====

# 路网与仿真
SPEED_KMH_DEFAULT = 60.0
DT_S_DEFAULT = 0.2

# 时间轴
SIM_DAYS = 5
TRUCKS_PER_DAY = 5
DAY_SECONDS = 24 * 3600
SIM_START_EPOCH_S = 0

# —— 工作时间窗（所有车的出车时间都必须在这个窗口内）——
WORK_WINDOW_START_S = 9 * 3600     # 09:00
WORK_WINDOW_END_S   = 18 * 3600    # 18:00

# （旧的间隔配置即使保留也不会再用于排程）
DEPART_INTERVAL_MIN_S = 10 * 60
DEPART_INTERVAL_MAX_S = 40 * 60

# 卸货时间范围
UNLOAD_MIN_S = 15 * 60
UNLOAD_MAX_S = 45 * 60

# —— 场地容量 —— 
WP_CAPACITY = 10     # 韦竣可同时停靠的车位数
LT_CAPACITY = 1      # 蓝田只允许 1 车卸货

# 个体速度离散
SPEED_VARIATION_MIN = 0.85
SPEED_VARIATION_MAX = 1.15

# 兴趣点（lon, lat）
POI_START = {"name": "Jiangmen Jiangsheng Technology Industrial Park", "lon": 113.0820, "lat": 22.5820}
POI_WAYPOINT = {"name": "Hong Kong Wei Jun Engineering Transportation Co., Ltd.", "lon": 113.991175, "lat": 22.427691}
POI_END = {"name": "Lantian North Bus Terminal Rest Area", "lon": 114.2348, "lat": 22.3070}


# JIT 调度与队列容忍
ETA_NOISE_FRAC   = 0.10   # 行驶时间不确定性占比（预测标准差 = 10% * τ）
Z_EARLY          = 0.30   # 分位修正，越大越不易“太早到”
EARLY_SLACK_S    = 60.0   # 允许“稍早到”的容忍秒数
MAX_QUEUE_EARLY_S= 60.0  # 允许到站等待上限（秒），默认 15 分钟

# 速度调节枚举
SPEED_TUNE_MIN   = 0.90
SPEED_TUNE_MAX   = 1.10
SPEED_TUNE_STEPS = 5
W_EARLY          = 2.0    # 早到惩罚权重
W_SPEED          = 0.2    # 速度调节惩罚
