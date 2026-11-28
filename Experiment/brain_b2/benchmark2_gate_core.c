/*
 * benchmark2_core.c - Benchmark-2 核心实现
 * 两关节虚拟臂到达
 *
 * 架构：
 *   目标位置(x,y) → 2D 高斯群体编码(N个) → 隐藏层 → 运动层1(ω1,群体解码)
 *                                              → 运动层2(ω2,群体解码)
 *   ω1,ω2 → 两关节臂物理模拟 → 末端 → reward = 1 - dist/max_dist
 */

#include "benchmark2_gate_core.h"

/* ============================================================
 * 工具
 * ============================================================ */
static unsigned int g_rand = 12345;
static inline double r_u(void) {
    g_rand = g_rand * 1103515245 + 12345;
    return (double)((g_rand >> 16) & 0x7FFF) / 32767.0;
}
static inline double r_gauss(double m, double s) {
    double u1 = r_u(); if (u1 < 1e-10) u1 = 1e-10;
    return m + s * sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * r_u());
}
static inline double clamp2(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* 突触数组容量保障：任何写入前调用，容量不足时 realloc 扩容。
 * 返回 0 成功；-1 表示分配失败（调用者应清理并返回错误）。 */
#define SYN_CAP_HARD_LIMIT 20000000
static int ensure_synapse_capacity(NetworkState2* net, int needed) {
    if (needed < 0 || needed > SYN_CAP_HARD_LIMIT) return -1;
    if (needed <= net->synapse_capacity) return 0;
    int newcap = net->synapse_capacity > 0 ? net->synapse_capacity : 1024;
    while (newcap < needed) {
        if (newcap > SYN_CAP_HARD_LIMIT / 2) { newcap = needed; break; }
        newcap *= 2;
    }
    Synapse2* p = (Synapse2*)realloc(net->synapses, (size_t)newcap * sizeof(Synapse2));
    if (!p) return -1;
    net->synapses = p;
    net->synapse_capacity = newcap;
    return 0;
}

/* v18（B2-struct）：共激活统计缓冲按需分配（[input+hidden] × [motor]，饱和 uint16）。
 * struct_mode=0 时永不调用 ⇒ 默认路径零内存、零读写。返回 0 成功。 */
static int struct_ensure_coact(NetworkState2* net) {
    if (net->coact) return 0;
    int rows = net->input_count + net->hidden_count;
    int cols = net->motor1_count + net->motor2_count;
    if (rows <= 0 || cols <= 0) return -1;
    net->coact = (unsigned short*)calloc((size_t)rows * (size_t)cols, sizeof(unsigned short));
    if (!net->coact) return -1;
    net->coact_rows = rows;
    net->coact_cols = cols;
    return 0;
}

/* 中位数（会就地排序，调用者传副本） */
static int struct_cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}
static double median_inplace(double* v, int n) {
    if (n <= 0) return 0.0;
    qsort(v, (size_t)n, sizeof(double), struct_cmp_double);
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int struct_cmp_int(const void* a, const void* b) {
    int x = *(const int*)a, y = *(const int*)b;
    return (x > y) - (x < y);
}

/* 候选 (pre_id, score)：按 score 降序，score 相同则 pre 升序（保证确定性） */
typedef struct { int pre; double score; } StructCand;
static int struct_cmp_cand(const void* a, const void* b) {
    const StructCand* x = (const StructCand*)a;
    const StructCand* y = (const StructCand*)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return (x->pre > y->pre) - (x->pre < y->pre);
}

/* ============================================================
 * 两关节臂物理
 * ============================================================ */
/* EMA 平滑状态（全局，便于 episode 重置时清零） */
static double g_ema_o1 = 0.0, g_ema_o2 = 0.0;
void net2_reset_ema(void) { g_ema_o1 = 0.0; g_ema_o2 = 0.0; }

/* v25（B2-startpose）：起始位形扰动的独立 RNG 流，仿 g_het_rand。
 * 不消耗主 g_rand ⇒ start_jitter=0 时旧路径逐位不变。
 * 静态种子固定 → 每次进程、每个 seed 得到同一组起点扰动（确定性、可按 seed 复现对比）。 */
static unsigned int g_start_rand = 0u;
static inline double start_u(void) {
    g_start_rand = g_start_rand * 1664525u + 1013904223u;
    return (double)((g_start_rand >> 8) & 0xFFFFFF) / 16777216.0;
}
/* 由主 seed 派生一个固定起点种子，避免不同 seed 用同一组扰动。 */
static void start_seed(unsigned int master) { g_start_rand = master ^ 0x5A17C0DEu; }

/* ============================================================
 * v6 异构群体编码：独立于主 RNG，避免打开 hetero_* 时
 * 消耗 g_rand 而污染 A/B 对照的随机序列。
 * ============================================================ */
static unsigned int g_het_rand = 20261111u;
static inline double het_u(void) {
    g_het_rand = g_het_rand * 1664525u + 1013904223u;
    return (double)((g_het_rand >> 8) & 0xFFFFFF) / 16777216.0;
}
static inline double het_gauss(void) {
    double u1 = het_u(), u2 = het_u();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void gate_sync_from_decay(NetworkState2* net);

/* 只扰动运动层。三个 sigma 全为 0 时结果 = 旧版逐位一致。
 * 膜时间常数取对数正态、阈值取高斯、调谐宽度取对数正态，
 * 偏好角速度保持均匀覆盖并加微抖动。 */
static void apply_heterogeneity(NetworkState2* net) {
    if (!net || !net->neurons) return;
    HyperParams2* hp = &net->hp;
    g_het_rand = 20261111u;          /* 固定种子：每次调用得到同一组异质参数 */
    int m1_base = net->input_count + net->hidden_count;
    int m2_base = m1_base + net->motor1_count;
    for (int layer = 0; layer < 2; layer++) {
        int base = (layer == 0) ? m1_base : m2_base;
        int cnt  = (layer == 0) ? net->motor1_count : net->motor2_count;
        for (int i = 0; i < cnt; i++) {
            Neuron2* n = &net->neurons[base + i];
            double base_pref = -0.5 + 1.0 * (double)i / (double)(cnt - 1);
            double f = (hp->hetero_tau > 0.0) ? exp(het_gauss() * hp->hetero_tau) : 1.0;
            n->membrane_decay = clamp2(1.0 - (1.0 - MEMBRANE_DECAY) * f, 0.80, 0.995);
            n->spike_threshold = SPIKE_THRESHOLD
                + ((hp->hetero_thresh > 0.0) ? het_gauss() * hp->hetero_thresh : 0.0);
            n->tuning_width = (hp->hetero_tune > 0.0)
                ? clamp2(exp(het_gauss() * hp->hetero_tune), 0.4, 2.5) : 1.0;
            n->pref_omega = base_pref
                + ((hp->hetero_tune > 0.0) ? het_gauss() * 0.02 * hp->hetero_tune : 0.0);
        }
    }
    if (hp->gate_mode) gate_sync_from_decay(net);
}

/* R4（2026-11-28）：把门控 decay logit 同步为当前 membrane_decay。
 * 用于 hetero_* 改写膜时间常数后、以及 gate_mode 首次开启时，
 * 保证门控臂的初始前向与静态臂等价（d_j(0)=membrane_decay_j，g_j(0)=1）。 */
static void gate_sync_from_decay(NetworkState2* net) {
    if (!net || !net->gate_decay_logit || !net->neurons) return;
    for (int i = 0; i < net->neuron_count; i++) {
        double d = net->neurons[i].membrane_decay;
        if (d < 0.5) d = 0.5;
        if (d > 0.995) d = 0.995;
        net->gate_decay_logit[i] = log(d / (1.0 - d));
    }
}

/* R4c（2026-11-29，audit/b2_r4c_prereg_2026-11-29.md §2）：
 * 运动层逐神经元标量 RLS 前向模型 + 相对信用。只在训练 tick 调用。
 *   s_j ∈ {0,1}：本 tick 是否发放；Δd = d(t) − d(t−1)，d = |end − target|（arm_step 后观测）
 *   P ← P/λ_f; k = P·s/(1+P·s); m ← m + k(Δd − m·s); P ← P(1 − k·s)
 *   m̄ = mean m_j; a = mean|m_j − m̄| + 1e-9; q_j = clamp(−(m_j − m̄)/a, ±2)
 * 诊断：pred_err = mean_{s=1}|Δd − m_j| 的 ep 累计（与 q 的 min/mean/max/饱和）。 */
static void fwd_update_credit(NetworkState2* net) {
    const int m1b = net->input_count + net->hidden_count;
    const int ntot = net->neuron_count;
    double dx = net->arm.end_x - net->arm.target_x;
    double dy = net->arm.end_y - net->arm.target_y;
    double d = sqrt(dx * dx + dy * dy);
    double dd = d - net->fwd_prev_dist;
    net->fwd_prev_dist = d;
    double lam = net->hp.fwd_forget;
    if (!(lam > 0.5 && lam < 1.0)) lam = 0.999;
    double pred_sum = 0.0;
    int pred_n = 0;
    int i;
    for (i = m1b; i < ntot; i++) {
        double s = net->neurons[i].is_spiking ? 1.0 : 0.0;
        net->fwd_P[i] /= lam;
        double k = net->fwd_P[i] * s / (1.0 + net->fwd_P[i] * s);
        net->fwd_m[i] += k * (dd - net->fwd_m[i] * s);
        net->fwd_P[i] *= (1.0 - k * s);
        if (s > 0.0) { pred_sum += fabs(dd - net->fwd_m[i]); pred_n++; }
    }
    int nm = ntot - m1b;
    double mbar = 0.0, adev = 0.0, qabs = 0.0, qmin = 1e30, qmax = -1e30;
    int nsat = 0;
    if (nm > 0) {
        for (i = m1b; i < ntot; i++) mbar += net->fwd_m[i];
        mbar /= (double)nm;
        for (i = m1b; i < ntot; i++) adev += fabs(net->fwd_m[i] - mbar);
        adev = adev / (double)nm + 1e-9;
        for (i = m1b; i < ntot; i++) {
            double q = -(net->fwd_m[i] - mbar) / adev;
            if (q >  2.0) q =  2.0;
            if (q < -2.0) q = -2.0;
            net->fwd_q[i] = q;
            if (q < qmin) qmin = q;
            if (q > qmax) qmax = q;
            qabs += fabs(q);
            if (fabs(q) >= 1.999) nsat++;
        }
        net->fwd_ep_absq += qabs;
        net->fwd_ep_qn   += nm;
        net->fwd_ep_sat  += nsat;
        if (qmin < net->fwd_ep_qmin) net->fwd_ep_qmin = qmin;
        if (qmax > net->fwd_ep_qmax) net->fwd_ep_qmax = qmax;
    }
    if (pred_n > 0) {
        net->fwd_ep_pred += pred_sum / (double)pred_n;
        net->fwd_ep_pred_n++;
    }
}

void arm_step(ArmState* arm, double omega1_cmd, double omega2_cmd) {
    /* 直接用原始 omega，不加 EMA 平滑
     * 抖动是好事：让 arm 有机会朝各种方向试探，碰到正反馈就能启动学习 */
    double max_omega = 0.5;
    arm->omega1 = clamp2(omega1_cmd, -max_omega, max_omega);
    arm->omega2 = clamp2(omega2_cmd, -max_omega, max_omega);
    
    arm->theta1 += arm->omega1 * ARM_DT;
    arm->theta2 += arm->omega2 * ARM_DT;
    
    /* 肩关节可 360° 旋转：周期性回绕，不能硬裁剪。
     * 旧版把 θ1 钳在 ±π，一旦顶到边界就成了吸收态（ω 方向不变时永远
     * 出不来），末端自由度只剩 θ2，只能在以肘为圆心的单位圆上绕圈。 */
    if (arm->theta1 > M_PI)  arm->theta1 -= 2.0 * M_PI;
    if (arm->theta1 < -M_PI) arm->theta1 += 2.0 * M_PI;
    /* 肘关节保留生理限位 */
    if (arm->theta2 < ARM_THETA2_MIN) arm->theta2 = ARM_THETA2_MIN;
    if (arm->theta2 > ARM_THETA2_MAX) arm->theta2 = ARM_THETA2_MAX;
    
    /* 正运动学 */
    arm->end_x = ARM_L1 * cos(arm->theta1) + ARM_L2 * cos(arm->theta1 + arm->theta2);
    arm->end_y = ARM_L1 * sin(arm->theta1) + ARM_L2 * sin(arm->theta1 + arm->theta2);
    
    arm->max_reach = ARM_L1 + ARM_L2;
    arm->reward = arm_reward(arm);
}

void arm_set_target(ArmState* arm, double tx, double ty) {
    arm->target_x = tx;
    arm->target_y = ty;
}

double arm_reward(const ArmState* arm) {
    double dx = arm->end_x - arm->target_x;
    double dy = arm->end_y - arm->target_y;
    double dist = sqrt(dx*dx + dy*dy);
    /* 用 (1 - dist/max_reach) 作为绝对 reward，同时改进量后面处理 */
    double normalized = dist / arm->max_reach;
    return 1.0 - clamp2(normalized, 0.0, 1.0);
}

/* v25：按 start_jitter 设置起始关节角并重算末端正运动学。
 * jitter=0 时严格写 (0,0)/(2,0) ⇒ 旧路径逐位不变（不调用 start_u，不改 RNG 状态）。 */
static void arm_set_start(ArmState* arm, double jitter) {
    if (jitter > 0.0) {
        arm->theta1 = (2.0 * start_u() - 1.0) * jitter;
        arm->theta2 = (2.0 * start_u() - 1.0) * jitter;
    } else {
        arm->theta1 = 0.0;
        arm->theta2 = 0.0;
    }
    arm->end_x = ARM_L1 * cos(arm->theta1) + ARM_L2 * cos(arm->theta1 + arm->theta2);
    arm->end_y = ARM_L1 * sin(arm->theta1) + ARM_L2 * sin(arm->theta1 + arm->theta2);
}

/* v25：对外接口——按当前 hp.start_jitter 重设起点（供 host 每轮调用）。
 * 使用与 init 相同的独立 RNG 流，跨轮连续抽样；jitter=0 时严格旧行为。 */
void net2_apply_start(NetworkState2* net) {
    if (!net) return;
    arm_set_start(&net->arm, net->hp.start_jitter);
}

/* v26（B2-RSC，2026-11-26 负责人指示，audit/b2_rsc_her_prereg_2026-11-26.md）：
 * 显式设置起始关节角（host 反向起点课程用）。只写关节角并按正运动学重算末端，
 * 不消耗任何 RNG、不碰目标/权重/学习状态。默认协议不调用 ⇒ 旧行为逐位不变。 */
void net2_set_start_pose(NetworkState2* net, double th1, double th2) {
    if (!net) return;
    net->arm.theta1 = th1;
    net->arm.theta2 = th2;
    net->arm.end_x = ARM_L1 * cos(th1) + ARM_L2 * cos(th1 + th2);
    net->arm.end_y = ARM_L1 * sin(th1) + ARM_L2 * sin(th1 + th2);
}

/* ============================================================
 * 网络初始化
 * ============================================================ */
int net2_init_ex(NetworkState2* net, int input_n, int hidden_n,
                 int motor1_n, int motor2_n, double avg_conn,
                 unsigned int seed, int direct_fan, double hm_scale, double im_scale,
                 int ih_fan) {
    /* 参数下界：避免 grid_side-1 / motor_n-1 的除零，以及空网络 */
    if (!net || input_n < 2 || hidden_n < 1 || motor1_n < 2 || motor2_n < 2
        || avg_conn < 1.0 || ih_fan < 1) return -1;
    memset(net, 0, sizeof(NetworkState2));
    g_rand = seed;
    
    net->input_count = input_n + PROP_N;   /* 位置编码 + 本体感觉 */
    net->hidden_count = hidden_n;
    net->motor1_count = motor1_n;
    net->motor2_count = motor2_n;
    net->neuron_count = net->input_count + hidden_n + motor1_n + motor2_n;
    
    net->neurons = (Neuron2*)calloc(net->neuron_count, sizeof(Neuron2));
    if (!net->neurons) return -1;
    
    /* 1. 位置编码输入层：偏好点均匀分布在工作空间 */
    int idx = 0, i;
    /* v6：所有神经元先写入统一的膜动力学默认值（calloc 给的是 0，
     * 直接拿来当衰减系数会让膜电位每 tick 归零，必须显式初始化）。*/
    for (i = 0; i < net->neuron_count; i++) {
        net->neurons[i].membrane_decay = MEMBRANE_DECAY;
        net->neurons[i].tuning_width = 1.0;
    }
    for (i = 0; i < input_n; i++, idx++) {
        net->neurons[idx].id = idx;
        net->neurons[idx].type = NT_INPUT_X;
        net->neurons[idx].membrane_potential = MEMBRANE_REST;
        net->neurons[idx].last_spike_tick = -1;
        net->neurons[idx].spike_threshold = SPIKE_THRESHOLD;
        
        /* 2D 网格 + 抖动，覆盖相对位置范围 [-4, 4]²
         * 之前是可达空间 [-2, 2]，改成 [-4, 4] 以覆盖 target - arm_end 的相对位置 */
        int grid_side = (int)ceil(sqrt((double)input_n));
        int gx = i % grid_side;
        int gy = i / grid_side;
        double range = ARM_L1 + ARM_L2 + ARM_L1 + ARM_L2;  /* 相对位置范围 = target - arm ∈ [-4, 4] */
        double step = 2.0 * range / (grid_side - 1);     /* 8.0 / 9 ≈ 0.89 for 100 神经元 */
        net->neurons[idx].pref_x = -range + gx * step + r_u() * 0.1;
        net->neurons[idx].pref_y = -range + gy * step + r_u() * 0.1;
        /* 不再限制到可达空间——相对位置本来就在可达空间之外 */
    }
    
    /* 1b. 本体感觉+方位特征输入层：
     *   tag0 (12个): θ1 关节角；tag1 (12个): θ2 关节角 —— 修复状态混叠
     *   tag2 (16个): ψ1 = bearing(target) - θ1 —— 上臂相对目标方位差 → 直接驱动 ω1
     *   tag3 (16个): ψ2 = bearing(target-elbow) - (θ1+θ2) —— 前臂方位差 → 直接驱动 ω2
     * 没有方位特征时 (dx,dy,θ)→ω 是乘性交互，加性随机特征表达不了（2000ep 只降到 0.77）。
     * pref_x = tag，pref_omega = 偏好角度 ∈ [-π, π] */
    for (i = 0; i < PROP_N; i++, idx++) {
        net->neurons[idx].id = idx;
        net->neurons[idx].type = NT_INPUT_PROP;
        net->neurons[idx].membrane_potential = MEMBRANE_REST;
        net->neurons[idx].last_spike_tick = -1;
        net->neurons[idx].spike_threshold = SPIKE_THRESHOLD;
        int tag, j, gn;
        if      (i < 12) { tag = 0; j = i;      gn = 12; }
        else if (i < 24) { tag = 1; j = i - 12; gn = 12; }
        else if (i < 40) { tag = 2; j = i - 24; gn = 16; }
        else             { tag = 3; j = i - 40; gn = 16; }
        net->neurons[idx].pref_x = (double)tag;
        net->neurons[idx].pref_y = 0.0;
        net->neurons[idx].pref_omega = -M_PI + 2.0 * M_PI * (double)j / (double)(gn - 1);
    }
    
    /* 2. 隐藏层 */
    for (i = 0; i < hidden_n; i++, idx++) {
        net->neurons[idx].id = idx;
        net->neurons[idx].type = NT_HIDDEN;
        net->neurons[idx].membrane_potential = MEMBRANE_REST;
        net->neurons[idx].last_spike_tick = -1;
        net->neurons[idx].spike_threshold = SPIKE_THRESHOLD;
    }
    
    /* 3. 关节1运动层：偏好角速度 -1~1 均匀分布 */
    for (i = 0; i < motor1_n; i++, idx++) {
        net->neurons[idx].id = idx;
        net->neurons[idx].type = NT_MOTOR_OMEGA1;
        net->neurons[idx].membrane_potential = MEMBRANE_REST;
        net->neurons[idx].last_spike_tick = -1;
        net->neurons[idx].spike_threshold = SPIKE_THRESHOLD;
        /* motor1: pref_omega ∈ [-0.5, 0.5] 均匀分布 → 和 max_omega 匹配，解码更精确 */
        net->neurons[idx].pref_omega = -0.5 + 1.0 * (double)i / (double)(motor1_n - 1);
    }
    
    /* 4. 关节2运动层 */
    for (i = 0; i < motor2_n; i++, idx++) {
        net->neurons[idx].id = idx;
        net->neurons[idx].type = NT_MOTOR_OMEGA2;
        net->neurons[idx].membrane_potential = MEMBRANE_REST;
        net->neurons[idx].last_spike_tick = -1;
        net->neurons[idx].spike_threshold = SPIKE_THRESHOLD;
        net->neurons[idx].pref_omega = -0.5 + 1.0 * (double)i / (double)(motor2_n - 1);
    }
    
    /* 突触容量：按 6 个连接层循环次数求安全上界（去重只会更少），
     * 并保留 ensure_synapse_capacity 作为兜底，任何估算偏差都不会越界。 */
    int K = (int)avg_conn;
    if (K < 3) K = 3;
    /* v11（T2h 结构改动）：I→M 扇出可调；默认 12 时与旧容量估算逐位一致 */
    int fan1 = direct_fan < 0 ? 0 : (direct_fan > motor1_n ? motor1_n : direct_fan);
    int fan2 = direct_fan < 0 ? 0 : (direct_fan > motor2_n ? motor2_n : direct_fan);
    long long upper = (long long)net->input_count * ih_fan
                    + (long long)hidden_n * (K / 2)
                    + (long long)hidden_n * K * 2
                    + (long long)net->input_count * fan1
                    + (long long)net->input_count * fan2;
    if (upper < 1 || upper > SYN_CAP_HARD_LIMIT) { free(net->neurons); return -1; }
    net->synapse_capacity = (int)upper + 64;
    net->synapses = (Synapse2*)calloc((size_t)net->synapse_capacity, sizeof(Synapse2));
    if (!net->synapses) { free(net->neurons); return -1; }
    
    net->synapse_count = 0;
    int s_idx;
    
    /* === 连接1: INPUT_X → HIDDEN（更密！让 target 信息充分传播） === */
    for (i = 0; i < net->input_count; i++) {
        int pre = i;
        int hidden_base = net->input_count;
        for (int k = 0; k < ih_fan; k++) {  /* v24：默认 20 = 旧行为；--ih-fan 可调 I→H 感受野 */
            int post = hidden_base + (int)(r_u() * hidden_n);
            if (post >= hidden_base + hidden_n) continue;
            
            int dup = 0;
            for (int s = 0; s < net->synapse_count; s++) {
                if (net->synapses[s].pre_id == pre && net->synapses[s].post_id == post) { dup = 1; break; }
            }
            if (dup) continue;
            
            if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) {
                net2_destroy(net);
                return -1;
            }
            s_idx = net->synapse_count++;
            net->synapses[s_idx].pre_id = pre;
            net->synapses[s_idx].post_id = post;
            net->synapses[s_idx].weight = 1.0 + r_u() * 2.0;  /* 1.0-3.0, mean 2.0 — handoff PASS 配置 */
            net->synapses[s_idx].eligibility_trace = 0.0;
            net->synapses[s_idx].last_stdp_tick = 0;
        }
    }
    
    /* === 连接2: HIDDEN → HIDDEN（稀疏递归） === */
    for (i = 0; i < hidden_n; i++) {
        int pre = net->input_count + i;
        for (int k = 0; k < K / 2; k++) {
            int post = net->input_count + (int)(r_u() * hidden_n);
            if (post == pre) continue;
            
            int dup = 0;
            for (int s = 0; s < net->synapse_count; s++) {
                if (net->synapses[s].pre_id == pre && net->synapses[s].post_id == post) { dup = 1; break; }
            }
            if (dup) continue;
            
            if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) {
                net2_destroy(net);
                return -1;
            }
            s_idx = net->synapse_count++;
            net->synapses[s_idx].pre_id = pre;
            net->synapses[s_idx].post_id = post;
            net->synapses[s_idx].weight = 0.1 + r_u() * 0.3;
            net->synapses[s_idx].eligibility_trace = 0.0;
            net->synapses[s_idx].last_stdp_tick = 0;
        }
    }
    
    /* === 连接3: HIDDEN → MOTOR1（减弱！让 I→M 主导初期） === */
    int motor1_base = net->input_count + hidden_n;
    /* v11（T2h）：hm_scale=0 → 整层不建（纯直通臂）；默认 1.0 时逐位不变 */
    for (i = 0; hm_scale > 0.0 && i < hidden_n; i++) {
        int pre = net->input_count + i;
        for (int k = 0; k < K; k++) {
            int post = motor1_base + (int)(r_u() * motor1_n);
            if (post >= motor1_base + motor1_n) continue;
            
            int dup = 0;
            for (int s = 0; s < net->synapse_count; s++) {
                if (net->synapses[s].pre_id == pre && net->synapses[s].post_id == post) { dup = 1; break; }
            }
            if (dup) continue;
            
            if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) {
                net2_destroy(net);
                return -1;
            }
            s_idx = net->synapse_count++;
            net->synapses[s_idx].pre_id = pre;
            net->synapses[s_idx].post_id = post;
            net->synapses[s_idx].weight = (0.3 + r_u() * 0.4) * hm_scale;  /* 0.3-0.7 */
            net->synapses[s_idx].eligibility_trace = 0.0;
            net->synapses[s_idx].last_stdp_tick = 0;
        }
    }
    
    /* === 连接4: HIDDEN → MOTOR2 === */
    int motor2_base = motor1_base + motor1_n;
    for (i = 0; hm_scale > 0.0 && i < hidden_n; i++) {
        int pre = net->input_count + i;
        for (int k = 0; k < K; k++) {
            int post = motor2_base + (int)(r_u() * motor2_n);
            if (post >= motor2_base + motor2_n) continue;
            
            int dup = 0;
            for (int s = 0; s < net->synapse_count; s++) {
                if (net->synapses[s].pre_id == pre && net->synapses[s].post_id == post) { dup = 1; break; }
            }
            if (dup) continue;
            
            if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) {
                net2_destroy(net);
                return -1;
            }
            s_idx = net->synapse_count++;
            net->synapses[s_idx].pre_id = pre;
            net->synapses[s_idx].post_id = post;
            net->synapses[s_idx].weight = (0.3 + r_u() * 0.4) * hm_scale;  /* 0.3-0.7 */
            net->synapses[s_idx].eligibility_trace = 0.0;
            net->synapses[s_idx].last_stdp_tick = 0;
        }
    }
    
    /* === 连接5: INPUT → MOTOR1（直通/残差通路，绕过 hidden！）===
     * v11（T2h 结构改动，负责人签字）：扇出由 direct_fan 决定，默认 12 = 旧拓扑逐位不变。
     * 非 12 时用无放回抽样（O(fan)），避免全局去重扫描在大扇出下退化为 O(n²)。 */
    int* pool = (int*)malloc((size_t)(motor1_n > motor2_n ? motor1_n : motor2_n) * sizeof(int));
    if (!pool) { net2_destroy(net); return -1; }
    for (i = 0; i < net->input_count; i++) {
        int pre = i;
        if (fan1 == 12) {
            for (int k = 0; k < 12; k++) {
                int post = motor1_base + (int)(r_u() * motor1_n);
                if (post >= motor1_base + motor1_n) continue;
                int dup = 0;
                for (int s = 0; s < net->synapse_count; s++) {
                    if (net->synapses[s].pre_id == pre && net->synapses[s].post_id == post) { dup = 1; break; }
                }
                if (dup) continue;
                if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) {
                    free(pool); net2_destroy(net);
                    return -1;
                }
                s_idx = net->synapse_count++;
                net->synapses[s_idx].pre_id = pre;
                net->synapses[s_idx].post_id = post;
                net->synapses[s_idx].weight = (1.5 + r_u() * 1.0) * im_scale;  /* 1.5-2.5, mean 2.0 — 恢复 */
                net->synapses[s_idx].eligibility_trace = 0.0;
                net->synapses[s_idx].last_stdp_tick = 0;
            }
        } else {
            for (int j = 0; j < motor1_n; j++) pool[j] = j;
            for (int k = 0; k < fan1; k++) {
                int j = k + (int)(r_u() * (double)(motor1_n - k));
                if (j >= motor1_n) j = motor1_n - 1;
                int t = pool[k]; pool[k] = pool[j]; pool[j] = t;
                if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) {
                    free(pool); net2_destroy(net);
                    return -1;
                }
                s_idx = net->synapse_count++;
                net->synapses[s_idx].pre_id = pre;
                net->synapses[s_idx].post_id = motor1_base + pool[k];
                net->synapses[s_idx].weight = (1.5 + r_u() * 1.0) * im_scale;
                net->synapses[s_idx].eligibility_trace = 0.0;
                net->synapses[s_idx].last_stdp_tick = 0;
            }
        }
    }
    
    /* === 连接6: INPUT → MOTOR2（同上）=== */
    for (i = 0; i < net->input_count; i++) {
        int pre = i;
        if (fan2 == 12) {
            for (int k = 0; k < 12; k++) {
                int post = motor2_base + (int)(r_u() * motor2_n);
                if (post >= motor2_base + motor2_n) continue;
                int dup = 0;
                for (int s = 0; s < net->synapse_count; s++) {
                    if (net->synapses[s].pre_id == pre && net->synapses[s].post_id == post) { dup = 1; break; }
                }
                if (dup) continue;
                if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) {
                    free(pool); net2_destroy(net);
                    return -1;
                }
                s_idx = net->synapse_count++;
                net->synapses[s_idx].pre_id = pre;
                net->synapses[s_idx].post_id = post;
                net->synapses[s_idx].weight = (1.5 + r_u() * 1.0) * im_scale;  /* 1.5-2.5, mean 2.0 */
                net->synapses[s_idx].eligibility_trace = 0.0;
                net->synapses[s_idx].last_stdp_tick = 0;
            }
        } else {
            for (int j = 0; j < motor2_n; j++) pool[j] = j;
            for (int k = 0; k < fan2; k++) {
                int j = k + (int)(r_u() * (double)(motor2_n - k));
                if (j >= motor2_n) j = motor2_n - 1;
                int t = pool[k]; pool[k] = pool[j]; pool[j] = t;
                if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) {
                    free(pool); net2_destroy(net);
                    return -1;
                }
                s_idx = net->synapse_count++;
                net->synapses[s_idx].pre_id = pre;
                net->synapses[s_idx].post_id = motor2_base + pool[k];
                net->synapses[s_idx].weight = (1.5 + r_u() * 1.0) * im_scale;
                net->synapses[s_idx].eligibility_trace = 0.0;
                net->synapses[s_idx].last_stdp_tick = 0;
            }
        }
    }
    free(pool);
    
    /* 超参数：防止 trace 瞬间饱和 */
    net->hp.tau_stdp = 50.0;
    net->hp.tau_trace = 2000.0;          /* 2000 最佳 */
    net->hp.lambda_trace = exp(-1.0 / net->hp.tau_trace);
    net->hp.stdp_a_plus = 0.05;         /* 旧版最佳 0.05：配合 trace clamp [-1,1]，trace 快速饱和到 1 */
    net->hp.stdp_a_minus = 0.06;        /* 保持 1.2:1 比例 */
    net->hp.learning_rate = 0.15;       /* 恢复 0.15 */
    net->hp.weight_decay_lambda = 1e-5;
    net->hp.reward_baseline_window = 200;  /* 200 最佳，500 太慢 */
    /* 运行时可调参数：默认值 = 旧版硬编码值 */
    net->hp.psp_factor = 25.0;
    net->hp.trace_clamp = 1.0;
    net->hp.decode_mode = 0;
    net->hp.wta_k = 3;
    net->hp.use_reward_baseline = 1;
    /* v6 三因子通道 / 异构群体编码：默认全关，旧实验逐位可复现 */
    net->hp.error_gain     = 0.0;
    net->hp.novelty_gain   = 0.0;
    net->hp.cf_lambda      = 1.0;
    net->hp.hetero_tau     = 0.0;
    net->hp.hetero_thresh  = 0.0;
    net->hp.hetero_tune    = 0.0;
    net->hp.prop_mode      = 0;   /* full：与历史实验逐位一致 */
    /* v14（M1）：内在基电流默认值 = 旧字面量（core.c L838-843），逐位不变 */
    net->hp.hidden_base_current = 2.0;
    net->hp.motor_base_current  = 3.0;

    /* v8：T2 上界实验的外部读出（默认关闭，旧路径逐位不变） */
    net->ext_beta   = NULL;
    net->ext_on     = 0;
    net->ext_src    = 0;   /* v9：默认 hidden，旧路径逐位不变 */
    net->drive_mode = 0;
    /* v12（T2j）：速率迹默认关闭 */
    net->rate       = NULL;
    net->rate_tau   = 0.0;
    net->ext_rate   = 0;

    /* v13（T2r）：隐藏层可塑范围默认关闭；缓冲预分配但不参与计算 */
    net->hp.error_scope      = 0;
    net->hp.error_scope_gain = 0.1;
    net->hid_dir = (double*)calloc((size_t)(net->hidden_count > 0 ? net->hidden_count : 1), sizeof(double));
    if (!net->hid_dir) { net2_destroy(net); return -1; }

    /* v17（M4）：e-prop 状态。eprop_mode=0 时恒为 0、不参与任何计算 → 旧路径逐位不变 */
    net->hp.eprop_mode  = 0;
    net->hp.eprop_scope = 0;
    net->hp.eprop_alpha = 0.3;
    net->hp.eprop_lr    = 1e-3;
    net->hp.eprop_beta1 = 0.9;
    net->hp.eprop_beta2 = 0.999;
    net->hp.eprop_eps   = 1e-8;
    net->ep_step = 0;
    net->ep_m = (double*)calloc((size_t)(net->synapse_count > 0 ? net->synapse_count : 1), sizeof(double));
    net->ep_v = (double*)calloc((size_t)(net->synapse_count > 0 ? net->synapse_count : 1), sizeof(double));
    net->ep_L = (double*)calloc((size_t)(net->neuron_count > 0 ? net->neuron_count : 1), sizeof(double));
    net->ep_z = (double*)calloc((size_t)(net->neuron_count > 0 ? net->neuron_count : 1), sizeof(double));
    net->ep_eps_a = (double*)calloc((size_t)(net->synapse_count > 0 ? net->synapse_count : 1), sizeof(double));
    if (!net->ep_m || !net->ep_v || !net->ep_L || !net->ep_z || !net->ep_eps_a) { net2_destroy(net); return -1; }

    /* R4（2026-11-28）：门控参数/迹/Adam。gate_mode=0 时不读写；数组恒分配。
     * z_j 初始化 logit(membrane_decay)，u_j 初始化 0 ⇒ g=1；
     * hetero_* 在后续 set_param 里改写 membrane_decay 后由 gate_mode 重新同步。 */
    net->hp.gate_mode = 0;
    net->hp.gate_lr   = 1e-5;
    net->hp.gate_rec  = 0;   /* R4b：默认局部迹，逐位等价 R4 */
    net->gate_step    = 0;
    net->gate_drift_d = 0.0;
    net->gate_drift_u = 0.0;
    {
        size_t nn = (size_t)(net->neuron_count > 0 ? net->neuron_count : 1);
        net->gate_decay_logit = (double*)calloc(nn, sizeof(double));
        net->gate_gain_logit  = (double*)calloc(nn, sizeof(double));
        net->gate_eg_d        = (double*)calloc(nn, sizeof(double));
        net->gate_eg_u        = (double*)calloc(nn, sizeof(double));
        net->gate_m_d         = (double*)calloc(nn, sizeof(double));
        net->gate_v_d         = (double*)calloc(nn, sizeof(double));
        net->gate_m_u         = (double*)calloc(nn, sizeof(double));
        net->gate_v_u         = (double*)calloc(nn, sizeof(double));
        net->gate_in_sum      = (double*)calloc(nn, sizeof(double));
        net->gate_v_prev      = (double*)calloc(nn, sizeof(double));
        net->gate_rec_d       = (double*)calloc(nn, sizeof(double));
        net->gate_rec_u       = (double*)calloc(nn, sizeof(double));
        if (!net->gate_decay_logit || !net->gate_gain_logit || !net->gate_eg_d ||
            !net->gate_eg_u || !net->gate_m_d || !net->gate_v_d || !net->gate_m_u ||
            !net->gate_v_u || !net->gate_in_sum || !net->gate_v_prev ||
            !net->gate_rec_d || !net->gate_rec_u) {
            net2_destroy(net); return -1;
        }
        for (int gi = 0; gi < net->neuron_count; gi++) {
            double d = net->neurons[gi].membrane_decay;
            if (d < 0.5) d = 0.5;
            if (d > 0.995) d = 0.995;
            net->gate_decay_logit[gi] = log(d / (1.0 - d));
            net->gate_gain_logit[gi]  = 0.0;
        }
    }

    /* R4c（2026-11-29）：局部 RLS 前向模型状态。fwd_mode=0 时不读写；数组恒分配。 */
    net->hp.fwd_mode   = 0;
    net->hp.fwd_kappa  = 0.3;
    net->hp.fwd_forget = 0.999;
    net->fwd_prev_dist = 0.0;
    net->fwd_ep_pred   = 0.0;
    net->fwd_ep_pred_n = 0;
    net->fwd_ep_absq   = 0.0;
    net->fwd_ep_qn     = 0;
    net->fwd_ep_qmin   = 0.0;
    net->fwd_ep_qmax   = 0.0;
    net->fwd_ep_sat    = 0;
    {
        size_t nn = (size_t)(net->neuron_count > 0 ? net->neuron_count : 1);
        net->fwd_m = (double*)calloc(nn, sizeof(double));
        net->fwd_P = (double*)malloc(nn * sizeof(double));
        net->fwd_q = (double*)calloc(nn, sizeof(double));
        if (!net->fwd_m || !net->fwd_P || !net->fwd_q) { net2_destroy(net); return -1; }
        for (size_t fi = 0; fi < nn; fi++) net->fwd_P[fi] = 1.0;
    }

    /* v18（B2-struct）：结构可塑。默认全关；coact 延迟到 struct_mode>0 的第一次 tick 才分配，
     * 因此 struct_mode=0 时既无额外内存也无任何读写 ⇒ 旧路径逐位不变。 */
    net->hp.struct_mode       = 0;
    net->hp.struct_fmin       = 150;
    net->hp.struct_interval   = 100;
    net->hp.struct_window     = 20;
    net->hp.struct_new_scale  = 0.5;
    net->hp.struct_budget     = 0.20;
    net->hp.struct_round_frac = 0.02;
    net->hp.struct_score      = 0;      /* v19：0=coact（旧，逐位不变） */
    /* v21（B2-ALIF A 路径）：beta=0 关闭 ⇒ 旧路径逐位不变 */
    net->hp.alif_beta         = 0.0;
    net->hp.alif_tau_a        = 100.0;
    net->hp.alif_bpath        = 0;
    /* v22（B2-EI）：默认关闭 ⇒ 旧路径逐位不变 */
    net->hp.ei_mode           = 0;
    net->hp.ei_n              = 0;
    net->hp.ei_w              = 0.0;
    net->hp.ei_tau            = 100.0;
    net->hp.ei_sigma          = 0.25;
    /* v24（B2-fan/EMA）：默认 ih_fan=20 / decode_ema=0 ⇒ 旧路径逐位不变 */
    net->hp.ih_fan            = ih_fan;
    net->hp.decode_ema        = 0;
    /* v25：start_jitter 默认 0（旧路径逐位不变）；起点 RNG 由主 seed 派生固定种子 */
    net->hp.start_jitter      = 0.0;
    start_seed(seed);
    net->dec_ema1 = 0.0;
    net->dec_ema2 = 0.0;
    net->ei_v  = (double*)calloc((size_t)EI_MAX_N, sizeof(double));
    net->ei_spk = (int*)calloc((size_t)EI_MAX_N, sizeof(int));
    if (!net->ei_v || !net->ei_spk) { net2_destroy(net); return -1; }
    net->coact = NULL;
    net->coact_rows = 0;
    net->coact_cols = 0;
    net->struct_rounds = 0;
    net->struct_added = 0;

    #if ELIGIBILITY_TRACE_ENABLE
    net->use_eligibility_trace = 1;
    #else
    net->use_eligibility_trace = 0;
    #endif
    #if REWARD_MODULATION_ENABLE
    net->use_reward_modulation = 1;
    #else
    net->use_reward_modulation = 0;
    #endif
    
    net->reward_baseline = 0.0;
    net->reward_history = (double*)calloc(net->hp.reward_baseline_window, sizeof(double));
    if (!net->reward_history) { net2_destroy(net); return -1; }
    
    /* 关节臂初始状态（v25：init 时 hp.start_jitter 仍为默认 0，严格旧行为；
     * host 在 init 后设置 start_jitter，实际起点由每轮 net2_episode_reset 应用） */
    net->arm.theta1 = 0.0;
    net->arm.theta2 = 0.0;
    net->arm.end_x = ARM_L1 + ARM_L2;
    net->arm.end_y = 0.0;
    net->arm.max_reach = ARM_L1 + ARM_L2;
    arm_set_target(&net->arm, net->arm.end_x, net->arm.end_y);
    net->arm.reward = 1.0;
    
    net->queue_head = 0;
    net->queue_tail = 0;
    net->current_tick = 0;
    
    return 0;
}

/* 兼容入口：旧拓扑（I→M 扇出 12、H→M 满权重），与 v10 及以前逐位一致 */
int net2_init(NetworkState2* net, int input_n, int hidden_n,
              int motor1_n, int motor2_n, double avg_conn,
              unsigned int seed) {
    return net2_init_ex(net, input_n, hidden_n, motor1_n, motor2_n,
                        avg_conn, seed, 12, 1.0, 1.0, 20);
}

void net2_destroy(NetworkState2* net) {
    if (!net) return;
    if (net->neurons) free(net->neurons);
    if (net->synapses) free(net->synapses);
    if (net->reward_history) free(net->reward_history);
    if (net->ext_beta) free(net->ext_beta);
    if (net->rate) free(net->rate);
    if (net->hid_dir) free(net->hid_dir);
    if (net->ep_m) free(net->ep_m);
    if (net->ep_v) free(net->ep_v);
    if (net->ep_L) free(net->ep_L);
    if (net->ep_z) free(net->ep_z);
    if (net->ep_eps_a) free(net->ep_eps_a);
    if (net->gate_decay_logit) free(net->gate_decay_logit);
    if (net->gate_gain_logit) free(net->gate_gain_logit);
    if (net->gate_eg_d) free(net->gate_eg_d);
    if (net->gate_eg_u) free(net->gate_eg_u);
    if (net->gate_m_d) free(net->gate_m_d);
    if (net->gate_v_d) free(net->gate_v_d);
    if (net->gate_m_u) free(net->gate_m_u);
    if (net->gate_v_u) free(net->gate_v_u);
    if (net->gate_in_sum) free(net->gate_in_sum);
    if (net->gate_v_prev) free(net->gate_v_prev);
    if (net->gate_rec_d) free(net->gate_rec_d);
    if (net->gate_rec_u) free(net->gate_rec_u);
    if (net->fwd_m) free(net->fwd_m);
    if (net->fwd_P) free(net->fwd_P);
    if (net->fwd_q) free(net->fwd_q);
    if (net->ei_v) free(net->ei_v);
    if (net->ei_spk) free(net->ei_spk);
    if (net->coact) free(net->coact);
    memset(net, 0, sizeof(NetworkState2));
}

/* v8（T2 上界实验）：外部线性读出。beta 长度 2*hidden_count，
 * 前一半是 joint1 的系数、后一半是 joint2 的。只读叠加，不改权重与学习。 */
int net2_set_ext_readout_src(NetworkState2* net, const double* beta, int src) {
    if (!net || !beta) return -1;
    if (src != 0 && src != 1 && src != 2) return -1;
    int cnt = (src == 2) ? (net->input_count + net->hidden_count)
            : (src == 1) ? net->input_count : net->hidden_count;
    if (cnt <= 0) return -1;
    size_t n = (size_t)cnt * 2;
    double* buf = (double*)malloc(n * sizeof(double));
    if (!buf) return -1;
    memcpy(buf, beta, n * sizeof(double));
    if (net->ext_beta) free(net->ext_beta);
    net->ext_beta = buf;
    net->ext_src = src;
    net->ext_on = 1;
    return 0;
}

int net2_set_ext_readout(NetworkState2* net, const double* beta) {
    return net2_set_ext_readout_src(net, beta, 0);
}

/* v12（T2j 时序/速率编码）：速率迹。tau<=0 关闭（释放缓冲，回到瞬时 0/1 路径）。 */
void net2_set_rate_trace(NetworkState2* net, double tau) {
    if (!net) return;
    if (tau <= 0.0) {
        if (net->rate) { free(net->rate); net->rate = NULL; }
        net->rate_tau = 0.0;
        net->ext_rate = 0;
        return;
    }
    if (!net->rate) {
        net->rate = (double*)calloc((size_t)net->neuron_count, sizeof(double));
        if (!net->rate) return;
    }
    net->rate_tau = tau;
}

void net2_set_ext_rate(NetworkState2* net, int on) {
    if (!net) return;
    net->ext_rate = (on == 1 && net->rate && net->rate_tau > 0.0) ? 1 : 0;
}

void net2_set_drive_mode(NetworkState2* net, int mode) {
    if (!net) return;
    net->drive_mode = (mode == 1) ? 1 : 0;
    if (net->drive_mode == 1) net->ext_on = 0;
}

int net2_neuron_count(const NetworkState2* net) {
    return net ? net->neuron_count : 0;
}

int net2_synapse_count(const NetworkState2* net) {
    return net ? net->synapse_count : 0;
}

/* ============================================================
 * 目标设置 → 群体编码激活
 * ============================================================ */
void net2_set_target(NetworkState2* net, double tx, double ty) {
    arm_set_target(&net->arm, tx, ty);
    
    /* 用高斯核直接激活输入层神经元——**编码 target - arm_end 的相对位置**！
     * SNN 必须知道"我离 target 还有多远、什么方向"才能输出正确 omega！
     * 之前编码绝对 target 位置 → SNN 输出固定值 → 永远不能精确到达！*/
    int i;
    double sigma2 = ENCODE_SIGMA_POS * ENCODE_SIGMA_POS;
    double cur_end_x = net->arm.end_x;
    double cur_end_y = net->arm.end_y;
    for (i = 0; i < net->input_count; i++) {
        Neuron2* n = &net->neurons[i];
        double rel_tx = tx - cur_end_x;   /* 相对 target 位置 */
        double rel_ty = ty - cur_end_y;
        double dx = n->pref_x - rel_tx;
        double dy = n->pref_y - rel_ty;
        double dist2 = dx*dx + dy*dy;
        double response = exp(-dist2 / (2.0 * sigma2));
        n->membrane_potential = MEMBRANE_REST + response * (SPIKE_THRESHOLD - MEMBRANE_REST + 3.0);
        if (r_u() < response * 0.3) {
            n->membrane_potential = SPIKE_THRESHOLD + 5.0;
        }
    }
}

/* ============================================================
 * STDP 核
 * ============================================================ */
static double stdp_kernel2(NetworkState2* net, double dt) {
    if (dt > 0)  return net->hp.stdp_a_plus * exp(-dt / net->hp.tau_stdp);
    if (dt < 0)  return -net->hp.stdp_a_minus * exp(dt / net->hp.tau_stdp);
    return 0.0;
}

/* ============================================================
 * Tick 核心
 * ============================================================ */
void net2_tick(NetworkState2* net) {
    /* v21（B2-ALIF A 路径，2026-11-19 签字）：适应衰减因子每 tick 算一次。
     * beta=0 时下方所有适应分支都不进入 → 旧路径逐位不变。
     * 实现决策（记入预注册 §8）：适应只作用于 hidden + motor（k-WTA winner 所在的
     * 可整合层）；输入层是钳位刺激编码层（Step 0 每 tick 直接重写膜电位），施加
     * 适应会使其迅速静默、毁掉刺激通路，故豁免。 */
    const double alif_rho = (net->hp.alif_beta > 0.0 && net->hp.alif_tau_a > 0.0)
                            ? exp(-1.0 / net->hp.alif_tau_a) : 0.0;
    const int alif_on = (net->hp.alif_beta > 0.0);
    /* R4（2026-11-28）：门控开关。gate_mode=0 时两者恒 0，下方分支全部跳过。 */
    const int gate_decay_on = ((net->hp.gate_mode & 1) != 0);
    const int gate_gain_on  = ((net->hp.gate_mode & 2) != 0);
    int hidden_spike_sum = 0;   /* v22 E-I：本 tick hidden 发放数（整数，ei_mode=0 时也不影响浮点） */
    /* ═══════════════════════════════════════════════════════
     * REWARD QUEUE：tick **开头** 处理上一 tick host 注入的 reward
     * 关键时序对齐：
     *   tick N 的 spike → omega → arm_step → dist 变化 → host 注入 reward N
     *   reward N 在下一 tick (N+1) 的**开头**被处理
     *   此时 trace 已包含 tick N 的 spike（tick N 的 Step 3 做过了）
     *   → reward N credit 给 tick N 的 spike ✓！
     * 之前放在 Step 6（结尾）导致 reward N credit 给了 tick N+1 的 spike（差 1 tick！）
     * ═══════════════════════════════════════════════════════ */
    while (net->queue_head != net->queue_tail &&
           net->reward_queue[net->queue_head].delivery_tick <= net->current_tick) {
        RewardEvent2 ev = net->reward_queue[net->queue_head];
        net->queue_head = (net->queue_head + 1) % QUEUE_SIZE;
        
        /* 默认减滑动基线；新模式可关闭，让缓慢变化的势能奖励保留长期梯度 */
        double base = net->hp.use_reward_baseline ? net->reward_baseline : 0.0;
        double err = ev.reward_scalar - base;
        double err1 = ev.r1 - base;
        double err2 = ev.r2 - base;

        /* 第三因子之「惊讶/新颖性」通道（类乙酰胆碱）：奖励偏离预期越多，
         * 本步学习率越高。只做增益，不碰 STDP 核与资格迹。 */
        double nov = 1.0 + net->hp.novelty_gain * clamp2(ev.novelty, 0.0, 2.0);
        int has_reward = fabs(err) > 0.001;
        int has_error  = (net->hp.error_gain > 0.0) &&
                         (fabs(ev.e1) > 1e-6 || fabs(ev.e2) > 1e-6);

        #if REWARD_MODULATION_ENABLE
        /* v17（M4）：e-prop 模式下 R-STDP/误差通道整体关闭，避免两套规则叠加 */
        if (net->use_reward_modulation && !net->hp.eprop_mode && (has_reward || has_error)) {
            /* v13（T2r，签字项）：把「该隐藏神经元经 H→M 权重对运动命令的净贡献」
             * 汇总成标量 hid_dir[h] = Σ_m w_{h→m}·tanh(pref_m/0.15)·e_m，
             * 供隐藏层输入突触的误差更新做方向（反馈对齐式信用分配）。
             * error_scope=0 时整段跳过 —— 旧路径逐位不变。 */
            if (has_error && net->hp.error_scope > 0 && net->hid_dir) {
                int hn = net->hidden_count;
                for (int i = 0; i < hn; i++) net->hid_dir[i] = 0.0;
                for (int s2 = 0; s2 < net->synapse_count; s2++) {
                    Synapse2* sy = &net->synapses[s2];
                    NeuronType2 pt2 = net->neurons[sy->post_id].type;
                    if (pt2 != NT_MOTOR_OMEGA1 && pt2 != NT_MOTOR_OMEGA2) continue;
                    int h = sy->pre_id - net->input_count;
                    if (h < 0 || h >= hn) continue;
                    double ej2 = (pt2 == NT_MOTOR_OMEGA1) ? ev.e1 : ev.e2;
                    net->hid_dir[h] += sy->weight * tanh(net->neurons[sy->post_id].pref_omega / 0.15) * ej2;
                }
            }
            for (int s = 0; s < net->synapse_count; s++) {
                Synapse2* syn = &net->synapses[s];
                #if ELIGIBILITY_TRACE_ENABLE
                double credit = net->use_eligibility_trace ? syn->eligibility_trace : 0.0;
                #else
                double credit = 0.0;
                #endif
                if (fabs(credit) <= 1e-8) continue;

                Neuron2* post = &net->neurons[syn->post_id];
                NeuronType2 pt = post->type;
                double e = (pt == NT_MOTOR_OMEGA1) ? err1
                         : (pt == NT_MOTOR_OMEGA2) ? err2 : err;

                /* 奖励通道（类多巴胺）：原 R-STDP，nov=1 时与旧版逐位一致 */
                double dw = net->hp.learning_rate * nov * e * credit;

                /* 运动误差通道（类小脑攀爬纤维 → 浦肯野细胞定向 LTD）：
                 * e_j = omega*_j - omega_j 是逐 tick、连续、有符号的关节级
                 * 感觉预测误差；dir = tanh(pref/0.15) 是突触后神经元编码的
                 * 输出方向。同号 → 增强正确方向(LTP)，异号 → 抑制导致错误
                 * 方向的突触(LTD)。只作用于运动层输入突触，不改变隐藏层。 */
                if (has_error && (pt == NT_MOTOR_OMEGA1 || pt == NT_MOTOR_OMEGA2)) {
                    /* 攀爬纤维 × 平行纤维同步条件：只有突触前神经元在本步
                     * 发放过（平行纤维活跃）的输入突触才接受误差信号，
                     * 对应小脑 PF–PF/CF 的联合 LTD 条件。*/
                    Neuron2* pre = &net->neurons[syn->pre_id];
                    if (pre->is_spiking) {
                        double ej = (pt == NT_MOTOR_OMEGA1) ? ev.e1 : ev.e2;
                        double dir = tanh(post->pref_omega / 0.15);
                        dw += net->hp.learning_rate * net->hp.error_gain * ej * dir * credit;
                    }
                }
                /* v13（T2r）：误差通道扩到隐藏层输入突触（默认关闭）。
                 * 方向取 hid_dir[post]（该隐藏神经元对运动命令的净贡献）；
                 * 仍要求突触前本 tick 发放（与运动层的 PF–CF 同步条件一致）。 */
                if (has_error && net->hp.error_scope > 0 && pt == NT_HIDDEN) {
                    Neuron2* preh = &net->neurons[syn->pre_id];
                    if (preh->is_spiking) {
                        int h = syn->post_id - net->input_count;
                        double dirh = (h >= 0 && h < net->hidden_count) ? net->hid_dir[h] : 0.0;
                        dw += net->hp.learning_rate * net->hp.error_gain
                              * net->hp.error_scope_gain * dirh * credit;
                    }
                }

                syn->weight = clamp2(syn->weight + dw, WEIGHT_MIN, WEIGHT_MAX);
            }
        }
        #endif
        
        /* 更新基线（sliding window=200）—— v2 已经证明这是正确配置
         * EMA alpha=0.005 太慢导致 baseline 和 reward 脱节 → 权重不涨反跌 */
        net->reward_history[net->reward_hist_head] = ev.reward_scalar;
        net->reward_hist_head = (net->reward_hist_head + 1) % net->hp.reward_baseline_window;
        if (net->reward_hist_count < net->hp.reward_baseline_window) net->reward_hist_count++;
        
        double sum = 0.0;
        for (int k = 0; k < net->reward_hist_count; k++) sum += net->reward_history[k];
        net->reward_baseline = sum / net->reward_hist_count;
    }

    net->current_tick++;
    int s, i;
    
    /* Step 0: 重新设置输入层膜电位（**持续编码 target - arm_end 相对位置 + 关节角度**！）
     * SNN 每 tick 感知到 "我离 target 还有多远 + 臂形是什么"，才能输出正确 omega！*/
    {
        double tx = net->arm.target_x;
        double ty = net->arm.target_y;
        double sigma2 = ENCODE_SIGMA_POS * ENCODE_SIGMA_POS;
        double sig_p2 = ENCODE_SIGMA_PROP * ENCODE_SIGMA_PROP;
        double cur_end_x = net->arm.end_x;
        double cur_end_y = net->arm.end_y;
        double rel_tx = tx - cur_end_x;
        double rel_ty = ty - cur_end_y;
        for (i = 0; i < net->input_count; i++) {
            Neuron2* n = &net->neurons[i];
            double response;
            if (n->type == NT_INPUT_PROP) {
                /* 本体感觉/方位特征：偏好角度 vs 当前特征角（环形距离） */
                int tag = (int)(n->pref_x + 0.5);
                /* v7 prop_mode=1（raw）：tag2/tag3 是由解析几何算出的目标方位差，
                 * g=0 严格口径下不给，保持静息，只剩 θ1/θ2 纯本体感觉。 */
                if (net->hp.prop_mode == 1 && tag >= 2) {
                    n->membrane_potential = MEMBRANE_REST;
                    continue;
                }
                double th;
                if (tag == 0) {
                    th = net->arm.theta1;
                } else if (tag == 1) {
                    th = net->arm.theta2;
                } else if (tag == 2) {
                    /* ψ1 = 目标相对肩的方位 - θ1 */
                    th = atan2(ty, tx) - net->arm.theta1;
                } else {
                    /* ψ2 = 目标相对肘的方位 - (θ1+θ2) */
                    double ex = ARM_L1 * cos(net->arm.theta1);
                    double ey = ARM_L1 * sin(net->arm.theta1);
                    th = atan2(ty - ey, tx - ex) - (net->arm.theta1 + net->arm.theta2);
                }
                double d = th - n->pref_omega;
                while (d >  M_PI) d -= 2.0 * M_PI;
                while (d < -M_PI) d += 2.0 * M_PI;
                response = exp(-d * d / (2.0 * sig_p2));
            } else {
                double dx = n->pref_x - rel_tx;
                double dy = n->pref_y - rel_ty;
                double dist2 = dx*dx + dy*dy;
                response = exp(-dist2 / (2.0 * sigma2));
            }
            n->membrane_potential = MEMBRANE_REST + response * (SPIKE_THRESHOLD - MEMBRANE_REST + 5.0);
        }
    }
    
    /* Step 1: 突触电流累加（用上一tick的发放）
     * R4：gate_gain_on 时把每条 PSP 同时累进 gate_in_sum[post]，
     * 再把 (g_j−1)·Σ 作为额外电流加到 hidden/motor（输入层不门控）。
     * gate_gain_on=0 时 gate_in_sum 不读不写 → 原路径逐位不变。 */
    if (gate_gain_on) {
        memset(net->gate_in_sum, 0, (size_t)net->neuron_count * sizeof(double));
    }
    for (s = 0; s < net->synapse_count; s++) {
        Neuron2* pre = &net->neurons[net->synapses[s].pre_id];
        Neuron2* post = &net->neurons[net->synapses[s].post_id];
        if (pre->is_spiking) {
            double cur = net->synapses[s].weight * net->hp.psp_factor;
            post->membrane_potential += cur;
            if (gate_gain_on) net->gate_in_sum[net->synapses[s].post_id] += cur;
        }
    }
    if (gate_gain_on) {
        for (int gi = net->input_count; gi < net->neuron_count; gi++) {
            double gu = net->gate_gain_logit[gi];
            if (gu < -4.0) gu = -4.0;
            if (gu >  4.0) gu =  4.0;
            double gf = 2.0 / (1.0 + exp(-gu));
            net->neurons[gi].membrane_potential += (gf - 1.0) * net->gate_in_sum[gi];
        }
    }
    
    /* Step 2: 清零 is_spiking → 膜电位衰减 → 发放判定 → motor 层 k-WTA */
    for (i = 0; i < net->neuron_count; i++) {
        net->neurons[i].is_spiking = 0;
        
        Neuron2* n = &net->neurons[i];
        /* v21 ALIF：循环开头先衰减适应状态（仅 hidden/motor，输入层豁免）。
         * alif_on=false 时整段跳过，adapt_a 恒为 0 → 旧路径逐位不变。 */
        if (alif_on && n->type != NT_INPUT_X && n->type != NT_INPUT_PROP) {
            n->adapt_a *= alif_rho;
        }
        /* 输入层（位置+本体感觉）：不衰减（持续刺激），但必须做发放判定！ */
        if (n->type != NT_INPUT_X && n->type != NT_INPUT_PROP) {
            /* 不应期 */
            if (n->refractory_remaining > 0) {
                n->refractory_remaining--;
                n->membrane_potential = MEMBRANE_REST;
                continue;
            }
            /* 膜电位衰减（v6：每神经元独立时间常数，默认 = MEMBRANE_DECAY；
             * R4：gate_decay_on 时改用可学习 d_j = sigmoid(z_j)，
             * 并在衰减前记录 v_j^{t−1} 供门控资格迹使用） */
            double md = n->membrane_decay;
            if (gate_decay_on) {
                net->gate_v_prev[i] = n->membrane_potential;
                double gz = net->gate_decay_logit[i];
                if (gz < -3.0) gz = -3.0;
                if (gz >  6.0) gz =  6.0;
                md = 1.0 / (1.0 + exp(-gz));
            }
            n->membrane_potential = n->membrane_potential * md + MEMBRANE_REST * (1.0 - md);
            
            /* base current + 膜电位噪声：
             * 噪声让 WTA winner 每次都略有不同 → 探索不同方向 → 碰到正反馈就能增强权重！
             * 噪声 σ=1.0mV 不大：不会淹没突触电流信号，但足够让 winner 抖动 */
            if (n->type == NT_HIDDEN) {
                /* v14（M1）：基电流改为可配（默认 2.0 = 旧字面量，逐位不变） */
                n->membrane_potential += net->hp.hidden_base_current;
                n->membrane_potential += r_gauss(0.0, 0.5);   /* 高斯噪声 σ=0.5（降噪提速） */
            } else if (n->type == NT_MOTOR_OMEGA1 || n->type == NT_MOTOR_OMEGA2) {
                n->membrane_potential += net->hp.motor_base_current;
                n->membrane_potential += r_gauss(0.0, 0.5);   /* σ=0.5：WTA 更稳，reward 信号更干净 */
            }
        }
        
        /* 发放判定（先标记，后统一处理 WTA 和膜电位重置）
         * v21 ALIF：阈值 = 静态阈值 + beta×适应状态；beta=0 时 thr 严格等于
         * n->spike_threshold，判定逐位不变。 */
        double thr = n->spike_threshold;
        if (alif_on && n->type != NT_INPUT_X && n->type != NT_INPUT_PROP) {
            thr += net->hp.alif_beta * n->adapt_a;
        }
        if (n->membrane_potential >= thr) {
            n->is_spiking = 1;
            if (n->type == NT_HIDDEN) hidden_spike_sum++;   /* v22 E-I 驱动 */
            /* v17（M4）：伪导数（在重置之前捕获）。
             * 偏离记录：预注册写的是 Bellec 分段线性式 z=α·max(0,1−|v−θ|/(θ−v_rest))，
             * 但本网络 EPSP = PSP_FACTOR×w = 25–75 mV 远大于阈值间隔 10 mV，跨阈时过冲常达
             * 数十 mV ⇒ 该式在运动层恒为 0，实测 320 ep 内 H→M/I→M 权重零更新（梯度消失）。
             * 故改用**常数代理**（等价于"在阈值处取梯度 α"，硬重置 LIF 的常规做法）；
             * 见 audit/m4_eprop_report。 */
            if (net->hp.eprop_mode) {
                net->ep_z[i] = net->hp.eprop_alpha;
            }
        }
    }

    /* v22（B2-EI，2026-11-20 签字）：IIN 侧抑制，在 k-WTA 之前对 motor 膜电位注入负电流。
     * IIN 是网络内部真实神经元：驱动 = 本 tick hidden 群体发放率（Step2 已更新 is_spiking）。
     * 膜电位衰减 + 驱动累积，超自身阈值发放后按确定性均匀分区抑制对应 motor 段
     * （IIN k → motor 索引 [k*M/n,(k+1)*M/n)，覆盖全部、结构对称，非手工选边）。
     * ei_mode=0 时整段跳过 ⇒ 旧路径逐位不变；不碰权重/clamp/资格迹/k-WTA 语义，
     * winner 仍在抑制后的膜电位上由 k-WTA 自主排序产生。 */
    if (net->hp.ei_mode >= 1 && net->hp.ei_n > 0) {
        int n_iin = net->hp.ei_n;
        if (n_iin > EI_MAX_N) n_iin = EI_MAX_N;
        double ei_decay = (net->hp.ei_tau > 0.0) ? exp(-1.0 / net->hp.ei_tau) : 0.0;
        double drive = (net->hidden_count > 0)
                       ? (double)hidden_spike_sum / (double)net->hidden_count : 0.0;
        net->ei_drive_sum = drive;
        int m1_base = net->input_count + net->hidden_count;
        int m2_base = m1_base + net->motor1_count;
        int m_total = net->motor1_count + net->motor2_count;
        int mode2 = (net->hp.ei_mode == 2);
        double inv_2sig2 = (net->hp.ei_sigma > 0.0)
                           ? 1.0 / (2.0 * net->hp.ei_sigma * net->hp.ei_sigma) : 0.0;
        for (int k = 0; k < n_iin; k++) {
            double ei_thr = 0.10 + 0.80 * (double)(k + 1) / (double)n_iin;
            net->ei_v[k] = ei_decay * net->ei_v[k] + drive;
            net->ei_spk[k] = 0;
            if (net->ei_v[k] < ei_thr) continue;   /* 未达阈值：本 tick 不注入 */
            double amt = net->ei_v[k];             /* 活动依赖：注入量随 IIN 活动连续变化 */
            net->ei_v[k] = 0.0;                    /* 硬重置 */
            net->ei_spk[k] = 1;
            if (!mode2) {
                /* v22 均匀硬分区（保持可复现） */
                int lo = (int)((long long)k * m_total / n_iin);
                int hi = (int)((long long)(k + 1) * m_total / n_iin);
                if (hi > m_total) hi = m_total;
                for (int m = lo; m < hi; m++) {
                    net->neurons[m1_base + m].membrane_potential -= net->hp.ei_w;
                }
            } else {
                /* v23 高斯选择性：IIN 中心偏好 c_k 均匀覆盖 [-0.5,0.5]，
                 * 对每层 motor 按 |c_k − pref_j| 高斯加权；注入量 ∝ ei_w·amt·g/n。 */
                double c_k = -0.5 + (double)(k + 0.5) / (double)n_iin;
                double scale = net->hp.ei_w * amt / (double)n_iin;
                for (int layer = 0; layer < 2; layer++) {
                    int base = (layer == 0) ? m1_base : m2_base;
                    int cnt  = (layer == 0) ? net->motor1_count : net->motor2_count;
                    for (int j = 0; j < cnt; j++) {
                        double dp = c_k - net->neurons[base + j].pref_omega;
                        double g = exp(-dp * dp * inv_2sig2);
                        net->neurons[base + j].membrane_potential -= scale * g;
                    }
                }
            }
        }
    }
    
    /* MOTOR 层 k-winner-take-all：每关节只让 K=3 个运动神经元 spike
     * K 小 → 方向更明确（正负池不会数量相当抵消），学习更快
     * 正确算法：遍历找膜电位最高的 K 个（不断替换最小的 winner）*/
    {
        enum { WTA_MAX = 64 };
        int m1_base = net->input_count + net->hidden_count;
        int m2_base = m1_base + net->motor1_count;
        int WTA_K = net->hp.wta_k;  /* 运行时可配，默认 3 */
        if (WTA_K < 1) WTA_K = 1;
        if (WTA_K > WTA_MAX) WTA_K = WTA_MAX;
        
        for (int m_layer = 0; m_layer < 2; m_layer++) {
            int base = (m_layer == 0) ? m1_base : m2_base;
            int count = (m_layer == 0) ? net->motor1_count : net->motor2_count;

            /* v7 decode_mode=3（PDc 群体解码）：不做 k-WTA 截断，
             * 保留本 tick 所有越阈的运动神经元；Step 4 的 else 分支按全部发放
             * 神经元对 pref_omega 取平均，即 Σ s_i·pref_i / Σ s_i。 */
            if (net->hp.decode_mode == 3) continue;
            
            /* 正确的 k-winner 算法：
             * 维护 K 个 winner，每次找到最小的 winner，若当前神经元更大则替换 */
            int winners[WTA_MAX];
            for (int w = 0; w < WTA_K; w++) winners[w] = -1;
            
            for (int j = 0; j < count; j++) {
                /* 找 winners 中膜电位最小的那个（包括空位置 -1）*/
                int min_w = 0;
                for (int w = 1; w < WTA_K; w++) {
                    if (winners[w] == -1) { min_w = w; break; }
                    if (winners[min_w] == -1) continue;
                    if (net->neurons[base + winners[w]].membrane_potential < 
                        net->neurons[base + winners[min_w]].membrane_potential) min_w = w;
                }
                
                double cur_v = net->neurons[base + j].membrane_potential;
                /* 如果 min_w 是空的，或者当前神经元比最小的 winner 更大 → 替换 */
                if (winners[min_w] == -1 || cur_v > net->neurons[base + winners[min_w]].membrane_potential) {
                    winners[min_w] = j;
                }
            }
            
            /* 先清零所有，再标记 winner */
            for (int j = 0; j < count; j++) net->neurons[base + j].is_spiking = 0;
            for (int w = 0; w < WTA_K; w++) {
                if (winners[w] >= 0) {
                    net->neurons[base + winners[w]].is_spiking = 1;
                }
            }
            
            /* 加权解码：膜电位尚未被 winner 重置，按相对阈值强度加权 pref_omega */
            if (net->hp.decode_mode == 2) {
                double wsum = 0.0, wtot = 0.0;
                for (int w = 0; w < WTA_K; w++) {
                    if (winners[w] < 0) continue;
                    Neuron2* wn = &net->neurons[base + winners[w]];
                    double v = (wn->membrane_potential - MEMBRANE_REST) * wn->tuning_width;
                    if (v < 1e-6) v = 1e-6;
                    wsum += v * wn->pref_omega;
                    wtot += v;
                }
                double cmd = (wtot > 0.0) ? wsum / wtot : 0.0;
                if (m_layer == 0) net->decoded_omega1 = cmd;
                else              net->decoded_omega2 = cmd;
            }
        }
    }
    
    /* 最后统一处理：设置 last_spike_tick + 不应期 + 重置膜电位 */
    for (i = 0; i < net->neuron_count; i++) {
        if (!net->neurons[i].is_spiking) continue;
        Neuron2* n = &net->neurons[i];
        n->last_spike_tick = net->current_tick;
        if (n->type != NT_INPUT_X && n->type != NT_INPUT_PROP) {
            n->refractory_remaining = REFRACTORY_TICKS;
            /* v21 ALIF：每发放一次，适应状态 +1（仅 hidden/motor）。
             * WTA 已在此前把非 winner 的 is_spiking 清零，故只有实际 winner 累加。 */
            if (alif_on) n->adapt_a += 1.0;
            net->spike_count++;   /* Gate 0：hidden+motor 发放计数，整数自增 */
        }
        n->membrane_potential = MEMBRANE_REST;
    }
    
    /* v12（T2j）：速率迹更新（指数滑动平均发放率）；rate_tau<=0 时整段跳过 */
    if (net->rate_tau > 0.0 && net->rate) {
        const double a_rate = 1.0 / net->rate_tau;
        for (i = 0; i < net->neuron_count; i++) {
            double s = net->neurons[i].is_spiking ? 1.0 : 0.0;
            net->rate[i] += a_rate * (s - net->rate[i]);
        }
    }
    
    /* Step 3: 资格迹更新（事件驱动）
     * v17（M4）：e-prop 模式改用 tick 末的「前突触滤波迹」，此处整体跳过，避免双重更新 */
    for (s = 0; net->hp.eprop_mode == 0 && s < net->synapse_count; s++) {
        Neuron2* pre = &net->neurons[net->synapses[s].pre_id];
        Neuron2* post = &net->neurons[net->synapses[s].post_id];
        
        if (!pre->is_spiking && !post->is_spiking) continue;
        
        int delta_tick = net->current_tick - net->synapses[s].last_stdp_tick;
        if (delta_tick > 1) {
            net->synapses[s].eligibility_trace *= pow(net->hp.lambda_trace, (double)delta_tick - 1.0);
        }
        net->synapses[s].last_stdp_tick = net->current_tick;
        
        #if ELIGIBILITY_TRACE_ENABLE
        if (net->use_eligibility_trace) {
            double stdp_val = 0.0;
            /* STDP：pre→post 时间差 → LTP，post→pre 时间差 → LTD
             * 关键修复：I→M 突触跳过分支1（pre-then-post LTD）！
             * 原因：INPUT 每 tick 都 spike（持续编码），MOTOR 也常 spike
             * 两个分支同时触发，a_minus(0.06)>a_plus(0.05) → net LTD
             * → R-STDP 的 err*trace 被反转！学习停滞！
             * 对于 I→M 突触，只保留分支2（post spike, pre 已 spike → LTP）
             * H→H 和 H→M 突触保持完整 STDP */
            int is_I_to_M = (pre->type == NT_INPUT_X || pre->type == NT_INPUT_PROP) &&
                            (post->type == NT_MOTOR_OMEGA1 || post->type == NT_MOTOR_OMEGA2);
            
            if (!is_I_to_M && pre->is_spiking && post->last_spike_tick > 0) {
                /* 分支1: pre 在 post 后 spike → LTD（只对非 I→M 生效） */
                stdp_val += stdp_kernel2(net, -(double)(net->current_tick - post->last_spike_tick));
            }
            if (post->is_spiking && pre->last_spike_tick > 0) {
                /* 分支2: pre 在 post 前 spike → LTP（对所有突触生效） */
                stdp_val += stdp_kernel2(net, (double)(net->current_tick - pre->last_spike_tick));
            }
            net->synapses[s].eligibility_trace += stdp_val;
            /* 截断幅度运行时可配：默认 1.0（旧版行为），<=0 表示不截断 */
            double tc = net->hp.trace_clamp;
            if (tc > 0.0) {
                if (net->synapses[s].eligibility_trace >  tc) net->synapses[s].eligibility_trace =  tc;
                if (net->synapses[s].eligibility_trace < -tc) net->synapses[s].eligibility_trace = -tc;
            }
        } else {
            net->synapses[s].eligibility_trace = 0.0;
        }
        #else
        net->synapses[s].eligibility_trace = 0.0;
        #endif
    }
    
    /* Step 4: SNN 解码 → 直接平均所有 spike winner 的 pref_omega
     * STDP 是 spike-based，解码也用 spike-based 方式，信号匹配 */
    double omega1_cmd = 0.0, omega2_cmd = 0.0;
    if (net->ext_on && net->ext_beta) {
        /* v8 T2 上界：外部线性读出 ω = Σ s_i·β_i（不碰权重、不碰学习）
         * v9 T2c：源层可选（0=hidden / 1=input / 2=input⊕hidden），base/cnt 随之切换。 */
        const int src_input = (net->ext_src == 1 || net->ext_src == 2);
        const int base = src_input ? 0 : net->input_count;
        const int cnt  = (net->ext_src == 2) ? (net->input_count + net->hidden_count)
                       : (net->ext_src == 1) ? net->input_count : net->hidden_count;
        double s1 = 0.0, s2 = 0.0;
        for (int hi = 0; hi < cnt; hi++) {
            double val;
            if (net->ext_rate && net->rate) {
                val = net->rate[base + hi];
            } else {
                if (!net->neurons[base + hi].is_spiking) continue;
                val = 1.0;
            }
            if (val == 0.0) continue;
            s1 += val * net->ext_beta[hi];
            s2 += val * net->ext_beta[cnt + hi];
        }
        omega1_cmd = s1;
        omega2_cmd = s2;
    } else if (net->drive_mode == 1) {
        /* v8 评估链路对照：直接用上一 tick 的解析 ω*（1 tick 延迟，已记录在报告里） */
        omega1_cmd = net->cf_omega1_star;
        omega2_cmd = net->cf_omega2_star;
    } else if (net->hp.decode_mode == 2) {
        /* 加权解码结果在 WTA 阶段算好（膜电位那时还未被重置） */
        omega1_cmd = net->decoded_omega1;
        omega2_cmd = net->decoded_omega2;
    } else {
        int m1_base = net->input_count + net->hidden_count;
        int m2_base = m1_base + net->motor1_count;
        
        for (int j = 0; j < 2; j++) {
            int m_base = (j == 0) ? m1_base : m2_base;
            int m_count = (j == 0) ? net->motor1_count : net->motor2_count;
            
            int w_count = 0; double w_sum = 0.0;
            for (int i = 0; i < m_count; i++) {
                Neuron2* n = &net->neurons[m_base + i];
                if (!n->is_spiking) continue;
                w_sum += n->pref_omega;
                w_count++;
            }
            double cmd = (w_count > 0) ? w_sum / (double)w_count : 0.0;
            
            if (j == 0) omega1_cmd = cmd; else omega2_cmd = cmd;
        }
    }
    
    /* 解码后加小探索噪声 σ=0.02：最优值 */
    omega1_cmd += r_gauss(0.0, 0.02);
    omega2_cmd += r_gauss(0.0, 0.02);
    omega1_cmd = fmax(-0.5, fmin(0.5, omega1_cmd));
    omega2_cmd = fmax(-0.5, fmin(0.5, omega2_cmd));
    
    net->decoded_omega1 = omega1_cmd;
    net->decoded_omega2 = omega2_cmd;

    /* v24（B2-fan/EMA，2026-11-20 签字）：解码输出一阶低通 τ=decode_ema。
     * 只作用于驱动臂的 omega；decoded_omega*（学习/诊断用）与 cf_err*（攀爬纤维）
     * 仍用未平滑的原始解码值 ⇒ 学习信号零改动，纯解码侧操纵。
     * decode_ema=0 时整段跳过 ⇒ 旧路径逐位不变。
     * 实现位置注：预注册 §2 草案写的是 arm_step 内，实际放在 net2_tick 调用点，
     * 等效且避免改 arm_step 公开语义与 ArmState 布局（报告偏离表记录）。 */
    double drive1 = omega1_cmd, drive2 = omega2_cmd;
    if (net->hp.decode_ema > 0) {
        double alpha = 1.0 / (double)net->hp.decode_ema;
        net->dec_ema1 += alpha * (drive1 - net->dec_ema1);
        net->dec_ema2 += alpha * (drive2 - net->dec_ema2);
        drive1 = net->dec_ema1;
        drive2 = net->dec_ema2;
    }

    /* Step 5: 物理模拟一步 */
    arm_step(&net->arm, drive1, drive2);

    /* Step 5b: 攀爬纤维误差信号 —— 感觉目标误差 → 关节级运动指令误差
     * 生物学对应：小脑攀爬纤维在运动进行中（而非试次结束）传递感觉预测
     * 误差，诱导平行纤维–浦肯野细胞突触的定向 LTD，校准内部逆模型。
     * 工程实现：用 Jacobian 转置（最速下降方向，天然避开求逆奇异）把末端
     * 指向目标的单位向量映射成期望关节角速度 omega*，与实际解码 omega 的
     * 差即为逐 tick、连续、有符号、方向性的误差。密度远高于稀疏到达奖励。
     * 结果由 net2_inject_reward2 在本 tick 末随奖励一起入队，下一 tick 开头生效。*/
    {
        double t1 = net->arm.theta1, t2 = net->arm.theta2;
        double s1 = sin(t1), c1 = cos(t1);
        double s12 = sin(t1 + t2), c12 = cos(t1 + t2);
        double J11 = -ARM_L1 * s1 - ARM_L2 * s12;
        double J21 =  ARM_L1 * c1 + ARM_L2 * c12;
        double J12 = -ARM_L2 * s12;
        double J22 =  ARM_L2 * c12;
        double dx = net->arm.target_x - net->arm.end_x;
        double dy = net->arm.target_y - net->arm.end_y;
        double d  = sqrt(dx * dx + dy * dy);
        double ux = 0.0, uy = 0.0;
        if (d > 1e-6) { ux = dx / d; uy = dy / d; }
        double g1 = J11 * ux + J21 * uy;   /* J^T · u */
        double g2 = J12 * ux + J22 * uy;
        /* 接近目标时把期望速度收敛到 0，避免到达点附近持续抖动 */
        double prox = (d < 0.15) ? d / 0.15 : 1.0;
        double lam = (net->hp.cf_lambda > 0.0) ? net->hp.cf_lambda : 1.0;
        double w1s = clamp2(0.5 * g1 / lam, -0.5, 0.5) * prox;
        double w2s = clamp2(0.5 * g2 / lam, -0.5, 0.5) * prox;
        net->cf_omega1_star = w1s;
        net->cf_omega2_star = w2s;
        net->cf_err1 = clamp2(w1s - omega1_cmd, -1.0, 1.0);
        net->cf_err2 = clamp2(w2s - omega2_cmd, -1.0, 1.0);
        /* 内部模型对误差的预期：EMA ~50 tick。注入的是 de = e - EMA(e)，
         * 即「超出预期的那部分误差」，攀爬纤维在误差已被预测时沉默。 */
        const double CF_EMA_ALPHA = 0.02;
        net->cf_ema1 += CF_EMA_ALPHA * (net->cf_err1 - net->cf_ema1);
        net->cf_ema2 += CF_EMA_ALPHA * (net->cf_err2 - net->cf_ema2);
    }

    /* v18（B2-struct，2026-11-18 签字）：共激活计数——为下一次结构轮选边用。
     * 只统计 (pre ∈ input∪hidden, post ∈ motor) 且同 tick 双方都发放的对，饱和 uint16。
     * struct_mode=0 → 整段跳过（连缓冲都不分配）⇒ 旧路径逐位不变。 */
    if (net->hp.struct_mode > 0) {
        if (struct_ensure_coact(net) == 0) {
            const int cm1b = net->input_count + net->hidden_count;
            const int cols = net->coact_cols;
            int s2;
            for (s2 = 0; s2 < net->synapse_count; s2++) {
                Synapse2* sy2 = &net->synapses[s2];
                int po2 = sy2->post_id;
                if (po2 < cm1b) continue;
                if (!net->neurons[po2].is_spiking) continue;
                if (!net->neurons[sy2->pre_id].is_spiking) continue;
                {
                    unsigned short* c = &net->coact[(size_t)sy2->pre_id * (size_t)cols
                                                    + (size_t)(po2 - cm1b)];
                    if (*c < 65535) (*c)++;
                }
            }
        }
    }

    /* v17（M4，负责人 2026-11-17「签字」）：symmetric e-prop
     *   L_j = Σ_k w_{j→k}·e_k （k 为运动层，用真实输出权重；e_k = clamp(ω*_k − ω_k, ±1)）
     *   z_j = α·max(0, 1 − |v_j − θ_j| / (θ_j − v_rest))
     *   ē_ij ← λ·ē_ij + pre_spike_i（截断到 trace_clamp）
     *   Δw_ij = lr · L_post · z_post · ē_ij（仅在后突触发放的 tick 施加），ADAM 一阶/二阶矩
     * eprop_mode=0 时整段跳过 → 旧路径逐位不变 */
    if (net->hp.eprop_mode && net->use_reward_modulation) {
        /* use_reward_modulation 是 host 的「学习开关」（评估段置 0）⇒ e-prop 也在此冻结，
         * 与 R-STDP 的评测语义保持一致 */
        const int m1b = net->input_count + net->hidden_count;
        const int m2b = m1b + net->motor1_count;
        const int ntot = net->neuron_count;
        double e1 = clamp2(net->cf_omega1_star - omega1_cmd, -1.0, 1.0);
        double e2 = clamp2(net->cf_omega2_star - omega2_cmd, -1.0, 1.0);

        /* 1) 伪导数已在发放判定处（重置之前）写入 ep_z[]，此处不再重算。
         *    非发放神经元的 ep_z 值不参与更新（更新只对 post->is_spiking 施加）。 */

        /* 2) 学习信号：输出层 = 任务误差 × 该运动神经元对指令的**有符号**贡献。
         *    解码为 ω = (1/K)·Σ_{winners} pref_i ⇒ ∂ω/∂s_i = pref_i/K，
         *    故 err_i = e·pref_i（省去常数 1/K，ADAM 归一化后不影响方向）。
         *    早期实现把 e1 一律赋给 ω1 群**全体**（含 pref<0 的另一半），
         *    等于要求"正负两个池同时加强"⇒ 净指令不动、只把总活动压向 0：
         *    实测 corr_main≈0、sign_acc≈0.49（掷硬币），见 audit/m4_eprop_report §6。 */
        for (i = 0; i < ntot; i++) net->ep_L[i] = 0.0;
        /* R4c（2026-11-29）：训练 tick 内先更新运动层 RLS 前向模型并算出相对信用 q_j，
         * 再把 κ·q_j·|e_k| 与解析误差项并联注入运动层学习信号。fwd_mode=0 时整段跳过。 */
        if (net->hp.fwd_mode) fwd_update_credit(net);
        if (net->hp.fwd_mode) {
            double kappa = net->hp.fwd_kappa;
            double a1 = fabs(e1), a2 = fabs(e2);
            for (i = m1b; i < m2b; i++)
                net->ep_L[i] = e1 * net->neurons[i].pref_omega + kappa * net->fwd_q[i] * a1;
            for (i = m2b; i < ntot; i++)
                net->ep_L[i] = e2 * net->neurons[i].pref_omega + kappa * net->fwd_q[i] * a2;
        } else {
            for (i = m1b; i < m2b; i++)  net->ep_L[i] = e1 * net->neurons[i].pref_omega;
            for (i = m2b; i < ntot; i++) net->ep_L[i] = e2 * net->neurons[i].pref_omega;
        }
        for (s = 0; s < net->synapse_count; s++) {
            Synapse2* sy = &net->synapses[s];
            int po = sy->post_id;
            if (po < m1b) continue;                       /* 只从运动层往回传 */
            net->ep_L[sy->pre_id] += sy->weight * net->ep_L[po];   /* 对称反馈：真实输出权重 */
        }

        /* 3) 前突触滤波迹 + 逐突触 ADAM */
        net->ep_step++;
        {
            double b1 = net->hp.eprop_beta1, b2 = net->hp.eprop_beta2;
            double c1 = 1.0 - pow(b1, (double)net->ep_step);
            double c2 = 1.0 - pow(b2, (double)net->ep_step);
            double lr = net->hp.eprop_lr, eps = net->hp.eprop_eps;
            double lam = net->hp.lambda_trace * 0.95;   /* 迹的 tick 衰减 */
            double tc = net->hp.trace_clamp;
            int scope_im_only = (net->hp.eprop_scope == 1);
            /* v21（B2-ALIF B 路径）：适应资格向量递推参数。
             * 实现诠释（记入 §8 偏离）：eps_a 是资格迹 e 的指数滑动平均（低通），
             *   eps_a^t = rho_a·eps_a^{t-1} + (1−rho_a)·e^{t-1}，
             * 代表"过去资格迹对当前适应阈值的贡献"（−beta·da/dv 的积分效应）；
             *   e_eff = e − beta_eff·eps_a（与 e 同量纲）。
             * 2026-11-19 首次实现误用 eps_a=rho·eps_a+e（无 (1−rho) 归一化），
             * 在 tau_a=100(rho=0.99) 下放大 100× 致 medR 崩溃(3.47)，已修正为上述低通形式。
             * beta_eff = beta/(v_th−v_rest) = beta/10：论文 beta 无量纲，本仓库 beta 为 mV，
             * 按阈值间隔 10 mV 归一。beta=0 时整段跳过 ⇒ 旧路径逐位不变。 */
            int adapt_on = (net->hp.alif_beta > 0.0 && net->hp.alif_bpath == 1);
            double adapt_rho = (net->hp.alif_tau_a > 0.0) ? exp(-1.0 / net->hp.alif_tau_a) : 0.0;
            double beta_eff = net->hp.alif_beta / 10.0;
            /* 资格迹 = Σ_{t'≤t} λ^{t−t'}·z_post(t')·ē_pre(t')，**每 tick 更新并施加一次 ADAM**。
             * 早期实现把 ADAM 放在"后突触发放的那一 tick"，等价于每 tick 数千次步进，
             * lr=1e-3 时 80 ep 内 H→H 99.94% 顶到 10（发散）；
             * 证据与「运动层确已更新」的验证见 audit/m4_eprop_report_2026-11-17.md；
             * 按 e-prop 的连续时间形式改为逐 tick 单步，步长与 tick 数线性对应。 */
            for (s = 0; s < net->synapse_count; s++) {
                Synapse2* sy = &net->synapses[s];
                Neuron2* pre = &net->neurons[sy->pre_id];
                Neuron2* post = &net->neurons[sy->post_id];
                double prev_e = sy->eligibility_trace;   /* e^{t-1}，供适应资格向量递推 */
                sy->eligibility_trace *= lam;
                if (pre->is_spiking && post->is_spiking) {
                    sy->eligibility_trace += net->ep_z[sy->post_id];
                }
                if (tc > 0.0) {
                    if (sy->eligibility_trace >  tc) sy->eligibility_trace =  tc;
                    if (sy->eligibility_trace < -tc) sy->eligibility_trace = -tc;
                }
                if (scope_im_only) {
                    int pre_in = (pre->type == NT_INPUT_X || pre->type == NT_INPUT_PROP);
                    int post_m = (post->type == NT_MOTOR_OMEGA1 || post->type == NT_MOTOR_OMEGA2);
                    if (!(pre_in && post_m)) continue;
                }
                double ct = sy->eligibility_trace;
                /* v21（B 路径）：适应阈值对资格迹的扣减（修正版，低通）。
                 * eps_a^t = rho_a·eps_a^{t-1} + (1−rho_a)·e^{t-1}：资格迹的低通记忆；
                 * e_eff = e − beta_eff·eps_a（同量纲）。只改 ct（进 ADAM 的有效迹），
                 * 不改 sy->eligibility_trace 本体递推 ⇒ beta=0 时 ct 严格等于原值。 */
                if (adapt_on) {
                    net->ep_eps_a[s] = adapt_rho * net->ep_eps_a[s] + (1.0 - adapt_rho) * prev_e;
                    ct -= beta_eff * net->ep_eps_a[s];
                }
                if (ct > -1e-9 && ct < 1e-9) continue;   /* 迹近零 → 本 tick 无梯度 */
                double g = net->ep_L[sy->post_id] * ct;
                if (g == 0.0) continue;
                double m = b1 * net->ep_m[s] + (1.0 - b1) * g;
                double v = b2 * net->ep_v[s] + (1.0 - b2) * g * g;
                net->ep_m[s] = m;
                net->ep_v[s] = v;
                double dw = lr * (m / c1) / (sqrt(v / c2) + eps);
                sy->weight = clamp2(sy->weight + dw, WEIGHT_MIN, WEIGHT_MAX);
            }
        }

        /* R4（2026-11-28，audit/b2_r4_prereg_2026-11-28.md）：门控资格迹 + 逐神经元 Adam。
         * 与冻结权重迹同构的一阶局部形式（不含 W_rec 递归传播）：
         *   e_d,j ← λ·e_d,j + ψ_j·d'_j·v_j^{t−1}
         *   e_u,j ← λ·e_u,j + ψ_j·g'_j·Σ_i w_ij·s_i
         *   Δz_j = Adam(L_j·e_d,j)，Δu_j = Adam(L_j·e_u,j)
         * gate_mode=0 时整段跳过 ⇒ 冻结路径逐位不变。 */
        if (net->hp.gate_mode != 0) {
            int j, sr;
            double glr = net->hp.gate_lr;
            double gb1 = net->hp.eprop_beta1, gb2 = net->hp.eprop_beta2;
            double geps = net->hp.eprop_eps;
            double glam = net->hp.lambda_trace * 0.95;
            const int rec_on = (net->hp.gate_rec != 0);
            /* R4b（audit/b2_r4b_prereg_2026-11-28.md）：完整递归项取 t−1 的迹，
             * 只经既有出边累加（rec_j = Σ_{j→k} W_jk·e_k）；gate_rec=0 时整段跳过。 */
            if (rec_on) {
                memset(net->gate_rec_d, 0, (size_t)net->neuron_count * sizeof(double));
                memset(net->gate_rec_u, 0, (size_t)net->neuron_count * sizeof(double));
                for (sr = 0; sr < net->synapse_count; sr++) {
                    int p = net->synapses[sr].pre_id;
                    if (p < net->input_count) continue;
                    double w = net->synapses[sr].weight;
                    int q = net->synapses[sr].post_id;
                    net->gate_rec_d[p] += w * net->gate_eg_d[q];
                    net->gate_rec_u[p] += w * net->gate_eg_u[q];
                }
            }
            net->gate_step++;
            double gc1 = 1.0 - pow(gb1, (double)net->gate_step);
            double gc2 = 1.0 - pow(gb2, (double)net->gate_step);
            for (j = net->input_count; j < net->neuron_count; j++) {
                Neuron2* gn = &net->neurons[j];
                double psi = gn->is_spiking ? net->hp.eprop_alpha : 0.0;
                double Lj = net->ep_L[j];
                if (gate_decay_on) {
                    double z = net->gate_decay_logit[j];
                    if (z < -3.0) z = -3.0;
                    if (z >  6.0) z =  6.0;
                    double d = 1.0 / (1.0 + exp(-z));
                    double dp = d * (1.0 - d);
                    /* 本模拟器的衰减式为 v ← d·v + rest·(1−d)，故 ∂v/∂d = v−rest；
                     * 用 (v_prev − MEMBRANE_REST) 而不是裸 v，避免 −65 mV 直流项
                     * 主导梯度（B0 的 v 无静息项，等价于 rest=0）。 */
                    net->gate_eg_d[j] = glam * net->gate_eg_d[j]
                                        + psi * dp * ((net->gate_v_prev[j] - MEMBRANE_REST)
                                                      + (rec_on ? net->gate_rec_d[j] : 0.0));
                    double gg = Lj * net->gate_eg_d[j];
                    double gm = gb1 * net->gate_m_d[j] + (1.0 - gb1) * gg;
                    double gv = gb2 * net->gate_v_d[j] + (1.0 - gb2) * gg * gg;
                    net->gate_m_d[j] = gm; net->gate_v_d[j] = gv;
                    double dz = glr * (gm / gc1) / (sqrt(gv / gc2) + geps);
                    double zn = z + dz;
                    if (zn < -3.0) zn = -3.0;
                    if (zn >  6.0) zn =  6.0;
                    net->gate_drift_d += fabs(zn - z);
                    net->gate_decay_logit[j] = zn;
                }
                if (gate_gain_on) {
                    double u = net->gate_gain_logit[j];
                    if (u < -4.0) u = -4.0;
                    if (u >  4.0) u =  4.0;
                    double sg = 1.0 / (1.0 + exp(-u));
                    double gp = 2.0 * sg * (1.0 - sg);
                    net->gate_eg_u[j] = glam * net->gate_eg_u[j]
                                        + psi * gp * (net->gate_in_sum[j]
                                                      + (rec_on ? net->gate_rec_u[j] : 0.0));
                    double gg = Lj * net->gate_eg_u[j];
                    double gm = gb1 * net->gate_m_u[j] + (1.0 - gb1) * gg;
                    double gv = gb2 * net->gate_v_u[j] + (1.0 - gb2) * gg * gg;
                    net->gate_m_u[j] = gm; net->gate_v_u[j] = gv;
                    double du = glr * (gm / gc1) / (sqrt(gv / gc2) + geps);
                    double un = u + du;
                    if (un < -4.0) un = -4.0;
                    if (un >  4.0) un =  4.0;
                    net->gate_drift_u += fabs(un - u);
                    net->gate_gain_logit[j] = un;
                }
            }
        }
    }

    /* reward queue 已移到 tick 开头处理（修正了 1 tick 的时序错位） */
}

/* ============================================================
 * v18（B2-struct，负责人 2026-11-18 签字，预注册 audit/b2_struct_prereg_2026-11-18.md）
 * 结构轮：只生长、不剪枝。host 在每个 episode 边界调用（内部早退，未到轮次时开销≈0）。
 *   struct_mode=1 活动依赖：候选按 coact/(1+出度) 排序，为入度不足的运动神经元补到 F_MIN
 *   struct_mode=2 随机生长：新增数量同 1，但 (pre,post) 随机（对照臂 C，排除"多连接=更好"）
 *   struct_mode=3 按索引补入度：候选按 pre 序号取，不看共激活（臂 D）
 * 预算：总量 ≤ struct_budget×S0；单轮 ≤ struct_round_frac×S0（S0 = 初始突触数）。
 * out4 = [本轮新增, 总突触数, 入度最小, 入度中位]（可为 NULL）。
 * ============================================================ */
int net2_struct_round(NetworkState2* net, int ep, int* out4) {
    HyperParams2* hp;
    int m1b, ntot, nm, rows, cols, S0, budget_total, budget_round, cap;
    int *fanin = NULL, *odeg = NULL, *need = NULL, *order = NULL;
    unsigned char* conn = NULL;
    double* wbuf = NULL;
    int i, s, added = 0, to_add, nI = 0, nH = 0;
    double wItoM, wHtoM;
    int is_round, fail = 0;

    if (!net) return -1;
    hp = &net->hp;
    if (out4) { out4[0] = 0; out4[1] = net->synapse_count; out4[2] = 0; out4[3] = 0; }
    if (hp->struct_mode <= 0 || hp->struct_interval <= 0) return 0;
    if (ep <= 0) return 0;
    if (struct_ensure_coact(net) != 0) return -1;

    m1b  = net->input_count + net->hidden_count;
    ntot = net->neuron_count;
    nm   = net->motor1_count + net->motor2_count;
    rows = net->coact_rows;
    cols = net->coact_cols;
    if (rows != m1b || cols != nm) return -1;

    is_round = ((ep % hp->struct_interval) == 0);
    if (!is_round) {
        /* 窗口重置：每 struct_window ep 清零 ⇒ 到结构轮时缓冲≈最近一个窗口 */
        if (hp->struct_window > 0 && (ep % hp->struct_window) == 0)
            memset(net->coact, 0, (size_t)rows * (size_t)cols * sizeof(unsigned short));
        return 0;
    }

    S0 = net->synapse_count - net->struct_added;      /* 初始突触数 */
    budget_total = (int)(S0 * hp->struct_budget) - net->struct_added;
    budget_round = (int)(S0 * hp->struct_round_frac);
    cap = (budget_total < budget_round) ? budget_total : budget_round;
    if (cap <= 1) return 0;                            /* 预算耗尽 → 不再生长 */

    fanin = (int*)calloc((size_t)nm, sizeof(int));
    odeg  = (int*)calloc((size_t)rows, sizeof(int));
    need  = (int*)calloc((size_t)nm, sizeof(int));
    order = (int*)calloc((size_t)nm, sizeof(int));
    conn  = (unsigned char*)calloc((size_t)rows * (size_t)cols, 1);
    wbuf  = (double*)calloc((size_t)(net->synapse_count > 0 ? net->synapse_count : 1), sizeof(double));
    if (!fanin || !odeg || !need || !order || !conn || !wbuf) { fail = 1; goto done; }

    for (s = 0; s < net->synapse_count; s++) {
        int po = net->synapses[s].post_id;
        int pr = net->synapses[s].pre_id;
        if (po < m1b || po >= ntot) continue;
        fanin[po - m1b]++;
        if (pr >= 0 && pr < rows) {
            odeg[pr]++;
            conn[(size_t)pr * (size_t)cols + (size_t)(po - m1b)] = 1;
        }
    }

    /* 新边权重 = scale × 同通路中位数：I→M 从 buffer 头、H→M 从 buffer 尾各自堆叠 */
    for (s = 0; s < net->synapse_count; s++) {
        int po = net->synapses[s].post_id;
        int pr = net->synapses[s].pre_id;
        if (po < m1b || po >= ntot) continue;
        if (pr < net->input_count) {
            wbuf[nI++] = net->synapses[s].weight;
        } else if (pr < m1b) {
            wbuf[(net->synapse_count - 1) - nH] = net->synapses[s].weight;
            nH++;
        }
    }
    wItoM = median_inplace(wbuf, nI);
    wHtoM = median_inplace(wbuf + (net->synapse_count - nH), nH);
    if (wItoM <= 0.0) wItoM = 1.0;
    if (wHtoM <= 0.0) wHtoM = 1.0;
    wItoM = clamp2(hp->struct_new_scale * wItoM, WEIGHT_MIN, WEIGHT_MAX);
    wHtoM = clamp2(hp->struct_new_scale * wHtoM, WEIGHT_MIN, WEIGHT_MAX);

    to_add = 0;
    for (i = 0; i < nm; i++) {
        need[i] = hp->struct_fmin - fanin[i];
        if (need[i] < 0) need[i] = 0;
        order[i] = i;
        to_add += need[i];
    }
    if (to_add > cap) to_add = cap;

    /* 预留 ep_m/ep_v 槽位：新增突触必须有 ADAM 状态，否则索引越界 */
    if (to_add > 0) {
        int ns = net->synapse_count + to_add;
        double* tmp = (double*)realloc(net->ep_m, (size_t)ns * sizeof(double));
        if (!tmp) { fail = 1; goto done; }
        net->ep_m = tmp;
        tmp = (double*)realloc(net->ep_v, (size_t)ns * sizeof(double));
        if (!tmp) { fail = 1; goto done; }
        net->ep_v = tmp;
        tmp = (double*)realloc(net->ep_eps_a, (size_t)ns * sizeof(double));
        if (!tmp) { fail = 1; goto done; }
        net->ep_eps_a = tmp;
        for (i = net->synapse_count; i < ns; i++) {
            net->ep_m[i] = 0.0; net->ep_v[i] = 0.0; net->ep_eps_a[i] = 0.0;
        }
    }

    if (hp->struct_mode == 2) {
        /* 随机生长：数量相同、位置随机；独立 LCG，不污染网络主 RNG */
        unsigned int rs = 0x9E3779B9u ^ (unsigned int)ep;
        int k;
        for (k = 0; k < to_add; k++) {
            int mo, pre = -1, guard = 0;
            rs = rs * 1664525u + 1013904223u;
            mo = (int)(rs % (unsigned int)cols);
            for (;;) {
                rs = rs * 1664525u + 1013904223u;
                pre = (int)(rs % (unsigned int)rows);
                if (!conn[(size_t)pre * (size_t)cols + (size_t)mo]) break;
                if (++guard > 64) { pre = -1; break; }
            }
            if (pre < 0) continue;
            if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) break;
            {
                Synapse2* sy = &net->synapses[net->synapse_count];
                sy->pre_id = pre;
                sy->post_id = m1b + mo;
                sy->weight = (pre < net->input_count) ? wItoM : wHtoM;
                sy->eligibility_trace = 0.0;
                sy->last_stdp_tick = -1;
                net->synapse_count++;
                added++;
                conn[(size_t)pre * (size_t)cols + (size_t)mo] = 1;
                fanin[mo]++;
            }
        }
    } else {
        StructCand* cand = (StructCand*)calloc((size_t)rows, sizeof(StructCand));
        int remaining = to_add;
        if (!cand) { fail = 1; goto done; }
        /* 缺口大的先补（同一 cap 下优先救最缺的运动神经元） */
        for (i = 0; i < nm; i++) {
            int best = i, j;
            for (j = i + 1; j < nm; j++) if (need[order[j]] > need[order[best]]) best = j;
            { int t = order[i]; order[i] = order[best]; order[best] = t; }
        }
        for (i = 0; i < nm && remaining > 0; i++) {
            int mo = order[i], k, want, nc = 0;
            if (need[mo] <= 0) continue;
            want = (need[mo] < remaining) ? need[mo] : remaining;
            for (k = 0; k < rows; k++) {
                NeuronType2 ty = net->neurons[k].type;
                if (ty != NT_INPUT_X && ty != NT_INPUT_PROP && ty != NT_HIDDEN) continue;
                if (conn[(size_t)k * (size_t)cols + (size_t)mo]) continue;
                cand[nc].pre = k;
                if (hp->struct_mode == 3) {
                    cand[nc].score = -(double)k;                        /* 按索引 */
                } else if (hp->struct_score == 1 && net->rate) {
                    /* v19（D5 修复）：用真实发放率而非共激活计数。
                     * 旧 coact 在多数 (前,后) 对上恒为 0 ⇒ 打分全相等、qsort 退化为任意序，
                     * 选出来的是几乎不发放的 input_x 前神经元，新增边永远沉默。 */
                    cand[nc].score = net->rate[k] / (1.0 + (double)odeg[k]);
                } else {
                    cand[nc].score = (double)net->coact[(size_t)k * (size_t)cols + (size_t)mo]
                                     / (1.0 + (double)odeg[k]);         /* 活动依赖 */
                }
                nc++;
            }
            if (nc == 0) continue;
            qsort(cand, (size_t)nc, sizeof(StructCand), struct_cmp_cand);
            if (want > nc) want = nc;
            for (k = 0; k < want; k++) {
                int pre = cand[k].pre;
                if (ensure_synapse_capacity(net, net->synapse_count + 1) != 0) break;
                {
                    Synapse2* sy = &net->synapses[net->synapse_count];
                    sy->pre_id = pre;
                    sy->post_id = m1b + mo;
                    sy->weight = (pre < net->input_count) ? wItoM : wHtoM;
                    sy->eligibility_trace = 0.0;
                    sy->last_stdp_tick = -1;
                    net->synapse_count++;
                    added++;
                    conn[(size_t)pre * (size_t)cols + (size_t)mo] = 1;
                    odeg[pre]++;
                    fanin[mo]++;
                }
            }
            remaining -= want;
        }
        free(cand);
    }

done:
    net->struct_added += added;
    if (added > 0) net->struct_rounds++;
    if (out4) {
        int mn = -1;
        out4[0] = added;
        out4[1] = net->synapse_count;
        if (fanin) {
            int* tmp = (int*)calloc((size_t)nm, sizeof(int));
            if (tmp) {
                for (i = 0; i < nm; i++) tmp[i] = fanin[i];
                qsort(tmp, (size_t)nm, sizeof(int), struct_cmp_int);
                mn = tmp[0];
                out4[2] = mn;
                out4[3] = (nm & 1) ? tmp[nm / 2] : (tmp[nm / 2 - 1] + tmp[nm / 2]) / 2;
                free(tmp);
            }
        }
    }
    if (fanin) free(fanin);
    if (odeg) free(odeg);
    if (need) free(need);
    if (order) free(order);
    if (conn) free(conn);
    if (wbuf) free(wbuf);
    return fail ? -1 : added;
}

void net2_get_cf_error(const NetworkState2* net, double* out4) {
    if (!net || !out4) return;
    out4[0] = net->cf_err1;
    out4[1] = net->cf_err2;
    out4[2] = net->cf_omega1_star;
    out4[3] = net->cf_omega2_star;
}

void net2_inject_modulation(NetworkState2* net, double r1, double r2,
                            double e1, double e2, double novelty,
                            int delay_ticks) {
    if (!net) return;
    int next = (net->queue_tail + 1) % QUEUE_SIZE;
    if (next == net->queue_head) return;  /* 队列满 */
    RewardEvent2* ev = &net->reward_queue[net->queue_tail];
    ev->reward_scalar = 0.5 * (r1 + r2);   /* 兼容字段，仅用于滑动基线 */
    ev->r1 = r1;
    ev->r2 = r2;
    ev->e1 = e1;
    ev->e2 = e2;
    ev->novelty = novelty;
    ev->delivery_tick = net->current_tick + delay_ticks;
    net->queue_tail = next;
}

void net2_inject_reward2(NetworkState2* net, double r1, double r2, int delay_ticks) {
    if (!net) return;
    /* 自动携带核心在本 tick 物理步之后算好的攀爬纤维误差；
     * 惊讶度 = 当前奖励与滑动基线的偏差（乙酰胆碱通道）。
     * 这样旧调用方（host / 可视化）无需改动即可获得多通道调制。 */
    double nov = fabs(0.5 * (r1 + r2) - net->reward_baseline);
    net2_inject_modulation(net, r1, r2,
                           clamp2(net->cf_err1 - net->cf_ema1, -1.0, 1.0),
                           clamp2(net->cf_err2 - net->cf_ema2, -1.0, 1.0),
                           clamp2(nov, 0.0, 2.0), delay_ticks);
}

void net2_inject_reward(NetworkState2* net, double reward, int delay_ticks) {
    net2_inject_reward2(net, reward, reward, delay_ticks);
}

/* ============================================================
 * 诊断
 * ============================================================ */
void net2_dump_stats(NetworkState2* net, FILE* fp) {
    if (!net || !fp) return;
    double w_sum = 0, w_min = 1e9, w_max = -1e9;
    int s;
    for (s = 0; s < net->synapse_count; s++) {
        w_sum += net->synapses[s].weight;
        if (net->synapses[s].weight < w_min) w_min = net->synapses[s].weight;
        if (net->synapses[s].weight > w_max) w_max = net->synapses[s].weight;
    }
    fprintf(fp, "Neurons: in=%d h=%d m1=%d m2=%d total=%d\n",
            net->input_count, net->hidden_count, net->motor1_count, net->motor2_count, net->neuron_count);
    fprintf(fp, "Synapses: %d, w_mean=%.4f min=%.4f max=%.4f\n",
            net->synapse_count,
            net->synapse_count > 0 ? w_sum / net->synapse_count : 0.0,
            net->synapse_count > 0 ? w_min : 0.0,
            net->synapse_count > 0 ? w_max : 0.0);
    fprintf(fp, "Arm: theta1=%.3f theta2=%.3f endpoint=(%.3f,%.3f) target=(%.3f,%.3f) reward=%.3f\n",
            net->arm.theta1, net->arm.theta2, net->arm.end_x, net->arm.end_y,
            net->arm.target_x, net->arm.target_y, net->arm.reward);
}

/* ============================================================
 * VIS 调试接口实现
 * ============================================================ */

/* 层类型常量 —— 与 Python 端保持一致 */
#define LAYER_INPUT_X   0
#define LAYER_HIDDEN    1
#define LAYER_MOTOR1    2
#define LAYER_MOTOR2    3

int net2_get_topology(NetworkState2* net,
                      int* neuron_types, double* neuron_pref_x, double* neuron_pref_y, double* neuron_pref_omega,
                      int* syn_pre, int* syn_post, double* syn_weight) {
    if (!net) return -1;
    int n = net->neuron_count;
    int s = net->synapse_count;
    int i, j;
    for (i = 0; i < n; i++) {
        Neuron2* nr = &net->neurons[i];
        int ltype;
        if      (i < net->input_count)                       ltype = LAYER_INPUT_X;
        else if (i < net->input_count + net->hidden_count)   ltype = LAYER_HIDDEN;
        else if (i < net->input_count + net->hidden_count + net->motor1_count) ltype = LAYER_MOTOR1;
        else                                                 ltype = LAYER_MOTOR2;
        neuron_types[i]     = ltype;
        neuron_pref_x[i]    = nr->pref_x;
        neuron_pref_y[i]    = nr->pref_y;
        neuron_pref_omega[i]= nr->pref_omega;
    }
    for (j = 0; j < s; j++) {
        syn_pre[j]   = net->synapses[j].pre_id;
        syn_post[j]  = net->synapses[j].post_id;
        syn_weight[j]= net->synapses[j].weight;
    }
    return 0;
}

void net2_get_snapshot(NetworkState2* net,
                       double* neuron_membrane, double* neuron_spiking, double* neuron_last_spike,
                       double* arm_state, int* meta) {
    if (!net) return;
    int n = net->neuron_count;
    int i;
    for (i = 0; i < n; i++) {
        neuron_membrane[i]    = net->neurons[i].membrane_potential;
        neuron_spiking[i]     = net->neurons[i].is_spiking ? 1.0 : 0.0;
        neuron_last_spike[i]  = (double)net->neurons[i].last_spike_tick;
    }
    arm_state[0] = net->arm.theta1;
    arm_state[1] = net->arm.theta2;
    arm_state[2] = net->arm.omega1;
    arm_state[3] = net->arm.omega2;
    arm_state[4] = net->arm.end_x;
    arm_state[5] = net->arm.end_y;
    arm_state[6] = net->arm.target_x;
    arm_state[7] = net->arm.target_y;
    arm_state[8] = net->arm.reward;
    arm_state[9] = net->arm.max_reach;
    meta[0] = net->current_tick;
    meta[1] = net->queue_head;
    meta[2] = net->queue_tail;
}

/* ============================================================
 * 运行时参数设置 / 轮次控制（供宿主与 Python 可视化调用）
 * ============================================================ */

/* v20（B2-workpoint S2，2026-11-18 签字）：H→H 子矩阵谱半径归一。
 * 幂迭代求 ρ（权重全 ≥ WEIGHT_MIN ⇒ 非负矩阵，Perron 根实正），按 target/ρ 缩放 H→H 权重，
 * clamp 后复算，最多 3 轮；偏离 >5% 时通过 rho_out 返回实测值（不静默失败）。
 * 只在 host 显式给出 --rho-target>0 时调用 ⇒ 默认路径逐位不变。 */
int net2_normalize_rho(NetworkState2* net, double target, double* rho_out) {
    int i, it, round, h0, hn;
    double *x = NULL, *y = NULL, lam = 0.0, nl, s;
    long nz = 0, k;
    if (!net || !net->synapses || target <= 0.0) return -1;
    h0 = net->input_count;
    hn = net->hidden_count;
    if (hn <= 1) return -1;
    for (k = 0; k < net->synapse_count; k++) {
        int a = net->synapses[k].pre_id, b = net->synapses[k].post_id;
        if (a >= h0 && a < h0 + hn && b >= h0 && b < h0 + hn) nz++;
    }
    if (nz == 0) return -1;
    x = (double*)calloc((size_t)hn, sizeof(double));
    y = (double*)calloc((size_t)hn, sizeof(double));
    if (!x || !y) { free(x); free(y); return -1; }

    for (round = 0; round < 3; round++) {
        /* 幂迭代（固定初值，保证可复现） */
        for (i = 0; i < hn; i++) { x[i] = 1.0; }
        nl = sqrt((double)hn);
        for (i = 0; i < hn; i++) x[i] /= nl;
        lam = 0.0;
        for (it = 0; it < 300; it++) {
            for (i = 0; i < hn; i++) y[i] = 0.0;
            for (k = 0; k < net->synapse_count; k++) {
                int a = net->synapses[k].pre_id, b = net->synapses[k].post_id;
                if (a >= h0 && a < h0 + hn && b >= h0 && b < h0 + hn)
                    y[b - h0] += net->synapses[k].weight * x[a - h0];
            }
            nl = 0.0;
            for (i = 0; i < hn; i++) nl += y[i] * y[i];
            nl = sqrt(nl);
            if (nl <= 0.0) { lam = 0.0; break; }
            for (i = 0; i < hn; i++) x[i] = y[i] / nl;
            if (fabs(nl - lam) < 1e-9 * (nl > 1.0 ? nl : 1.0)) { lam = nl; break; }
            lam = nl;
        }
        if (lam <= 0.0) break;
        if (rho_out) *rho_out = lam;
        if (fabs(lam - target) <= 0.05 * target) break;
        s = target / lam;
        for (k = 0; k < net->synapse_count; k++) {
            int a = net->synapses[k].pre_id, b = net->synapses[k].post_id;
            if (a >= h0 && a < h0 + hn && b >= h0 && b < h0 + hn)
                net->synapses[k].weight = clamp2(net->synapses[k].weight * s,
                                                 WEIGHT_MIN, WEIGHT_MAX);
        }
    }
    free(x); free(y);
    if (rho_out) *rho_out = lam;
    return 0;
}

static int b2_param_is(const char* a, const char* b) {
    return strcmp(a, b) == 0;
}

int net2_set_param(NetworkState2* net, const char* name, double value) {
    HyperParams2* hp;
    if (!net || !name) return -1;
    hp = &net->hp;

    if (b2_param_is(name, "learning_rate")) {
        if (value < 0.0 || value > 10.0) return -1;
        hp->learning_rate = value;
    } else if (b2_param_is(name, "tau_stdp")) {
        if (value < 1.0) return -1;
        hp->tau_stdp = value;
    } else if (b2_param_is(name, "tau_trace")) {
        if (value < 1.0) return -1;
        hp->tau_trace = value;
        hp->lambda_trace = exp(-1.0 / value);   /* 派生量必须同步 */
    } else if (b2_param_is(name, "stdp_a_plus")) {
        if (value < 0.0) return -1;
        hp->stdp_a_plus = value;
    } else if (b2_param_is(name, "stdp_a_minus")) {
        if (value < 0.0) return -1;
        hp->stdp_a_minus = value;
    } else if (b2_param_is(name, "weight_decay_lambda")) {
        if (value < 0.0) return -1;
        hp->weight_decay_lambda = value;
    } else if (b2_param_is(name, "psp_factor")) {
        if (value <= 0.0) return -1;
        hp->psp_factor = value;
    } else if (b2_param_is(name, "trace_clamp")) {
        if (value < 0.0) return -1;
        hp->trace_clamp = value;
    } else if (b2_param_is(name, "decode_mode")) {
        if (value != 0.0 && value != 2.0 && value != 3.0) return -1;
        hp->decode_mode = (int)value;
    } else if (b2_param_is(name, "prop_mode")) {
        if (value != 0.0 && value != 1.0) return -1;
        hp->prop_mode = (int)value;
    } else if (b2_param_is(name, "wta_k")) {
        if (value < 1.0 || value > 64.0) return -1;
        hp->wta_k = (int)value;
    } else if (b2_param_is(name, "use_reward_baseline")) {
        hp->use_reward_baseline = value >= 0.5 ? 1 : 0;
    } else if (b2_param_is(name, "el_trace")) {
        net->use_eligibility_trace = value >= 0.5 ? 1 : 0;
    } else if (b2_param_is(name, "reward_mod")) {
        net->use_reward_modulation = value >= 0.5 ? 1 : 0;
    } else if (b2_param_is(name, "reward_baseline_window")) {
        int w = (int)value;
        double* nh;
        if (w < 1 || w > 100000) return -1;
        nh = (double*)calloc((size_t)w, sizeof(double));
        if (!nh) return -1;
        free(net->reward_history);
        net->reward_history = nh;
        hp->reward_baseline_window = w;
        net->reward_baseline = 0.0;
        net->reward_hist_head = 0;
        net->reward_hist_count = 0;
    } else if (b2_param_is(name, "error_gain")) {
        if (value < 0.0 || value > 10.0) return -1;
        hp->error_gain = value;
    } else if (b2_param_is(name, "novelty_gain")) {
        if (value < 0.0 || value > 10.0) return -1;
        hp->novelty_gain = value;
    } else if (b2_param_is(name, "cf_lambda")) {
        /* v7：允许 0 = 明确关闭解析逆运动学期望速度（g=0 口径）。
         * 注意 core 仍会计算 omega* 供诊断，但 error_gain=0 时它没有任何通往权重的路径。 */
        if (value < 0.0 || value > 10.0) return -1;
        hp->cf_lambda = value;
    } else if (b2_param_is(name, "error_scope")) {
        /* v13（T2r，签字项）：0=仅运动层（默认，旧路径）；1=+隐藏层输入突触 */
        if (value < 0.0 || value > 1.0) return -1;
        hp->error_scope = (int)(value + 0.5);
    } else if (b2_param_is(name, "error_scope_gain")) {
        if (value < 0.0 || value > 10.0) return -1;
        hp->error_scope_gain = value;
    } else if (b2_param_is(name, "hetero_tau")) {
        if (value < 0.0 || value > 1.0) return -1;
        hp->hetero_tau = value;
        apply_heterogeneity(net);
    } else if (b2_param_is(name, "hetero_thresh")) {
        if (value < 0.0 || value > 10.0) return -1;
        hp->hetero_thresh = value;
        apply_heterogeneity(net);
    } else if (b2_param_is(name, "hetero_tune")) {
        if (value < 0.0 || value > 1.0) return -1;
        hp->hetero_tune = value;
        apply_heterogeneity(net);
    } else if (b2_param_is(name, "hidden_base_current")) {
        /* v14（M1，签字项）：0 = 关闭隐藏层内在基电流 */
        if (value < 0.0 || value > 50.0) return -1;
        hp->hidden_base_current = value;
    } else if (b2_param_is(name, "motor_base_current")) {
        if (value < 0.0 || value > 50.0) return -1;
        hp->motor_base_current = value;
    } else if (b2_param_is(name, "eprop_mode")) {
        /* v17（M4）：0=旧 R-STDP（默认） 1=symmetric e-prop */
        if (value < 0.0 || value > 1.0) return -1;
        hp->eprop_mode = (value >= 0.5) ? 1 : 0;
        if (hp->eprop_mode) {  /* 切到 e-prop 时清空 ADAM 状态与迹 */
            int i;
            for (i = 0; i < net->synapse_count; i++) {
                net->ep_m[i] = 0.0; net->ep_v[i] = 0.0;
                net->ep_eps_a[i] = 0.0;
                net->synapses[i].eligibility_trace = 0.0;
            }
            for (i = 0; i < net->neuron_count; i++) { net->ep_L[i] = 0.0; net->ep_z[i] = 0.0; }
            net->ep_step = 0;
        }
    } else if (b2_param_is(name, "eprop_scope")) {
        if (value < 0.0 || value > 1.0) return -1;
        hp->eprop_scope = (value >= 0.5) ? 1 : 0;   /* 1 = 仅 I→M（消融臂） */
    } else if (b2_param_is(name, "eprop_alpha")) {
        if (value <= 0.0 || value > 5.0) return -1;
        hp->eprop_alpha = value;
    } else if (b2_param_is(name, "eprop_lr")) {
        if (value <= 0.0 || value > 1.0) return -1;
        hp->eprop_lr = value;
    } else if (b2_param_is(name, "struct_mode")) {
        /* v18（B2-struct）：0=关闭（默认） 1=活动依赖 2=随机（对照） 3=按索引 */
        if (value < 0.0 || value > 3.0) return -1;
        hp->struct_mode = (int)(value + 0.5);
    } else if (b2_param_is(name, "struct_fmin")) {
        if (value < 1.0 || value > 100000.0) return -1;
        hp->struct_fmin = (int)(value + 0.5);
    } else if (b2_param_is(name, "struct_interval")) {
        if (value < 1.0 || value > 100000.0) return -1;
        hp->struct_interval = (int)(value + 0.5);
    } else if (b2_param_is(name, "struct_window")) {
        if (value < 1.0 || value > 100000.0) return -1;
        hp->struct_window = (int)(value + 0.5);
    } else if (b2_param_is(name, "struct_new_scale")) {
        if (value <= 0.0 || value > 10.0) return -1;
        hp->struct_new_scale = value;
    } else if (b2_param_is(name, "struct_budget")) {
        if (value < 0.0 || value > 5.0) return -1;
        hp->struct_budget = value;
    } else if (b2_param_is(name, "struct_round_frac")) {
        if (value <= 0.0 || value > 1.0) return -1;
        hp->struct_round_frac = value;
    } else if (b2_param_is(name, "struct_score")) {
        /* v19（D5 修复）：0=coact（旧，逐位不变） 1=rate[] */
        if (value != 0.0 && value != 1.0) return -1;
        hp->struct_score = (int)value;
    } else if (b2_param_is(name, "alif_beta")) {
        /* v21（B2-ALIF A 路径）：0=关闭（旧，逐位不变）；β 档只允许 4/8 */
        if (value < 0.0 || value > 20.0) return -1;
        hp->alif_beta = value;
    } else if (b2_param_is(name, "alif_tau_a")) {
        if (value <= 0.0 || value > 100000.0) return -1;
        hp->alif_tau_a = value;
    } else if (b2_param_is(name, "alif_bpath")) {
        if (value != 0.0 && value != 1.0) return -1;
        hp->alif_bpath = (int)value;
    } else if (b2_param_is(name, "ei_mode")) {
        if (value != 0.0 && value != 1.0) return -1;
        hp->ei_mode = (int)value;
    } else if (b2_param_is(name, "ei_n")) {
        if (value < 0.0 || value > EI_MAX_N) return -1;
        hp->ei_n = (int)value;
    } else if (b2_param_is(name, "ei_w")) {
        if (value < 0.0 || value > 100.0) return -1;
        hp->ei_w = value;
    } else if (b2_param_is(name, "ei_tau")) {
        if (value <= 0.0 || value > 100000.0) return -1;
        hp->ei_tau = value;
    } else if (b2_param_is(name, "ei_sigma")) {
        if (value <= 0.0 || value > 10.0) return -1;
        hp->ei_sigma = value;
    } else if (b2_param_is(name, "decode_ema")) {
        /* v24：0=关闭；1..200 = 低通 τ。只影响驱动臂，不改学习信号。 */
        if (value < 0.0 || value > 200.0) return -1;
        hp->decode_ema = (int)value;
    } else if (b2_param_is(name, "ih_fan")) {
        /* 只更新 hp 记录值；已建突触不重建，运行时改不产生效应。 */
        if (value < 1.0 || value > 256.0) return -1;
        hp->ih_fan = (int)value;
    } else if (b2_param_is(name, "gate_mode")) {
        /* R4（2026-11-28）：0=关 1=decay 2=gain 3=both。开启时按当前
         * membrane_decay 同步 decay logit，并清零门控迹/Adam（单变量起点）。 */
        if (value < 0.0 || value > 3.0) return -1;
        hp->gate_mode = (int)(value + 0.5);
        if (hp->gate_mode) {
            int i;
            gate_sync_from_decay(net);
            for (i = 0; i < net->neuron_count; i++) {
                net->gate_gain_logit[i] = 0.0;
                net->gate_eg_d[i] = 0.0; net->gate_eg_u[i] = 0.0;
                net->gate_m_d[i] = 0.0;  net->gate_v_d[i] = 0.0;
                net->gate_m_u[i] = 0.0;  net->gate_v_u[i] = 0.0;
            }
            net->gate_step = 0;
            net->gate_drift_d = 0.0;
            net->gate_drift_u = 0.0;
        }
    } else if (b2_param_is(name, "gate_lr")) {
        if (value <= 0.0 || value > 1.0) return -1;
        hp->gate_lr = value;
    } else if (b2_param_is(name, "gate_rec")) {
        /* R4b：0=局部迹（默认）1=完整递归迹。切换时清零递归缓冲（初值本就为 0）。 */
        if (value < 0.0 || value > 1.0) return -1;
        hp->gate_rec = (int)(value + 0.5);
        if (net->gate_rec_d) memset(net->gate_rec_d, 0, (size_t)net->neuron_count * sizeof(double));
        if (net->gate_rec_u) memset(net->gate_rec_u, 0, (size_t)net->neuron_count * sizeof(double));
    } else if (b2_param_is(name, "fwd_mode")) {
        /* R4c（2026-11-29）：0=关（默认） 1=运动层局部 RLS 前向模型 + 相对信用注入。
         * 开启时重置 m/P/q 与 d(t−1)，保证从当前臂位姿起算（单变量起点）。 */
        if (value != 0.0 && value != 1.0) return -1;
        hp->fwd_mode = (int)value;
        if (hp->fwd_mode) {
            int i;
            for (i = 0; i < net->neuron_count; i++) {
                net->fwd_m[i] = 0.0; net->fwd_P[i] = 1.0; net->fwd_q[i] = 0.0;
            }
            double dx = net->arm.end_x - net->arm.target_x;
            double dy = net->arm.end_y - net->arm.target_y;
            net->fwd_prev_dist = sqrt(dx * dx + dy * dy);
            net->fwd_ep_pred = 0.0; net->fwd_ep_pred_n = 0;
            net->fwd_ep_absq = 0.0; net->fwd_ep_qn = 0;
            net->fwd_ep_qmin = 0.0; net->fwd_ep_qmax = 0.0; net->fwd_ep_sat = 0;
        }
    } else if (b2_param_is(name, "fwd_kappa")) {
        if (value < 0.0 || value > 5.0) return -1;
        hp->fwd_kappa = value;
    } else if (b2_param_is(name, "fwd_forget")) {
        if (value <= 0.5 || value >= 1.0) return -1;
        hp->fwd_forget = value;
    } else if (b2_param_is(name, "start_jitter")) {
        /* v25：起点扰动幅度（rad），0=关闭；下一轮 episode_reset 起生效。 */
        if (value < 0.0 || value > 1.0) return -1;
        hp->start_jitter = value;
    } else {
        return -1;
    }
    return 0;
}

double net2_get_param(const NetworkState2* net, const char* name) {
    const HyperParams2* hp;
    if (!net || !name) return NAN;
    hp = &net->hp;
#define B2_GET(n, f) if (b2_param_is(name, n)) return (double)(f)
    B2_GET("learning_rate", hp->learning_rate);
    B2_GET("tau_stdp", hp->tau_stdp);
    B2_GET("tau_trace", hp->tau_trace);
    B2_GET("lambda_trace", hp->lambda_trace);
    B2_GET("stdp_a_plus", hp->stdp_a_plus);
    B2_GET("stdp_a_minus", hp->stdp_a_minus);
    B2_GET("weight_decay_lambda", hp->weight_decay_lambda);
    B2_GET("reward_baseline_window", hp->reward_baseline_window);
    B2_GET("psp_factor", hp->psp_factor);
    B2_GET("hidden_base_current", hp->hidden_base_current);
    B2_GET("motor_base_current", hp->motor_base_current);
    B2_GET("eprop_mode", (double)hp->eprop_mode);
    B2_GET("eprop_scope", (double)hp->eprop_scope);
    B2_GET("eprop_alpha", hp->eprop_alpha);
    B2_GET("eprop_lr", hp->eprop_lr);
    B2_GET("gate_mode", hp->gate_mode);
    B2_GET("gate_lr", hp->gate_lr);
    B2_GET("gate_rec", (double)hp->gate_rec);
    B2_GET("fwd_mode", (double)hp->fwd_mode);
    B2_GET("fwd_kappa", hp->fwd_kappa);
    B2_GET("fwd_forget", hp->fwd_forget);
    B2_GET("struct_mode", (double)hp->struct_mode);
    B2_GET("struct_fmin", (double)hp->struct_fmin);
    B2_GET("struct_added", (double)net->struct_added);
    B2_GET("trace_clamp", hp->trace_clamp);
    B2_GET("decode_mode", hp->decode_mode);
    B2_GET("wta_k", hp->wta_k);
    B2_GET("use_reward_baseline", hp->use_reward_baseline);
    B2_GET("el_trace", net->use_eligibility_trace);
    B2_GET("reward_mod", net->use_reward_modulation);
    B2_GET("reward_baseline", net->reward_baseline);
    B2_GET("current_tick", net->current_tick);
    B2_GET("error_gain", hp->error_gain);
    B2_GET("novelty_gain", hp->novelty_gain);
    B2_GET("cf_lambda", hp->cf_lambda);
    B2_GET("error_scope", (double)hp->error_scope);
    B2_GET("error_scope_gain", hp->error_scope_gain);
    B2_GET("hetero_tau", hp->hetero_tau);
    B2_GET("prop_mode", hp->prop_mode);
    B2_GET("hetero_thresh", hp->hetero_thresh);
    B2_GET("hetero_tune", hp->hetero_tune);
    B2_GET("alif_beta", hp->alif_beta);
    B2_GET("alif_tau_a", hp->alif_tau_a);
    B2_GET("alif_bpath", (double)hp->alif_bpath);
    B2_GET("ei_mode", (double)hp->ei_mode);
    B2_GET("ei_n", (double)hp->ei_n);
    B2_GET("ei_w", hp->ei_w);
    B2_GET("ei_tau", hp->ei_tau);
    B2_GET("ei_sigma", hp->ei_sigma);
    B2_GET("ei_drive_sum", net->ei_drive_sum);
    B2_GET("ih_fan", (double)hp->ih_fan);
    B2_GET("decode_ema", (double)hp->decode_ema);
    B2_GET("start_jitter", hp->start_jitter);
    B2_GET("spike_count", (double)net->spike_count);
    B2_GET("cf_err1", net->cf_err1);
    B2_GET("cf_err2", net->cf_err2);
#undef B2_GET
    return NAN;
}

void net2_episode_reset(NetworkState2* net, double tx, double ty) {
    int i;
    if (!net) return;
    /* 关节与末端归位；资格迹、奖励基线、权重全部保留，学习成果不丢
     * v25：起点按 start_jitter 扰动（独立 RNG，jitter=0 时严格旧行为 (0,0)/(2,0)）。 */
    arm_set_start(&net->arm, net->hp.start_jitter);
    net->arm.omega1 = 0.0;
    net->arm.omega2 = 0.0;
    net->arm.max_reach = ARM_L1 + ARM_L2;
    net->arm.reward = 1.0;
    net->decoded_omega1 = 0.0;
    net->decoded_omega2 = 0.0;
    net->cf_err1 = 0.0;
    net->cf_err2 = 0.0;
    net->cf_omega1_star = 0.0;
    net->cf_omega2_star = 0.0;
    net->cf_ema1 = 0.0;
    net->cf_ema2 = 0.0;
    /* v24：解码低通状态每轮归零（默认关闭时写 0 不改任何参与计算的量） */
    net->dec_ema1 = 0.0;
    net->dec_ema2 = 0.0;
    net2_reset_ema();
    net2_set_target(net, tx, ty);
    /* R4c：新 episode 的 d(t−1) 取起点到目标的距离（首 tick Δd 才有意义） */
    if (net->hp.fwd_mode) {
        double dx = net->arm.end_x - net->arm.target_x;
        double dy = net->arm.end_y - net->arm.target_y;
        net->fwd_prev_dist = sqrt(dx * dx + dy * dy);
    }
    for (i = 0; i < net->neuron_count; i++) {
        Neuron2* n = &net->neurons[i];
        if (n->type == NT_INPUT_X) continue;   /* 输入层保留目标编码 */
        n->membrane_potential = MEMBRANE_REST;
        n->is_spiking = 0;
        n->refractory_remaining = 0;
        n->last_spike_tick = -1;
    }
    net->queue_head = 0;
    net->queue_tail = 0;
}

void net2_get_arm(const NetworkState2* net, double* a) {
    if (!net || !a) return;
    a[0] = net->arm.theta1;
    a[1] = net->arm.theta2;
    a[2] = net->arm.omega1;
    a[3] = net->arm.omega2;
    a[4] = net->arm.end_x;
    a[5] = net->arm.end_y;
    a[6] = net->arm.target_x;
    a[7] = net->arm.target_y;
    a[8] = net->arm.reward;
    a[9] = net->arm.max_reach;
}

/* v15（M3）：整体权重缩放（初始化后、任何 tick 之前调用一次） */
void net2_scale_weights(NetworkState2* net, double s) {
    int i;
    if (!net || !net->synapses || !(s > 0.0)) return;
    for (i = 0; i < net->synapse_count; i++) {
        double w = net->synapses[i].weight * s;
        if (w < WEIGHT_MIN) w = WEIGHT_MIN;
        if (w > WEIGHT_MAX) w = WEIGHT_MAX;
        net->synapses[i].weight = w;
    }
}

/* v16：权重导出（文本，17 位有效数字，可逐位回环） */
int net2_export_weights(NetworkState2* net, const char* path) {
    FILE* f;
    int i;
    if (!net || !path) return -1;
    f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "# B2W 1 %d %d\n", net->neuron_count, net->synapse_count);
    for (i = 0; i < net->synapse_count; i++) {
        fprintf(f, "%d %d %.17g\n", net->synapses[i].pre_id,
                net->synapses[i].post_id, net->synapses[i].weight);
    }
    if (fclose(f) != 0) return -1;
    return 0;
}

/* v16：权重导入（校验规模；失败不动现有权重） */
int net2_import_weights(NetworkState2* net, const char* path) {
    FILE* f;
    char line[256];
    int i, tag, ver, nn = -1, ns = -1;
    if (!net || !path) return -1;
    f = fopen(path, "r");
    if (!f) return -1;
    if (!fgets(line, sizeof(line), f)) { fclose(f); return -1; }
    /* 首行固定为 "# B2W <ver> <neurons> <synapses>" */
    if (sscanf(line, "# B2W %d %d %d", &ver, &nn, &ns) != 3) { fclose(f); return -1; }
    (void)tag;
    if (ver != 1) { fclose(f); return -1; }
    if (nn != net->neuron_count || ns != net->synapse_count) { fclose(f); return -1; }
    for (i = 0; i < net->synapse_count; i++) {
        int pre = 0, post = 0;
        double w = 0.0;
        if (!fgets(line, sizeof(line), f)) { fclose(f); return -1; }
        if (sscanf(line, "%d %d %lf", &pre, &post, &w) != 3) { fclose(f); return -1; }
        if (pre != net->synapses[i].pre_id || post != net->synapses[i].post_id) { fclose(f); return -1; }
        net->synapses[i].weight = w;
    }
    fclose(f);
    return 0;
}

/* JSON 拓扑（一次性，初始化后调用） */
void net2_dump_topology_json(NetworkState2* net, const char* filepath) {
    if (!net || !filepath) return;
    FILE* f = fopen(filepath, "w");
    if (!f) return;
    int n = net->neuron_count;
    int s = net->synapse_count;
    int i;
    fprintf(f, "{\"neuron_count\":%d,\"synapse_count\":%d,\"input\":%d,\"hidden\":%d,\"motor1\":%d,\"motor2\":%d,\n",
            n, s, net->input_count, net->hidden_count, net->motor1_count, net->motor2_count);
    fprintf(f, "\"neurons\":[");
    for (i = 0; i < n; i++) {
        Neuron2* nr = &net->neurons[i];
        int ltype;
        if      (i < net->input_count)                       ltype = LAYER_INPUT_X;
        else if (i < net->input_count + net->hidden_count)   ltype = LAYER_HIDDEN;
        else if (i < net->input_count + net->hidden_count + net->motor1_count) ltype = LAYER_MOTOR1;
        else                                                 ltype = LAYER_MOTOR2;
        fprintf(f, "%s{\"id\":%d,\"layer\":%d,\"pref_x\":%.4f,\"pref_y\":%.4f,\"pref_omega\":%.4f}",
                i ? "," : "", i, ltype, nr->pref_x, nr->pref_y, nr->pref_omega);
    }
    fprintf(f, "],\n\"synapses\":[");
    for (i = 0; i < s; i++) {
        fprintf(f, "%s{\"pre\":%d,\"post\":%d,\"w\":%.5f}",
                i ? "," : "", net->synapses[i].pre_id, net->synapses[i].post_id, net->synapses[i].weight);
    }
    fprintf(f, "]}\n");
    fclose(f);
}

/* JSON 实时状态（每 tick 覆盖写） */
void net2_dump_snapshot_json(NetworkState2* net, const char* filepath) {
    if (!net || !filepath) return;
    FILE* f = fopen(filepath, "w");
    if (!f) return;
    int n = net->neuron_count;
    int i;
    fprintf(f, "{\"tick\":%d,\"neurons\":[", net->current_tick);
    for (i = 0; i < n; i++) {
        Neuron2* nr = &net->neurons[i];
        fprintf(f, "%s{\"m\":%.3f,\"s\":%d,\"lst\":%d}",
                i ? "," : "", nr->membrane_potential, nr->is_spiking ? 1 : 0, nr->last_spike_tick);
    }
    ArmState* a = &net->arm;
    fprintf(f, "],\"arm\":{");
    fprintf(f, "\"t1\":%.4f,\"t2\":%.4f,\"o1\":%.4f,\"o2\":%.4f,\"ex\":%.4f,\"ey\":%.4f,",
            a->theta1, a->theta2, a->omega1, a->omega2, a->end_x, a->end_y);
    fprintf(f, "\"tx\":%.4f,\"ty\":%.4f,\"r\":%.4f,\"mr\":%.4f}}\n",
            a->target_x, a->target_y, a->reward, a->max_reach);
    fclose(f);
}

/* R4（2026-11-28）：门控诊断，只读。
 * out8 = [gate_mode, mean(d), min(d), max(d), mean(g), min(g), max(g), drift]
 * gate_mode=0 时 d 取静态 membrane_decay，g 取 1，drift=0。 */
void net2_gate_stats(NetworkState2* net, double* out8) {
    if (!out8) return;
    int i;
    for (i = 0; i < 8; i++) out8[i] = 0.0;
    if (!net || !net->neurons) return;
    double sd = 0.0, sdn = 0.0, sdmin = 1e30, sdmax = -1e30;
    double sg = 0.0, sgn = 0.0, sgmin = 1e30, sgmax = -1e30;
    for (i = net->input_count; i < net->neuron_count; i++) {
        double d, g;
        if (net->hp.gate_mode && net->gate_decay_logit) {
            double z = net->gate_decay_logit[i];
            if (z < -3.0) z = -3.0;
            if (z >  6.0) z =  6.0;
            d = 1.0 / (1.0 + exp(-z));
        } else {
            d = net->neurons[i].membrane_decay;
        }
        if (net->hp.gate_mode && net->gate_gain_logit) {
            double u = net->gate_gain_logit[i];
            if (u < -4.0) u = -4.0;
            if (u >  4.0) u =  4.0;
            g = 2.0 / (1.0 + exp(-u));
        } else {
            g = 1.0;
        }
        sd += d; sdn += 1.0;
        if (d < sdmin) sdmin = d;
        if (d > sdmax) sdmax = d;
        sg += g; sgn += 1.0;
        if (g < sgmin) sgmin = g;
        if (g > sgmax) sgmax = g;
    }
    out8[0] = (double)net->hp.gate_mode;
    out8[1] = sdn > 0 ? sd / sdn : 0.0;
    out8[2] = sdn > 0 ? sdmin : 0.0;
    out8[3] = sdn > 0 ? sdmax : 0.0;
    out8[4] = sgn > 0 ? sg / sgn : 0.0;
    out8[5] = sgn > 0 ? sgmin : 0.0;
    out8[6] = sgn > 0 ? sgmax : 0.0;
    out8[7] = net->gate_drift_d + net->gate_drift_u;
}

/* R4c（2026-11-29）：读取并清零本 episode 的前向模型诊断。
 * out6 = [pred_err_mean, mean|q|, q_min, q_max, sat_frac, n_pred_ticks] */
void net2_fwd_ep_stats(NetworkState2* net, double* out6) {
    if (!out6) return;
    int i;
    for (i = 0; i < 6; i++) out6[i] = 0.0;
    if (!net) return;
    out6[0] = net->fwd_ep_pred_n > 0
              ? net->fwd_ep_pred / (double)net->fwd_ep_pred_n : 0.0;
    out6[1] = net->fwd_ep_qn > 0
              ? net->fwd_ep_absq / (double)net->fwd_ep_qn : 0.0;
    out6[2] = net->fwd_ep_qmin;
    out6[3] = net->fwd_ep_qmax;
    out6[4] = net->fwd_ep_qn > 0
              ? (double)net->fwd_ep_sat / (double)net->fwd_ep_qn : 0.0;
    out6[5] = (double)net->fwd_ep_pred_n;
    net->fwd_ep_pred = 0.0; net->fwd_ep_pred_n = 0;
    net->fwd_ep_absq = 0.0; net->fwd_ep_qn = 0;
    net->fwd_ep_qmin = 0.0; net->fwd_ep_qmax = 0.0; net->fwd_ep_sat = 0;
}

