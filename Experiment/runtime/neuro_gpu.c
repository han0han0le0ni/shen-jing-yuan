/* M8.5 GPU PoC 实现：运行时 LoadLibrary("OpenCL.dll")，kernel 源码运行时编译。
 * 不链接 -lOpenCL、不安装 CUDA Toolkit、不改变默认构建与运行路径。
 */
#include "neuro_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

#include "neuro_io.h"

/* ------------------------------------------------------------ minimal ABI
 * 只声明本模块用到的 OpenCL 1.2 / 3.0 子集；Win64 只有一种调用约定。 */
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef intptr_t cl_context_properties;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_uint    cl_device_info;
typedef cl_uint    cl_platform_info;
typedef cl_uint    cl_program_build_info;
typedef uint8_t    cl_bool;

typedef struct _cl_platform_id   *cl_platform_id;
typedef struct _cl_device_id     *cl_device_id;
typedef struct _cl_context       *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem           *cl_mem;
typedef struct _cl_program       *cl_program;
typedef struct _cl_kernel        *cl_kernel;
typedef struct _cl_event         *cl_event;

#define CL_SUCCESS                       0
#define CL_DEVICE_TYPE_GPU               (1u << 2)
#define CL_DEVICE_TYPE_ALL               0xFFFFFFFFu
#define CL_PLATFORM_NAME                 0x0902u
#define CL_DEVICE_NAME                   0x102Bu
#define CL_DRIVER_VERSION                0x102Du
#define CL_DEVICE_VERSION                0x102Fu
#define CL_DEVICE_EXTENSIONS             0x1030u
#define CL_DEVICE_DOUBLE_FP_CONFIG       0x1032u
#define CL_DEVICE_GLOBAL_MEM_SIZE        0x101Fu
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE     0x1010u
#define CL_MEM_READ_WRITE                (1u << 0)
#define CL_MEM_WRITE_ONLY                (1u << 1)
#define CL_MEM_READ_ONLY                 (1u << 2)
#define CL_MEM_COPY_HOST_PTR             (1u << 5)
#define CL_TRUE                          1u
#define CL_FALSE                         0u
#define CL_PROGRAM_BUILD_LOG             0x1183u

typedef struct {
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetPlatformInfo)(cl_platform_id, cl_platform_info, size_t,
                              void *, size_t *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint,
                           cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_device_info, size_t, void *,
                            size_t *);
    cl_context (*CreateContext)(const cl_context_properties *, cl_uint,
                                const cl_device_id *,
                                void (*)(const char *, const void *, size_t,
                                         void *),
                                void *, cl_int *);
    cl_int (*ReleaseContext)(cl_context);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id,
                                           cl_command_queue_properties,
                                           cl_int *);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **,
                                          const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *,
                           const char *,
                           void (*)(cl_program, void *), void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id,
                                  cl_program_build_info, size_t, void *,
                                  size_t *);
    cl_int (*ReleaseProgram)(cl_program);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_mem (*CreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t,
                                 size_t, const void *, cl_uint,
                                 const cl_event *, cl_event *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t,
                                size_t, void *, cl_uint, const cl_event *,
                                cl_event *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint,
                                   const size_t *, const size_t *,
                                   const size_t *, cl_uint, const cl_event *,
                                   cl_event *);
    cl_int (*Finish)(cl_command_queue);
} ClApi;

static ClApi g_api;
static int    g_loaded = 0;

static double now_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static void set_err(char *err, size_t cap, const char *msg) {
    if (!err || cap == 0) return;
    snprintf(err, cap, "%s", msg);
}

static int cl_load(char *err, size_t cap) {
    if (g_loaded) return 1;
#ifdef _WIN32
    HMODULE h = LoadLibraryA("OpenCL.dll");
    if (!h) {
        set_err(err, cap, "LoadLibrary(OpenCL.dll) failed");
        return 0;
    }
#define CL_LOAD(field, sym)                                                   \
    do {                                                                      \
        FARPROC p = GetProcAddress(h, sym);                                   \
        if (!p) {                                                             \
            snprintf(err, cap, "OpenCL.dll missing %s", sym);                 \
            return 0;                                                         \
        }                                                                     \
        memcpy(&g_api.field, &p, sizeof(p));                                  \
    } while (0)
    CL_LOAD(GetPlatformIDs, "clGetPlatformIDs");
    CL_LOAD(GetPlatformInfo, "clGetPlatformInfo");
    CL_LOAD(GetDeviceIDs, "clGetDeviceIDs");
    CL_LOAD(GetDeviceInfo, "clGetDeviceInfo");
    CL_LOAD(CreateContext, "clCreateContext");
    CL_LOAD(ReleaseContext, "clReleaseContext");
    CL_LOAD(CreateCommandQueue, "clCreateCommandQueue");
    CL_LOAD(ReleaseCommandQueue, "clReleaseCommandQueue");
    CL_LOAD(CreateProgramWithSource, "clCreateProgramWithSource");
    CL_LOAD(BuildProgram, "clBuildProgram");
    CL_LOAD(GetProgramBuildInfo, "clGetProgramBuildInfo");
    CL_LOAD(ReleaseProgram, "clReleaseProgram");
    CL_LOAD(CreateKernel, "clCreateKernel");
    CL_LOAD(ReleaseKernel, "clReleaseKernel");
    CL_LOAD(CreateBuffer, "clCreateBuffer");
    CL_LOAD(ReleaseMemObject, "clReleaseMemObject");
    CL_LOAD(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
    CL_LOAD(EnqueueReadBuffer, "clEnqueueReadBuffer");
    CL_LOAD(SetKernelArg, "clSetKernelArg");
    CL_LOAD(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    CL_LOAD(Finish, "clFinish");
#undef CL_LOAD
    g_loaded = 1;
    return 1;
#else
    (void)err;
    (void)cap;
    set_err(err, cap, "OpenCL dynamic load not implemented on this platform");
    return 0;
#endif
}

static int query_dev_str(cl_device_id d, cl_device_info p, char *buf,
                         size_t cap) {
    size_t n = 0;
    if (!buf || cap == 0) return 0;
    buf[0] = '\0';
    if (g_api.GetDeviceInfo(d, p, cap, buf, &n) != CL_SUCCESS) return 0;
    buf[cap - 1] = '\0';
    return 1;
}

static int query_plat_str(cl_platform_id p, cl_platform_info what, char *buf,
                          size_t cap) {
    size_t n = 0;
    if (!buf || cap == 0) return 0;
    buf[0] = '\0';
    if (g_api.GetPlatformInfo(p, what, cap, buf, &n) != CL_SUCCESS) return 0;
    buf[cap - 1] = '\0';
    return 1;
}

static int cl_select(cl_platform_id *plat_out, cl_device_id *dev_out,
                     NeuroGpuInfo *info, char *err, size_t cap) {
    enum { MAXP = 8 };
    cl_platform_id plats[MAXP];
    cl_uint np = 0;
    if (g_api.GetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) {
        set_err(err, cap, "no OpenCL platform");
        return 0;
    }
    if (np > (cl_uint)MAXP) np = (cl_uint)MAXP;
    cl_uint got = 0;
    if (g_api.GetPlatformIDs(np, plats, &got) != CL_SUCCESS || got == 0) {
        set_err(err, cap, "clGetPlatformIDs returned no platform");
        return 0;
    }
    if (info) info->platforms = (int)got;

    cl_platform_id plat = NULL;
    cl_device_id dev = NULL;
    for (cl_uint i = 0; i < got && !dev; i++) {
        cl_uint nd = 0;
        if (g_api.GetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 0, NULL, &nd) ==
                CL_SUCCESS && nd > 0) {
            cl_device_id d = NULL;
            if (g_api.GetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &d, NULL) ==
                    CL_SUCCESS && d) {
                plat = plats[i];
                dev = d;
            }
        }
    }
    for (cl_uint i = 0; i < got && !dev; i++) {
        cl_uint nd = 0;
        if (g_api.GetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, 0, NULL, &nd) ==
                CL_SUCCESS && nd > 0) {
            cl_device_id d = NULL;
            if (g_api.GetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, 1, &d, NULL) ==
                    CL_SUCCESS && d) {
                plat = plats[i];
                dev = d;
            }
        }
    }
    if (!dev) {
        set_err(err, cap, "no OpenCL device");
        return 0;
    }
    *plat_out = plat;
    *dev_out = dev;

    if (info) {
        query_plat_str(plat, CL_PLATFORM_NAME, info->platform,
                       sizeof(info->platform));
        query_dev_str(dev, CL_DEVICE_NAME, info->device, sizeof(info->device));
        query_dev_str(dev, CL_DEVICE_VERSION, info->version,
                      sizeof(info->version));
        query_dev_str(dev, CL_DRIVER_VERSION, info->driver,
                      sizeof(info->driver));
        size_t r = 0;
        uint64_t v64 = 0;
        if (g_api.GetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(v64),
                                &v64, &r) == CL_SUCCESS)
            info->global_mem = v64;
        v64 = 0;
        if (g_api.GetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(v64),
                                &v64, &r) == CL_SUCCESS)
            info->max_alloc = v64;
        char ext[2048];
        uint64_t dcfg = 0;
        int has_dcfg =
            g_api.GetDeviceInfo(dev, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(dcfg),
                                &dcfg, &r) == CL_SUCCESS;
        info->fp64 = (has_dcfg && dcfg != 0) ||
                     (query_dev_str(dev, CL_DEVICE_EXTENSIONS, ext,
                                    sizeof(ext)) &&
                      strstr(ext, "cl_khr_fp64") != NULL);
        info->ok = 1;
    }
    return 1;
}

int ngpu_probe(NeuroGpuInfo *out) {
    if (!out) return NEURO_E_BAD_ARG;
    memset(out, 0, sizeof(*out));
    if (!cl_load(out->err, sizeof(out->err))) return NEURO_E_UNSUPPORTED;
    cl_platform_id plat = NULL;
    cl_device_id dev = NULL;
    if (!cl_select(&plat, &dev, out, out->err, sizeof(out->err))) {
        out->ok = 0;
        return NEURO_E_UNSUPPORTED;
    }
    return NEURO_OK;
}

/* ------------------------------------------------------------------ kernel
 * 与 neuro_dyn.c 的串行语义逐位对齐：
 *  - PSP 按 post 的 in-CSR 升序累加（与 dense 串行 / post 分片同序）；
 *  - 全部 double；显式 *_rte 阻止 FMA 收缩；
 *  - 外部输入按 fill_input 同式在设备内生成。
 */
static const char *k_kernel_src =
    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
    "#pragma OPENCL FP_CONTRACT OFF\n"
    "__kernel void ngpu_psp(__global const uint *pre,\n"
    "                       __global const float *wt,\n"
    "                       __global const uint *in_off,\n"
    "                       __global const uint *in_idx,\n"
    "                       __global const uchar *fired,\n"
    "                       __global double *v,\n"
    "                       const double psp)\n"
    "{\n"
    "    uint p = (uint)get_global_id(0);\n"
    "    double acc = v[p];\n"
    "    uint b = in_off[p];\n"
    "    uint e = in_off[p + 1];\n"
    "    for (uint j = b; j < e; ++j) {\n"
    "        uint si = in_idx[j];\n"
    "        if (fired[pre[si]] != (uchar)0) {\n"
    "            double prod = (double)wt[si] * psp;\n"
    "            acc = acc + prod;\n"
    "        }\n"
    "    }\n"
    "    v[p] = acc;\n"
    "}\n"
    "__kernel void ngpu_lif(__global double *v,\n"
    "                       __global int *last_spike,\n"
    "                       __global int *refractory,\n"
    "                       __global uchar *fired,\n"
    "                       __global volatile int *spk,\n"
    "                       const uint n,\n"
    "                       const uint tick,\n"
    "                       const uint drive_mod,\n"
    "                       const double decay,\n"
    "                       const double rest,\n"
    "                       const double threshold,\n"
    "                       const int refr_ticks)\n"
    "{\n"
    "    uint i = (uint)get_global_id(0);\n"
    "    if (i >= n) return;\n"
    "    fired[i] = (uchar)0;\n"
    "    if (refractory[i] > 0) {\n"
    "        refractory[i] = refractory[i] - 1;\n"
    "        v[i] = rest;\n"
    "        return;\n"
    "    }\n"
    "    ulong mod = (ulong)(drive_mod ? drive_mod : 5u);\n"
    "    ulong lane = (ulong)tick * 31ul + (ulong)i * 7ul;\n"
    "    if ((lane % mod) < 1ul) v[i] = v[i] + 30.0;\n"
    "    double d1 = v[i] * decay;\n"
    "    double d2 = rest * (1.0 - decay);\n"
    "    v[i] = d1 + d2;\n"
    "    if (v[i] >= threshold) {\n"
    "        fired[i] = (uchar)1;\n"
    "        last_spike[i] = (int)tick;\n"
    "        refractory[i] = refr_ticks;\n"
    "        v[i] = rest;\n"
    "        atomic_inc(spk);\n"
    "    }\n"
    "}\n";

struct NeuroGpu {
    cl_context       ctx;
    cl_command_queue q;
    cl_program       prog;
    cl_kernel        k_psp;
    cl_kernel        k_lif;

    cl_mem d_raw;
    cl_mem d_pre;
    cl_mem d_post;   /* 预留给 M8.5b（trace），本轮不读 */
    cl_mem d_w;
    cl_mem d_off;
    cl_mem d_idx;
    cl_mem d_v;
    cl_mem d_last;
    cl_mem d_refr;
    cl_mem d_fired;
    cl_mem d_spk;

    uint32_t   n;
    uint64_t   s;
    NeuroDynParams hp;
    uint64_t   device_bytes;
    double     max_kernel_ms;

    uint8_t *h_fired;
    int32_t *h_last;
    int32_t *h_refr;
    double  *h_v;
    int      h_spk[1];
    int      zero;
};

const uint8_t *ngpu_fired(const NeuroGpu *g) { return g ? g->h_fired : NULL; }
const int32_t *ngpu_last_spike(const NeuroGpu *g) {
    return g ? g->h_last : NULL;
}
uint64_t ngpu_device_bytes(const NeuroGpu *g) {
    return g ? g->device_bytes : 0;
}
double ngpu_max_kernel_ms(const NeuroGpu *g) {
    return g ? g->max_kernel_ms : 0.0;
}

static void gpu_release(NeuroGpu *g) {
    if (!g) return;
    if (g->k_psp) g_api.ReleaseKernel(g->k_psp);
    if (g->k_lif) g_api.ReleaseKernel(g->k_lif);
    if (g->prog) g_api.ReleaseProgram(g->prog);
    cl_mem bufs[] = { g->d_raw, g->d_pre, g->d_post, g->d_w, g->d_off,
                      g->d_idx, g->d_v, g->d_last, g->d_refr, g->d_fired,
                      g->d_spk };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        if (bufs[i]) g_api.ReleaseMemObject(bufs[i]);
    if (g->q) g_api.ReleaseCommandQueue(g->q);
    if (g->ctx) g_api.ReleaseContext(g->ctx);
    free(g->h_fired);
    free(g->h_last);
    free(g->h_refr);
    free(g->h_v);
}

void ngpu_destroy(NeuroGpu *g) {
    if (!g) return;
    gpu_release(g);
    free(g);
}

int ngpu_create(NeuroGpu **out, const SynapseHot *syn, uint64_t syn_count,
                uint32_t neuron_count, const NeuroDynParams *hp,
                NeuroGpuStats *stats, char *err, size_t cap) {
    if (!out || !syn || syn_count == 0 || neuron_count == 0)
        return NEURO_E_BAD_ARG;
    *out = NULL;
    if (stats) memset(stats, 0, sizeof(*stats));
    if (!cl_load(err, cap)) return NEURO_E_UNSUPPORTED;

    NeuroGpuInfo info;
    memset(&info, 0, sizeof(info));
    cl_platform_id plat = NULL;
    cl_device_id dev = NULL;
    if (!cl_select(&plat, &dev, &info, err, cap)) return NEURO_E_UNSUPPORTED;

    NeuroGpu *g = (NeuroGpu *)calloc(1, sizeof(*g));
    if (!g) return NEURO_E_IO;
    g->n = neuron_count;
    g->s = syn_count;
    if (hp) g->hp = *hp;
    else ndyn_params_default(&g->hp);

    const size_t raw_bytes = (size_t)syn_count * sizeof(SynapseHot);
    const size_t n = (size_t)neuron_count;
    const size_t s = (size_t)syn_count;

    double t0 = now_sec();
    cl_int e = CL_SUCCESS;
    g->ctx = g_api.CreateContext(NULL, 1, &dev, NULL, NULL, &e);
    if (!g->ctx) {
        snprintf(err, cap, "clCreateContext failed: %d", (int)e);
        goto fail;
    }
    g->q = g_api.CreateCommandQueue(g->ctx, dev, 0, &e);
    if (!g->q) {
        snprintf(err, cap, "clCreateCommandQueue failed: %d", (int)e);
        goto fail;
    }
    {
        const char *src = k_kernel_src;
        g->prog = g_api.CreateProgramWithSource(g->ctx, 1, &src, NULL, &e);
    }
    if (!g->prog) {
        snprintf(err, cap, "clCreateProgramWithSource failed: %d", (int)e);
        goto fail;
    }
    e = g_api.BuildProgram(g->prog, 1, &dev, "-cl-std=CL1.2", NULL, NULL);
    if (e != CL_SUCCESS) {
        size_t lsz = 0;
        g_api.GetProgramBuildInfo(g->prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL,
                                  &lsz);
        if (lsz > 0) {
            char *log = (char *)malloc(lsz + 1);
            if (log) {
                if (g_api.GetProgramBuildInfo(g->prog, dev,
                                              CL_PROGRAM_BUILD_LOG, lsz, log,
                                              NULL) == CL_SUCCESS) {
                    log[lsz] = '\0';
                    fprintf(stderr, "OpenCL build log:\n%s\n", log);
                }
                free(log);
            }
        }
        snprintf(err, cap, "kernel build failed: %d", (int)e);
        goto fail;
    }
    g->k_psp = g_api.CreateKernel(g->prog, "ngpu_psp", &e);
    if (!g->k_psp) {
        snprintf(err, cap, "clCreateKernel(ngpu_psp) failed: %d", (int)e);
        goto fail;
    }
    g->k_lif = g_api.CreateKernel(g->prog, "ngpu_lif", &e);
    if (!g->k_lif) {
        snprintf(err, cap, "clCreateKernel(ngpu_lif) failed: %d", (int)e);
        goto fail;
    }
    double t1 = now_sec();
    if (stats) stats->compile_ms = (t1 - t0) * 1000.0;

    /* ① 热块原样复制（G1 用）。 */
    g->d_raw = g_api.CreateBuffer(g->ctx, CL_MEM_READ_WRITE, raw_bytes, NULL,
                                  &e);
    if (!g->d_raw) {
        snprintf(err, cap, "raw buffer failed: %d", (int)e);
        goto fail;
    }
    e = g_api.EnqueueWriteBuffer(g->q, g->d_raw, CL_TRUE, 0, raw_bytes, syn,
                                 0, NULL, NULL);
    if (e != CL_SUCCESS) {
        snprintf(err, cap, "raw upload failed: %d", (int)e);
        goto fail;
    }

    /* ② SoA：pre/post (u32) + w (f32)。 */
    uint32_t *h_pre = (uint32_t *)malloc(s * sizeof(uint32_t));
    uint32_t *h_post = (uint32_t *)malloc(s * sizeof(uint32_t));
    float    *h_w = (float *)malloc(s * sizeof(float));
    /* ③ in-CSR。 */
    uint32_t *h_off = (uint32_t *)calloc(n + 1, sizeof(uint32_t));
    uint32_t *h_idx = (uint32_t *)malloc(s * sizeof(uint32_t));
    uint32_t *cursor = (uint32_t *)malloc(n * sizeof(uint32_t));
    /* ④ 状态。 */
    double  *h_v = (double *)malloc(n * sizeof(double));
    int32_t *h_last = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *h_refr = (int32_t *)calloc(n, sizeof(int32_t));
    uint8_t *h_fired = (uint8_t *)calloc(n, 1);
    g->h_fired = h_fired;
    g->h_last = h_last;
    g->h_refr = h_refr;
    g->h_v = h_v;
    int host_ok = h_pre && h_post && h_w && h_off && h_idx && cursor && h_v &&
                  h_last && h_refr && h_fired;
    if (host_ok) {
        for (size_t i = 0; i < s; i++) {
            h_pre[i] = syn[i].pre;
            h_post[i] = syn[i].post;
            h_w[i] = syn[i].w;
            h_off[syn[i].post + 1]++;
        }
        for (size_t k = 1; k <= n; k++) h_off[k] += h_off[k - 1];
        for (size_t k = 0; k < n; k++) cursor[k] = h_off[k];
        for (size_t i = 0; i < s; i++) h_idx[cursor[h_post[i]]++] = (uint32_t)i;
        for (size_t i = 0; i < n; i++) {
            h_v[i] = g->hp.rest;
            h_last[i] = -1;
        }
    }
    if (!host_ok) {
        free(h_pre); free(h_post); free(h_w); free(h_off); free(h_idx);
        free(cursor);
        snprintf(err, cap, "host allocation failed");
        goto fail;
    }

    g->d_pre = g_api.CreateBuffer(g->ctx,
                                  CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  s * sizeof(uint32_t), h_pre, &e);
    g->d_post = g_api.CreateBuffer(g->ctx,
                                   CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   s * sizeof(uint32_t), h_post, &e);
    g->d_w = g_api.CreateBuffer(g->ctx,
                                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                s * sizeof(float), h_w, &e);
    g->d_off = g_api.CreateBuffer(g->ctx,
                                  CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  (n + 1) * sizeof(uint32_t), h_off, &e);
    g->d_idx = g_api.CreateBuffer(g->ctx,
                                  CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  s * sizeof(uint32_t), h_idx, &e);
    g->d_v = g_api.CreateBuffer(g->ctx,
                                CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                n * sizeof(double), h_v, &e);
    g->d_last = g_api.CreateBuffer(g->ctx,
                                   CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   n * sizeof(int32_t), h_last, &e);
    g->d_refr = g_api.CreateBuffer(g->ctx,
                                   CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                   n * sizeof(int32_t), h_refr, &e);
    g->d_fired = g_api.CreateBuffer(g->ctx,
                                    CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                    n, h_fired, &e);
    g->zero = 0;
    g->d_spk = g_api.CreateBuffer(g->ctx,
                                  CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                  sizeof(int), &g->zero, &e);

    free(h_pre); free(h_post); free(h_w); free(h_off); free(h_idx); free(cursor);

    if (!g->d_pre || !g->d_post || !g->d_w || !g->d_off || !g->d_idx ||
        !g->d_v || !g->d_last || !g->d_refr || !g->d_fired || !g->d_spk) {
        snprintf(err, cap, "device buffer allocation failed: %d", (int)e);
        goto fail;
    }
    double t2 = now_sec();
    if (stats) stats->upload_ms = (t2 - t1) * 1000.0;

    g->device_bytes = (uint64_t)raw_bytes +
                      (uint64_t)s * 4u * 3u +          /* pre/post/w */
                      (uint64_t)s * 4u +               /* in_idx */
                      (uint64_t)(n + 1) * 4u +         /* in_off */
                      (uint64_t)n * (8u + 4u + 4u + 1u) + /* v/last/refr/fired */
                      (uint64_t)sizeof(int);
    if (stats) stats->device_bytes = g->device_bytes;
    *out = g;
    return NEURO_OK;

fail:
    gpu_release(g);
    free(g);
    return NEURO_E_IO;
}

void ngpu_reset(NeuroGpu *g) {
    if (!g || !g->q) return;
    size_t n = (size_t)g->n;
    for (size_t i = 0; i < n; i++) {
        g->h_v[i] = g->hp.rest;
        g->h_last[i] = -1;
    }
    memset(g->h_refr, 0, n * sizeof(int32_t));
    memset(g->h_fired, 0, n);
    g->zero = 0;
    g_api.EnqueueWriteBuffer(g->q, g->d_v, CL_TRUE, 0, n * sizeof(double),
                             g->h_v, 0, NULL, NULL);
    g_api.EnqueueWriteBuffer(g->q, g->d_last, CL_TRUE, 0,
                             n * sizeof(int32_t), g->h_last, 0, NULL, NULL);
    g_api.EnqueueWriteBuffer(g->q, g->d_refr, CL_TRUE, 0,
                             n * sizeof(int32_t), g->h_refr, 0, NULL, NULL);
    g_api.EnqueueWriteBuffer(g->q, g->d_fired, CL_TRUE, 0, n, g->h_fired, 0,
                             NULL, NULL);
    g_api.EnqueueWriteBuffer(g->q, g->d_spk, CL_TRUE, 0, sizeof(int), &g->zero,
                             0, NULL, NULL);
}

int ngpu_copy_verify(NeuroGpu *g, const void *host, uint64_t bytes,
                     uint32_t *crc_out, int *byte_equal) {
    if (!g || !host || bytes == 0 || !crc_out || !byte_equal)
        return NEURO_E_BAD_ARG;
    uint8_t *back = (uint8_t *)malloc((size_t)bytes);
    if (!back) return NEURO_E_IO;
    cl_int e = g_api.EnqueueReadBuffer(g->q, g->d_raw, CL_TRUE, 0,
                                       (size_t)bytes, back, 0, NULL, NULL);
    if (e != CL_SUCCESS) {
        free(back);
        return NEURO_E_IO;
    }
    *byte_equal = memcmp(back, host, (size_t)bytes) == 0 ? 1 : 0;
    *crc_out = neuro_crc32(0, back, (size_t)bytes);
    free(back);
    return NEURO_OK;
}

int ngpu_step(NeuroGpu *g, uint32_t tick, uint32_t drive_mod,
              NeuroGpuProfile *prof) {
    if (!g || !g->q) return NEURO_E_BAD_ARG;
    const size_t gsz = (size_t)g->n;
    cl_int e = CL_SUCCESS;

    double ta = now_sec();
    g->zero = 0;
    e = g_api.EnqueueWriteBuffer(g->q, g->d_spk, CL_FALSE, 0, sizeof(int),
                                 &g->zero, 0, NULL, NULL);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    double tb = now_sec();

    /* PSP */
    g_api.SetKernelArg(g->k_psp, 0, sizeof(cl_mem), &g->d_pre);
    g_api.SetKernelArg(g->k_psp, 1, sizeof(cl_mem), &g->d_w);
    g_api.SetKernelArg(g->k_psp, 2, sizeof(cl_mem), &g->d_off);
    g_api.SetKernelArg(g->k_psp, 3, sizeof(cl_mem), &g->d_idx);
    g_api.SetKernelArg(g->k_psp, 4, sizeof(cl_mem), &g->d_fired);
    g_api.SetKernelArg(g->k_psp, 5, sizeof(cl_mem), &g->d_v);
    g_api.SetKernelArg(g->k_psp, 6, sizeof(double), &g->hp.psp);
    e = g_api.EnqueueNDRangeKernel(g->q, g->k_psp, 1, NULL, &gsz, NULL, 0, NULL,
                                   NULL);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    e = g_api.Finish(g->q);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    double tc = now_sec();

    /* LIF（外部输入在设备内生成） */
    uint32_t n32 = g->n;
    uint32_t tick32 = tick;
    uint32_t mod32 = drive_mod ? drive_mod : 5u;
    int32_t refr = g->hp.refractory_ticks;
    g_api.SetKernelArg(g->k_lif, 0, sizeof(cl_mem), &g->d_v);
    g_api.SetKernelArg(g->k_lif, 1, sizeof(cl_mem), &g->d_last);
    g_api.SetKernelArg(g->k_lif, 2, sizeof(cl_mem), &g->d_refr);
    g_api.SetKernelArg(g->k_lif, 3, sizeof(cl_mem), &g->d_fired);
    g_api.SetKernelArg(g->k_lif, 4, sizeof(cl_mem), &g->d_spk);
    g_api.SetKernelArg(g->k_lif, 5, sizeof(uint32_t), &n32);
    g_api.SetKernelArg(g->k_lif, 6, sizeof(uint32_t), &tick32);
    g_api.SetKernelArg(g->k_lif, 7, sizeof(uint32_t), &mod32);
    g_api.SetKernelArg(g->k_lif, 8, sizeof(double), &g->hp.decay);
    g_api.SetKernelArg(g->k_lif, 9, sizeof(double), &g->hp.rest);
    g_api.SetKernelArg(g->k_lif, 10, sizeof(double), &g->hp.threshold);
    g_api.SetKernelArg(g->k_lif, 11, sizeof(int32_t), &refr);
    e = g_api.EnqueueNDRangeKernel(g->q, g->k_lif, 1, NULL, &gsz, NULL, 0, NULL,
                                   NULL);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    e = g_api.Finish(g->q);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    double td = now_sec();

    /* 回传 fired / last_spike / spike_count */
    e = g_api.EnqueueReadBuffer(g->q, g->d_fired, CL_FALSE, 0, (size_t)g->n,
                                g->h_fired, 0, NULL, NULL);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    e = g_api.EnqueueReadBuffer(g->q, g->d_last, CL_FALSE, 0,
                                (size_t)g->n * sizeof(int32_t), g->h_last, 0,
                                NULL, NULL);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    e = g_api.EnqueueReadBuffer(g->q, g->d_spk, CL_FALSE, 0, sizeof(int),
                                g->h_spk, 0, NULL, NULL);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    e = g_api.Finish(g->q);
    if (e != CL_SUCCESS) return NEURO_E_IO;
    double te = now_sec();

    double k_ms = (tc - tb) * 1000.0;
    if (k_ms > g->max_kernel_ms) g->max_kernel_ms = k_ms;
    k_ms = (td - tc) * 1000.0;
    if (k_ms > g->max_kernel_ms) g->max_kernel_ms = k_ms;

    if (prof) {
        prof->h2d_s += tb - ta;
        prof->psp_s += tc - tb;
        prof->lif_s += td - tc;
        prof->d2h_s += te - td;
        prof->ticks++;
    }
    return g->h_spk[0];
}

int ngpu_read_v(NeuroGpu *g, double *out_v) {
    if (!g || !out_v) return NEURO_E_BAD_ARG;
    cl_int e = g_api.EnqueueReadBuffer(g->q, g->d_v, CL_TRUE, 0,
                                       (size_t)g->n * sizeof(double), out_v,
                                       0, NULL, NULL);
    return e == CL_SUCCESS ? NEURO_OK : NEURO_E_IO;
}
