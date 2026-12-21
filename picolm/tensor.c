#include <assert.h>
#include "tensor.h"
#include "sgemm.h"
/* Forward decl for NEON GEMM task wrapper */
#if defined(PICOLM_NEON)
extern int sgemm_iq2_k_q8_k_neon(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern int sgemm_iq3_k_q8_k_neon(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern int sgemm_iq4_k_q8_k_avx2(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern int sgemm_iq4_k_q8_k_neon(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern int sgemm_q8_k_r8_q8_k_neon(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern int sgemm_q8_k_r8_q8_k_avx2(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern void convert_iq2_k_to_q8_k_r8(int n, const void *vx, size_t bx, void *vy, int nrc_x);
extern void vec_dot_q8_k_r8_q8_k_neon(const void *vx, const void *wy, int n, float *out, int nrows);
/* NEON R4 GEMV declarations */
extern int sgemm_iq6_k_q8_k_neon(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern void vec_dot_iq6_k_q8_k_neon(const void *vx, const void *wy, int n, float *out);
#endif

/* AVX2 GEMM declarations */
#if defined(PICOLM_AVX2)
extern int sgemm_iq6_k_q8_k_avx2(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern int sgemm_q4_k_r4_q8_k_avx2(int nrows, int ncols, int k, const void *vx, const void *vy, float *out, size_t bs, int ith, int nth);
extern void vec_dot_iq2_k_r4_q8_k_neon(const void *vx, const void *wy, int n, float *out, int nrows);
extern void vec_dot_iq3_k_r4_q8_k_neon(const void *vx, const void *wy, int n, float *out, int nrows);
extern void vec_dot_iq4_k_r4_q8_k_neon(const void *vx, const void *wy, int n, float *out, int nrows);
#endif
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <errno.h>
#ifndef _WIN32
#if defined(__linux__) || defined(__FreeBSD__) || defined(__GLIBC__)
#include <dlfcn.h>
#endif
#endif
#include <stdio.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef WINVER
#define WINVER 0x0600
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <windows.h>
#include <synchapi.h>
#elif !defined(PICOLM_DOS)
#include <pthread.h>
#include <unistd.h>
#include <dirent.h>
#include <time.h>
#include <stdlib.h>
#endif

#ifdef PICOLM_GPU
#include "backend_gpu.h"
/* GPU dispatch: if a GPU tensor handle is registered for this weight matrix,
 * offload to GPU. The handle is stored per-tensor via tensor_set_gpu_tensor().
 * This is checked at the very start of matmul/matmul_batch before any CPU path.
 *
 * Load-bearing invariant: gpu_tensor/gpu_device are accessed ONLY from the
 * orchestrator thread (the same thread that calls model_forward/model_forward_prefill).
 * All task functions passed to tensor_parallel_for must NOT call matmul/matmul_batch.
 *
 * We record the orchestrator thread ID and abort if any GPU dispatch
 * or tensor_set_gpu_tensor call originates from a different thread. This catches
 * silent corruption (wrong weight matrix used) by converting it into a loud crash. */
static picolm_gpu_tensor_t *gpu_tensor = NULL;
static int gpu_device = 0;
#ifdef _WIN32
static DWORD gpu_orchestrator_thread = 0;
#else
static pthread_t gpu_orchestrator_thread = 0;
#endif
static int gpu_orchestrator_set = 0;

static void gpu_assert_orchestrator(const char *fn) {
    if (!gpu_orchestrator_set) return;
#ifdef _WIN32
    if (GetCurrentThreadId() != gpu_orchestrator_thread) {
#else
    if (pthread_self() != gpu_orchestrator_thread) {
#endif
        fprintf(stderr, "FATAL: GPU %s called from non-orchestrator thread (corruption risk)\n", fn);
        abort();
    }
}

void tensor_set_gpu_tensor(picolm_gpu_tensor_t *t, int device) {
    if (!gpu_orchestrator_set) {
#ifdef _WIN32
        gpu_orchestrator_thread = GetCurrentThreadId();
#else
        gpu_orchestrator_thread = pthread_self();
#endif
        gpu_orchestrator_set = 1;
    }
    gpu_assert_orchestrator("tensor_set_gpu_tensor");
    gpu_tensor = t;
    gpu_device = device;
}

/* Weight registry (tensor_gpu_allow): open addressing on the weight pointer.
 * t stays NULL until the first eligible matmul_batch() uploads W; a failed
 * upload (failed) or batched matmul (no_batch) marks the entry so it is not
 * retried. tensor_gpu_weight() still hands out a no_batch tensor. */
#define GPU_REG_SIZE 8192   /* power of two; a 45-layer GLM-5 allows ~1000 */
typedef struct { const void *w; picolm_gpu_tensor_t *t; int dev, failed, no_batch, n, d; } gpu_reg_t;
static gpu_reg_t gpu_reg[GPU_REG_SIZE];
static int gpu_reg_n = 0;

static gpu_reg_t *gpu_reg_find(const void *w, int insert) {
    size_t h = ((uintptr_t)w >> 4) * 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < GPU_REG_SIZE; i++) {
        gpu_reg_t *e = &gpu_reg[(h + i) & (GPU_REG_SIZE - 1)];
        if (e->w == w) return e;
        if (!e->w) {
            if (!insert || gpu_reg_n >= GPU_REG_SIZE / 2) return NULL;
            e->w = w; gpu_reg_n++;
            return e;
        }
    }
    return NULL;
}

static int gpu_is_orchestrator(void) {
#ifdef _WIN32
    return gpu_orchestrator_set && GetCurrentThreadId() == gpu_orchestrator_thread;
#else
    return gpu_orchestrator_set && pthread_equal(pthread_self(), gpu_orchestrator_thread);
#endif
}

void tensor_gpu_allow(const void *W, int device) {
    if (!W) return;
    if (!gpu_orchestrator_set) {
#ifdef _WIN32
        gpu_orchestrator_thread = GetCurrentThreadId();
#else
        gpu_orchestrator_thread = pthread_self();
#endif
        gpu_orchestrator_set = 1;
    }
    gpu_reg_t *e = gpu_reg_find(W, 1);
    if (e) e->dev = device;
}

/* Device handle of an allowed weight for n -> d, uploaded on first use (the
 * same upload matmul_batch uses). NULL if W was not allowed, its upload failed
 * or it was uploaded with another shape. */
picolm_gpu_tensor_t *tensor_gpu_weight(const void *W, gguf_type_t qtype, int n, int d) {
    gpu_reg_t *e = W ? gpu_reg_find(W, 0) : NULL;
    if (!e || e->failed) return NULL;
    if (!e->t) {
        if (!picolm_gpu_tensor_upload((void **)&e->t, W, qtype, n, d, e->dev)) {
            e->t = NULL; e->failed = 1;
            return NULL;
        }
        e->n = n; e->d = d;
    }
    return e->n == n && e->d == d ? e->t : NULL;
}
#endif /* PICOLM_GPU */

/* Mac OS X < 10.5 compat: _SC_NPROCESSORS_ONLN may not be defined */
#if defined(__APPLE__) && !defined(_SC_NPROCESSORS_ONLN)
#include <sys/types.h>
#include <sys/sysctl.h>
#define _SC_NPROCESSORS_ONLN 99
static int sysconf_compat(int name) {
    if (name == _SC_NPROCESSORS_ONLN) {
        int mib[2] = { CTL_HW, HW_NCPU };
        int ncpu; size_t len = sizeof(ncpu);
        if (sysctl(mib, 2, &ncpu, &len, NULL, 0) == 0) return ncpu;
    }
    return 1;
}
#define sysconf(n) sysconf_compat(n)
#endif

/* Thread pool (Windows-native or POSIX) */
#ifdef _WIN32
typedef HANDLE            win_thread_t;
typedef SRWLOCK           win_mutex_t;
typedef CONDITION_VARIABLE win_cond_t;
#elif defined(PICOLM_DOS)
/* DOS: no threading. Stubs for compilation. */
typedef int               win_thread_t;
typedef int               win_mutex_t;
typedef int               win_cond_t;
#else
typedef pthread_t  win_thread_t;
typedef pthread_mutex_t win_mutex_t;
typedef pthread_cond_t  win_cond_t;
#endif

/* ---- Scratch buffer (kept for dequantize_row in model.c) ---- */

static float *scratch_buf = NULL;
static int    scratch_size = 0;

/* Repacked Q4_0->Q4_0x8 weight pointer (set per-matmul by caller on AVX2) */
static const void *wptr_repacked = NULL;

void tensor_set_repacked(const void *ptr) {
    wptr_repacked = ptr;
}

void tensor_init_scratch(float *buf, int size) {
    scratch_buf  = buf;
    scratch_size = size;
}

/* ---- Threading for matmul ---- */

static int n_threads = 1;

int tensor_get_n_threads(void) { return n_threads; }
void tensor_set_n_threads(int n) { n_threads = n; }

/* ---- Physical core enumeration ---- */

/* ---- big.LITTLE CPU group detection (Linux only) ---- */

#ifndef _WIN32

typedef struct {
    int ids[256];        /* CPU logical IDs in this group */
    int nids;           /* number of IDs */
    uint32_t min_freq;  /* kHz (cpufreq units) */
    uint32_t max_freq;  /* kHz */
} cpu_group_t;

/* Detect CPU core groups from cpufreq topology.
 * Returns number of groups found (0 = fallback to single group).
 * Groups are sorted by max_freq ascending (little first, big last). */
static int detect_cpu_groups(cpu_group_t groups[], int max_groups) {
#if !defined(PICOLM_DOS)
    DIR *root = opendir("/sys/devices/system/cpu/cpufreq");
    if (!root) return 0;

    int ng = 0;
    struct dirent *ent;
    while ((ent = readdir(root)) != NULL && ng < max_groups) {
        /* Match policy0, policy1, etc. */
        if (ent->d_name[0] != 'p') continue;
        if (strlen(ent->d_name) > 120) continue; /* sanity limit */
        char dir[256];
        /* Prefix is 37 chars + max 120 from d_name = 157 < 256, no truncation */
        snprintf(dir, sizeof(dir), "/sys/devices/system/cpu/cpufreq/%.218s", ent->d_name);

        cpu_group_t *g = &groups[ng];
        g->nids = 0;
        g->min_freq = 0;
        g->max_freq = 0;

        /* Read affected_cpus */
        {
            char path[384];
            snprintf(path, sizeof(path), "%s/affected_cpus", dir);
            FILE *f = fopen(path, "r");
            if (f) {
                char buf[256] = {0};
                if (fgets(buf, sizeof(buf), f)) {
                    char *tok = strtok(buf, ", \t\n");
                    while (tok && g->nids < 256) {
                        g->ids[g->nids++] = atoi(tok);
                        tok = strtok(NULL, ", \t\n");
                    }
                }
                fclose(f);
            }
        }

        /* Read cpuinfo_min_freq and cpuinfo_max_freq (in kHz) */
        {
            char path[384];
            FILE *f;
            snprintf(path, sizeof(path), "%s/cpuinfo_min_freq", dir);
            f = fopen(path, "r");
            if (f) { fscanf(f, "%u", &g->min_freq); fclose(f); }
            snprintf(path, sizeof(path), "%s/cpuinfo_max_freq", dir);
            f = fopen(path, "r");
            if (f) { fscanf(f, "%u", &g->max_freq); fclose(f); }
        }

        if (g->nids > 0) ng++;
    }
    closedir(root);
#else
    return 0;
#endif

#if !defined(PICOLM_DOS)
    /* Sort groups by max_freq ascending (bubble sort, small N) */
    for (int i = 0; i < ng - 1; i++) {
        for (int j = i + 1; j < ng; j++) {
            if (groups[j].max_freq < groups[i].max_freq) {
                cpu_group_t tmp = groups[i];
                groups[i] = groups[j];
                groups[j] = tmp;
            }
        }
    }

    /* Merge groups with same max_freq, then merge adjacent groups within
     * 15% frequency gap. This handles 3-tier big.LITTLE (e.g. 4+3+1 where
     * medium and big are close in freq) without merging truly dissimilar
     * little+big clusters. */
    int merged = 0;
    for (int i = 0; i < ng; i++) {
        if (merged > 0) {
            cpu_group_t *prev = &groups[merged-1];
            /* Merge if same freq or the gap is <= 15% of the slower group.
             * groups[] is sorted ascending, so groups[i].max_freq >= prev->max_freq.
             * Check: (groups[i].max_freq - prev->max_freq) <= prev->max_freq * 15/100
             * Equivalently: groups[i].max_freq * 20 <= prev->max_freq * 23 */
            if (prev->max_freq > 0 &&
                (uint64_t)groups[i].max_freq * 20 <= (uint64_t)prev->max_freq * 23) {
                for (int k = 0; k < groups[i].nids; k++) {
                    if (prev->nids < 256) prev->ids[prev->nids++] = groups[i].ids[k];
                }
                if (groups[i].min_freq < prev->min_freq) prev->min_freq = groups[i].min_freq;
                continue;
            }
        }
        if (merged != i) {
            groups[merged] = groups[i];
        }
        merged++;
    }
    return merged;
#else
    return 0;
#endif
}

#endif /* _WIN32 */

/* Count physical CPU cores (excluding hyperthread siblings).
 * Linux: parses /sys/devices/system/cpu/ topology files.
 * Windows: uses GetLogicalProcessorInformation with RelationProcessorCore.
 * Fallback: sysconf(_SC_NPROCESSORS_ONLN) on POSIX, GetProcessorCount() on Win. */
static int count_physical_cores(void) {
#ifdef _WIN32
    {
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION *buf = NULL;
        DWORD len = 0;
        GetLogicalProcessorInformation(NULL, &len);
        buf = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION *)malloc(len);
        if (buf && GetLogicalProcessorInformation(buf, &len)) {
            int cores = 0;
            for (DWORD i = 0; i < len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION); i++) {
                if (buf[i].Relationship == RelationProcessorCore) {
                    cores++;
                }
            }
            free(buf);
            if (cores > 0) return cores;
        } else if (buf) {
            free(buf);
        }
        /* Fallback: total logical processors (works on Win7+) */
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (int)si.dwNumberOfProcessors;
    }
#elif defined(PICOLM_DOS)
    /* DOS: single thread */
    return 1;
#else /* Linux / POSIX */
    {
        /* Count physical cores from /sys topology files.
         * Use unique (physical_package_id, core_id) pairs: on multi-socket
         * systems, core_id is per-socket and resets to 0 on each socket.
         * Counting only core_id would halve the count on 2-socket systems. */
        {
            int max_cpus = 1024;
            int n_cpus = 0;
            int *pkg_ids = (int *)calloc(max_cpus, sizeof(int));
            int *core_ids = (int *)calloc(max_cpus, sizeof(int));
            if (!pkg_ids || !core_ids) { free(pkg_ids); free(core_ids); return (int)sysconf(_SC_NPROCESSORS_ONLN); }
            for (int i = 0; i < max_cpus; i++) {
                char path[128];
                snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", i);
                FILE *cf = fopen(path, "r");
                if (!cf) break;
                int pid = 0;
                if (fscanf(cf, "%d", &pid) != 1) { fclose(cf); break; }
                fclose(cf);
                snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", i);
                cf = fopen(path, "r");
                if (!cf) break;
                int cid = 0;
                if (fscanf(cf, "%d", &cid) != 1) { fclose(cf); break; }
                fclose(cf);
                pkg_ids[n_cpus] = pid;
                core_ids[n_cpus] = cid;
                n_cpus++;
            }
            /* Count unique (pkg, core) pairs = physical cores across all sockets */
            int unique = 0;
            for (int i = 0; i < n_cpus; i++) {
                int found = 0;
                for (int j = 0; j < i; j++) {
                    if (pkg_ids[i] == pkg_ids[j] && core_ids[i] == core_ids[j]) { found = 1; break; }
                }
                if (!found) unique++;
            }
            free(pkg_ids);
            free(core_ids);
            if (unique > 0) return unique;
        }
        /* Fallback */
        return (int)sysconf(_SC_NPROCESSORS_ONLN);
    }
#endif
}

void tensor_set_threads(int t) {
    if (t < 1) t = 1;
    if (t > MAX_THREADS) t = MAX_THREADS;
    n_threads = t;
}

/* Return the default thread count based on physical core enumeration.
 * Uses only physical cores (no HT siblings) for generation performance.
 * On big.LITTLE systems, prefers big cores only. */
int tensor_default_threads(void) {
    int cores = count_physical_cores();
    if (cores < 1) cores = 4; /* fallback */

#ifndef _WIN32
    /* Try to detect big.LITTLE groups. If found, prefer big cores only. */
    cpu_group_t groups[256];
    int ng = detect_cpu_groups(groups, 256);
    if (ng >= 2) {
        /* Multiple groups detected: use only the fastest (last group = big cores) */
        int big_cores = groups[ng - 1].nids;
        fprintf(stderr, "CPU: detected %d groups, using %d big cores (skipping %d little)\n",
                ng, big_cores, cores - big_cores);
        cores = big_cores;
        /* Cap default threads on big.LITTLE to avoid over-subscription on decode
         * workloads. The thread pool's broadcast-wait model has O(n_threads)
         * overhead per matmul. For decode (S=1), each layer has ~8 matmuls
         * with 4096-14336 output rows. Empirical sweet spot: 4-8 threads.
         * Users who need more threads for prefill can use -j explicitly. */
        if (cores > 6) cores = 6;
    }
#endif

    if (cores > MAX_THREADS) cores = MAX_THREADS;
    return cores;
}

/* Return the number of big cores on a big.LITTLE system, or total physical
 * cores if no big.LITTLE detected. Returns 0 if detection fails. */
int tensor_get_big_cores(void) {
#ifdef _WIN32
    int cores = count_physical_cores();
    return (cores > 0) ? cores : 0;
#else
    cpu_group_t groups[256];
    int ng = detect_cpu_groups(groups, 256);
    if (ng >= 2) {
        return groups[ng - 1].nids;
    }
    int cores = count_physical_cores();
    return (cores > 0) ? cores : 0;
#endif
}

/* Threshold: skip threading if output vector is smaller than this.
 * Avoids mutex overhead for tiny matmuls. */
static double barrier_now(void);   /* monotonic clock, defined below */
static int matmul_min_rows = 16;   /* decode matmuls with d>=16 are worth threading:
                                    * GLM-5 hc_pre is n=16384 x d=24 and gains ~8 ms/token. */

/* PICOLM_MATMUL_MIN_ROWS overrides the threshold above. Useful because some
 * decode matmuls are narrow but wide in k (GLM-5's hc_pre is n=16384, d=24),
 * and whether threading them wins is a measurement, not a principle. */
static int matmul_min_rows_eff(void) {
    static int v = 0;
    if (!v) {
        const char *e = getenv("PICOLM_MATMUL_MIN_ROWS");
        v = (e && atoi(e) > 0) ? atoi(e) : matmul_min_rows;
    }
    return v;
}

void tensor_set_matmul_min_rows(int r) {
    if (r < 0) r = 0;
    matmul_min_rows = r;
}

int tensor_get_threads(void) {
    return n_threads;
}

typedef struct {
    float       *out;
    const float *x;
    const float *x_d;     /* pre-converted fp32 deltas for Q8_0 quantized x */
    int          x_is_q8k; /* 1 if x points to Q8_K activations (for IQ2_K/IQ3_K) */
    const char  *W;
    size_t       row_bytes;
    int          n;        /* input dimension */
    int          d;        /* output dimension (for batched: output stride) */
    int          start;    /* first output row */
    int          end;      /* one past last output row */
    gguf_type_t  qtype;
    int          n_batch;  /* batch count (0 = single, >0 = batched) */
    /* Dynamic chunk claiming (PICOLM_MATMUL_CHUNK).
     * When `steal` is non-NULL the worker ignores its static start/end and
     * instead pulls [chunk_base, chunk_base+chunk) ranges from the shared
     * atomic counter until the rows are exhausted. The static start/end stays
     * populated so the split degrades to today's behaviour when stealing is
     * off. See matmul_worker_dyn() below. */
    int          chunk;
    int          dyn_total;   /* number of output rows to be claimed (d) */
    int         *steal;       /* shared atomic next-row cursor, or NULL */
} matmul_task_t;

/* Forward decl: the dynamic wrapper below calls the real worker. */
static void matmul_worker_f(matmul_task_t *t);

/* Execute one worker's share with dynamic chunk claiming.
 *
 * The static split (pool_assign_rows) gives each thread a contiguous block.
 * That is the right shape for the memory system -- contiguous streams beat
 * interleaved ones by ~34% on this box, because the HW prefetcher needs long
 * runs -- but it makes every barrier wait for the slowest thread. Measured on
 * GLM decode: 18% of pool wall time is straggler skew.
 *
 * So: each thread starts at its own block (t->start) exactly as before, and
 * when it runs out it atomically claims further 32-row chunks. The chunks are
 * still contiguous (prefetcher-friendly), the start offsets stay spread out,
 * and a thread that finishes early picks up the tail instead of spinning.
 *
 * Per-row dots do not depend on how the rows are partitioned, so this is
 * bit-identical to the static split: every output row is written exactly once
 * with the same arithmetic. */
static void matmul_worker_dyn(matmul_task_t *t) {
    if (!t->steal) { matmul_worker_f(t); return; }

    /* ggml-style shared work queue: `steal` starts at `active`, i.e. past the
     * first block, and every thread (including the main one) claims 32-row
     * chunks from it after doing its own block. Thread t's own block is
     * [t*chunk, t*chunk+chunk) so the start is spread across the matrix,
     * preserving long contiguous streams. */
    matmul_task_t me = *t;
    const int chunk = t->chunk > 0 ? t->chunk : 32;
    const int total = t->dyn_total;

    /* own slice first */
    int s0 = t->start, e0 = t->end;
    while (s0 < e0) {
        int e = s0 + chunk;
        if (e > e0) e = e0;
        me.start = s0; me.end = e;
        matmul_worker_f(&me);
        s0 = e;
    }

    /* then steal from the shared cursor until exhausted */
    for (;;) {
        int st = PICOLM_ATOMIC_FETCH_ADD(t->steal, chunk);
        if (st >= total) break;
        int en = st + chunk;
        if (en > total) en = total;
        me.start = st; me.end = en;
        matmul_worker_f(&me);
    }
}

/* ---- Persistent thread pool (port from picolm-evilbinary, simplified) ---- */

/* Pool state: generation-counter barrier pattern.
 *
 * Workers loop:
 *   - Wait on pool_cond while pool_gen == last_gen
 *   - When pool_gen changes, wake up, read pool_tasks[tid], execute matmul_worker_f
 *   - Increment pool_done, broadcast pool_cond, loop back
 *
 * Dispatcher:
 *   - Fill pool_tasks[0..nt-1], increment pool_gen, broadcast pool_cond
 *   - Main thread executes task 0
 *   - Wait on pool_cond until pool_done == nt - 1
 *   - Reset pool_done = 0
 */

/* ---- Threading efficiency profile (PICOLM_THREAD_PROF=1) ----
 *
 * Answers the question the Spark-X2.5 investigation kept asking: when a parallel
 * region takes W wall-clock milliseconds on N threads, how much of W*N is real
 * work and how much is a thread with nothing to do (uneven split) or one blocked
 * waiting for the slowest (barrier)?
 *
 * Per dispatch, keyed by the task function:
 *   wall  - wall time of the region (wake .. last worker done)
 *   cpu   - sum of per-thread CPU time measured by each thread around its own
 *           task call. A thread that finished early and spins/sleeps in the pool
 *           adds nothing, so cpu < wall*active shows up as idle/wait time.
 *   busy% - cpu / (wall * active). ~100% = every thread worked the whole region.
 *
 * Cost when enabled: two clock_gettime(CLOCK_THREAD_CPUTIME_ID) calls per thread
 * per dispatch. Zero when PICOLM_THREAD_PROF is unset.
 */
typedef struct {
    void (*fn)(int, void *);
    const char *name;       /* explicit label, or the symbol name */
    double wall_s, cpu_s, wall_max_s, cpu_max_s;
    long   calls, threads_used, items;
} thprof_t;
#define THPROF_MAX 40
static thprof_t thprof[THPROF_MAX];
static int      thprof_n;
static int      thprof_on = -1;

/* Per-dispatch CPU time, indexed by pool thread id (0 = main). */
static double thprof_tl_s[MAX_THREADS];
static int    thprof_tl_used[MAX_THREADS];

/* Region naming for the profilers (region + thread). A region is identified by an
 * explicit label set with tensor_set_region_label() - which is what makes the table
 * readable, since one task function serves every GEMM shape - and otherwise by the
 * nearest preceding ELF symbol. dladdr() is tried first but normally fails: PicoLM is
 * not linked with -rdynamic, so static functions have no dynamic symbol. The fallback
 * reads our own .symtab once (<elf.h>) and maps the runtime address back through the
 * executable's load base, so PIE/ASLR does not matter. */
#if !defined(PICOLM_DOS) && defined(__linux__)
#include <elf.h>
#include <link.h>
typedef struct { char *name; unsigned long addr; } elf_sym_t;
static elf_sym_t elf_syms[8192];
static int elf_nsyms;
static int elf_syms_loaded;

static void elf_load_syms(void) {
    elf_syms_loaded = 1;
    FILE *f = fopen("/proc/self/exe", "rb");
    if (!f) return;
    Elf64_Ehdr eh;
    if (fread(&eh, sizeof eh, 1, f) != 1 || memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
        eh.e_ident[EI_CLASS] != ELFCLASS64) { fclose(f); return; }
    if (eh.e_shoff == 0 || eh.e_shentsize != sizeof(Elf64_Shdr)) { fclose(f); return; }
    for (int si = 0; si < eh.e_shnum && elf_nsyms < 8192; si++) {
        Elf64_Shdr sh;
        fseek(f, (long)(eh.e_shoff + (size_t)si * sizeof sh), SEEK_SET);
        if (fread(&sh, sizeof sh, 1, f) != 1) break;
        if (sh.sh_type != SHT_SYMTAB || sh.sh_entsize != sizeof(Elf64_Sym)) continue;
        long nsym = (long)(sh.sh_size / sh.sh_entsize);
        Elf64_Shdr sth;
        fseek(f, (long)(eh.e_shoff + (size_t)sh.sh_link * sizeof sth), SEEK_SET);
        if (fread(&sth, sizeof sth, 1, f) != 1) break;
        char *strtab = malloc(sth.sh_size ? sth.sh_size : 1);
        if (!strtab) break;
        fseek(f, (long)sth.sh_offset, SEEK_SET);
        if (fread(strtab, 1, sth.sh_size, f) != sth.sh_size) { free(strtab); break; }
        for (long k = 0; k < nsym && elf_nsyms < 8192; k++) {
            Elf64_Sym sym;
            fseek(f, (long)(sh.sh_offset + (size_t)k * sizeof sym), SEEK_SET);
            if (fread(&sym, sizeof sym, 1, f) != 1) break;
            if (ELF64_ST_TYPE(sym.st_info) != STT_FUNC || sym.st_value == 0) continue;
            if (sym.st_shndx == SHN_UNDEF || sym.st_shndx >= SHN_LORESERVE) continue;
            const char *nm = strtab + sym.st_name;
            if (!*nm) continue;
            elf_syms[elf_nsyms].name = strdup(nm);
            elf_syms[elf_nsyms].addr = (unsigned long)sym.st_value;
            elf_nsyms++;
        }
        free(strtab);
    }
    fclose(f);
    /* sort by address (the symtab is usually sorted already, but aliases and the
     * multiple symtabs of a linked binary are not guaranteed to be) */
    for (int i = 1; i < elf_nsyms; i++) {
        elf_sym_t k = elf_syms[i];
        int j = i - 1;
        while (j >= 0 && elf_syms[j].addr > k.addr) { elf_syms[j + 1] = elf_syms[j]; j--; }
        elf_syms[j + 1] = k;
    }
}

/* Symbol of first executable mapping, for PIE address translation. */
static int elf_exe_probe(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    for (int i = 0; info->dlpi_phdr && i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) continue;
        if (!(info->dlpi_phdr[i].p_flags & PF_X)) continue;
        *(unsigned long *)data = (unsigned long)(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
        return 1;
    }
    return 0;
}
#endif

static const char *fn_name_hint(void (*fn)(int, void *)) {
#if defined(__GNUC__) && !defined(_WIN32) && !defined(PICOLM_DOS) && defined(HAVE_DLFCN_H)
    /* dladdr needs the executable linked with -rdynamic/-export-dynamic; the Makefile
     * does not do that, so this usually fails and the ELF scan below answers. */
    Dl_info info;
    if (dladdr((void *)fn, &info) && info.dli_sname) return info.dli_sname;
#endif
#if !defined(PICOLM_DOS) && defined(__linux__)
    /* Fallback that always works for a local (unstripped) build: read our own
     * .symtab once and map the runtime address back by link-time offset. For a PIE
     * the executable's first PT_LOAD starts at link address 0, so
     * runtime_addr - dlpi_addr is the st_value to look up. */
    if (!elf_syms_loaded) elf_load_syms();
    if (!elf_nsyms) return NULL;
    unsigned long base = 0;
    dl_iterate_phdr(elf_exe_probe, &base);
    unsigned long off = (unsigned long)(size_t)fn - base;
    /* Preceding symbol; among the (address-sorted) entries pick the nearest one. */
    long found = -1, lo = 0, hi = elf_nsyms - 1;
    while (lo <= hi) {
        long mid = (lo + hi) / 2;
        if (elf_syms[mid].addr <= off) { found = mid; lo = mid + 1; }
        else hi = mid - 1;
    }
    if (found >= 0) return elf_syms[found].name;
#endif
    return NULL;
}

static double thprof_cpu_now(void) {
#if defined(_MSC_VER)
    FILETIME c, e, k, u;
    if (!GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u)) return 0.0;
    ULARGE_INTEGER ku, uu;
    ku.LowPart = k.dwLowDateTime;   ku.HighPart = k.dwHighDateTime;
    uu.LowPart = u.dwLowDateTime;   uu.HighPart = u.dwHighDateTime;
    return ((double)ku.QuadPart + (double)uu.QuadPart) * 1e-7;
#else
#ifdef CLOCK_THREAD_CPUTIME_ID
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
#endif
}

/* Explicit label for the regions dispatched next (tensor_set_region_label). */
static PICOLM_TLS const char *thprof_label;

void tensor_set_region_label(const char *label) { thprof_label = label; }

/* Copy a label into a static slot so callers can pass stack buffers (matmul_batch
 * formats its label into a local char[]). The pool is indexed by the region slot, so
 * it can never be exhausted independently of thprof[] - returning the caller's buffer
 * would leave a dangling pointer in the table. */
static const char *thprof_strdup(int slot, const char *label) {
    static char pool[THPROF_MAX][160];
    snprintf(pool[slot], sizeof pool[slot], "%s", label);
    return pool[slot];
}

static int thprof_slot(void (*fn)(int, void *)) {
    /* Key on (fn, label): one task function serves several call sites with very
     * different shapes (qgemm_d_task runs the QKV, o_proj, gate, up and down GEMMs),
     * so the explicit label is what makes the profile readable. */
    const char *lbl = thprof_label;
    for (int i = 0; i < thprof_n; i++)
        if (thprof[i].fn == fn && ((!lbl && !thprof[i].name) ||
            (lbl && thprof[i].name && !strcmp(thprof[i].name, lbl)))) return i;
    if (thprof_n >= THPROF_MAX) return -1;
    int s = thprof_n++;
    memset(&thprof[s], 0, sizeof thprof[s]);
    thprof[s].fn = fn;
    thprof[s].name = lbl ? thprof_strdup(s, lbl) : fn_name_hint(fn);
    return s;
}

/* Called by the workers around each task execution (no-ops unless enabled). */
static void thprof_task_begin(int tid) {
    thprof_tl_used[tid] = 1;
    thprof_tl_s[tid] = thprof_cpu_now();
}
static void thprof_task_end(int tid) {
    if (!thprof_tl_used[tid]) return;
    thprof_tl_used[tid] = 0;
    thprof_tl_s[tid] = thprof_cpu_now() - thprof_tl_s[tid];
}

/* Per-dispatch skew accounting for matmul(). Answers "is the barrier waiting on
 * a slow thread, or are the threads all finishing together?".
 *   work    = sum of per-thread busy time (the useful work in this dispatch)
 *   straggler = slowest thread's busy time minus the mean
 *   serial  = dispatch wall time minus the slowest thread (= barrier + gaps)
 * Reported as a percentage of dispatch wall time. */
static double mm_work_s, mm_skew_s, mm_serial_s, mm_pre_s, mm_total_s;
static long   mm_calls;
static void mm_thprof_record(int active, double wall_s) {
    double tot = 0.0, tmax = 0.0;
    for (int t = 0; t < active; t++) {
        tot += thprof_tl_s[t];
        if (thprof_tl_s[t] > tmax) tmax = thprof_tl_s[t];
    }
    mm_work_s += tot;
    mm_serial_s += wall_s > tmax ? wall_s - tmax : 0.0;
    mm_calls++;
    if (active > 1) {
        double mean = tot / (double)active;
        mm_skew_s += tmax - mean;
    }
}
static void mm_thprof_print(void) {
    if (mm_calls <= 0) return;
    /* work/total are per-dispatch wall-equivalents already normalised below */
    double pool_wall = mm_work_s / 24.0 + mm_skew_s + mm_serial_s;
    fprintf(stderr, "\n=== matmul dispatch breakdown (PICOLM_THREAD_PROF) ===\n");
    fprintf(stderr, "  %ld dispatches\n", mm_calls);
    fprintf(stderr, "  pool wall: useful work            %8.1f ms  %5.1f%%\n", mm_work_s/24.0*1e3, 100*(mm_work_s/24.0)/pool_wall);
    fprintf(stderr, "  pool wall: straggler skew          %8.1f ms  %5.1f%%\n", mm_skew_s*1e3, 100*mm_skew_s/pool_wall);
    fprintf(stderr, "  pool wall: barrier/handshake       %8.1f ms  %5.1f%%\n", mm_serial_s*1e3, 100*mm_serial_s/pool_wall);
    fprintf(stderr, "  --- main thread ---\n");
    fprintf(stderr, "  before dispatch (quantize/setup)  %8.1f ms\n", mm_pre_s*1e3);
    fprintf(stderr, "  whole matmul() call              %8.1f ms\n", mm_total_s*1e3);
    fprintf(stderr, "  => main-thread serial time        %8.1f ms  %5.1f%% of matmul()\n",
            (mm_total_s - pool_wall)*1e3, 100*(mm_total_s - pool_wall)/mm_total_s);
}

void tensor_thread_profile_set(int on) {
    thprof_on = on;
    if (on) { atexit(tensor_thread_profile_print); atexit(mm_thprof_print); }
}

/* Discard everything collected so far (used to drop a warm-up pass). */
void tensor_thread_profile_reset(void) {
    for (int i = 0; i < thprof_n; i++) {
        thprof[i].wall_s = thprof[i].cpu_s = 0;
        thprof[i].wall_max_s = thprof[i].cpu_max_s = 0;
        thprof[i].calls = thprof[i].threads_used = thprof[i].items = 0;
    }
}

void tensor_thread_profile_print(void) {
    if (thprof_n == 0) return;
    for (int i = 0; i < thprof_n; i++)
        if (!thprof[i].name) thprof[i].name = fn_name_hint(thprof[i].fn);
    /* Print the heaviest regions first: the profile exists to answer "where did the
     * prefill time go and was every thread busy doing it". */
    int order[THPROF_MAX];
    int n = 0;
    double tw = 0, tc = 0;
    for (int i = 0; i < thprof_n; i++) {
        if (!thprof[i].calls) continue;
        tw += thprof[i].wall_s; tc += thprof[i].cpu_s;
        order[n++] = i;
    }
    for (int i = 1; i < n; i++) {
        int k = order[i], j = i - 1;
        while (j >= 0 && thprof[order[j]].wall_s < thprof[k].wall_s) { order[j + 1] = order[j]; j--; }
        order[j + 1] = k;
    }
    fprintf(stderr, "\n=== thread utilisation profile (PICOLM_THREAD_PROF) ===\n");
    fprintf(stderr, "  %-32s %6s %5s %9s %9s %7s %7s\n",
            "region", "calls", "thr", "wall ms", "cpu ms", "busy%", "wall%");
    for (int i = 0; i < n; i++) {
        thprof_t *p = &thprof[order[i]];
        double busy = p->wall_s > 0 ? 100.0 * p->cpu_s / (p->wall_s * (double)p->threads_used / (double)p->calls) : 0;
        fprintf(stderr, "  %-32s %6ld %5.1f %9.1f %9.1f %6.1f%% %6.1f%%\n",
                p->name ? p->name : "?", p->calls,
                (double)p->threads_used / (double)p->calls,
                p->wall_s * 1e3, p->cpu_s * 1e3, busy,
                tw > 0 ? 100.0 * p->wall_s / tw : 0);
    }
    fprintf(stderr, "  %-32s %6s %5s %9.1f %9.1f\n", "TOTAL", "", "", tw * 1e3, tc * 1e3);
    fprintf(stderr, "  busy%% = region CPU time / (wall * threads): 100%% means every thread\n"
                    "  worked the whole region. Lower means an uneven split or tasks too\n"
                    "  small to amortise the dispatch. wall%% is the share of the total.\n");
}

/* Per-dispatch-site wall-time profile (PICOLM_REGION_PROF=1) */
static void (*region_prof_fn[32])(int, void *);
static const char *region_prof_name[32];
static double region_prof_d[32];
static double region_prof_max[32];
static long   region_prof_cnt[32];
static int    region_prof_n = 0;
static int    region_prof_on = -1;

static void region_prof_print(void) {
    double total = 0;
    fprintf(stderr, "\n=== tensor_parallel_for region profile (wall time per fn) ===\n");
    for (int i = 0; i < region_prof_n; i++) {
        if (!region_prof_cnt[i]) continue;
        total += region_prof_d[i];
        fprintf(stderr, "  %-24s %8ld calls %10.1f ms  avg %8.3f ms  max %8.3f ms\n",
                region_prof_name[i] ? region_prof_name[i] : "?",
                region_prof_cnt[i], region_prof_d[i] * 1e3,
                region_prof_d[i] * 1e3 / region_prof_cnt[i],
                region_prof_max[i] * 1e3);
    }
    fprintf(stderr, "  TOTAL wall-in-regions: %.1f ms\n", total * 1e3);
}


static win_thread_t    pool_threads[MAX_THREADS];
static win_mutex_t     pool_mutex;
static win_cond_t      pool_cond;
static volatile int        pool_gen      = 0;
static volatile long long  pool_done     = 0;   /* monotonic, never reset */
static volatile int        pool_shutdown = 0;
static long long           pool_done_base = 0;   /* snapshot taken in pool_wake */
static volatile int    pool_nworkers = 0;
/* Nesting guard: set on pool workers (permanently) and on the main thread while it runs task 0 of a
 * generic dispatch. tensor_parallel_for* use ONE global task table, so a nested call (e.g. an attention
 * worker calling matmul_batch -> batched activation quantization) would corrupt the outer dispatch.
 * A nested call now just runs serially on the calling thread. */
static PICOLM_TLS int tl_in_parallel = 0;

/* ---- Spin-then-sleep synchronization (replaces broadcast-per-completion) ----
 *
 * The original pool slept every worker in pthread_cond_wait between dispatches
 * and made every finishing worker broadcast the shared condvar: ~23 futex wakeups
 * to start a dispatch plus ~23*23 spurious ones to finish it, all serialized on
 * one mutex. A 48-layer decode token has ~400 dispatches, which measured at
 * ~92,000 voluntary context switches per token (ik_llama.cpp: ~86) and CPU use
 * oscillating between 900% and 2400% on 24 threads.
 *
 * Now: dispatch = one atomic increment of pool_gen (workers poll it), completion =
 * one atomic increment of pool_done (main polls it). A thread that finds nothing to
 * do for pool_spin_ns falls back to the condvar so idle processes use no CPU; the
 * wake side only touches the mutex when someone is actually asleep (Dekker-style
 * seq_cst handshake via pool_nsleep / pool_main_wait, so no wakeup is ever lost).
 *
 * Env PICOLM_POOL_SPIN_US=N sets the worker spin budget in microseconds (default
 * 10000; the main thread waits up to 4x that for stragglers; 0 = never spin, sleep
 * immediately). Spinning is disabled automatically when the pool has more threads
 * than online CPUs, than the taskset/cpuset allows, or than a cgroup CPU quota
 * grants, unless the env var is set explicitly. PICOLM_PIN=1 pins pool workers. Build with
 * -DPICOLM_NO_SPIN_POOL for the previous behaviour (also used on non-GNU compilers). */
#if (defined(__GNUC__) && (__GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 7))) || defined(_MSC_VER)
#if !defined(PICOLM_DOS) && !defined(PICOLM_NO_SPIN_POOL)
#define PICOLM_SPIN_POOL 1
#endif
#endif
#ifdef PICOLM_SPIN_POOL
static win_cond_t      pool_done_cond;      /* main thread sleeps here waiting for workers */
static int             pool_nsleep = 0;     /* workers blocked in pool_cond (written under pool_mutex) */
static int             pool_main_wait = 0;  /* main thread blocked in pool_done_cond */
static long long       pool_spin_ns = 10000000;   /* 10 ms: see PICOLM_POOL_SPIN_US */
#define POOL_LD(p)  PICOLM_ATOMIC_LOAD(p)
#if defined(__x86_64__) || defined(__i386__)
#define POOL_RELAX() __builtin_ia32_pause()
#elif defined(_M_X64) || defined(_M_IX86)
#define POOL_RELAX() _mm_pause()
#elif defined(__aarch64__) || (defined(__ARM_ARCH) && __ARM_ARCH >= 7)
#define POOL_RELAX() __asm__ __volatile__("yield" ::: "memory")
#else
#define POOL_RELAX() do { } while (0)
#endif
static long long pool_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (t.QuadPart / f.QuadPart) * 1000000000LL + (t.QuadPart % f.QuadPart) * 1000000000LL / f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}

/* ---- Pool dispatch timing (PICOLM_POOL_GAPS=1) --------------------------------
 * Splits wall time as seen by the dispatching (main) thread into:
 *   gap   : pool_wait() return -> next pool_wake(): serial main-thread work
 *           between dispatches (norms, routing, setup, anything not in the pool).
 *           Every worker is idle for all of it.
 *   main  : pool_wake() -> pool_wait() entry: the main thread's own slot of work.
 *   wait  : pool_wait() entry -> all workers done: main idle, waiting for the
 *           slowest worker (barrier skew / stragglers).
 * plus the latency from pool_wake() to worker 1 observing it (sampled on one
 * worker only, to keep the probe cheap). Off by default; when off the cost is one
 * predictable branch per dispatch. Only the dispatching thread touches the
 * gap/main/wait counters. */
static int       pg_on = -1;
static long long pg_t_wake, pg_t_wait0, pg_t_prev_end;
static double    pg_gap_ns, pg_main_ns, pg_wait_ns;
static long      pg_n;
static volatile long long pg_t_wake_pub;
static long long pg_wake_ns_sum; static long pg_wake_n;
static inline int pg_enabled(void) {
    if (pg_on < 0) { const char *e = getenv("PICOLM_POOL_GAPS"); pg_on = (e && *e && *e != '0'); }
    return pg_on;
}
#if defined(__linux__)
#include <sched.h>
/* CPUs this process may actually use: online CPUs narrowed by taskset/cpuset, and by a cgroup
 * CPU quota (docker --cpus, k8s limits). Spinning more threads than that burns the quota. */
static double pool_usable_cpus(void) {
    double n = (double)sysconf(_SC_NPROCESSORS_ONLN);
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) { int a = CPU_COUNT(&set); if (a > 0 && a < n) n = a; }
    FILE *f = fopen("/sys/fs/cgroup/cpu.max", "r");          /* cgroup v2: "<quota|max> <period>" */
    if (f) {
        char q[32] = ""; long per = 0;
        if (fscanf(f, "%31s %ld", q, &per) == 2 && strcmp(q, "max") != 0 && per > 0) { double c = atof(q) / per; if (c > 0 && c < n) n = c; }
        fclose(f);
    } else if ((f = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r"))) {   /* cgroup v1 */
        long q = -1, per = 0; FILE *g = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
        if (g) { if (fscanf(g, "%ld", &per) != 1) per = 0; fclose(g); }
        if (fscanf(f, "%ld", &q) == 1 && q > 0 && per > 0) { double c = (double)q / per; if (c < n) n = c; }
        fclose(f);
    }
    return n;
}

/* Optional pinning (PICOLM_PIN=1): worker i -> i-th CPU of the allowed set, one logical CPU per
 * physical core first (lowest sibling id), hyperthread siblings last. Keeps -j N threads off each
 * other's cores on SMT machines and stops the scheduler migrating them mid-GEMM.
 * The calling (main) thread is worker 0: it is confined to that slot's physical core (CPU + SMT
 * siblings), created AFTER the workers so they never inherit its mask. */
static cpu_set_t pool_orig_set;
static int pool_orig_have;
static int pool_pin_cpus[1024], pool_pin_n;
static int pool_pin_node[1024];   /* NUMA node of each slot in pool_pin_cpus */

/* Read the NUMA node of a CPU, -1 if unknown. */
static int pool_cpu_node(int cpu) {
    char path[96], buf[32] = "";
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/node%d", cpu, 0);
    /* nodes are enumerated by probing node0..nodeN; the first that exists wins */
    for (int n = 0; n < 64; n++) {
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/node%d", cpu, n);
        FILE *f = fopen(path, "r");
        if (f) { fclose(f); return n; }
    }
    (void)buf;
    return -1;
}

/* CPU order for the pool: one logical CPU per physical core first, SMT siblings
 * last, and every NUMA node's cores kept together.
 *
 * The node grouping matters on multi-socket hosts. The old order was simply
 * "ascending CPU id", which on a 2-socket box interleaves: CPUs 0..11 are node 0
 * and 12..23 are node 1, so a 24-thread GEMM touched both sockets' memory and
 * streamed every weight row over the inter-socket link (measured on Xeon Silver
 * 4214: Spark-1.7B prefill 69 tok/s at 8 threads, 83 at 24, versus 74 -> ~180
 * tok/s once workers are kept on one node). Filling node by node keeps a pool
 * that fits on one socket on one socket; a pool larger than a socket spills in
 * whole nodes rather than splitting every GEMM across the link.
 * PICOLM_PIN_ORDER=flat restores the old ascending order for A/B numbers. */
static void pool_pin_setup(int nt) {
    const char *e = getenv("PICOLM_PIN");
    pool_pin_n = 0;
    if (!e || !*e || e[0] == '0') return;
    if (!pool_orig_have) { if (sched_getaffinity(0, sizeof pool_orig_set, &pool_orig_set) != 0) return; pool_orig_have = 1; }
    static int prim[1024], sec[1024], node_of[1024];
    int np = 0, ns = 0;
    for (int cpu = 0; cpu < 1024 && cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, &pool_orig_set)) continue;
        char path[96]; snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        int first = cpu; FILE *f = fopen(path, "r");
        if (f) { if (fscanf(f, "%d", &first) != 1) first = cpu; fclose(f); }
        if (first == cpu) { node_of[np] = pool_cpu_node(cpu); prim[np++] = cpu; }
        else              { sec[ns] = cpu; sec[ns + 512] = pool_cpu_node(cpu); ns++; }
    }
    if (nt > np + ns) { fprintf(stderr, "pool: PICOLM_PIN ignored (%d threads > %d allowed CPUs)\n", nt, np + ns); return; }
    const char *ord = getenv("PICOLM_PIN_ORDER");
    const int flat = (ord && ord[0] == 'f');
    if (!flat) {
        /* stable sort primary cores by node (already ascending within a node) */
        for (int i = 1; i < np; i++) {
            int c = prim[i], nd = node_of[i], j = i - 1;
            while (j >= 0 && node_of[j] > nd) { prim[j + 1] = prim[j]; node_of[j + 1] = node_of[j]; j--; }
            prim[j + 1] = c; node_of[j + 1] = nd;
        }
    }
    for (int i = 0; i < np; i++) { pool_pin_cpus[pool_pin_n] = prim[i]; pool_pin_node[pool_pin_n++] = node_of[i]; }
    for (int i = 0; i < ns; i++) {
        pool_pin_cpus[pool_pin_n] = sec[i];
        pool_pin_node[pool_pin_n++] = flat ? 0 : sec[i + 512];
    }
    if (getenv("PICOLM_PIN_VERBOSE")) {
        fprintf(stderr, "pool: pin order");
        for (int i = 0; i < pool_pin_n; i++) fprintf(stderr, " %d(n%d)", pool_pin_cpus[i], pool_pin_node[i]);
        fprintf(stderr, "\n");
    }
}
static int pool_pin_actual[1024];  /* sched_getcpu() result per worker, filled after pin */
static void pool_pin_self(int idx) {       /* workers (idx >= 1) */
    if (!pool_pin_n) return;
    cpu_set_t s;
    if (idx >= 1 && idx < pool_pin_n) { CPU_ZERO(&s); CPU_SET(pool_pin_cpus[idx], &s); }
    else s = pool_orig_set;
#ifdef HAVE_PTHREAD_SETAFFINITY_NP
    int r = pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    if (r != 0) fprintf(stderr, "pool: PICOLM_PIN: thread %d setaffinity failed (errno %d)\n", idx, r);
#else
    /* pthread_setaffinity_np not available (e.g. Bionic/Termux); pin via sched_setaffinity */
    if (sched_setaffinity(0, sizeof s, &s) != 0)
        fprintf(stderr, "pool: PICOLM_PIN: thread %d sched_setaffinity failed (errno %d)\n", idx, errno);
#endif
    pool_pin_actual[idx] = sched_getcpu();
}
/* Parse a sysfs CPU list such as "0,24" or "0-1,24-25" into a mask. */
static void pool_parse_cpulist(const char *str, cpu_set_t *out) {
    CPU_ZERO(out);
    const char *p = str;
    while (*p) {
        char *end; long a = strtol(p, &end, 10);
        if (end == p) break;
        long b = a;
        if (*end == '-') { p = end + 1; b = strtol(p, &end, 10); }
        for (long c = a; c <= b && c < CPU_SETSIZE; c++) CPU_SET((int)c, out);
        p = end; while (*p == ',' || *p == ' ' || *p == '\n') p++;
    }
}
static void pool_pin_main(int nt) {        /* after the workers exist */
    if (!pool_pin_n) return;
    /* Main thread = worker slot 0. Confine it to that slot's physical core (the CPU and its SMT
     * siblings). A wider mask lets it settle on an SMT sibling of a pinned worker's core, where
     * both run at roughly half speed and the static row split makes everyone wait for them. */
    cpu_set_t m; CPU_ZERO(&m);
    char path[96], buf[256] = "";
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", pool_pin_cpus[0]);
    FILE *f = fopen(path, "r");
    if (f) { if (!fgets(buf, sizeof buf, f)) buf[0] = 0; fclose(f); }
    if (buf[0]) pool_parse_cpulist(buf, &m);
    CPU_AND(&m, &m, &pool_orig_set);
    for (int i = 1; i < nt && i < pool_pin_n; i++) CPU_CLR(pool_pin_cpus[i], &m);   /* never a worker's CPU */
    if (CPU_COUNT(&m) == 0) { CPU_ZERO(&m); CPU_SET(pool_pin_cpus[0], &m); }
    #ifdef HAVE_PTHREAD_SETAFFINITY_NP
    int r = pthread_setaffinity_np(pthread_self(), sizeof m, &m);
    if (r != 0) fprintf(stderr, "pool: PICOLM_PIN: main thread setaffinity failed (errno %d)\n", r);
#else
    if (sched_setaffinity(0, sizeof m, &m) != 0)
        fprintf(stderr, "pool: PICOLM_PIN: main thread sched_setaffinity failed (errno %d)\n", errno);
#endif
    /* Single summary line for all threads (main + workers), only when PICOLM_DISPATCH is set. */
    if (getenv("PICOLM_DISPATCH")) {
        fprintf(stderr, "pool: pin %d threads: main=%d workers=", nt, sched_getcpu());
        for (int i = 1; i < nt && i < pool_pin_n; i++) fprintf(stderr, "%s%d", i == 1 ? "" : " ", pool_pin_actual[i]);
        fprintf(stderr, "\n");
    }
}
#else
static void pool_pin_setup(int nt) { (void)nt; }
static void pool_pin_self(int idx) { (void)idx; }
static void pool_pin_main(int nt) { (void)nt; }
static double pool_usable_cpus(void) { return 1e9; }
#endif

static void pool_spin_setup(int nt) {
    const char *e = getenv("PICOLM_POOL_SPIN_US");
    if (e && *e) { long v = atol(e); pool_spin_ns = v > 0 ? (long long)v * 1000LL : 0; return; }
#ifndef _WIN32
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0 && nt > ncpu) pool_spin_ns = 0;   /* oversubscribed: spinners would starve workers */
    if (nt > pool_usable_cpus() + 0.01) pool_spin_ns = 0;   /* taskset / cgroup quota smaller than the pool */
#else
    (void)nt;
#endif
}
#endif /* PICOLM_SPIN_POOL */

/* Pool gap profiling API -- always declared, used by model_glm5.c unconditionally.
 * When PICOLM_SPIN_POOL is not defined (old compilers, DOS, MSVC without spin pool),
 * these are no-ops so the linker is satisfied. */
#ifdef PICOLM_SPIN_POOL
int tensor_pool_gaps_enabled(void) { return pg_enabled(); }
void tensor_pool_gap_reset(void) {
    pg_gap_ns = pg_main_ns = pg_wait_ns = 0.0; pg_n = 0; pg_t_prev_end = 0;
    pg_wake_ns_sum = 0; pg_wake_n = 0;
}
int tensor_pool_gap_take(double *gap_ms, double *main_ms, double *wait_ms,
                         double *wake_us_avg, long *n) {
    if (!pg_enabled() || pg_n == 0) return 0;
    *gap_ms = pg_gap_ns / 1e6; *main_ms = pg_main_ns / 1e6; *wait_ms = pg_wait_ns / 1e6;
    *wake_us_avg = pg_wake_n ? (double)pg_wake_ns_sum / pg_wake_n / 1e3 : 0.0;
    *n = pg_n;
    return 1;
}
#else
int tensor_pool_gaps_enabled(void) { return 0; }
void tensor_pool_gap_reset(void) { }
int tensor_pool_gap_take(double *gap_ms, double *main_ms, double *wait_ms,
                         double *wake_us_avg, long *n) {
    (void)gap_ms; (void)main_ms; (void)wait_ms; (void)wake_us_avg; (void)n;
    return 0;
}
#endif

static matmul_task_t   pool_tasks[MAX_THREADS];

/* Generic task type: lets the same worker threads run an arbitrary
 * per-index function (e.g. per-attention-head work), not just matmul rows.
 * pool_mode selects which task array/dispatcher a woken worker should use. */
typedef struct {
    void (*fn)(int idx, void *ctx);
    void *ctx;
    int   start, end;
    int   stride;  /* 1 = contiguous chunk [start,end); >1 = strided start,start+stride,... < end */
} generic_task_t;

static generic_task_t  generic_tasks[MAX_THREADS];
static volatile int    pool_mode = 0; /* 0 = matmul_task_t, 1 = generic_task_t */
static int pool_total_threads(int requested);
static PICOLM_TLS int pool_my_tid = 0; /* TLS: current thread's pool index (0 for main) */

/* Return current thread's pool index (0 for main thread, 1..n-1 for workers) */
int tensor_get_thread_id(void) {
    return pool_my_tid;
}

static void generic_worker_f(generic_task_t *t) {
    if (t->stride > 1) {
        for (int i = t->start; i < t->end; i += t->stride) t->fn(i, t->ctx);
    } else {
        for (int i = t->start; i < t->end; i++) t->fn(i, t->ctx);
    }
}

/* Cross-platform mutex/cond helpers */
#ifdef _WIN32
static void win_mutex_init(win_mutex_t *m) { InitializeSRWLock(m); }
static void win_mutex_lock(win_mutex_t *m) { AcquireSRWLockExclusive(m); }
static void win_mutex_unlock(win_mutex_t *m) { ReleaseSRWLockExclusive(m); }
static void win_cond_init(win_cond_t *c) { InitializeConditionVariable(c); }
static void win_cond_wait(win_cond_t *c, win_mutex_t *m) { SleepConditionVariableSRW(c, m, INFINITE, 0); }
static void win_cond_broadcast(win_cond_t *c) { WakeAllConditionVariable(c); }
static void win_cond_destroy(win_cond_t *c) { (void)c; }
static void win_thread_create(win_thread_t *t, DWORD (WINAPI *fn)(void*), void *arg) { *t = CreateThread(NULL, 0, fn, arg, 0, NULL); }
static void win_thread_join(win_thread_t *t) { WaitForSingleObject(*t, INFINITE); CloseHandle(*t); }
#elif defined(PICOLM_DOS)
static void win_mutex_init(win_mutex_t *m) { (void)m; }
static void win_mutex_lock(win_mutex_t *m) { (void)m; }
static void win_mutex_unlock(win_mutex_t *m) { (void)m; }
static void win_cond_init(win_cond_t *c) { (void)c; }
static void win_cond_wait(win_cond_t *c, win_mutex_t *m) { (void)c; (void)m; }
static void win_cond_broadcast(win_cond_t *c) { (void)c; }
static void win_cond_destroy(win_cond_t *c) { (void)c; }
static void win_thread_create(win_thread_t *t, void (*fn)(void*), void *arg) { (void)t; (void)fn; (void)arg; }
static void win_thread_join(win_thread_t *t) { (void)t; }
#else
static void win_mutex_init(win_mutex_t *m) { pthread_mutex_init(m, NULL); }
static void win_mutex_lock(win_mutex_t *m) { pthread_mutex_lock(m); }
static void win_mutex_unlock(win_mutex_t *m) { pthread_mutex_unlock(m); }
static void win_cond_init(win_cond_t *c) { pthread_cond_init(c, NULL); }
static void win_cond_wait(win_cond_t *c, win_mutex_t *m) { pthread_cond_wait(c, m); }
static void win_cond_broadcast(win_cond_t *c) { pthread_cond_broadcast(c); }
static void win_cond_destroy(win_cond_t *c) { pthread_cond_destroy(c); }
static void win_thread_create(win_thread_t *t, void *(*fn)(void*), void *arg) { pthread_create(t, NULL, fn, arg); }
static void win_thread_join(win_thread_t *t) { pthread_join(*t, NULL); }
#endif

/* Core worker logic (same as before: handles Q8_0/Q4_K/Q4_0 fast paths) */
/* ---- Table-driven matmul_worker_f (replaces the old if-else chain) ---- */

#include "type_dispatch.h"

static void matmul_worker_f(matmul_task_t *t) {
    const type_info_t *ti = typeinfo(t->qtype);
    int nb = t->n_batch;
    int out_stride = nb > 0 ? t->d : t->end - t->start;

    /* F32/F16: no quantization, use generic vec_dot */
    if (!ti || ti->act_fmt == ACT_FMT_F32) {
        if (nb > 0) {
            for (int i = t->start; i < t->end; i++) {
                const char *wrow = t->W + (size_t)i * t->row_bytes;
                for (int b = 0; b < nb; b++)
                    t->out[b * out_stride + i] = vec_dot(wrow, t->x + b * t->n, t->n, t->qtype);
            }
        } else {
            for (int i = t->start; i < t->end; i++) {
                t->out[i] = vec_dot(t->W + (size_t)i * t->row_bytes, t->x, t->n, t->qtype);
            }
        }
        return;
    }

    /* Determine activation row stride based on format */
    size_t qstride;
    switch (ti->act_fmt) {
    case ACT_FMT_Q8_0: qstride = (t->n / 32) * sizeof(block_q8_0); break;
    case ACT_FMT_Q8_K: qstride = (t->n / 256) * sizeof(block_q8_K); break;
    case ACT_FMT_Q8_2: qstride = (t->n / 32) * sizeof(block_q8_2); break;
    default: qstride = 0; break;
    }
    const char *qx_base = (const char *)t->x;
    int nblk = t->n / 32; /* for Q8_0 delta indexing */

    if (nb > 0) {
        /* ---- Batched mode ---- */
        if (ti->rows_per_block > 1) {
            /* Interleaved (R4/R8): process rows in groups */
            int rpb = ti->rows_per_block;
            int start_g = (t->start / rpb) * rpb;
            int end_g = (t->end + rpb - 1) / rpb * rpb;
            size_t block_stride = t->row_bytes * rpb;

            for (int g = start_g; g < end_g; g += rpb) {
                const char *wblock = t->W + (g / rpb) * block_stride;
                for (int b = 0; b < nb; b++) {
                    const char *xb = qx_base + (size_t)b * qstride;
                    float results[TYPE_INFO_MAX_RPB];
                    ti->fn_gemv(wblock, xb, t->n, results, rpb);
                    for (int r = 0; r < rpb && g + r < t->end; r++)
                        t->out[b * out_stride + g + r] = results[r];
                }
            }
        } else {
            /* Plain: one row at a time */
            /* Special case: Q8_0 uses FP32 deltas appended after blocks */
            if (t->qtype == GGUF_TYPE_Q8_0 && t->x_d) {
                for (int i = t->start; i < t->end; i++) {
                    const char *wrow = t->W + (size_t)i * t->row_bytes;
                    for (int b = 0; b < nb; b++) {
                        const char *xb = qx_base + (size_t)b * qstride;
                        const float *xqd = t->x_d + (size_t)b * nblk;
                        t->out[b * out_stride + i] = vec_dot_q8_0_q8_0_deltas(xb, xqd, wrow, t->n);
                    }
                }
            }
            /* Special case: Q4_0 uses shadow Q8_0 conversion for batch reuse */
            else if (t->qtype == GGUF_TYPE_Q4_0 && t->x_d) {
                size_t q8_rb = (t->n / 32) * sizeof(block_q8_0);
                uint8_t shadow_stack[32768];
                void *shadow = (q8_rb <= sizeof(shadow_stack)) ? (void *)shadow_stack : malloc(q8_rb);
                for (int i = t->start; i < t->end; i++) {
                    const char *wrow = t->W + (size_t)i * t->row_bytes;
                    q4_0_row_to_q8_0_shadow(wrow, shadow, t->n);
                    for (int b = 0; b < nb; b++) {
                        const char *xb = qx_base + (size_t)b * q8_rb;
                        const float *xqd = t->x_d + (size_t)b * nblk;
                        t->out[b * out_stride + i] = vec_dot_q8_0_q8_0_deltas(xb, xqd, shadow, t->n);
                    }
                }
                if (shadow != shadow_stack) free(shadow);
            }
            /* Special case: IQ4_NL uses shadow Q8_0 conversion */
            else if (t->qtype == GGUF_TYPE_IQ4_NL && t->x_d) {
                size_t q8_rb = (t->n / 32) * sizeof(block_q8_0);
                PICOLM_ALIGNED(64) uint8_t shadow_stack[32768];
                void *shadow = (q8_rb <= sizeof(shadow_stack)) ? (void *)shadow_stack : malloc(q8_rb);
                for (int i = t->start; i < t->end; i++) {
                    const char *wrow = t->W + (size_t)i * t->row_bytes;
                    iq4_nl_row_to_q8_0_shadow(wrow, shadow, t->n);
                    for (int b = 0; b < nb; b++) {
                        const char *xb = qx_base + (size_t)b * q8_rb;
                        const float *xqd = t->x_d + (size_t)b * nblk;
                        t->out[b * out_stride + i] = vec_dot_q8_0_q8_0_deltas(xb, xqd, shadow, t->n);
                    }
                }
                if (shadow != shadow_stack) free(shadow);
            }
            /* Generic table-driven path */
            else if (ti->fn_gemv) {
                if (ti->rows_per_block > 1) {
                    /* Row-interleaved types (R4/R8): process in groups.
                     * Weights are stored as groups of rpb rows sharing a block.
                     * fn_gemv takes the group base pointer and processes all rpb rows. */
                    int rpb = ti->rows_per_block;
                    int d = t->end - t->start;
                    int dg = (d / rpb) * rpb;
                    const char *xb0 = qx_base; /* nb==0: single activation at base */
                    for (int i = 0; i < dg; i += rpb) {
                        const char *wgroup = t->W + (size_t)(t->start + i) * t->row_bytes;
                        float result[8]; /* max rows_per_block */
                        if (nb > 0) {
                            for (int b = 0; b < nb; b++) {
                                const char *xb = qx_base + (size_t)b * qstride;
                                ti->fn_gemv(wgroup, xb, t->n, result, rpb);
                                for (int r = 0; r < rpb; r++)
                                    t->out[b * out_stride + t->start + i + r] = result[r];
                            }
                        } else {
                            ti->fn_gemv(wgroup, xb0, t->n, result, rpb);
                            for (int r = 0; r < rpb; r++)
                                t->out[t->start + i + r] = result[r];
                        }
                    }
                    /* Tail rows: dequantize activation back to float, then vec_dot_row */
                    for (int i = dg; i < d; i++) {
                        int row = t->start + i;
                        const void *group_base = t->W + (size_t)(row / rpb) * rpb * t->row_bytes;
                        if (nb > 0) {
                            for (int b = 0; b < nb; b++) {
                                float xbuf[256];
                                dequantize_row_q8_0(qx_base + (size_t)b * qstride, xbuf, t->n);
                                t->out[b * out_stride + row] =
                                    vec_dot_row(group_base, xbuf, t->n, t->qtype, row % rpb);
                            }
                        } else {
                            t->out[row] = vec_dot_row(group_base, t->x, t->n, t->qtype, row % rpb);
                        }
                    }
                } else {
                    for (int i = t->start; i < t->end; i++) {
                        const char *wrow = t->W + (size_t)i * t->row_bytes;
                        for (int b = 0; b < nb; b++) {
                            const char *xb = qx_base + (size_t)b * qstride;
                            float result;
                            ti->fn_gemv(wrow, xb, t->n, &result, 1);
                            t->out[b * out_stride + i] = result;
                        }
                    }
                }
            }
            /* No fn_gemv for a quantized type. matmul_batch only reaches the
             * batched worker path after quant_activations(), so t->x here is a
             * QUANTIZED buffer (Q8_0 / Q8_K blocks), not float*. Calling the
             * F32 vec_dot on it reinterprets block_q8_0 as float* -- that
             * produced NaN for Q5_0, and made the scalar build disagree with
             * the SIMD one (which routes Q5_0 through picolm_sgemm_d).
             *
             * Refuse rather than compute nonsense: a type that wants quantized
             * activations must provide fn_gemv (a kernel taking that format) or
             * a qgemm/GEMM path. */
            else {
                fprintf(stderr,
                        "FATAL: matmul_worker_f: qtype %d has no fn_gemv, so its "
                        "quantized activation buffer cannot be consumed.\n"
                        "       Add a fn_gemv entry in type_dispatch.c that takes the "
                        "%s activation format.\n",
                        (int)t->qtype,
                        ti->act_fmt == ACT_FMT_Q8_0 ? "Q8_0" :
                        ti->act_fmt == ACT_FMT_Q8_K ? "Q8_K" : "quantized");
                abort();
            }
        }
        return;
    }

    /* ---- Non-batched (decode) mode ---- */
    if (ti->rows_per_block > 1) {
        /* Interleaved (R4/R8): process rows in groups */
        int rpb = ti->rows_per_block;
        int start_g = (t->start / rpb) * rpb;
        int end_g = (t->end + rpb - 1) / rpb * rpb;
        size_t block_stride = t->row_bytes * rpb;

        for (int g = start_g; g < end_g; g += rpb) {
            const char *wblock = t->W + (g / rpb) * block_stride;
            float results[TYPE_INFO_MAX_RPB];
            ti->fn_gemv(wblock, t->x, t->n, results, rpb);
            for (int r = 0; r < rpb && g + r < t->end; r++)
                t->out[g + r] = results[r];
        }
    } else {
        /* Plain: one row at a time */
        if (ti->fn_gemv) {
            for (int i = t->start; i < t->end; i++) {
                float result;
                ti->fn_gemv(t->W + (size_t)i * t->row_bytes, t->x, t->n, &result, 1);
                t->out[i] = result;
            }
        } else {
            for (int i = t->start; i < t->end; i++) {
                t->out[i] = vec_dot(t->W + (size_t)i * t->row_bytes, t->x, t->n, t->qtype);
            }
        }
    }
}


#ifdef PICOLM_SPIN_POOL
#ifdef _WIN32
static DWORD WINAPI pool_worker(void *arg) {
#else
static void *pool_worker(void *arg) {
#endif
    int tid = (int)(size_t)arg;
    pool_my_tid = tid;
    pool_pin_self(tid);
    tl_in_parallel = 1;
    int last_gen = 0;
    for (;;) {
        int g = POOL_LD(&pool_gen);
        if (g == last_gen && !POOL_LD(&pool_shutdown)) {
            /* 1. spin for up to pool_spin_ns */
            long long t0 = pool_spin_ns > 0 ? pool_now_ns() : 0;
            unsigned it = 0;
            int sleep_now = (pool_spin_ns <= 0);
            while (!sleep_now) {
                POOL_RELAX();
                g = POOL_LD(&pool_gen);
                if (g != last_gen || POOL_LD(&pool_shutdown)) break;
                if ((++it & 127) == 0 && pool_now_ns() - t0 >= pool_spin_ns) sleep_now = 1;
            }
            /* 2. nothing arrived: block on the condvar */
            if (sleep_now) {
                win_mutex_lock(&pool_mutex);
                /* Recheck gen AFTER locking the mutex but BEFORE incrementing
                 * pool_nsleep, so a wake that lands between the spin loop and the
                 * lock is not lost: pool_wake() only broadcasts when it observes
                 * pool_nsleep > 0. */
                if (POOL_LD(&pool_gen) != last_gen || POOL_LD(&pool_shutdown)) {
                    win_mutex_unlock(&pool_mutex);
                } else {
                    PICOLM_ATOMIC_ADD_FETCH(&pool_nsleep, 1);
                    while (POOL_LD(&pool_gen) == last_gen && !POOL_LD(&pool_shutdown))
                        win_cond_wait(&pool_cond, &pool_mutex);
                    PICOLM_ATOMIC_SUB_FETCH(&pool_nsleep, 1);
                    win_mutex_unlock(&pool_mutex);
                }
                /* CRITICAL: re-read the generation AFTER the condvar wait and
                 * unlock. The `g` from the spin loop / the pre-lock recheck is
                 * the OLD generation -- it must not be latched into last_gen
                 * below. Doing so leaves last_gen stale, so the next iteration
                 * sees the (already consumed) generation as "new", runs a task
                 * nobody published (stale generic_tasks[tid]/pool_tasks[tid]
                 * pointing at a dead caller frame -> segfault) and bumps
                 * pool_done an extra time (pool_wait returns early -> garbage
                 * output). This was the a9a7c4a regression. */
                g = POOL_LD(&pool_gen);
            }
        }
        if (POOL_LD(&pool_shutdown)) break;
        last_gen = g;
        if (pg_on > 0 && tid == 1) {
            long long d = pool_now_ns() - pg_t_wake_pub;
            if (d >= 0 && d < 1000000000LL) { pg_wake_ns_sum += d; pg_wake_n++; }
        }
        /* CPU-time accounting for PICOLM_THREAD_PROF (matmul dispatches are not
         * region-profiled; they go through pool_tasks and are timed by the caller). */
        const int tprof = (thprof_on == 1 && tid < MAX_THREADS);
        if (tprof) thprof_task_begin(tid);
        if (pool_mode) {
            tl_in_parallel = 1;
            generic_worker_f(&generic_tasks[tid]);
            tl_in_parallel = 0;
        } else {
            matmul_worker_dyn(&pool_tasks[tid]);
        }
        if (tprof) { thprof_task_end(tid); thprof_tl_s[tid] = thprof_tl_s[tid]; }
        PICOLM_ATOMIC_ADD_FETCH64(&pool_done, 1);
        /* Always broadcast pool_done_cond to prevent lost-wakeup:
         * if the last worker finishes before main sets pool_main_wait=1,
         * an unconditional broadcast ensures the main thread wakes. */
        if (PICOLM_ATOMIC_LOAD_SEQCST(&pool_main_wait)) {
            win_mutex_lock(&pool_mutex);
            win_cond_broadcast(&pool_done_cond);
            win_mutex_unlock(&pool_mutex);
        }
        /* Also broadcast the worker condvar, so a sleeping worker can be
         * woken by a peer's completion (helps with spurious wakeups on Windows). */
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}
#else /* !PICOLM_SPIN_POOL: original mutex + broadcast implementation */
#ifdef _WIN32
static DWORD WINAPI pool_worker(void *arg) {
#else
static void *pool_worker(void *arg) {
#endif
    int tid = (int)(size_t)arg;
    pool_my_tid = tid;
    int last_gen = 0;
    win_mutex_lock(&pool_mutex);
    while (1) {
        while (pool_gen == last_gen && !pool_shutdown) {
            win_cond_wait(&pool_cond, &pool_mutex);
        }
        if (pool_shutdown) break;
        last_gen = pool_gen;
        win_mutex_unlock(&pool_mutex);
        /* CPU-time accounting for PICOLM_THREAD_PROF (matmul dispatches are not
         * region-profiled; they go through pool_tasks and are timed by the caller). */
        const int tprof = (thprof_on == 1 && tid < MAX_THREADS);
        if (tprof) thprof_task_begin(tid);
        if (pool_mode) {
            tl_in_parallel = 1;
            generic_worker_f(&generic_tasks[tid]);
            tl_in_parallel = 0;
        } else {
            matmul_worker_dyn(&pool_tasks[tid]);
        }
        if (tprof) { thprof_task_end(tid); thprof_tl_s[tid] = thprof_tl_s[tid]; }
        win_mutex_lock(&pool_mutex);
        pool_done++;
        win_cond_broadcast(&pool_cond);
    }
    win_mutex_unlock(&pool_mutex);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

#endif /* PICOLM_SPIN_POOL */

static void pool_init(int nt) {
    if (pool_nworkers > 0) return;
    if (nt <= 1) return;
    win_mutex_init(&pool_mutex);
    win_cond_init(&pool_cond);
    pool_gen = 0;
    pool_done = 0;
    pool_done_base = 0;
    pool_shutdown = 0;
#ifdef PICOLM_SPIN_POOL
    win_cond_init(&pool_done_cond);
    pool_nsleep = 0;
    pool_main_wait = 0;
    pool_spin_setup(nt);
    pool_pin_setup(nt);
#endif
    pool_nworkers = nt - 1;
    for (int i = 1; i < nt; i++) {
        win_thread_create(&pool_threads[i], pool_worker, (void *)(size_t)i);
    }
#ifdef PICOLM_SPIN_POOL
    pool_pin_main(nt);
#endif
}

#ifdef PICOLM_SPIN_POOL
static void pool_wake(int nt) {
    (void)nt;
    /* Capture the current monotonic done count as base before publishing the new
     * generation. pool_done is never reset, so a straggler from an earlier
     * generation can no longer corrupt the next generation's count (the ABA race
     * of the old reset-in-pool_wait scheme). The previous generation is always
     * fully drained here because pool_wait() waits for exactly the nt-1 workers
     * this pool physically owns, so the snapshot is exact. */
    pool_done_base = PICOLM_ATOMIC_LOAD64_SEQCST(&pool_done);
    if (pg_enabled()) {
        long long t = pool_now_ns();
        if (pg_t_prev_end) pg_gap_ns += (double)(t - pg_t_prev_end);
        pg_t_wake = t; pg_t_wake_pub = t;
    }
    /* seq_cst: publishes the task arrays / pool_mode written by the caller, and orders
     * this increment before the pool_nsleep read below (see handshake note above). */
    PICOLM_ATOMIC_ADD_FETCH(&pool_gen, 1);
    if (PICOLM_ATOMIC_LOAD_SEQCST(&pool_nsleep) > 0) {
        win_mutex_lock(&pool_mutex);
        win_cond_broadcast(&pool_cond);
        win_mutex_unlock(&pool_mutex);
    }
}

static void pool_wait(int nt) {
    const long long want = pool_done_base + (nt - 1);
    if (pg_on > 0) { pg_t_wait0 = pool_now_ns(); pg_main_ns += (double)(pg_t_wait0 - pg_t_wake); }
    if (PICOLM_ATOMIC_LOAD64(&pool_done) < want) {
        const long long budget = pool_spin_ns * 4;   /* stragglers: dispatches take ~1ms at 24 threads */
        long long t0 = budget > 0 ? pool_now_ns() : 0;
        unsigned it = 0;
        int sleep_now = (budget <= 0);
        while (!sleep_now) {
            POOL_RELAX();
            if (PICOLM_ATOMIC_LOAD64(&pool_done) >= want) break;
            if ((++it & 127) == 0 && pool_now_ns() - t0 >= budget) sleep_now = 1;
        }
        if (sleep_now) {
            /* Set main_wait BEFORE entering condvar to prevent lost-wakeup:
             * if the last worker finishes between our initial pool_done check
             * and entering the condvar, it will see pool_main_wait==1 and broadcast. */
            PICOLM_ATOMIC_STORE(&pool_main_wait, 1);
            win_mutex_lock(&pool_mutex);
            while (PICOLM_ATOMIC_LOAD64(&pool_done) < want)
                win_cond_wait(&pool_done_cond, &pool_mutex);
            win_mutex_unlock(&pool_mutex);
            PICOLM_ATOMIC_STORE(&pool_main_wait, 0);
        }
    }
    /* pool_done is monotonic, never reset. Next pool_wake captures a fresh base. */
    if (pg_on > 0) {
        long long t = pool_now_ns();
        pg_wait_ns += (double)(t - pg_t_wait0); pg_t_prev_end = t; pg_n++;
    }
}
#else
static void pool_wake(int nt) {
    (void)nt;
    win_mutex_lock(&pool_mutex);
    pool_done_base = pool_done;
    pool_gen++;
    win_cond_broadcast(&pool_cond);
    win_mutex_unlock(&pool_mutex);
}

static void pool_wait(int nt) {
    const long long want = pool_done_base + (nt - 1);
    win_mutex_lock(&pool_mutex);
    while (pool_done < want) {
        win_cond_wait(&pool_cond, &pool_mutex);
    }
    /* pool_done is monotonic, never reset */
    win_mutex_unlock(&pool_mutex);
}
#endif /* PICOLM_SPIN_POOL */

/* ---- Public API ---- */

void tensor_threadpool_init(int n_req_threads) {
    if (n_req_threads > MAX_THREADS) n_req_threads = MAX_THREADS;
    if (n_req_threads > 1) pool_init(n_req_threads);
}

void tensor_threadpool_free(void) {
    if (pool_nworkers <= 0) return;
    win_mutex_lock(&pool_mutex);
#ifdef PICOLM_SPIN_POOL
    PICOLM_ATOMIC_STORE(&pool_shutdown, 1);
#else
    pool_shutdown = 1;
#endif
    win_cond_broadcast(&pool_cond);
    win_mutex_unlock(&pool_mutex);
    for (int i = 1; i <= pool_nworkers; i++) {
        win_thread_join(&pool_threads[i]);
    }
    pool_nworkers = 0;
    win_cond_destroy(&pool_cond);
#ifdef PICOLM_SPIN_POOL
    win_cond_destroy(&pool_done_cond);
#endif
#ifdef _WIN32
    /* SRWLOCK has no destroy */
#else
    pthread_mutex_destroy(&pool_mutex);
#endif
}

/* Shared safe dispatch helpers (see tensor_parallel_for's comment for the
 * full explanation of why partial-slot dispatch is unsafe): every call
 * that wakes the pool must refresh every slot in [0, n_threads), because
 * pool_wake() broadcasts to every worker thread that was ever spawned,
 * not just the ones a given call needs.
 *
 * pool_assign_rows() splits `d` output rows across `count` task slots
 * starting at `base`, writing only .start/.end -- callers fill the other
 * fields (out/x/W/qtype/...) for slots [base, base+active) afterwards.
 * pool_clear_unused() gives the remaining slots an empty range so they
 * safely no-op instead of running a stale task from a previous call. */
static int pool_assign_rows(int base, int count, int d) {
    if (count <= 0) return 0;
    int active = count > d ? d : count;
    if (active < 1) active = 1;
    int rows_per = d / active, extra = d % active, tstart = 0;
    for (int t = 0; t < active; t++) {
        int tend = tstart + rows_per + (t < extra ? 1 : 0);
        pool_tasks[base + t].start = tstart;
        pool_tasks[base + t].end = tend;
        tstart = tend;
    }
    return active;
}

static void pool_clear_unused(int from, int to) {
    for (int t = from; t < to; t++) {
        pool_tasks[t].start = 0;
        pool_tasks[t].end = 0;
    }
}

/* Returns the pool's actual physical thread count (workers + main thread),
 * creating the pool on first use sized to `requested`.
 *
 * This is deliberately NOT the same as the mutable `n_threads` global.
 * Once created the pool's physical size is fixed forever. pool_wake()
 * broadcasts to every physical worker, so the count passed to
 * pool_wake()/pool_wait() must equal the pool's true physical size. */
static int pool_total_threads(int requested) {
    pool_init(requested);
    return (pool_nworkers > 0) ? (pool_nworkers + 1) : 1;
}

/* Short quant name for the thread-profile labels (no model_gguf.c dependency). */
static const char *qtype_short_name(gguf_type_t t) {
    switch (t) {
    case GGUF_TYPE_Q8_0: return "Q8_0";   case GGUF_TYPE_Q4_0: return "Q4_0";
    case GGUF_TYPE_Q5_0: return "Q5_0";   case GGUF_TYPE_IQ4_NL: return "IQ4_NL";
    case GGUF_TYPE_Q4_K: return "Q4_K";   case GGUF_TYPE_Q5_K: return "Q5_K";
    case GGUF_TYPE_Q6_K: return "Q6_K";   case GGUF_TYPE_Q2_K: return "Q2_K";
    case GGUF_TYPE_Q3_K: return "Q3_K";   case PICOLM_ACT_Q8_K: return "Q8_K";
    case GGUF_TYPE_IQ2_K: return "IQ2_K"; case GGUF_TYPE_IQ3_K: return "IQ3_K";
    case GGUF_TYPE_IQ4_K: return "IQ4_K"; case GGUF_TYPE_IQ4_XS: return "IQ4_XS";
    case GGUF_TYPE_IQ6_K: return "IQ6_K"; case GGUF_TYPE_Q1_0: return "Q1_0";
    case GGUF_TYPE_Q2_0: return "Q2_0";   case GGUF_TYPE_F16: return "F16";
    case GGUF_TYPE_F32: return "F32";     case GGUF_TYPE_BF16: return "BF16";
    default: return "quant";
    }
}

/* ---- Table-driven matmul (replaces ~1700 lines of if-else chains) ---- */

/* Arm dynamic chunk claiming for a dispatch.
 *
 * `start_cursor` should be `active` when the static block already gives each
 * thread its own share (pool_assign_rows did that), so the first steal lands
 * past the last static block. Returns 1 when claiming is on.
 *
 * Chunk size: 32 rows. Each row here is `n` values wide (4 KB for n=4096), so
 * 32 rows is a 128 KB contiguous run -- short enough to balance a straggler,
 * long enough that the HW prefetcher still sees a stream (the contiguous-vs-
 * interleaved measurement showed runs matter).
 * PICOLM_MATMUL_CHUNK=0 disables claiming entirely. */
static PICOLM_TLS int tl_dyn_cursor;
static int matmul_chunk_rows(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PICOLM_MATMUL_CHUNK");
        v = e ? atoi(e) : 32;
    }
    return v;
}
static int matmul_arm_dynamic(int active, int nt, int d, int *cursor) {
    const int c = matmul_chunk_rows();
    if (c <= 0 || active < 2) return 0;
    /* Each thread's static block becomes exactly ONE chunk, and the shared
     * cursor starts right after the last of them, so the rest of the rows are
     * claimed dynamically. With d <= active*c this degenerates to the old
     * static behaviour (nothing to steal), which is what we want for the many
     * small dispatches. */
    *cursor = active * c;
    int pad = 0;
    for (int t = 0; t < active; t++) {
        pool_tasks[t].start = t * c + pad;
        int e = pool_tasks[t].start + c;
        if (e > d) e = d;
        if (pool_tasks[t].start > d) pool_tasks[t].start = d;
        pool_tasks[t].end = e;
    }
    for (int t = 0; t < nt; t++) {
        pool_tasks[t].steal = cursor;
        pool_tasks[t].chunk = c;
        pool_tasks[t].dyn_total = d;
    }
    return 1;
}
static void matmul_disarm_dynamic(int nt) {
    for (int t = 0; t < nt; t++) pool_tasks[t].steal = NULL;
}

void matmul(float *out, const float *x, const void *W, int n, int d, gguf_type_t qtype) {
    double _mm_entry = (thprof_on == 1) ? barrier_now() : 0.0;
    /* Prevent nested pool dispatch: matmul called from inside a
     * tensor_parallel_for worker would corrupt the pool state. */
    int ntl = tl_in_parallel ? 1 : n_threads;
    if (!W) {
        static int null_warn;
        if (!null_warn) {
            fprintf(stderr, "WARN: matmul NULL weight (n=%d d=%d qtype=%d) -> zero output\n", n, d, qtype);
            null_warn = 1;
        }
        if (out) memset(out, 0, (size_t)d * sizeof(float));
        return;
    }
#ifdef PICOLM_GPU
    if (gpu_tensor && d > 0 && n > 0 && !getenv("PICOLM_PREFILL_CPU") && !getenv("PICOLM_SSM_PREFILL_CPU")) {
        gpu_assert_orchestrator("matmul GPU dispatch");
        if (picolm_gpu_matmul(gpu_tensor, out, x, 1, gpu_device)) {
            static int gpu_matmul_count = 0;
            if (gpu_matmul_count++ == 0) fprintf(stderr, "INFO: GPU matmul active\n");
            return;
        }
    }
#endif
    if (!out) {
        static int null_out_warn;
        if (!null_out_warn) {
            fprintf(stderr, "WARN: matmul NULL out (n=%d d=%d qtype=%d)\n", n, d, qtype);
            null_out_warn = 1;
        }
        return;
    }
    const type_info_t *ti = typeinfo(qtype);
    size_t row_bytes = gguf_type_row_size(qtype, n);
    const char *wptr = (const char *)W;

    /* F32/F16: use generic vec_dot or tiled GEMM */
    if (!ti || ti->act_fmt == ACT_FMT_F32) {
        if (d < matmul_min_rows_eff() || ntl <= 1) {
            for (int i = 0; i < d; i++)
                out[i] = vec_dot(wptr + (size_t)i * row_bytes, x, n, qtype);
            return;
        }
        /* Threaded F32/F16 */
        int nt = pool_total_threads(ntl);
        int want = ntl < nt ? ntl : nt;
        int active = pool_assign_rows(0, want, d);
        for (int t = 0; t < active; t++) {
            pool_tasks[t].out = out; pool_tasks[t].x = x;
            pool_tasks[t].x_d = NULL; pool_tasks[t].W = wptr;
            pool_tasks[t].row_bytes = row_bytes; pool_tasks[t].n = n;
            pool_tasks[t].qtype = qtype; pool_tasks[t].n_batch = 0;
            pool_tasks[t].x_is_q8k = 0;
        }
        pool_clear_unused(active, nt);
        int dyn_cursor;
        int dyn = matmul_arm_dynamic(active, nt, d, &dyn_cursor);
        pool_init(nt); pool_wake(nt);
        matmul_worker_dyn(&pool_tasks[0]);
        pool_wait(nt);
        if (dyn) matmul_disarm_dynamic(nt);
        return;
    }

    /* Quantized path: quantize activations once, then dispatch.
     * Use amax deltas to match old matmul() decode behavior. */
    /* Thread-local activation scratch.
     *
     * This used to pass NULL when threading, so quant_activations_ex() did a
     * malloc/free on every matmul. GLM decode issues ~3000 matmuls per token,
     * so that was 3000 malloc/free pairs per token on the serial path, with
     * the worker threads idle. A per-thread buffer that only grows fixes it.
     * (Same pattern as gemm_convert_ctx_t's tl_scratch below.) */
    static PICOLM_TLS void  *mm_scratch = NULL;
    static PICOLM_TLS size_t mm_scratch_sz = 0;
    {
        /* Q8_0: 34 B/32 values + 4 B delta; Q8_K: 292 B/256 values. The
         * larger of the two per input value is ~1.2 B, so n*2 is ample. */
        size_t need = (size_t)n * 2 + 512;
        if (mm_scratch_sz < need) {
            void *nb = realloc(mm_scratch, need);
            if (nb) { mm_scratch = nb; mm_scratch_sz = need; }
        }
    }
    quant_buf_t qb = quant_activations_ex(qtype, x, 1, n,
                                           mm_scratch, mm_scratch_sz, 1);
    if (!qb.qbuf) {
        /* Allocation failed: fall back to generic vec_dot */
        for (int i = 0; i < d; i++)
            out[i] = vec_dot(wptr + (size_t)i * row_bytes, x, n, qtype);
        return;
    }

    /* Special case: Q4_0_8_8 uses repacked weights if available */
    if (ti->use_repacked) {
        const void *wptr8 = wptr_repacked;
        if (wptr8 && d % 8 == 0 && n % 32 == 0) {
#if defined(PICOLM_AVX2)
            vec_dot_q4_0x8_q8_0_avx2(wptr8, qb.qbuf, n, out, d);
            free_quant_buf(&qb, scratch_buf);
            return;
#endif
        }
    }

    /* Single-threaded or small d: direct GEMV */
    if (ntl <= 1 || d < 4 || d < matmul_min_rows_eff()) {
        if (ti->rows_per_block > 1) {
            /* Interleaved: process rows in groups */
            int rpb = ti->rows_per_block;
            int dg = (d / rpb) * rpb;
            size_t block_stride = row_bytes * rpb;
            for (int i = 0; i < dg; i += rpb) {
                ti->fn_gemv(wptr + (i / rpb) * block_stride, qb.qbuf, n, out + i, rpb);
            }
            /* Tail rows: use vec_dot_row for correct row extraction */
            for (int i = dg; i < d; i++) {
                out[i] = vec_dot_row(wptr, x, n, qtype, i);
            }
        } else if (ti->fn_gemv) {
            /* Plain: use table GEMV kernel */
            for (int i = 0; i < d; i++) {
                float result;
                ti->fn_gemv(wptr + (size_t)i * row_bytes, qb.qbuf, n, &result, 1);
                out[i] = result;
            }
        } else {
            /* No GEMV kernel: generic vec_dot */
            for (int i = 0; i < d; i++)
                out[i] = vec_dot(wptr + (size_t)i * row_bytes, x, n, qtype);
        }
        free_quant_buf(&qb, scratch_buf);
        return;
    }

    /* Threaded dispatch */
    {
        int nt = pool_total_threads(ntl);
        int want = ntl < nt ? ntl : nt;
        int active = pool_assign_rows(0, want, d);
        for (int t = 0; t < active; t++) {
            pool_tasks[t].out = out;
            pool_tasks[t].x = (const float *)qb.qbuf;
            pool_tasks[t].x_d = qb.dbuf;
            pool_tasks[t].W = wptr;
            pool_tasks[t].row_bytes = row_bytes;
            pool_tasks[t].n = n;
            pool_tasks[t].qtype = qtype;
            pool_tasks[t].n_batch = 0;
            pool_tasks[t].x_is_q8k = (ti->act_fmt == ACT_FMT_Q8_K) ? 1 : 0;
        }
        pool_clear_unused(active, nt);
        int dyn_cursor;
        int dyn = matmul_arm_dynamic(active, nt, d, &dyn_cursor);
        pool_init(nt);
        int mm_tp = thprof_on == 1;
        double mm_t0 = mm_tp ? barrier_now() : 0.0;
        pool_wake(nt);
        if (mm_tp) thprof_task_begin(0);
        matmul_worker_dyn(&pool_tasks[0]);
        if (mm_tp) thprof_task_end(0);
        pool_wait(nt);
        if (dyn) matmul_disarm_dynamic(nt);
        if (mm_tp) { mm_thprof_record(active, barrier_now() - mm_t0);
                     mm_pre_s += (mm_t0 - _mm_entry);
                     mm_total_s += (barrier_now() - _mm_entry); }
    }
    free_quant_buf(&qb, scratch_buf);
}

/* ================================================================
 * Batch matmul for prefill (weights read once for all tokens)
 * Output layout: out[batch * d + row]
 * ================================================================ */

typedef struct {
    const char *wptr;
    const void *qx_buf;
    size_t q8_row_bytes;
    float *out;
    int n, d;
} q4_0_4_4_batch_ctx_t;

static void q4_0_4_4_batch_task(int b, void *ctxp) {
    q4_0_4_4_batch_ctx_t *ctx = (q4_0_4_4_batch_ctx_t *)ctxp;
    const char *xb = (const char *)ctx->qx_buf + (size_t)b * ctx->q8_row_bytes;
    vec_dot_q4_0x4_q8_0(ctx->wptr, xb, ctx->n, ctx->out + (size_t)b * ctx->d, ctx->d);
}

#ifdef PICOLM_AVX2
typedef struct {
    const char *wptr;
    size_t w_row_bytes;      /* Q4_0_8_8 row_bytes for weight offset calc */
    const void *qx_buf;
    size_t q8_row_bytes;     /* Q8_0 row_bytes for activation offset calc */
    float *out;
    int n, d, n_batch;
    int row_offset;          /* skip first N rows (already processed by GEMM) */
} q4_0_8_8_batch_ctx_t;

/* Threaded Q4_0_8_8 dual-batch GEMM context */
typedef struct {
    int k;
    const void *w;
    void *abuf;
    int n_batch, n_batch_padded;
    int d;
    gguf_type_t qtype1, qtype2;
    const void *W1, *W2;
    float *out1, *out2;
} qgemm_q4x8_dual_ctx_t;

/* Process one (token, 8-row-group) pair. The AVX2 kernel handles partial
 * groups at the tail. This enables row-level parallelism within each
 * token, matching the matmul() single-token threaded path and closing
 * the perf gap vs Q8_0's row-parallel matmul_batch. */
static void q4_0_8_8_batch_task(int idx, void *ctxp) {
    q4_0_8_8_batch_ctx_t *ctx = (q4_0_8_8_batch_ctx_t *)ctxp;
    int total_groups = (ctx->d + 7) / 8;
    int b = idx / total_groups;
    int g = idx % total_groups;
    int row_start = g * 8;
    int nrows = (row_start + 8 < ctx->d) ? 8 : (ctx->d - row_start);
    if (row_start >= ctx->d) return;
    if (b < ctx->row_offset) return;  /* skip rows already processed by GEMM */

    const char *xb = (const char *)ctx->qx_buf + (size_t)b * ctx->q8_row_bytes;
    const void *wp = (const char *)ctx->wptr + (size_t)row_start * ctx->w_row_bytes;
    float *op = ctx->out + (size_t)b * ctx->d + row_start;
    vec_dot_q4_0x8_q8_0_avx2(wp, xb, ctx->n, op, nrows);
}

#if defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VNNI__)
/* Threaded task: distribute 16-row tiles across threads.
 * Each thread processes tiles spaced by nth to avoid false sharing.
 * tmp1/tmp2 are passed via out1/out2 fields of the context. */
static void qgemm_q4x8_dual_task(int idx, void *ctxp) {
    qgemm_q4x8_dual_ctx_t *c = (qgemm_q4x8_dual_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    int total_tiles = c->n_batch_padded / 16;
    int nb = c->k / 32;

    for (int t = idx; t < total_tiles; t += nth) {
        int nr_start = t * 16;
        block_q8_0x4 *ap = (block_q8_0x4 *)c->abuf + (nr_start / 4) * nb;

        if (c->qtype1 == GGUF_TYPE_Q4_0_8_8) {
            float *o1 = (float *)c->out1 + nr_start * c->d;
            sgemm_q4_0x8_q8_0x4(16, c->d, c->k, c->W1, ap, o1, c->d, idx, nth);
        } else if (c->qtype1 == GGUF_TYPE_Q4I_0_8_8) {
            float *o1 = (float *)c->out1 + nr_start * c->d;
            sgemm_q4i_0x8_q8_0x4(16, c->d, c->k, c->W1, ap, o1, c->d, idx, nth);
        }
        if (c->qtype2 == GGUF_TYPE_Q4_0_8_8) {
            float *o2 = (float *)c->out2 + nr_start * c->d;
            sgemm_q4_0x8_q8_0x4(16, c->d, c->k, c->W2, ap, o2, c->d, idx, nth);
        } else if (c->qtype2 == GGUF_TYPE_Q4I_0_8_8) {
            float *o2 = (float *)c->out2 + nr_start * c->d;
            sgemm_q4i_0x8_q8_0x4(16, c->d, c->k, c->W2, ap, o2, c->d, idx, nth);
        }
    }
}
#endif
#endif

/* matmul_q8_float: single-token matmul where the activation is already F32.
 * Used by matmul_q8 / matmul_q8_seq / matmul_q8_batch as the non-Q8_0
 * weight fallback.  For interleaved (R4/R8) types this uses vec_dot_row
 * per row, since fn_gemv expects Q8_0 activations (block_q8_0), not float*.
 * Passing float* to fn_gemv produced garbage output (e.g. "!!!!!!!!" on
 * Qwen4-35B-A3B-Q8_0_R8). */
static void matmul_q8_float(float *out, const float *xf, const void *W,
                             int n, int d, gguf_type_t qtype)
{
    size_t row_bytes = gguf_type_row_size(qtype, n);
    const char *wptr = (const char *)W;
    const type_info_t *ti = typeinfo(qtype);
    if (ti && ti->rows_per_block > 1) {
        /* Interleaved: each row must be dequantized individually.
         * fn_gemv is NOT usable here because it expects Q8_0 activations,
         * not the float* we have. */
        for (int i = 0; i < d; i++)
            out[i] = vec_dot_row(wptr, xf, n, qtype, i);
    } else {
        for (int i = 0; i < d; i++)
            out[i] = vec_dot(wptr + (size_t)i * row_bytes, xf, n, qtype);
    }
}

/* matmul_q8: matmul with pre-quantized Q8_0 activation.
 * qx: pre-quantized input as block_q8_0[], same layout as quantize_row_q8_0 output.
 * qx_d: pre-converted delta values (fp32) for each Q8_0 block of x.
 * This avoids re-quantizing x for every call, critical for MoE where x
 * is projected against 16+ expert weight matrices per layer.
 * n = input dimension (must be multiple of 32)
 * d = number of output rows (weight matrix columns) */
void matmul_q8(float *out, const void *qx, const float *qx_d,
               const void *W, int n, int d, gguf_type_t qtype) {
    int ntl = tl_in_parallel ? 1 : n_threads;
    size_t row_bytes = gguf_type_row_size(qtype, n);
    const char *wptr = (const char *)W;

    if (qtype == GGUF_TYPE_Q8_0 && n > 0) {
        /* Use Q8xQ8 dot products with pre-converted deltas */
        if (ntl <= 1 || d < 4 || d < matmul_min_rows_eff()) {
            for (int i = 0; i < d; i++) {
                out[i] = vec_dot_q8_0_q8_0_deltas(qx, qx_d, wptr + (size_t)i * row_bytes, n);
            }
            return;
        }

        /* Threaded dispatch: main thread does task 0, workers do tasks 1..nt-1 */
        {
            int nt = pool_total_threads(ntl);
            int want = ntl < nt ? ntl : nt;
            int active = pool_assign_rows(0, want, d);
            for (int t = 0; t < active; t++) {
                pool_tasks[t].out = out; pool_tasks[t].x = (const float *)qx;
                pool_tasks[t].x_d = (float *)qx_d; pool_tasks[t].W = wptr;
                pool_tasks[t].row_bytes = row_bytes; pool_tasks[t].n = n;
                pool_tasks[t].qtype = GGUF_TYPE_Q8_0;
                pool_tasks[t].n_batch = 0; pool_tasks[t].x_is_q8k = 0;
            }
            pool_clear_unused(active, nt);
            pool_init(nt);
            pool_wake(nt);
            matmul_worker_dyn(&pool_tasks[0]);
            pool_wait(nt);
        }
        return;
    }
    /* Non-Q8_0 weights: dequantize to float then dispatch. */
    {
        float *xf = (float *)malloc((size_t)n * sizeof(float));
        if (!xf) return;
        dequantize_row_q8_0(qx, xf, n);
        matmul_q8_float(out, xf, W, n, d, qtype);
        free(xf);
    }
}
/* matmul_q8_seq: sequential Q8xQ8 matmul that ignores n_threads.
 * Safe to call from inside tensor_parallel_for workers. */
void matmul_q8_seq(float *out, const void *qx, const float *qx_d,
                   const void *W, int n, int d, gguf_type_t qtype) {
    size_t row_bytes = gguf_type_row_size(qtype, n);
    const char *wptr = (const char *)W;

    if (qtype == GGUF_TYPE_Q8_0 && n > 0) {
        for (int i = 0; i < d; i++) {
            out[i] = vec_dot_q8_0_q8_0_deltas(qx, qx_d, wptr + (size_t)i * row_bytes, n);
        }
        return;
    }
    /* Non-Q8_0 weights: dequantize to float then dispatch. */
    {
        float *xf = (float *)malloc((size_t)n * sizeof(float));
        if (!xf) return;
        dequantize_row_q8_0(qx, xf, n);
        matmul_q8_float(out, xf, W, n, d, qtype);
        free(xf);
    }
}

/* matmul_q8_batch: batched Q8×Q8 matmul with pre-quantized activations.
 *
 * Strategy: for each weight row, process 4 tokens at a time using
 * vec_dot_q8_0_q8_0_deltas_batch4, which loads the weight block once
 * and reuses it across 4 different activations. This reduces weight
 * memory traffic by ~4x compared to sequential single-token calls.
 *
 * qx_all: array of n_batch pre-quantized Q8_0 inputs, each of size
 *         q8_buf_per_token floats.
 * qx_d_off: offset in floats from token buffer start to delta array.
 * out: output [n_batch * d], row-major: out[b*d + i] = token b, row i.
 * W: weight matrix [d rows × n cols] in Q8_0 format. */
void matmul_q8_batch(float *out, const float *qx_all, int qx_d_off,
                     int q8_buf_per_token, const void *W,
                     int n, int d, int n_batch, gguf_type_t qtype) {
    if (n <= 0 || d <= 0 || n_batch <= 0) return;

    if (qtype != GGUF_TYPE_Q8_0) {
        /* Non-Q8_0 weights: dequantize Q8_0 activation to float, then dispatch
         * (handles interleaved R4/R8 types via matmul_q8_float). */
        float *xf = (float *)malloc((size_t)n * sizeof(float));
        if (!xf) return;
        for (int b = 0; b < n_batch; b++) {
            const float *tbuf = qx_all + b * q8_buf_per_token;
            dequantize_row_q8_0(tbuf, xf, n);
            matmul_q8_float(out + b * d, xf, W, n, d, qtype);
        }
        free(xf);
        return;
    }

    size_t row_bytes = gguf_type_row_size(qtype, n);
    const char *wptr = (const char *)W;

    /* Process 4 tokens at a time per weight row */
    int n_batch4 = (n_batch / 4) * 4;

    for (int i = 0; i < d; i++) {
        const char *wi = wptr + (size_t)i * row_bytes;

        /* Batch-4 kernel: weight loaded once per block, reused across 4 tokens */
        for (int b = 0; b < n_batch4; b += 4) {
            const float *tb[4];
            const void *qx[4];
            const float *qx_d[4];
            float fout[4];

            for (int k = 0; k < 4; k++) {
                tb[k] = qx_all + (b + k) * q8_buf_per_token;
                qx[k] = (const void *)tb[k];
                qx_d[k] = tb[k] + qx_d_off;
            }

            vec_dot_q8_0_q8_0_deltas_batch4(qx[0], qx_d[0], qx[1], qx_d[1],
                                             qx[2], qx_d[2], qx[3], qx_d[3],
                                             wi, n,
                                             &fout[0], &fout[1], &fout[2], &fout[3]);

            for (int k = 0; k < 4; k++) {
                out[(b + k) * d + i] = fout[k];
            }
        }

        /* Remainder: single-token vec_dot */
        for (int b = n_batch4; b < n_batch; b++) {
            const float *tbuf = qx_all + b * q8_buf_per_token;
            out[b * d + i] = vec_dot_q8_0_q8_0_deltas((const void *)tbuf,
                tbuf + qx_d_off, wi, n);
        }
    }
}

/* ================================================================
 * Parallel mm_id expert dispatch
 *
 * Context struct shared between main thread and worker threads.
 * Worker functions are declared at file scope for C compliance.
 * ================================================================ */

/* Precomputed routing map: for each expert, list of (token_id << 8 | slot) entries.
 * Using packed token+slot to save space. expert_counts[e] tells how many entries. */
#define MOE_ROUTE_PACK(t, s)  ((t) << 8 | (s))
#define MOE_ROUTE_TOKEN(v)    ((v) >> 8)
#define MOE_ROUTE_SLOT(v)     ((v) & 0xff)

typedef struct {
    float *gate_out; float *up_out;
    const float *qx_all; int qx_d_off; int q8_buf_per_token;
    const void *gate_w_base; const void *up_w_base;
    const int *expert_assignments; /* [n_expert][n_tokens] packed token+slot */
    const int *expert_counts;      /* [n_expert] number of assigned tokens */
    int n_tokens; int n_used; int dim; int n_ff; int n_expert;
    gguf_type_t type;
    size_t row_bytes;
} mm_id_gate_ctx_t;

typedef struct {
    float *down_out;
    const float *expert_out;
    const void *down_w_base;
    const int *expert_assignments;
    const int *expert_counts;
    int n_tokens; int n_used; int dim; int n_ff; int n_expert;
    gguf_type_t type;
    size_t row_bytes; size_t dnb; size_t qx_d_off;
    block_q8_0 *scratch_qx; float *scratch_qx_d;
    block_q8_0 *exp_down_qx_all;
    int q8_per_token; int max_threads;
} mm_id_down_ctx_t;

/* AVX2 int8 dot-product for MoE kernels: 32 int8 pairs -> 8 int32 lanes. */
#if defined(PICOLM_AVX2)
static inline __m256i moe_mul_sum_i8_avx2(const __m256i x, const __m256i y) {
    __m256i ax = _mm256_sign_epi8(x, x);
    __m256i sy = _mm256_sign_epi8(y, x);
    __m256i dot = _mm256_maddubs_epi16(ax, sy);
    return _mm256_madd_epi16(_mm256_set1_epi16(1), dot);
}
#endif

static void mm_id_gate_expert_task(int idx, void *ctxp);
static void mm_id_down_expert_task(int idx, void *ctxp);

/* matmul_mm_id: llama.cpp-style MoE batched GEMM.
 *
 * Input layout (PicoLM native, no repacking needed):
 *   W: expert weights [n_expert][n_ff][dim] in Q8_0
 *   x_batch: input activations [n_tokens * dim] in F32
 *   ids: [n_tokens][n_used] — expert ID for each token's slot
 *   weights: [n_tokens][n_used] — routing weight for each slot
 *
 * Strategy: for each expert, gather the tokens that selected it,
 * process through gate/up/down, accumulate into output.
 * Uses pre-quantized Q8_0 activations to avoid redundant quantization.
 *
 * out: [n_tokens * n_used * n_ff] — per-token, per-slot expert output
 * qx_all: pre-quantized activations [n_tokens * q8_buf_per_token]
 */
void matmul_mm_id_gate_up(float *gate_out, float *up_out,
    const float *qx_all, int qx_d_off, int q8_buf_per_token,
    const void *gate_w_base, const void *up_w_base,
    const int *expert_assignments, const int *expert_counts,
    int n_tokens, int n_used, int dim, int n_ff, int n_expert,
    gguf_type_t type) {

    if (n_tokens <= 0 || n_used <= 0 || dim <= 0 || n_ff <= 0) return;

    size_t row_bytes = gguf_type_row_size(type, dim);

    /* Count active experts — only dispatch those with >0 assigned tokens */
    int active_eids[256];
    int n_active = 0;
    for (int eid = 0; eid < n_expert; eid++) {
        if (expert_counts[eid] > 0) active_eids[n_active++] = eid;
    }

    /* Use sequential path for small batches (dispatch overhead > benefit) */
    if (n_active < 8 || n_tokens <= 2) {
        for (int i = 0; i < n_active; i++) {
            mm_id_gate_expert_task(active_eids[i],
                (void *)&(mm_id_gate_ctx_t){ gate_out, up_out, qx_all, qx_d_off, q8_buf_per_token,
                    gate_w_base, up_w_base, expert_assignments, expert_counts,
                    n_tokens, n_used, dim, n_ff, n_expert, type, row_bytes });
        }
        return;
    }

    mm_id_gate_ctx_t ctx = { gate_out, up_out, qx_all, qx_d_off, q8_buf_per_token,
        gate_w_base, up_w_base, expert_assignments, expert_counts,
        n_tokens, n_used, dim, n_ff, n_expert, type, row_bytes };

    tensor_parallel_for(n_expert, mm_id_gate_expert_task, &ctx);
}

/* matmul_mm_id_down: down projection with mm_id pattern.
 *
 * Input: expert_out[t * n_used * n_ff + slot * n_ff] = SwiGLU output per token per expert slot
 * Output: down_out[t * n_used * dim + slot * dim] = down projection result
 *
 * Each expert's down weights: [n_ff, dim] in Q8_0
 *
 * Strategy: for each expert, gather assigned tokens, quantize their SwiGLU
 * outputs into pre-allocated Q8_0 buffers, then use matmul_q8_batch_expert
 * (with batch4 kernel) for the down projection.
 */
void matmul_mm_id_down(float *down_out,
    const float *expert_out, /* [n_tokens * n_used * n_ff] */
    const void *down_w_base,
    const int *expert_assignments, const int *expert_counts,
    int n_tokens, int n_used, int dim, int n_ff, int n_expert,
    gguf_type_t type,
    /* Scratch buffers */
    block_q8_0 *scratch_qx, float *scratch_qx_d,
    /* Per-expert batched quantization buffers */
    block_q8_0 *exp_down_qx_all, float *exp_down_qx_d_all, int q8_per_token) {
    /* exp_down_qx_all uses the same layout as moe_qx_all: contiguous float buffer
     * where each entry is [Q8_0 blocks as float-aligned bytes] + [dnb deltas].
     * q8_per_token = moe_q8_buf_per_token from run_state_t. */

    if (n_tokens <= 0 || n_used <= 0 || dim <= 0 || n_ff <= 0) return;

    (void)exp_down_qx_d_all;

    size_t row_bytes = gguf_type_row_size(type, n_ff);
    size_t dnb = n_ff / 32;

    /* Compute qx_d_off from q8_per_token (same as moe_qx_d_off calculation) */
    size_t q8_rb = n_ff / 32;
    size_t qx_d_off = (q8_rb * sizeof(block_q8_0) + sizeof(float) - 1) / sizeof(float);

    mm_id_down_ctx_t ctx = { down_out, expert_out, down_w_base,
        expert_assignments, expert_counts, n_tokens, n_used, dim, n_ff, n_expert,
        type, row_bytes, dnb, qx_d_off,
        scratch_qx, scratch_qx_d, exp_down_qx_all, q8_per_token, tensor_get_n_threads() };

    tensor_parallel_for(n_expert, mm_id_down_expert_task, &ctx);
}


/* ================================================================
 * mm_id parallel expert tasks (file-scope static functions)
 * ================================================================ */
/* Fused multi-column expert projection for the IQ grid types that have one.
 *
 * mm_id_gate_expert_task's generic path dequantises each weight row to F32 and
 * dots it with vec_dot_q8_0_f32 -- for IQ1_* that is a full grid gather plus
 * scale unpack per (row, token), the most expensive thing in IQ1_M prefill.
 * When the type exposes a kq_best-style fn_gemm we instead run the whole
 * (n_ff x n_assigned) tile through it, so each weight block is decoded once
 * and dotted against every token that selected this expert -- exactly what MoE
 * prefill wants. Bit-identical: same integer MACs, per-column accumulators.
 *
 * Returns 1 if it handled the projection, 0 to let the caller fall back.
 *
 * Layout note: fn_gemm(nrows, ncols, n, W, x, out, bs, ith, nth) writes
 * out[col*bs + row] (column-major over tokens), while the per-(token,slot)
 * caller wants gate_out[(token*n_used + slot)*n_ff + row]. The copy below does
 * that transpose; `rowbuf` is therefore indexed [row*64 + a].
 */
static int mm_id_expert_proj_fused(const mm_id_gate_ctx_t *c, const char *w_exp, float *out,
                                   const int *assigned, const int *slots, int n_assigned) {
    const type_info_t *ti = typeinfo(c->type);
    if (!ti || !ti->fn_gemm || ti->act_fmt != ACT_FMT_Q8_K) return 0;
    if (c->dim % QK_K != 0 || n_assigned < 3) return 0;   /* below 3 the requant is not paid back */

    const int nb = c->dim / QK_K;
    const size_t ys = (size_t)nb * sizeof(block_q8_K);
    block_q8_K *q8k = (block_q8_K *)malloc((size_t)n_assigned * ys);
    /* fn_gemm writes out[col*bs + row] for row < nr and col < n_assigned, so the
     * buffer must hold n_assigned * nr floats and bs must be nr. */
    float *colbuf = (float *)malloc((size_t)n_assigned * 64 * sizeof(float));
    if (!q8k || !colbuf) { free(q8k); free(colbuf); return 0; }

    /* qx_all is NOT float activations: per token it holds a block_q8_0 row
     * (dim/32 blocks, 34 bytes each) followed by the per-block d array at
     * byte offset qx_d_off. Decode it back to F32, then requantise to Q8_K
     * (the format every fused IQ grid GEMM consumes). */
    float *xf = (float *)malloc((size_t)c->dim * sizeof(float));
    if (!xf) { free(q8k); free(colbuf); return 0; }
    for (int a = 0; a < n_assigned; ++a) {
        const char *tbuf = (const char *)(c->qx_all + (size_t)assigned[a] * c->q8_buf_per_token);
        dequantize_row_q8_0(tbuf, xf, c->dim);
        quantize_row_q8_K(xf, (char *)q8k + (size_t)a * ys, c->dim);
    }
    free(xf);

    /* fn_gemm writes out[col*bs + row] with bs in FLOATS and row < nrows, so
     * colbuf holds nrows floats per column and bs must be nrows (NOT
     * n_assigned -- that overruns the buffer by n_assigned/nrows and was the
     * heap corruption this kernel first shipped with). */
    for (int r0 = 0; r0 < c->n_ff; r0 += 64) {
        const int nr = (c->n_ff - r0) < 64 ? (c->n_ff - r0) : 64;
        const char *wr = w_exp + (size_t)r0 * c->row_bytes;
        if (!ti->fn_gemm(nr, n_assigned, c->dim, wr, q8k, colbuf, (size_t)nr, 0, 1)) continue;
        for (int a = 0; a < n_assigned; ++a) {
            float *dst = out + (size_t)assigned[a] * c->n_used * c->n_ff
                             + (size_t)slots[a] * c->n_ff + r0;
            memcpy(dst, colbuf + (size_t)a * nr, (size_t)nr * sizeof(float));
        }
    }
    free(q8k);
    free(colbuf);
    return 1;
}

/* Down projection counterpart of mm_id_expert_proj_fused(). The input here is
 * the SwiGLU output, already quantised to Q8_0 into the caller's scratch; it is
 * retyped to Q8_K (one pass over n_ff values per token) so the same fused
 * multi-column GEMM can be used. Without this the down projection stayed on
 * matmul_q8_seq, i.e. a dequantise-then-dot per (row, token) -- and it is half
 * the IQ1 MoE cost. */
static int mm_id_down_proj_fused(const mm_id_down_ctx_t *c, const char *dw,
                                 const int *assigned, const int *slots, int n_assigned) {
    const type_info_t *ti = typeinfo(c->type);
    if (!ti || !ti->fn_gemm || ti->act_fmt != ACT_FMT_Q8_K) return 0;
    if (c->n_ff % QK_K != 0 || n_assigned < 3) return 0;

    const int nb = c->n_ff / QK_K;
    const size_t ys = (size_t)nb * sizeof(block_q8_K);
    block_q8_K *q8k = (block_q8_K *)malloc((size_t)n_assigned * ys);
    float *colbuf = (float *)malloc((size_t)n_assigned * 64 * sizeof(float) + 64);
    if (!q8k || !colbuf) { free(q8k); free(colbuf); return 0; }

    for (int a = 0; a < n_assigned; ++a) {
        const float *swiglu = c->expert_out + (size_t)assigned[a] * c->n_used * c->n_ff
                            + (size_t)slots[a] * c->n_ff;
        quantize_row_q8_K(swiglu, (char *)q8k + (size_t)a * ys, c->n_ff);
    }

    for (int r0 = 0; r0 < c->dim; r0 += 64) {
        const int nr = (c->dim - r0) < 64 ? (c->dim - r0) : 64;
        const char *wr = dw + (size_t)r0 * c->row_bytes;
        if (!ti->fn_gemm(nr, n_assigned, c->n_ff, wr, q8k, colbuf, (size_t)nr, 0, 1)) continue;
        for (int a = 0; a < n_assigned; ++a) {
            float *dst = c->down_out + (size_t)assigned[a] * c->n_used * c->dim
                                     + (size_t)slots[a] * c->dim + r0;
            memcpy(dst, colbuf + (size_t)a * nr, (size_t)nr * sizeof(float));
        }
    }
    free(q8k);
    free(colbuf);
    return 1;
}

static void mm_id_gate_expert_task(int idx, void *ctxp) {
    mm_id_gate_ctx_t *c = (mm_id_gate_ctx_t *)ctxp;
    int eid = idx;

    /* Use precomputed routing map */
    int n_assigned = c->expert_counts[eid];
    if (n_assigned == 0) return;

    const int *assignments = c->expert_assignments + eid * c->n_tokens;

    int assigned[256]; /* max tokens that can select one expert */
    int slots[256];
    int n_useful = n_assigned < 256 ? n_assigned : 256;
    for (int a = 0; a < n_useful; a++) {
        assigned[a] = MOE_ROUTE_TOKEN(assignments[a]);
        slots[a] = MOE_ROUTE_SLOT(assignments[a]);
    }
    n_assigned = n_useful;

    const char *gate_exp = (const char *)c->gate_w_base + (size_t)eid * c->n_ff * c->row_bytes;
    const char *up_exp = (const char *)c->up_w_base + (size_t)eid * c->n_ff * c->row_bytes;

#ifdef PICOLM_AVX512
    if (c->type == GGUF_TYPE_Q8_0) {
        /* Block-interleaved kernel: Q8_0 weights only.
         * For other types, fall through to scalar_gateup below. */
        int nblk = c->dim / 32;  /* 64 blocks per row for dim=2048 */

        /* Precompute token buffer pointers */
        const float *tbufs[256];
        const float *qx_d_ptrs[256];
    for (int a = 0; a < n_assigned; a++) {
        tbufs[a] = c->qx_all + assigned[a] * c->q8_buf_per_token;
        qx_d_ptrs[a] = tbufs[a] + c->qx_d_off;
    }

    /* Block-interleaved kernel: for each weight row, process all blocks
     * in the outer loop and all assigned tokens in the inner loop.
     * This keeps weight blocks in L1 cache across all tokens.
     * Per-token accumulators are __m512 registers (max 8 inline). */
    if (n_assigned <= 8) {
        for (int row = 0; row < c->n_ff; row++) {
            const block_q8_0 *gw = (const block_q8_0 *)(gate_exp + (size_t)row * c->row_bytes);
            const block_q8_0 *uw = (const block_q8_0 *)(up_exp + (size_t)row * c->row_bytes);

            __m512 g_acc[8], u_acc[8];
            for (int a = 0; a < n_assigned; a++) {
                g_acc[a] = _mm512_setzero_ps();
                u_acc[a] = _mm512_setzero_ps();
            }

            int bi;
            for (bi = 0; bi + 1 < nblk; bi += 2) {
                /* Load gate weight blocks (once, shared across tokens) */
                __m256i wg0 = _mm256_loadu_si256((const __m256i *)gw[bi].qs);
                __m256i wg1 = _mm256_loadu_si256((const __m256i *)gw[bi + 1].qs);
                __m512i ww_g = _mm512_inserti64x4(_mm512_castsi256_si512(wg0), wg1, 1);
                float wd_g0 = fp16_to_fp32_lookup(gw[bi].d);
                float wd_g1 = fp16_to_fp32_lookup(gw[bi + 1].d);

                /* Load up weight blocks (once, shared across tokens) */
                __m256i wu0 = _mm256_loadu_si256((const __m256i *)uw[bi].qs);
                __m256i wu1 = _mm256_loadu_si256((const __m256i *)uw[bi + 1].qs);
                __m512i ww_u = _mm512_inserti64x4(_mm512_castsi256_si512(wu0), wu1, 1);
                float wd_u0 = fp16_to_fp32_lookup(uw[bi].d);
                float wd_u1 = fp16_to_fp32_lookup(uw[bi + 1].d);

                for (int a = 0; a < n_assigned; a++) {
                    const block_q8_0 *xq = (const block_q8_0 *)tbufs[a];
                    const float *qx_d = qx_d_ptrs[a];

                    __m256i x0 = _mm256_loadu_si256((const __m256i *)xq[bi].qs);
                    __m256i x1 = _mm256_loadu_si256((const __m256i *)xq[bi + 1].qs);
                    __m512i xx = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);

                    /* Gate dot product */
                    __m512i dot_g = mul_sum_i8_pairs_avx512(xx, ww_g);
                    __m512 f_g = _mm512_cvtepi32_ps(dot_g);
                    float dg0 = qx_d[bi] * wd_g0;
                    float dg1 = qx_d[bi + 1] * wd_g1;
                    __m512 dvec_g = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(dg0)),
                        _mm256_set1_ps(dg1), 1);
                    g_acc[a] = _mm512_fmadd_ps(f_g, dvec_g, g_acc[a]);

                    /* Up dot product (same activation, different weights) */
                    __m512i dot_u = mul_sum_i8_pairs_avx512(xx, ww_u);
                    __m512 f_u = _mm512_cvtepi32_ps(dot_u);
                    float du0 = qx_d[bi] * wd_u0;
                    float du1 = qx_d[bi + 1] * wd_u1;
                    __m512 dvec_u = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(du0)),
                        _mm256_set1_ps(du1), 1);
                    u_acc[a] = _mm512_fmadd_ps(f_u, dvec_u, u_acc[a]);
                }
            }

            /* Reduce and scatter */
            for (int a = 0; a < n_assigned; a++) {
                const block_q8_0 *xq = (const block_q8_0 *)tbufs[a];
                const float *qx_d = qx_d_ptrs[a];
                float gs = _mm512_reduce_add_ps(g_acc[a]);
                float us = _mm512_reduce_add_ps(u_acc[a]);
                /* Scalar remainder for odd nblk */
                for (; bi < nblk; bi++) {
                    int si_g = 0, si_u = 0;
                    for (int j = 0; j < 32; j++) {
                        si_g += xq[bi].qs[j] * gw[bi].qs[j];
                        si_u += xq[bi].qs[j] * uw[bi].qs[j];
                    }
                    gs += (float)si_g * qx_d[bi] * fp16_to_fp32_lookup(gw[bi].d);
                    us += (float)si_u * qx_d[bi] * fp16_to_fp32_lookup(uw[bi].d);
                }
                int t = assigned[a];
                size_t idx = (size_t)t * c->n_used * c->n_ff + (size_t)slots[a] * c->n_ff + row;
                c->gate_out[idx] = gs;
                c->up_out[idx] = us;
            }
        }
    } else {
        /* >8 tokens per expert: use batch4 + scalar fallback */
        int n_batch4 = (n_assigned / 4) * 4;
        for (int row = 0; row < c->n_ff; row++) {
            const char *gw = gate_exp + row * c->row_bytes;
            const char *uw = up_exp + row * c->row_bytes;
            for (int a = 0; a < n_batch4; a += 4) {
                const void *qx[4];
                const float *qx_d_arr[4];
                float fout[4];
                for (int k = 0; k < 4; k++) {
                    qx[k] = (const void *)tbufs[a + k];
                    qx_d_arr[k] = qx_d_ptrs[a + k];
                }
                vec_dot_q8_0_q8_0_deltas_batch4(qx[0], qx_d_arr[0], qx[1], qx_d_arr[1],
                    qx[2], qx_d_arr[2], qx[3], qx_d_arr[3], gw, c->dim,
                    &fout[0], &fout[1], &fout[2], &fout[3]);
                for (int k = 0; k < 4; k++) {
                    size_t idx = (size_t)assigned[a + k] * c->n_used * c->n_ff
                               + (size_t)slots[a + k] * c->n_ff + row;
                    c->gate_out[idx] = fout[k];
                }
                vec_dot_q8_0_q8_0_deltas_batch4(qx[0], qx_d_arr[0], qx[1], qx_d_arr[1],
                    qx[2], qx_d_arr[2], qx[3], qx_d_arr[3], uw, c->dim,
                    &fout[0], &fout[1], &fout[2], &fout[3]);
                for (int k = 0; k < 4; k++) {
                    size_t idx = (size_t)assigned[a + k] * c->n_used * c->n_ff
                               + (size_t)slots[a + k] * c->n_ff + row;
                    c->up_out[idx] = fout[k];
                }
            }
            for (int a = n_batch4; a < n_assigned; a++) {
                size_t idx = (size_t)assigned[a] * c->n_used * c->n_ff
                           + (size_t)slots[a] * c->n_ff + row;
                c->gate_out[idx] = vec_dot_q8_0_q8_0_deltas(tbufs[a], qx_d_ptrs[a], gw, c->dim);
                c->up_out[idx] = vec_dot_q8_0_q8_0_deltas(tbufs[a], qx_d_ptrs[a], uw, c->dim);
            }
        }
    }
    } /* end if (c->type == GGUF_TYPE_Q8_0) */
    if (c->type == GGUF_TYPE_Q8_0) return;
    /* IQ1 and IQ2 families: one fused multi-column GEMM per expert instead of
     * a dequant-to-F32 per row. Both projections, same token set. */
    if (mm_id_expert_proj_fused(c, gate_exp, c->gate_out, assigned, slots, n_assigned) &&
        mm_id_expert_proj_fused(c, up_exp,   c->up_out,   assigned, slots, n_assigned)) {
        return;
    }
    /* For non-Q8_0 weights, dequantize each row to float once, then
     * compute dot products with Q8_0 activations. AVX-512 batch4 path
     * keeps the weight row resident while processing 4 tokens at a time.
     *
     * INTERLEAVED TYPES (R4/R8: Q8_0_R8, Q4_0_R8, IQ*_R4, ...): a single
     * "row" is not addressable on its own. gguf_type_row_size() is the size
     * of one rpb-row BLOCK, so `row * row_bytes` skips rpb rows at a time and
     * dequantize_row() at that offset decodes rpb rows (rpb*dim floats) into
     * a dim-float buffer -- a heap overflow that also returns the wrong rows.
     * Walk the groups with gguf_type_row_ptr() and dequantize the whole
     * group, then pick the row inside it. (ASan: heap-buffer-overflow in
     * dequantize_row_q8_0_r8, 8192-byte malloc written with 8*2048 floats,
     * on Qwen4-35B-A3B-Q8_0_R8.) */
    const int rpb = gguf_type_rows_per_block(c->type);
    float *wrow_f = (float *)malloc((size_t)rpb * c->dim * sizeof(float));
    if (!wrow_f) { fprintf(stderr, "OOM: scalar_gateup\n"); exit(1); }

    int n_batch4 = (n_assigned / 4) * 4;
    for (int row = 0; row < c->n_ff; row += rpb) {
        /* One group covers rows [row, row+rpb); emit only rows below n_ff. */
        int nrows_here = c->n_ff - row;
        if (nrows_here > rpb) nrows_here = rpb;

        /* pass 0 = gate, pass 1 = up: identical work, different weights/out. */
        for (int pass = 0; pass < 2; pass++) {
            const char *wbase = pass ? up_exp : gate_exp;
            float *cout = pass ? c->up_out : c->gate_out;
            const char *wgrp = (const char *)gguf_type_row_ptr(wbase, c->type,
                                                               c->row_bytes, row);
            /* n stays c->dim: the interleaved dequantizers take the PER-ROW
             * element count and fill rpb rows into dst (rpb*dim floats). */
            dequantize_row(wgrp, wrow_f, c->dim, c->type);

            for (int rr = 0; rr < nrows_here; rr++) {
                const float *wrow = wrow_f + (size_t)rr * c->dim;
                int outrow = row + rr;
                for (int a = 0; a < n_batch4; a += 4) {
                    float fout[4];
                    const float *tb[4];
                    for (int k = 0; k < 4; k++)
                        tb[k] = c->qx_all + assigned[a + k] * c->q8_buf_per_token;
                    vec_dot_q8_0_f32_batch4(tb[0], tb[1], tb[2], tb[3], wrow, c->dim,
                                            &fout[0], &fout[1], &fout[2], &fout[3]);
                    for (int k = 0; k < 4; k++) {
                        size_t idx = (size_t)assigned[a + k] * c->n_used * c->n_ff
                                   + (size_t)slots[a + k] * c->n_ff + outrow;
                        cout[idx] = fout[k];
                    }
                }
                for (int a = n_batch4; a < n_assigned; a++) {
                    int t = assigned[a];
                    const float *tbuf = c->qx_all + t * c->q8_buf_per_token;
                    size_t idx = (size_t)t * c->n_used * c->n_ff
                               + (size_t)slots[a] * c->n_ff + outrow;
                    cout[idx] = vec_dot_q8_0_f32(tbuf, wrow, c->dim);
                }
            }
        }
    }
    free(wrow_f);
#elif defined(PICOLM_AVX2)
    /* AVX2 block-interleaved kernel: Q8_0 weights, up to 4 tokens in parallel.
     * Same strategy as AVX-512 but 32 values/iter (1 block) instead of 64 (2 blocks). */
    if (c->type == GGUF_TYPE_Q8_0) {
        int nblk = c->dim / 32;
        const float *tbufs[256];
        const float *qx_d_ptrs[256];
        for (int a = 0; a < n_assigned; a++) {
            tbufs[a] = c->qx_all + assigned[a] * c->q8_buf_per_token;
            qx_d_ptrs[a] = tbufs[a] + c->qx_d_off;
        }

        if (n_assigned <= 4) {
            for (int row = 0; row < c->n_ff; row++) {
                const block_q8_0 *gw = (const block_q8_0 *)(gate_exp + (size_t)row * c->row_bytes);
                const block_q8_0 *uw = (const block_q8_0 *)(up_exp + (size_t)row * c->row_bytes);

                __m256 g_acc[4], u_acc[4];
                for (int a = 0; a < n_assigned; a++) {
                    g_acc[a] = _mm256_setzero_ps();
                    u_acc[a] = _mm256_setzero_ps();
                }

                int bi;
                for (bi = 0; bi < nblk; bi++) {
                    __m256i wg = _mm256_loadu_si256((const __m256i *)gw[bi].qs);
                    __m256i wu = _mm256_loadu_si256((const __m256i *)uw[bi].qs);
                    float wd_g = fp16_to_fp32_lookup(gw[bi].d);
                    float wd_u = fp16_to_fp32_lookup(uw[bi].d);

                    for (int a = 0; a < n_assigned; a++) {
                        const block_q8_0 *xq = (const block_q8_0 *)tbufs[a];
                        float qx_d = qx_d_ptrs[a][bi];
                        __m256i xx = _mm256_loadu_si256((const __m256i *)xq[bi].qs);

                        __m256i dot_g = moe_mul_sum_i8_avx2(xx, wg);
                        __m256 f_g = _mm256_cvtepi32_ps(dot_g);
                        __m256 dvec_g = _mm256_set1_ps(qx_d * wd_g);
                        g_acc[a] = _mm256_fmadd_ps(f_g, dvec_g, g_acc[a]);

                        __m256i dot_u = moe_mul_sum_i8_avx2(xx, wu);
                        __m256 f_u = _mm256_cvtepi32_ps(dot_u);
                        __m256 dvec_u = _mm256_set1_ps(qx_d * wd_u);
                        u_acc[a] = _mm256_fmadd_ps(f_u, dvec_u, u_acc[a]);
                    }
                }

                for (int a = 0; a < n_assigned; a++) {
                    float gs = hsum_avx(g_acc[a]);
                    float us = hsum_avx(u_acc[a]);
                    int t = assigned[a];
                    size_t idx = (size_t)t * c->n_used * c->n_ff + (size_t)slots[a] * c->n_ff + row;
                    c->gate_out[idx] = gs;
                    c->up_out[idx] = us;
                }
            }
        } else {
            /* >4 tokens: batch4 + scalar fallback */
            int n_batch4 = (n_assigned / 4) * 4;
            for (int row = 0; row < c->n_ff; row++) {
                const char *gw = gate_exp + row * c->row_bytes;
                const char *uw = up_exp + row * c->row_bytes;
                for (int a = 0; a < n_batch4; a += 4) {
                    const void *qx[4];
                    const float *qx_d_arr[4];
                    float fout[4];
                    for (int k = 0; k < 4; k++) {
                        qx[k] = (const void *)tbufs[a + k];
                        qx_d_arr[k] = qx_d_ptrs[a + k];
                    }
                    vec_dot_q8_0_q8_0_deltas_batch4(qx[0], qx_d_arr[0], qx[1], qx_d_arr[1],
                        qx[2], qx_d_arr[2], qx[3], qx_d_arr[3], gw, c->dim,
                        &fout[0], &fout[1], &fout[2], &fout[3]);
                    for (int k = 0; k < 4; k++) {
                        size_t idx = (size_t)assigned[a + k] * c->n_used * c->n_ff
                                   + (size_t)slots[a + k] * c->n_ff + row;
                        c->gate_out[idx] = fout[k];
                    }
                    vec_dot_q8_0_q8_0_deltas_batch4(qx[0], qx_d_arr[0], qx[1], qx_d_arr[1],
                        qx[2], qx_d_arr[2], qx[3], qx_d_arr[3], uw, c->dim,
                        &fout[0], &fout[1], &fout[2], &fout[3]);
                    for (int k = 0; k < 4; k++) {
                        size_t idx = (size_t)assigned[a + k] * c->n_used * c->n_ff
                                   + (size_t)slots[a + k] * c->n_ff + row;
                        c->up_out[idx] = fout[k];
                    }
                }
                for (int a = n_batch4; a < n_assigned; a++) {
                    size_t idx = (size_t)assigned[a] * c->n_used * c->n_ff
                               + (size_t)slots[a] * c->n_ff + row;
                    c->gate_out[idx] = vec_dot_q8_0_q8_0_deltas(tbufs[a], qx_d_ptrs[a], gw, c->dim);
                    c->up_out[idx] = vec_dot_q8_0_q8_0_deltas(tbufs[a], qx_d_ptrs[a], uw, c->dim);
                }
            }
        }
    } else {
        /* Non-Q8_0: dequantize + vec_dot_q8_0_f32.
         * Interleaved (R4/R8) types: a single logical row is not addressable
         * on its own (gguf_type_row_size() is the size of an rpb-row GROUP),
         * so walk groups with gguf_type_row_ptr() and dequantize the whole
         * group into an rpb*dim float buffer. The old `row * c->row_bytes`
         * stride plus a dim-float buffer overflowed for Q8_0_R8 weights --
         * same bug as the AVX-512 twin below/above. */
        const int rpb = gguf_type_rows_per_block(c->type);
        float *wrow_f = (float *)malloc((size_t)rpb * c->dim * sizeof(float));
        if (!wrow_f) { fprintf(stderr, "OOM: avx2_gateup\n"); exit(1); }
        int n_batch4 = (n_assigned / 4) * 4;
        for (int row = 0; row < c->n_ff; row += rpb) {
            int nrows_here = c->n_ff - row;
            if (nrows_here > rpb) nrows_here = rpb;
            /* gate, then up; `wofs` selects which dequantized group we use. */
            for (int pass = 0; pass < 2; pass++) {
                const char *wbase = pass ? up_exp : gate_exp;
                const char *wgrp = (const char *)gguf_type_row_ptr(wbase, c->type, c->row_bytes, row);
                float *cout = pass ? c->up_out : c->gate_out;
                dequantize_row(wgrp, wrow_f, c->dim, c->type);
                for (int rr = 0; rr < nrows_here; rr++) {
                    const float *wrow = wrow_f + (size_t)rr * c->dim;
                    int outrow = row + rr;
                    for (int a = 0; a < n_batch4; a += 4) {
                        float fout[4];
                        const float *tb[4];
                        for (int k = 0; k < 4; k++)
                            tb[k] = c->qx_all + assigned[a + k] * c->q8_buf_per_token;
                        vec_dot_q8_0_f32_batch4(tb[0], tb[1], tb[2], tb[3], wrow, c->dim,
                                                &fout[0], &fout[1], &fout[2], &fout[3]);
                        for (int k = 0; k < 4; k++) {
                            size_t idx = (size_t)assigned[a + k] * c->n_used * c->n_ff
                                       + (size_t)slots[a + k] * c->n_ff + outrow;
                            cout[idx] = fout[k];
                        }
                    }
                    for (int a = n_batch4; a < n_assigned; a++) {
                        int t = assigned[a];
                        const float *tbuf = c->qx_all + t * c->q8_buf_per_token;
                        size_t idx = (size_t)t * c->n_used * c->n_ff + (size_t)slots[a] * c->n_ff + outrow;
                        cout[idx] = vec_dot_q8_0_f32(tbuf, wrow, c->dim);
                    }
                }
            }
        }
        free(wrow_f);
    }
#else
    /* Non-AVX512/AVX2: scalar path for all weight types.
     * For Q8_0 weights, use vec_dot_q8_0_q8_0_deltas directly.
     * For non-Q8_0 weights, dequantize to float and use vec_dot_q8_0_f32. */
    if (c->type == GGUF_TYPE_Q8_0) {
        for (int row = 0; row < c->n_ff; row++) {
            const char *gw = gate_exp + row * c->row_bytes;
            const char *uw = up_exp + row * c->row_bytes;
            for (int a = 0; a < n_assigned; a++) {
                int t = assigned[a];
                const float *tbuf = c->qx_all + t * c->q8_buf_per_token;
                size_t idx = (size_t)t * c->n_used * c->n_ff + (size_t)slots[a] * c->n_ff + row;
                c->gate_out[idx] = vec_dot_q8_0_q8_0_deltas((const void *)tbuf,
                    tbuf + c->qx_d_off, gw, c->dim);
                c->up_out[idx] = vec_dot_q8_0_q8_0_deltas((const void *)tbuf,
                    tbuf + c->qx_d_off, uw, c->dim);
            }
        }
    } else {
        /* Non-Q8_0: dequantize each row to float, then dot with Q8_0 activations.
         * Interleaved (R4/R8) types are walked a whole rpb-row group at a time
         * -- see the AVX2 branch above for why row*row_bytes is wrong there. */
        const int rpb = gguf_type_rows_per_block(c->type);
        float *wrow_f = (float *)malloc((size_t)rpb * c->dim * sizeof(float));
        if (!wrow_f) { fprintf(stderr, "OOM: scalar_gateup\n"); exit(1); }
        for (int row = 0; row < c->n_ff; row += rpb) {
            int nrows_here = c->n_ff - row;
            if (nrows_here > rpb) nrows_here = rpb;
            for (int pass = 0; pass < 2; pass++) {
                const char *wbase = pass ? up_exp : gate_exp;
                const char *wgrp = (const char *)gguf_type_row_ptr(wbase, c->type, c->row_bytes, row);
                float *cout = pass ? c->up_out : c->gate_out;
                dequantize_row(wgrp, wrow_f, c->dim, c->type);
                for (int rr = 0; rr < nrows_here; rr++) {
                    const float *wrow = wrow_f + (size_t)rr * c->dim;
                    int outrow = row + rr;
                    for (int a = 0; a < n_assigned; a++) {
                        int t = assigned[a];
                        const void *tbuf = (const void *)(c->qx_all + t * c->q8_buf_per_token);
                        size_t idx = (size_t)t * c->n_used * c->n_ff + (size_t)slots[a] * c->n_ff + outrow;
                        cout[idx] = vec_dot_q8_0_f32(tbuf, wrow, c->dim);
                    }
                }
            }
        }
        free(wrow_f);
    }
#endif
}

static void mm_id_down_expert_task(int idx, void *ctxp) {
    mm_id_down_ctx_t *c = (mm_id_down_ctx_t *)ctxp;
    int eid = idx;

    /* Use precomputed routing map */
    int n_assigned = c->expert_counts[eid];
    if (n_assigned == 0) return;

    const int *assignments = c->expert_assignments + eid * c->n_tokens;

    int assigned[256];
    int slots[256];
    int n_useful = n_assigned < 256 ? n_assigned : 256;
    for (int a = 0; a < n_useful; a++) {
        assigned[a] = MOE_ROUTE_TOKEN(assignments[a]);
        slots[a] = MOE_ROUTE_SLOT(assignments[a]);
    }
    n_assigned = n_useful;

    /* Expert slice. This stride stays correct for interleaved (R4/R8) types:
     * gguf_type_row_size() is the size of one rpb-row GROUP, and a dim-row
     * expert holds dim/rpb groups, so dim * row_bytes is the right total.
     * Individual ROWS inside the expert must still be addressed with
     * gguf_type_row_ptr()/gguf_type_row_in_block() (see the gate/up task). */
    const char *dw = (const char *)c->down_w_base + (size_t)eid * c->dim * c->row_bytes;

    int tid = tensor_get_thread_id();
    float *my_qx_base = (float *)c->exp_down_qx_all + tid * 256 * c->q8_per_token;

    /* Quantize all assigned tokens' SwiGLU outputs to Q8_0 */
    const void *qx_bufs[256];
    const float *qx_d_arr[256];

    for (int a = 0; a < n_assigned; a++) {
        int t = assigned[a];
        int slot = slots[a];

        const float *swiglu = c->expert_out + (size_t)t * c->n_used * c->n_ff + (size_t)slot * c->n_ff;
        float *entry = my_qx_base + a * c->q8_per_token;
        block_q8_0 *exp_qx = (block_q8_0 *)entry;
        float *exp_qx_d = entry + c->qx_d_off;
        quantize_row_q8_0(swiglu, exp_qx, c->n_ff);
        for (size_t bi = 0; bi < c->dnb; bi++)
            exp_qx_d[bi] = fp16_to_fp32(exp_qx[bi].d);

        qx_bufs[a] = (const void *)exp_qx;
        qx_d_arr[a] = exp_qx_d;
    }

#ifdef PICOLM_AVX512
    int nblk = c->n_ff / 32;  /* 16 blocks per row for n_ff=512 */

    /* Block-interleaved kernel: Q8_0 weights only.
     * For non-Q8_0 types, fall through to matmul_q8_seq below. */
    if (c->type == GGUF_TYPE_Q8_0 && n_assigned <= 8) {
        for (int row = 0; row < c->dim; row++) {
            const block_q8_0 *dw_blocks = (const block_q8_0 *)(dw + (size_t)row * c->row_bytes);

            __m512 acc[8];
            for (int a = 0; a < n_assigned; a++)
                acc[a] = _mm512_setzero_ps();

            int bi;
            for (bi = 0; bi + 1 < nblk; bi += 2) {
                /* Load down weight blocks (once, shared across tokens) */
                __m256i wd0 = _mm256_loadu_si256((const __m256i *)dw_blocks[bi].qs);
                __m256i wd1 = _mm256_loadu_si256((const __m256i *)dw_blocks[bi + 1].qs);
                __m512i ww = _mm512_inserti64x4(_mm512_castsi256_si512(wd0), wd1, 1);
                float wd_d0 = fp16_to_fp32_lookup(dw_blocks[bi].d);
                float wd_d1 = fp16_to_fp32_lookup(dw_blocks[bi + 1].d);

                for (int a = 0; a < n_assigned; a++) {
                    const block_q8_0 *xq = (const block_q8_0 *)qx_bufs[a];
                    const float *qx_d = qx_d_arr[a];

                    __m256i x0 = _mm256_loadu_si256((const __m256i *)xq[bi].qs);
                    __m256i x1 = _mm256_loadu_si256((const __m256i *)xq[bi + 1].qs);
                    __m512i xx = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);

                    __m512i dot = mul_sum_i8_pairs_avx512(xx, ww);
                    __m512 f = _mm512_cvtepi32_ps(dot);
                    float d0 = qx_d[bi] * wd_d0;
                    float d1 = qx_d[bi + 1] * wd_d1;
                    __m512 dvec = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(d0)),
                        _mm256_set1_ps(d1), 1);
                    acc[a] = _mm512_fmadd_ps(f, dvec, acc[a]);
                }
            }

            /* Reduce and scatter */
            for (int a = 0; a < n_assigned; a++) {
                const block_q8_0 *xq = (const block_q8_0 *)qx_bufs[a];
                const float *qx_d = qx_d_arr[a];
                float result = _mm512_reduce_add_ps(acc[a]);
                /* Scalar remainder for odd nblk */
                for (; bi < nblk; bi++) {
                    int si = 0;
                    for (int j = 0; j < 32; j++)
                        si += xq[bi].qs[j] * dw_blocks[bi].qs[j];
                    result += (float)si * qx_d[bi] * fp16_to_fp32_lookup(dw_blocks[bi].d);
                }
                int t = assigned[a];
                size_t idx = (size_t)t * c->n_used * c->dim + (size_t)slots[a] * c->dim + row;
                c->down_out[idx] = result;
            }
        }
    } else if (n_assigned == 1) {
        float *dout = c->down_out + (size_t)assigned[0] * c->n_used * c->dim + (size_t)slots[0] * c->dim;
        matmul_q8_seq(dout, qx_bufs[0], qx_d_arr[0], dw, c->n_ff, c->dim, c->type);
    } else if (c->type == GGUF_TYPE_Q8_0) {
        /* >8 tokens per expert: batch4 + scalar fallback (Q8_0 only).
         * Rows of an interleaved (R8) type are not at row*row_bytes; that
         * stride lands on group boundaries. (Not reachable for plain Q8_0.) */
        int n_batch4 = (n_assigned / 4) * 4;
        for (int row = 0; row < c->dim; row++) {
            const char *wi = (const char *)gguf_type_row_ptr(dw, c->type, c->row_bytes, row);
            for (int a = 0; a < n_batch4; a += 4) {
                float fout[4];
                vec_dot_q8_0_q8_0_deltas_batch4(qx_bufs[a], qx_d_arr[a],
                    qx_bufs[a+1], qx_d_arr[a+1],
                    qx_bufs[a+2], qx_d_arr[a+2],
                    qx_bufs[a+3], qx_d_arr[a+3],
                    wi, c->n_ff,
                    &fout[0], &fout[1], &fout[2], &fout[3]);
                for (int k = 0; k < 4; k++) {
                    int t = assigned[a + k];
                    size_t idx = (size_t)t * c->n_used * c->dim + (size_t)slots[a + k] * c->dim + row;
                    c->down_out[idx] = fout[k];
                }
            }
            for (int a = n_batch4; a < n_assigned; a++) {
                int t = assigned[a];
                size_t idx = (size_t)t * c->n_used * c->dim + (size_t)slots[a] * c->dim + row;
                c->down_out[idx] = vec_dot_q8_0_q8_0_deltas(qx_bufs[a], qx_d_arr[a], wi, c->n_ff);
            }
        }
    } else if (mm_id_down_proj_fused(c, dw, assigned, slots, n_assigned)) {
        /* handled by the fused multi-column GEMM (IQ1/IQ2 families) */
    } else {
        /* Non-Q8_0 weights: use matmul_q8_seq which handles all types */
        for (int a = 0; a < n_assigned; a++) {
            int t = assigned[a];
            int slot = slots[a];
            float *dout = c->down_out + (size_t)t * c->n_used * c->dim + (size_t)slot * c->dim;
            matmul_q8_seq(dout, qx_bufs[a], qx_d_arr[a], dw, c->n_ff, c->dim, c->type);
        }
    }
#elif defined(PICOLM_AVX2)
    /* AVX2 block-interleaved kernel: Q8_0 weights, up to 4 tokens in parallel. */
    if (c->type == GGUF_TYPE_Q8_0 && n_assigned <= 4) {
        int nblk = c->n_ff / 32;
        for (int row = 0; row < c->dim; row++) {
            const block_q8_0 *dw_blocks = (const block_q8_0 *)(dw + (size_t)row * c->row_bytes);

            __m256 acc[4];
            for (int a = 0; a < n_assigned; a++)
                acc[a] = _mm256_setzero_ps();

            for (int bi = 0; bi < nblk; bi++) {
                __m256i wd = _mm256_loadu_si256((const __m256i *)dw_blocks[bi].qs);
                float wd_d = fp16_to_fp32_lookup(dw_blocks[bi].d);

                for (int a = 0; a < n_assigned; a++) {
                    const block_q8_0 *xq = (const block_q8_0 *)qx_bufs[a];
                    float qx_d = qx_d_arr[a][bi];
                    __m256i xx = _mm256_loadu_si256((const __m256i *)xq[bi].qs);

                    __m256i dot = moe_mul_sum_i8_avx2(xx, wd);
                    __m256 f = _mm256_cvtepi32_ps(dot);
                    __m256 dvec = _mm256_set1_ps(qx_d * wd_d);
                    acc[a] = _mm256_fmadd_ps(f, dvec, acc[a]);
                }
            }

            for (int a = 0; a < n_assigned; a++) {
                float result = hsum_avx(acc[a]);
                int t = assigned[a];
                size_t idx = (size_t)t * c->n_used * c->dim + (size_t)slots[a] * c->dim + row;
                c->down_out[idx] = result;
            }
        }
    } else {
        for (int a = 0; a < n_assigned; a++) {
            int t = assigned[a];
            int slot = slots[a];
            float *dout = c->down_out + (size_t)t * c->n_used * c->dim + (size_t)slot * c->dim;
            matmul_q8_seq(dout, qx_bufs[a], qx_d_arr[a], dw, c->n_ff, c->dim, c->type);
        }
    }
#else
    /* Non-AVX512/AVX2: use matmul_q8_seq for all weight types */
    for (int a = 0; a < n_assigned; a++) {
        int t = assigned[a];
        int slot = slots[a];
        float *dout = c->down_out + (size_t)t * c->n_used * c->dim + (size_t)slot * c->dim;
        matmul_q8_seq(dout, qx_bufs[a], qx_d_arr[a], dw, c->n_ff, c->dim, c->type);
    }
#endif
}

/* Threaded dispatch of the UNQUANTIZED GEMMs: F32/F16/BF16 weights.
 *
 * These all have act_fmt == ACT_FMT_F32 (no activation quantization), and
 * matmul_batch() used to call picolm_sgemm() once with ith=0, nth=1 -- i.e.
 * the entire GEMM ran on the calling thread with every pool worker asleep.
 * Measured on Spark-X2.6-1.7B-bf16 (Xeon Silver, 24 threads): prefill was
 * 9.5 tok/s and -j1 / -j24 were indistinguishable; the same model quantized
 * to Q8_0_R8 pre-fills at 447 tok/s. The kernels were never the problem --
 * sgemm_bf16_f32() is written for ith/nth slicing (JSTART/JEND over the
 * m-tile x n-tile space) and simply was never asked to use it.
 *
 * Same shape as qgemm_d_task: idx is both the work-slice id and the thread id
 * of the same-named pool dispatch, and picolm_sgemm() returns 0 *before*
 * touching C when the type/shape has no kernel, so a failed probe leaves the
 * output buffer clean for the caller's fallback. */
typedef struct {
    int m, n, k;
    const void *A; int lda;
    const float *B; int ldb;
    float *C; int ldc;
    gguf_type_t Atype;
    int nth;
    int failed;
    /* Optional pre-converted BF16 activation panel (see sgemm.h). When set and
     * the build has ARM BF16 FMA, every tile is computed by the bfdot kernel
     * instead of load-convert-FMA-f32; when the panel call declines, the task
     * falls back to the ordinary path transparently. */
    const void *panel;
} f32_gemm_ctx_t;

static void f32_gemm_task(int idx, void *ctxp) {
    f32_gemm_ctx_t *c = (f32_gemm_ctx_t *)ctxp;
    if (c->panel && picolm_sgemm_bf16_panel(c->m, c->n, c->k, c->A, c->lda,
                                            c->panel, c->C, c->ldc, idx, c->nth))
        return;
    if (!picolm_sgemm(c->m, c->n, c->k, c->A, c->lda, c->B, c->ldb, c->C, c->ldc,
                      (int)c->Atype, GGUF_TYPE_F32, idx, c->nth))
        c->failed = 1;
}

/* Build the BF16 activation panel (one row slice per thread, like the GEMM). */
typedef struct {
    void *panel;
    const float *B;
    int n, k, ldb, nth;
} bf16_panel_ctx_t;

static void bf16_panel_task(int idx, void *ctxp) {
    bf16_panel_ctx_t *c = (bf16_panel_ctx_t *)ctxp;
    picolm_sgemm_bf16_panel_build(c->panel, c->B, c->n, c->k, c->ldb, idx, c->nth);
}

/* GEMM threading context: dispatches picolm_sgemm_d via tensor_parallel_for.
 * Each worker thread gets a distinct idx (its ith), ensuring ALL output tiles
 * are computed. Without this, picolm_sgemm_d(..., ith=0, nth=16) would only
 * compute 1/16 of the output matrix. */
#if (defined(__AVX2__) && defined(__F16C__)) || defined(__ARM_NEON)
typedef struct {
    int m, n, k_blocks;
    const void *A; int lda;
    const block_q8_0 *B; int ldb;
    const float *B_d; int ldb_d;
    float *C; int ldc;
    int Atype;
    int nth;
    volatile int failed;   /* set by any task whose picolm_sgemm_d() returned 0 */
} qgemm_d_ctx_t;

/* Table-driven GEMM task wrapper: dispatches through type_info_t->fn_gemm with
 * correct per-thread ith/nth. Used by matmul_batch's GEMM_table path. */
typedef struct { int nrows, ncols, k; const void *w, *a; float *out; size_t bs;
                 type_gemm_fn fn; int nth;
                 /* Per-DISPATCH "someone computed something" flag. This used to
                  * be a single file-scope `static volatile int
                  * gemm_table_any_ok`, reset by the caller of every dispatch.
                  *
                  * That is only correct while exactly one dispatch is in
                  * flight. glm5_moe_ffn_batch_ep_any() breaks that: it issues
                  * matmul_batch() from INSIDE tensor_parallel_for worker tasks
                  * (one task per expert), so several matmul_batch calls run
                  * concurrently and each resets/reads the shared flag.
                  * DeepSeek V3's routed experts are IQ3_XXS with n_e in 2..3,
                  * which takes the GEMM_table path, so one expert's reset landed
                  * between another expert's writes and its gemm_table_check() --
                  * aborting with "fn_gemm returned 0" on a perfectly
                  * implemented kernel. Keeping the flag in the ctx makes it
                  * per-call by construction. */
                 volatile int any_ok; } gemm_table_ctx_t;

/* Set by any thread whose fn_gemm call did real work. See gemm_table_task.
 * Per-dispatch: belongs to gemm_table_ctx_t, not to the process. */

static void gemm_table_task(int idx, void *ctxp) {
    gemm_table_ctx_t *c = (gemm_table_ctx_t *)ctxp;
    /* nth is the DISPATCH size (set by the caller); the table fn_gemm kernels
     * partition ROWS across ith/nth (kq_best fallback: r0=ith*gpt over nrows;
     * iq6v_drive: groups=nrows/8; r4_gemm_generic: row groups; R8: row groups),
     * so nth may exceed ncols. The old clamp to ncols throttled small-batch
     * prefill GEMMs (e.g. DeepSeek dense layers, batch=6) to ncols threads. */
    int nth = c->nth;
    if (nth > c->nrows) nth = c->nrows;
    if (nth < 1) nth = 1;
    if (idx >= nth) return;
    int r = c->fn(c->nrows, c->ncols, c->k, c->w, c->a, c->out, c->bs, idx, nth);
    /* fn_gemm returning 0 means one of two things, and they must not be
     * conflated:
     *
     *  a) "not implemented for this build/shape" -- then nothing was computed
     *     and the output buffer is uninitialised, which produces
     *     plausible-looking garbage text. That must be fatal.
     *  b) "this thread has no columns/rows to process" -- the kernels split
     *     work as start_col = ncols*ith/nth, so with more threads than columns
     *     most threads legitimately get an empty range and return 0.
     *
     * The R4/R8 types reach this path at n_batch >= 1, so decode-shaped calls
     * like nrows=32 ncols=2 k=64 happen. Clamping above makes nth == ncols there
     * and all of them do work, but keep this check anyway: it is the guard that
     * stops a genuinely unimplemented kernel from silently producing garbage,
     * and it is what caught this bug (a CI case,
     * `./picolm models/stories260K-stuffed.gguf -p Once`).
     *
     * So: record that *someone* succeeded, and only abort at the end if no
     * thread did. */
    if (r != 0) c->any_ok = 1;
}

/* Called once after the dispatch completes; aborts if nothing was computed. */
static void gemm_table_check(const gemm_table_ctx_t *c, int nrows, int ncols, int k) {
    if (c->any_ok) return;
    fprintf(stderr,
            "FATAL: fn_gemm returned 0 (no implementation for this SIMD build).\n"
            "       nrows=%d ncols=%d k=%d nth=%d. Check the sgemm_*.c source.\n",
            nrows, ncols, k, pool_total_threads(1));
    abort();
}

/* Dual-matrix variant of gemm_table_task: two same-shaped GEMMs against ONE
 * activation buffer, in ONE tensor_parallel_for dispatch.
 *
 * Rationale (this is the FFN gate+up pair, ~50% of SSM prefill):
 * matmul_dual_batch has two fused paths, but both are unreachable for the
 * interleaved R4/R8 types (Q8_0_R8, Q4_0_R8, Q6_K_R4, ...) because those have
 * has_qgemm_d == 0 and has_dual_scalar_path == 0 in type_dispatch.c. Execution
 * therefore fell through to two independent matmul_batch() calls, which:
 *   - quantise the same n_batch x n activations TWICE, and
 *   - take two barrier dispatches instead of one.
 *
 * fn_gemm in the type table already implements those types correctly
 * (sgemm_q8_0_r8_q8_0_best and friends), so the fix is to drive fn_gemm twice
 * per thread from one dispatch, sharing the activation buffer and the barrier.
 * This deliberately goes through fn_gemm rather than picolm_sgemm_d, so it
 * covers any type with a table GEMM, not just R8.
 *
 * Both matrices must have identical nrows/ncols/k (true for gate+up).
 * Contract matches gemm_table_task: fn_gemm is responsible for the per-thread
 * row slice via (ith, nth); a 0 return is fatal here for the same reason.
 *
 * fn1 and fn2 are separate: the only requirement is that the two types share
 * the same act_fmt (so one quantised activation buffer serves both), NOT that
 * they resolve to the same kernel. Mixed pairs like Q2_K gate + Q4_K up are
 * common, and using fn1 for both sides silently runs the wrong dequantiser. */
typedef struct { int nrows, ncols, k; const void *w1, *w2, *a; float *out1, *out2;
                 size_t bs; type_gemm_fn fn1, fn2; int nth; } gemm_table_dual_ctx_t;

static void gemm_table_dual_task(int idx, void *ctxp) {
    gemm_table_dual_ctx_t *c = (gemm_table_dual_ctx_t *)ctxp;
    int nth = c->nth;
    int r1 = c->fn1(c->nrows, c->ncols, c->k, c->w1, c->a, c->out1, c->bs, idx, nth);
    int r2 = c->fn2(c->nrows, c->ncols, c->k, c->w2, c->a, c->out2, c->bs, idx, nth);
    if ((r1 == 0 || r2 == 0) && idx == 0) {
        fprintf(stderr,
                "FATAL: fn_gemm returned 0 in the fused dual path "
                "(no implementation for this SIMD build).\n"
                "       nrows=%d ncols=%d k=%d r1=%d r2=%d. Check the sgemm_*.c source.\n",
                c->nrows, c->ncols, c->k, r1, r2);
        abort();
    }
}

/* Convert+GEMM task for quant types that benefit from on-the-fly repacking
 * into a faster GEMM format (e.g., IQ2_K -> Q8_K_R8). Each invocation handles
 * a contiguous chunk of output rows: convert to scratch, then GEMM against
 * all activation columns. Called via tensor_parallel_for with idx = chunk. */
typedef void (*type_convert_fn)(int n, const void *vx, size_t bx, void *vy, int nrc_x);
typedef struct {
    int nrows, ncols, k;         /* GEMM dimensions (same as gemm_table_ctx_t) */
    const void *w;               /* original quantized weight matrix */
    const void *a;               /* quantized activations (Q8_K) */
    float *out;                  /* output [ncols x nrows], row-major per col */
    size_t bs;                   /* output stride (= nrows) */
    size_t row_bytes_src;        /* bytes per source weight row */
    int rows_per_chunk;          /* rows per convert+GEMM chunk (multiple of 8) */
    type_convert_fn convert_fn;  /* conversion function */
} gemm_convert_ctx_t;

static void gemm_convert_task(int idx, void *ctxp) {
    gemm_convert_ctx_t *c = (gemm_convert_ctx_t *)ctxp;
    int first = idx * c->rows_per_chunk;
    if (first >= c->nrows) return;
    int this_rows = c->rows_per_chunk;
    if (first + this_rows > c->nrows) this_rows = c->nrows - first;
    this_rows &= ~7;   /* round down to multiple of 8 (Q8_K_R8 interleave) */
    if (this_rows <= 0) return;
    /* Per-thread scratch buffer, grown on demand */
    static PICOLM_TLS void *tl_scratch = NULL;
    static PICOLM_TLS size_t tl_scratch_size = 0;
    size_t needed = (size_t)(this_rows / 8) * (c->k / 256) * sizeof(block_q8_k_r8);
    if (tl_scratch_size < needed) {
        free(tl_scratch);
        tl_scratch = malloc(needed);
        tl_scratch_size = needed;
    }
    if (!tl_scratch) return;
    /* Convert this chunk of rows from IQ2_K to Q8_K_R8 */
    const char *w_src = (const char *)c->w + (size_t)first * c->row_bytes_src;
    c->convert_fn(c->k, w_src, c->row_bytes_src, tl_scratch, this_rows);
    /* GEMM: this_rows x ncols x k into out[first..first+this_rows) */
    sgemm_q8_k_r8_q8_k_avx2(this_rows, c->ncols, c->k, tl_scratch, c->a,
                            c->out + first, c->bs, 0, 1);
}

static void qgemm_d_task(int idx, void *ctxp) {
    qgemm_d_ctx_t *c = (qgemm_d_ctx_t *)ctxp;
    int ok = picolm_sgemm_d(c->m, c->n, c->k_blocks, c->A, c->lda,
                   c->B, c->ldb, c->B_d, c->ldb_d,
                   c->C, c->ldc, c->Atype, idx, c->nth);
    /* If picolm_sgemm_d returns 0 here, the output buffer C is partially
     * uninitialized. This should not happen because the caller checks
     * PICOLM_SGEMM=0 before entering this path. */
    if (!ok) {
        c->failed = 1;   /* callers that can fall back check this */
        if (idx == 0)
            fprintf(stderr, "WARN: qgemm_d_task returned 0 (m=%d n=%d k=%d)\n",
                    c->m, c->n, c->k_blocks);
    }
}


/* Dual-matrix GEMM task: fuses two same-shape GEMMs (e.g. FFN gate + up)
 * into one tensor_parallel_for dispatch to halve barrier overhead.
 * Thread idx in [0, nth) -> matrix A1/C1, idx in [nth, 2*nth) -> A2/C2. */
typedef struct {
    int m, n, k_blocks;
    const void *A1, *A2; int lda;
    const block_q8_0 *B; int ldb;
    const float *B_d; int ldb_d;
    float *C1, *C2; int ldc;
    int Atype1, Atype2, nth;
} qgemm_d_dual_ctx_t;

static void qgemm_d_dual_task(int idx, void *ctxp) {
    qgemm_d_dual_ctx_t *c = (qgemm_d_dual_ctx_t *)ctxp;
    /* Each thread processes the same row range [idx*m/nth, (idx+1)*m/nth)
     * for BOTH matrices sequentially. This ensures both GEMMs complete
     * before the barrier, using all threads for both halves. */
    int ok1 = picolm_sgemm_d(c->m, c->n, c->k_blocks, c->A1, c->lda,
                   c->B, c->ldb, c->B_d, c->ldb_d,
                   c->C1, c->ldc, c->Atype1, idx, c->nth);
    int ok2 = picolm_sgemm_d(c->m, c->n, c->k_blocks, c->A2, c->lda,
                   c->B, c->ldb, c->B_d, c->ldb_d,
                   c->C2, c->ldc, c->Atype2, idx, c->nth);
    if ((!ok1 || !ok2) && idx == 0)
        fprintf(stderr, "WARN: qgemm_d_dual_task returned 0\n");
}

/* Non-delta GEMM worker: dispatches picolm_sgemm with Btype=Q8_0.
 *
 * TODO: This worker routes to sgemm_q4_q8_neon/sgemm_q5_q8_neon which are SLOWER
 * than the delta path. Only used when PICOLM_NEON_Q4=nondelta. The delta path
 * (qgemm_d_task -> picolm_sgemm_d) is the default and fastest on basic NEON. */
typedef struct {
    int m, n, k_blocks;
    const void *A; int lda;
    const void *B; int ldb;
    float *C; int ldc;
    int Atype, Btype;
    int nth;
} sgemm_q8_ctx_t;

static void sgemm_q8_worker(int idx, void *ctxp) {
    sgemm_q8_ctx_t *c = (sgemm_q8_ctx_t *)ctxp;
    int ok = picolm_sgemm(c->m, c->n, c->k_blocks, c->A, c->lda,
                 c->B, c->ldb, c->C, c->ldc,
                 c->Atype, c->Btype, idx, c->nth);
    if (!ok && idx == 0) {
        fprintf(stderr, "WARN: sgemm_q8_worker returned 0 (m=%d n=%d k=%d) -- output may be garbage\n",
                c->m, c->n, c->k_blocks);
    }
}
#endif /* AVX2+F16C || ARM NEON for qgemm_d_ctx_t / sgemm_q8_ctx_t */

/* Q4_K GEMM worker (AVX2+F16C/AVX1 or ARM NEON) */
#if (defined(__AVX2__) && defined(__F16C__)) || defined(__AVX__) || defined(__ARM_NEON)
typedef struct {
    int m, n, k_blocks_q4k;
    const void *A; int lda_q4k;
    const void *B; int ldb_q8k;
    float *C; int ldc;
    int nth;
} q4k_gemm_ctx_t;

static void q4k_gemm_task(int idx, void *ctxp) {
    q4k_gemm_ctx_t *c = (q4k_gemm_ctx_t *)ctxp;
    picolm_sgemm_d_q4k(c->m, c->n, c->k_blocks_q4k, c->A, c->lda_q4k,
                       c->B, c->ldb_q8k, c->C, c->ldc, idx, c->nth);
}
#endif /* AVX2+F16C || AVX1 || ARM_NEON for q4k_gemm_ctx_t */

#if defined(__AVX2__)
typedef struct {
    int m, n, k_blocks_q4xs;
    const void *A; int lda_q4xs;
    const void *B; int ldb_q8k;
    float *C; int ldc;
    int nth;
} iq4xs_gemm_ctx_t;

static void iq4xs_gemm_task(int idx, void *ctxp) {
    iq4xs_gemm_ctx_t *c = (iq4xs_gemm_ctx_t *)ctxp;
    picolm_sgemm_d_iq4xs(c->m, c->n, c->k_blocks_q4xs, c->A, c->lda_q4xs,
                         c->B, c->ldb_q8k, c->C, c->ldc, idx, c->nth);
}
#endif /* AVX2 for iq4xs_gemm_ctx_t */

static int picolm_sgemm_disabled_tensor(void) {
    static int checked = 0, disabled = 0;
    if (!checked) {
        const char *sv = getenv("PICOLM_SGEMM");
        disabled = sv && (sv[0] == '0' || (sv[0] == 'f' && sv[1] == 'a'));
        checked = 1;
    }
    return disabled;
}

/* qgemm_q4r8_ctx_t: used by both AVX2 and NEON GEMM task wrappers.
 * Must be defined outside #if PICOLM_AVX2 for NEON-only builds. */
typedef struct {
    int nr, nc, k;
    const void *w;
    const void *abuf;
    float *out;
    size_t bs;
} qgemm_q4r8_ctx_t;

#if defined(PICOLM_AVX2)
typedef struct {
    int nr, nc, k;
    const void *w;
    const void *abuf;
    float *out;
    size_t bs;
} qgemm_q4x8_ctx_t;

typedef struct {
    int nr, nc, k;
    const void *w;
    const void *abuf;
    float *out;
    size_t bs;
} qgemm_q4ix8_ctx_t;

static void qgemm_q4x8_task(int idx, void *ctxp) {
    qgemm_q4x8_ctx_t *c = (qgemm_q4x8_ctx_t *)ctxp;
    if (!picolm_sgemm_disabled_tensor()) {
        int nth = pool_total_threads(1);
        sgemm_q4_0x8_q8_0x4(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
    }
    /* If SGEMM disabled, output buffer is left untouched. Caller must
     * handle fallback. The Q4_0_8_8 dispatch in matmul_batch should
     * not be reached when PICOLM_SGEMM=0 (guarded at entry). */
}

/* Q4I_0_8_8 task (struct now in PICOLM_AVX2 block above) */
static void qgemm_q4ix8_task(int idx, void *ctxp) {
    qgemm_q4ix8_ctx_t *c = (qgemm_q4ix8_ctx_t *)ctxp;
    if (!picolm_sgemm_disabled_tensor()) {
        int nth = pool_total_threads(1);
        sgemm_q4i_0x8_q8_0x4(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
    }
}

/* Q4_0_R8 tiled GEMM task (Q8_2 activations with precomputed sum) */
static void qgemm_q4r8_task(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_q4_0_r8_q8_2_avx2(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* Q8_K_R8 tiled GEMM task (Q8_K activations, sign trick) */
static void qgemm_q8kr8_task(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_q8_k_r8_q8_k_avx2(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* IQ2_K_R4 tiled GEMM task (Q8_K activations, LUT dequant) */
static void qgemm_iq2kr4_task(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq2_k_r4_q8_k_avx2(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* IQ3_K_R4 tiled GEMM task (Q8_K activations, LUT dequant) */
static void qgemm_iq3kr4_task(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq3_k_r4_q8_k_avx2(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* IQ4_K_R4 tiled GEMM task (Q8_K activations, LUT dequant) */
static void qgemm_iq4kr4_task(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq4_k_r4_q8_k_avx2(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* Q4_K_R4 tiled GEMM task (Q8_K activations, raw 4-bit + bias correction) */
static void qgemm_q4kr4_task(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_q4_k_r4_q8_k_avx2(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* Q6_K_R4 tiled GEMM task (Q8_K activations, bsums bias correction) */
static void qgemm_q6kr4_task(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_q6_k_r4_q8_k(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* IQ6_K plain GEMM task (Q8_K activations, decode-once + sign trick) */
static void qgemm_iq6k_task(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq6_k_q8_k_avx2(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}
#endif /* PICOLM_AVX2 */

#ifdef PICOLM_NEON
/* NEON GEMM task wrappers */
static void qgemm_iq2kr4_task_neon(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq2_k_r4_q8_k_neon(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* Plain IQ2_K NEON GEMM task wrapper */
static void qgemm_iq2k_task_neon(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq2_k_q8_k_neon(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* Plain IQ3_K NEON GEMM task wrapper */
static void qgemm_iq3k_task_neon(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq3_k_q8_k_neon(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* Plain IQ4_K NEON GEMM task wrapper */
static void qgemm_iq4k_task_neon(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq4_k_q8_k_neon(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* Q8_K_R8 NEON GEMM task wrapper */
static void qgemm_q8kr8_task_neon(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_q8_k_r8_q8_k_neon(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}

/* IQ6_K plain NEON GEMM task wrapper */
static void qgemm_iq6k_task_neon(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq6_k_q8_k_neon(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}
#endif /* PICOLM_NEON */

/* Plain IQ4_K AVX2 GEMM task wrapper (outside NEON block) */
#if defined(PICOLM_AVX2)
static void qgemm_iq4k_task_avx2(int idx, void *ctxp) {
    qgemm_q4r8_ctx_t *c = (qgemm_q4r8_ctx_t *)ctxp;
    int nth = pool_total_threads(1);
    sgemm_iq4_k_q8_k_avx2(c->nr, c->nc, c->k, c->w, c->abuf, c->out, c->bs, idx, nth);
}
#endif

/* Profiling: per-path timing for matmul_batch (PICOLM_PROFILE=1) */
#ifdef _MSC_VER
#include <windows.h>
static inline double picolm_now(void) {
    static double freq = 0;
    if (!freq) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); freq = (double)f.QuadPart; }
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (double)t.QuadPart / freq;
}
#else
#include <time.h>
static inline double picolm_now(void) {
#ifdef CLOCK_MONOTONIC
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}
#endif
static double prof_f32_gemm, prof_q8_d, prof_q4_d, prof_q5_d, prof_scalar_par, prof_scalar_seq, prof_other;
static int    cnt_f32_gemm, cnt_q8_d, cnt_q4_d, cnt_q5_d, cnt_scalar_par, cnt_scalar_seq, cnt_other;
static int    prof_active;
/* Shape histogram for f32_gemm calls (debug: find hot shapes) */
static struct { int d, n, nb; double t; } f32_shapes[64];
static int f32_shapes_n;
static void prof_shape_add(int d, int n, int n_batch, double dt) {
    for (int i = 0; i < f32_shapes_n; i++)
        if (f32_shapes[i].d == d && f32_shapes[i].n == n && f32_shapes[i].nb == n_batch) {
            f32_shapes[i].t += dt; return;
        }
    if (f32_shapes_n < 64) {
        f32_shapes[f32_shapes_n].d = d; f32_shapes[f32_shapes_n].n = n;
        f32_shapes[f32_shapes_n].nb = n_batch; f32_shapes[f32_shapes_n].t = dt;
        f32_shapes_n++;
    }
}
static void prof_print(void) {
    double total = prof_f32_gemm + prof_q8_d + prof_q4_d + prof_q5_d + prof_scalar_par + prof_scalar_seq + prof_other;
    if (total < 0.001) return;
    fprintf(stderr, "\n=== matmul_batch profile (total %.1fms) ===\n", total*1000);
    #define P(l,v,n) if(n) fprintf(stderr, "  %16s: %4d calls %7.1fms %5.1f%%\n", l, n, v*1000, v/total*100)
    P("f32_gemm", prof_f32_gemm, cnt_f32_gemm);
    P("neon_q4_d", prof_q4_d, cnt_q4_d);
    P("neon_q5_d", prof_q5_d, cnt_q5_d);
    P("neon_q8_d", prof_q8_d, cnt_q8_d);
    P("scalar_par", prof_scalar_par, cnt_scalar_par);
    P("scalar_seq", prof_scalar_seq, cnt_scalar_seq);
    P("other", prof_other, cnt_other);
    fprintf(stderr, "===========================================\n");
    #undef P
    fprintf(stderr, "=== f32_gemm shape histogram ===\n");
    for (int i = 0; i < f32_shapes_n; i++)
        fprintf(stderr, "  d=%5d n=%5d batch=%5d: %8.1fms\n",
                f32_shapes[i].d, f32_shapes[i].n, f32_shapes[i].nb, f32_shapes[i].t*1000);
}

/* Forward decls for R8/R4 scalar worker tasks (defined after matmul_dual_batch). */
typedef struct { const void *W; float *out; const float *x; int n; int d; int d8; int ng; int n_batch; size_t rb; size_t block_stride; } q8kr8_batch_ctx_t;
typedef struct { const void *W; float *out; const float *x; int n; int d; int d8; int ng; int n_batch; size_t rb; size_t block_stride; } q4r8_batch_ctx_t;
typedef struct { float *out1; const void *W1; gguf_type_t qtype1; size_t rb1; float *out2; const void *W2; gguf_type_t qtype2; size_t rb2; const float *x; int n; int d; int d8; int ng; int n_batch; } r8_dual_ctx_t;
typedef struct { float *out1; const void *W1; gguf_type_t qtype1; int is_r4_1; float *out2; const void *W2; gguf_type_t qtype2; int is_r4_2; const float *x; int n; int d; int n_batch; size_t rb1; size_t rb2; } r4_scalar_dual_ctx_t;
static void q8kr8_batch_task(int idx, void *cp);
static void q4r8_batch_task(int idx, void *cp);
static void r8_dual_task(int idx, void *cp);
static void r4_scalar_dual_task(int idx, void *cp);
static void matmul_batch_scalar_threaded(float *out, const float *x, int n_batch, const void *W, int n, int d, gguf_type_t qtype, size_t rb);

/* ---- Table-driven matmul_batch (replaces ~2200 lines of if-else chains) ---- */

void matmul_batch(float *out, const float *x, int n_batch,
                   const void *W, int n, int d, gguf_type_t qtype) {
    /* Prevent nested pool dispatch: same issue as matmul() above. */
    int ntl = tl_in_parallel ? 1 : n_threads;
    /* Types without GEMM or qgemm_d support fall through to the threaded
     * worker path below, which uses fn_gemv per-row dispatch. */
    const type_info_t *ti_check = typeinfo(qtype);
    if (!ti_check) {
        fprintf(stderr, "ERROR: matmul_batch unknown qtype %d\n", qtype);
        memset(out, 0, (size_t)n_batch * d * sizeof(float));
        return;
    }

    static int init;
    if (!init && getenv("PICOLM_PROFILE")) { init = 1; prof_active = 1; atexit(prof_print); }
    double t0 = prof_active ? picolm_now() : 0;
    static const char *_dispatch_env = NULL;
    if (!_dispatch_env) _dispatch_env = getenv("PICOLM_DISPATCH");
    #define __DISPATCH_UNIQ_N(x, y) x##y
    #define __DISPATCH_UNIQ(x, y) __DISPATCH_UNIQ_N(x, y)
    #define DISPATCH(fmt) do { static int __DISPATCH_UNIQ(_d, __LINE__); if (_dispatch_env && !__DISPATCH_UNIQ(_d, __LINE__)) { __DISPATCH_UNIQ(_d, __LINE__)=1; fprintf(stderr, "DISPATCH matmul_batch: d=%d n=%d batch=%d qtype=%d -> " fmt "\n", d, n, n_batch, qtype); } } while(0)

    if (!W) {
        static int null_warn;
        if (!null_warn) {
            fprintf(stderr, "WARN: matmul_batch NULL weight (n=%d d=%d batch=%d qtype=%d) -> zero output\n", n, d, n_batch, qtype);
            null_warn = 1;
        }
        if (out) memset(out, 0, (size_t)n_batch * d * sizeof(float));
        DISPATCH("NULL (zero-filled)");
        return;
    }
#ifdef PICOLM_GPU
    if (gpu_tensor && n_batch > 0 && d > 0 && n > 0 && !getenv("PICOLM_PREFILL_CPU") && !getenv("PICOLM_SSM_PREFILL_CPU")) {
        gpu_assert_orchestrator("matmul_batch GPU dispatch");
        if (picolm_gpu_w4a16_matmul(gpu_tensor, out, x, n_batch, gpu_device)) {
            static int gpu_batch_count = 0;
            if (gpu_batch_count++ == 0) fprintf(stderr, "INFO: GPU WMMA batch matmul active\n");
            DISPATCH("GPU_WMMA");
            return;
        }
        if (picolm_gpu_matmul(gpu_tensor, out, x, n_batch, gpu_device)) {
            DISPATCH("GPU_host");
            return;
        }
    }
    static int reg_min = 0;
    if (!reg_min) { const char *e = getenv("PICOLM_GPU_BATCH_MIN"); reg_min = e && atoi(e) > 0 ? atoi(e) : 16; }
    if (!gpu_tensor && gpu_reg_n && n_batch >= reg_min && d > 0 && n > 0 && !tl_in_parallel && gpu_is_orchestrator()) {
        gpu_reg_t *e = gpu_reg_find(W, 0);
        if (e && !e->failed && !e->no_batch) {
            if (!e->t) {
                if (picolm_gpu_tensor_upload((void **)&e->t, W, qtype, n, d, e->dev)) { e->n = n; e->d = d; }
                else { e->t = NULL; e->failed = 1; }
            }
            if (e->t && e->n == n && e->d == d) {
                if (picolm_gpu_matmul(e->t, out, x, n_batch, e->dev)) { DISPATCH("GPU_registry"); return; }
                e->no_batch = 1;
            }
        }
    }
#endif
    /* Batch of one IS a decode step: hand it to matmul().
     *
     * Every kernel below is chosen for amortising one weight pass over several
     * activation columns; with n_batch==1 there is nothing to amortise and the
     * decisions invert:
     *   - the table GEMM is gated on n_batch >= 2 (or an interleaved type), so
     *     plain types drop into the per-row threaded_worker,
     *   - the qgemm_d path is gated on n_batch >= 2 as well,
     *   - the F32 branch above sends it to the *serial* vec_dot loop.
     * matmul() is the tuned single-token path: fn_gemv per row plus dynamic
     * chunk stealing, and it is the path the decode loop -- i.e. the reference
     * implementation every batching change is validated against -- already
     * uses. Both sides call the same fn_gemv on the same activation layout
     * (quant_activations_ex with amax deltas, appended after the blocks), so
     * this is bit-identical: per-row dots do not depend on how the rows are
     * partitioned across threads.
     *
     * This matters in practice: the server's checkpoint-driven prefill chunks
     * at n_prompt - tail_offset, which leaves a 1-token tail chunk on every
     * request, and GLM-5's batched prefill issues ~150 matmul_batch calls per
     * layer. Those used to cost 441 ms/token through threaded_worker instead
     * of 269 ms through the decode path.
     * (PICOLM_NO_BATCH1_MATMUL=1 restores the old dispatch for A/B testing.) */
    if (n_batch == 1) {
        static int batch1_off = -1;
        if (batch1_off < 0) batch1_off = getenv("PICOLM_NO_BATCH1_MATMUL") ? 1 : 0;
        if (!batch1_off) {
            matmul(out, x, W, n, d, qtype);
            DISPATCH("batch1->matmul");
            return;
        }
    }

    const type_info_t *ti = typeinfo(qtype);
    size_t row_bytes = gguf_type_row_size(qtype, n);
    const char *wptr = (const char *)W;

    /* F32/F16/BF16: tiled GEMM, threaded across the pool.
     *
     * The kernels slice the (m-tile x n-tile) work space by ith/nth, so all
     * we have to do is hand each worker its own idx. Probing support and
     * running the work are the same call: picolm_sgemm() returns 0 before
     * writing anything when the type/shape has no kernel, so `failed` means
     * "nothing was computed" and the vec_dot fallback below is safe.
     *
     * Never dispatch more slices than there are output columns: the kernels
     * split the column space as xt*ith/nth, so nth > ncols leaves *every*
     * thread with an empty range instead of just the surplus ones (same trap
     * gemm_table_task documents for fn_gemm). */
    if (!ti || ti->act_fmt == ACT_FMT_F32) {
        int nth = ntl > 1 ? pool_total_threads(ntl) : 1;
        if (nth > n_batch) nth = n_batch;
        if (nth < 1) nth = 1;
        if (nth > 1) {
            /* BF16 weights on a core with ARM BF16 FMA: converting the whole
             * activation block to bf16 once and sharing it across all thread
             * tiles is 1.28x faster than convert-then-f32-FMA, but converting
             * per k-step inside the kernel is SLOWER than not doing it at all
             * (see the panel notes in sgemm.h). The panel is cached scratch, so
             * steady-state prefill does no allocation.
             * Panel == NULL whenever the build/CPU/shape cannot use it, in which
             * case f32_gemm_task falls straight through to the plain path. */
            void *panel = NULL;
            static int panel_off = -1;
            if (panel_off < 0) panel_off = getenv("PICOLM_NO_BF16_PANEL") ? 1 : 0;
            if (qtype == GGUF_TYPE_BF16 && !panel_off) {
                size_t pbytes = picolm_sgemm_bf16_panel_bytes(n_batch, n);
                if (pbytes) {
                    /* Per-thread, like act_scratch above: the MoE expert
                     * tasks call matmul_batch() concurrently. */
                    static PICOLM_TLS void *bf16_panel = NULL;
                    static PICOLM_TLS size_t bf16_panel_size = 0;
                    if (pbytes > bf16_panel_size) {
                        void *np = realloc(bf16_panel, pbytes);
                        if (np) { bf16_panel = np; bf16_panel_size = pbytes; }
                    }
                    if (bf16_panel && bf16_panel_size >= pbytes) {
                        bf16_panel_ctx_t pctx = { bf16_panel, x, n_batch, n, n, nth };
                        tensor_parallel_for(nth, bf16_panel_task, &pctx);
                        panel = bf16_panel;
                    }
                }
            }
            f32_gemm_ctx_t fctx = {
                .m = d, .n = n_batch, .k = n,
                .A = wptr, .lda = n,
                .B = x, .ldb = n,
                .C = out, .ldc = d,
                .Atype = qtype, .nth = nth, .failed = 0,
                .panel = panel,
            };
            /* Label the region for PICOLM_THREAD_PROF: one task function serves
             * every projection, so without this the table lumps FFN and attention
             * GEMMs of different shapes into one meaningless row. */
            char lbl[160];
            snprintf(lbl, sizeof lbl, "gemm %s%s d=%d n=%d k=%d",
                     qtype_short_name(qtype), panel ? "+bfdot" : "", d, n_batch, n);
            tensor_set_region_label(lbl);
            tensor_parallel_for(nth, f32_gemm_task, &fctx);
            tensor_set_region_label(NULL);
            if (!fctx.failed) {
                if (prof_active) { double dt = picolm_now()-t0; prof_f32_gemm+=dt; cnt_f32_gemm++;
                    prof_shape_add(d, n, n_batch, dt); }
                DISPATCH("SGEMM_F32_threaded");
                return;
            }
            DISPATCH("SGEMM_F32_threaded_failed");
        } else if (picolm_sgemm(d, n_batch, n, wptr, n, x, n, out, d, qtype, GGUF_TYPE_F32, 0, 1)) {
            if (prof_active) { double dt = picolm_now()-t0; prof_f32_gemm+=dt; cnt_f32_gemm++;
                prof_shape_add(d, n, n_batch, dt); }
            DISPATCH("SGEMM_F32");
            return;
        }
        /* Fall back to generic vec_dot (also when nested, to avoid pool corruption).
         * n_batch <= 4 used to short-circuit here even for large d, which sent
         * e.g. a 4096x4096 BF16 projection of 4 tokens through one thread. The
         * threshold now only applies when d is too small to be worth threading. */
        if (ntl <= 1 || d < matmul_min_rows) {
            for (int b = 0; b < n_batch; b++)
                for (int i = 0; i < d; i++)
                    out[b * d + i] = vec_dot(wptr + (size_t)i * row_bytes, x + (size_t)b * n, n, qtype);
            DISPATCH("vec_dot_F32");
            return;
        }
        /* Threaded F32 */
        int nt = pool_total_threads(ntl);
        int want = ntl < nt ? ntl : nt;
        int active = pool_assign_rows(0, want, d);
        for (int t = 0; t < active; t++) {
            pool_tasks[t].out = out; pool_tasks[t].x = x;
            pool_tasks[t].x_d = NULL; pool_tasks[t].W = wptr;
            pool_tasks[t].row_bytes = row_bytes; pool_tasks[t].n = n;
            pool_tasks[t].d = d; pool_tasks[t].qtype = qtype;
            pool_tasks[t].n_batch = n_batch; pool_tasks[t].x_is_q8k = 0;
        }
        pool_clear_unused(active, nt);
        pool_init(nt); pool_wake(nt);
        matmul_worker_dyn(&pool_tasks[0]);
        pool_wait(nt);
        DISPATCH("threaded_F32");
        return;
    }

    /* Quantized path: try GEMM first, then fall back to threaded worker.
     * Use a persistent scratch buffer to avoid malloc/free per call.
     *
     * These MUST be per-thread. matmul_batch() serialises its own pool
     * dispatch when called from inside one (tl_in_parallel, above), but the
     * buffer is still shared state: glm5_moe_ffn_batch_ep_any() dispatches
     * one matmul_batch() per expert from tensor_parallel_for worker tasks,
     * so N experts quantised their activations into this ONE buffer
     * concurrently. Whoever lost the race computed its expert against another
     * expert's activations -- silently, with no crash, which is exactly the
     * garbage output it produced on DeepSeek V3. matmul()'s mm_scratch below
     * was already PICOLM_TLS for the same reason; this one was missed. */
    static PICOLM_TLS void *act_scratch = NULL;
    static PICOLM_TLS size_t act_scratch_size = 0;
    /* Over-allocate for any activation format: Q8_0 is 34 bytes/32 vals, Q8_K is 260 bytes/256 vals.
     * Q8_K is the largest common format: 256 * (sizeof(block_q8_K)) / 256 + delta = ~264 bytes per 256 values.
     * Use a generous upper bound: n_batch * n * 2 bytes (covers all quant formats). */
    size_t act_need = (size_t)n_batch * (size_t)n * 2 + 4096;
    if (act_need > act_scratch_size) {
        free(act_scratch);
        act_scratch = malloc(act_need);
        act_scratch_size = act_need ? act_need : 1;
    }
    /* use_amax_deltas MUST match matmul(), which passes 1. The Q8_0 activation
     * format carries a per-32-block fp32 delta alongside the int8 quants, and the
     * two delta flavours are not interchangeable:
     *   amax    (1): delta = amax/127, exact for the quantizer used here
     *   fp16 rt (0): delta = value that survived an fp16 round-trip
     * Passing 0 here made every Q8_0 projection in a batched prefill disagree
     * with the same row computed by matmul() by ~1.3e-4 relative while IQ6_K
     * (Q8_K activations, no deltas) matched exactly. That split is what made
     * GLM-5's batched prefill diverge from the per-token path: layer 0 was
     * clean for IQ6_K tensors and wrong for Q8_0 ones. */
    quant_buf_t qb = quant_activations_ex(qtype, x, n_batch, n, act_scratch, act_scratch_size, 1);
    if (!qb.qbuf) {
        /* Allocation failed: generic vec_dot fallback */
        for (int b = 0; b < n_batch; b++)
            for (int i = 0; i < d; i++)
                out[b * d + i] = vec_dot(wptr + (size_t)i * row_bytes, x + (size_t)b * n, n, qtype);
        DISPATCH("vec_dot_fallback");
        return;
    }

    /* IQ2_K -> Q8_K_R8 conversion GEMM for large batches (prefill).
     * ik_llama.cpp-style: each thread converts a chunk of IQ2_K rows into a
     * thread-local scratch buffer (Q8_K_R8 interleaved), then immediately GEMMs
     * those rows against all n_batch activation columns. The scratch is reused
     * for the next chunk, so memory overhead is bounded by chunk_size * row_size.
     * The expensive IQ2_K LUT decode is amortized over n_batch columns. */
#if defined(__AVX2__) && defined(__F16C__)
    static int iq2k_r8_minbatch = -1;
    if (iq2k_r8_minbatch < 0)
        iq2k_r8_minbatch = getenv("PICOLM_IQ2K_R8_MINBATCH") ? atoi(getenv("PICOLM_IQ2K_R8_MINBATCH")) : 64;
    if (qtype == GGUF_TYPE_IQ2_K && n_batch >= iq2k_r8_minbatch && n % 256 == 0 && d % 8 == 0) {
        int nth = pool_total_threads(1);
        /* Split rows across threads; each chunk must be a multiple of 8 */
        int rows_per_chunk = ((d / nth) & ~7);
        if (rows_per_chunk < 8) rows_per_chunk = 8;
        int nchunks = (d + rows_per_chunk - 1) / rows_per_chunk;
        gemm_convert_ctx_t ctx = { d, n_batch, n, W, qb.qbuf, out, (size_t)d,
                                   (size_t)row_bytes, rows_per_chunk,
                                   (type_convert_fn)convert_iq2_k_to_q8_k_r8 };
        tensor_parallel_for(nchunks, gemm_convert_task, &ctx);
        DISPATCH("IQ2K_R8_convert_gemm");
        free_quant_buf(&qb, NULL);
        return;
    }
#endif

    /* Try tiled GEMM if available for this type.
     * Must use tensor_parallel_for to dispatch with correct ith/nth per thread. */
#if (defined(__AVX2__) && defined(__F16C__)) || defined(__ARM_NEON)
    /* Lowered from n_batch >= 4 to n_batch >= 2: the table fn_gemm kernels
     * (e.g. sgemm_iq6_k_q8_k_best -> sgemm_iq6_k_q8_k_avx2) tile at 1 row x 2
     * columns and are still faster than the per-row GEMV threaded_worker path
     * even at batch=2. The MoE FFN frequently hits n_e in [2..3], and the old
     * threshold of 4 forced those through threaded_worker which decodes every
     * weight row independently with no tile amortization.
     *
     * R4 types (rows_per_block > 1) are allowed at n=1 as before: their
     * interleave already provides multiple rows per kernel call. */
    if (ti->fn_gemm && (n_batch >= 2 || (ti->rows_per_block > 1 && n_batch >= 1))) {
        /* Row-partitioned kernels: use the full pool (see gemm_table_task). */
        int nth = n_threads;
        /* Use a task wrapper that passes the table's fn_gemm with correct ith */
        gemm_table_ctx_t ctx = { d, n_batch, n, W, qb.qbuf, out, d, ti->fn_gemm, nth, 0 };
        tensor_parallel_for(nth, gemm_table_task, &ctx);
        gemm_table_check(&ctx, d, n_batch, n);
        DISPATCH("GEMM_table");
        free_quant_buf(&qb, NULL);
        return;
    }
#endif

    /* Q4_K GEMM: uses picolm_sgemm_d_q4k via q4k_gemm_task */
#if (defined(__AVX2__) && defined(__F16C__)) || defined(__ARM_NEON)
    if (qtype == GGUF_TYPE_Q4_K && n_batch >= 8 && n % 256 == 0 && d >= 4) {
        int k_blocks = n / 256;
        int nth = pool_total_threads(1);
        q4k_gemm_ctx_t ctx4k = {
            .m = d, .n = n_batch, .k_blocks_q4k = k_blocks,
            .A = W, .lda_q4k = k_blocks,
            .B = qb.qbuf, .ldb_q8k = k_blocks,
            .C = out, .ldc = d, .nth = nth,
        };
        tensor_parallel_for(nth, q4k_gemm_task, &ctx4k);
        DISPATCH("Q4_K_GEMM_d");
        free_quant_buf(&qb, NULL);
        return;
    }
#endif

    /* IQ4_XS GEMM: uses picolm_sgemm_d_iq4xs via iq4xs_gemm_task */
#if defined(__AVX2__)
    if (qtype == GGUF_TYPE_IQ4_XS && n_batch >= 2 && n % 256 == 0 && d >= 4) {
        int k_blocks = n / 256;
        int nth = pool_total_threads(1);
        iq4xs_gemm_ctx_t ctxxs = {
            .m = d, .n = n_batch, .k_blocks_q4xs = k_blocks,
            .A = W, .lda_q4xs = k_blocks,
            .B = qb.qbuf, .ldb_q8k = k_blocks,
            .C = out, .ldc = d, .nth = nth,
        };
        tensor_parallel_for(nth, iq4xs_gemm_task, &ctxxs);
        DISPATCH("IQ4_XS_GEMM_d");
        free_quant_buf(&qb, NULL);
        return;
    }
#endif

    /* Try qgemm_d for standard Q8_0-activation types */
#if (defined(__AVX2__) && defined(__F16C__)) || defined(__ARM_NEON)
    if (ti->has_qgemm_d && n_batch >= 2) {
        /* picolm_sgemm_d handles Q8_0/Q4_0/IQ4_NL with pre-quantized activations.
         * Must use tensor_parallel_for to dispatch with correct ith/nth. */
        int nb = n / 32;
        int nth = pool_total_threads(n_threads);
        qgemm_d_ctx_t ctx = {
            .m = d, .n = n_batch, .k_blocks = nb,
            .A = W, .lda = n / 32,
            .B = (const block_q8_0 *)qb.qbuf, .ldb = nb,
            .B_d = qb.dbuf, .ldb_d = nb,
            .C = out, .ldc = d,
            .Atype = qtype, .nth = nth, .failed = 0,
        };
        /* Profile label, e.g. "gemm Q8_0 d=6656 n=103 k=2048": qgemm_d_task is shared
         * by every projection, so without this the PICOLM_THREAD_PROF table would lump
         * the QKV, o_proj, gate, up and down GEMMs into one meaningless row.
         * thprof_strdup() copies it, so a stack buffer is fine here. */
        char lbl[160];
        snprintf(lbl, sizeof lbl, "gemm %s d=%d n=%d k=%d", qtype_short_name(qtype), d, n_batch, n);
        tensor_set_region_label(lbl);
        tensor_parallel_for(nth, qgemm_d_task, &ctx);
        tensor_set_region_label(NULL);
        if (!ctx.failed) {
            DISPATCH("qgemm_d");
            free_quant_buf(&qb, NULL);
            return;
        }
        DISPATCH("qgemm_d_failed");
    }
#endif

    /* Threaded worker fallback */
    {
        int nt = pool_total_threads(ntl);
        int want = ntl < nt ? ntl : nt;
        int active = pool_assign_rows(0, want, d);
        for (int t = 0; t < active; t++) {
            pool_tasks[t].out = out;
            pool_tasks[t].x = (const float *)qb.qbuf;
            pool_tasks[t].x_d = qb.dbuf;
            pool_tasks[t].W = wptr;
            pool_tasks[t].row_bytes = row_bytes;
            pool_tasks[t].n = n;
            pool_tasks[t].d = d;
            pool_tasks[t].qtype = qtype;
            pool_tasks[t].n_batch = n_batch;
            pool_tasks[t].x_is_q8k = (ti->act_fmt == ACT_FMT_Q8_K) ? 1 : 0;
        }
        pool_clear_unused(active, nt);
        pool_init(nt); pool_wake(nt);
        matmul_worker_dyn(&pool_tasks[0]);
        pool_wait(nt);
    }
    free_quant_buf(&qb, NULL);
    DISPATCH("threaded_worker");
    #undef DISPATCH
    #undef __DISPATCH_UNIQ
    #undef __DISPATCH_UNIQ_N
}

/* Dual-batch Q8_0 row task: one task per output row, processes all tokens */
typedef struct {
    float *out1, *out2;
    const void *W1, *W2;
    const float *x;              /* original float activations (for fallback) */
    const void *qx1_buf, *qx2_buf;
    const float *qx1_d, *qx2_d;
    size_t row_bytes1, row_bytes2, qx_stride1, qx_stride2;
    int n, d, n_batch;
    int have_qx1, have_qx2;     /* 1 if pre-quantized buffer valid */
    int out1_done, out2_done;   /* 1 if already computed by specialized handler */
    gguf_type_t qtype1, qtype2;
} dual_q8_row_ctx_t;

static void dual_q8_row_task(int i, void *ctxp) {
    dual_q8_row_ctx_t *c = (dual_q8_row_ctx_t *)ctxp;
    if (c->out1_done && c->out2_done) return;
    const char *wr1 = (const char *)c->W1 + (size_t)i * c->row_bytes1;
    const char *wr2 = (const char *)c->W2 + (size_t)i * c->row_bytes2;
    for (int b = 0; b < c->n_batch; b++) {
        if (!c->out1_done && c->have_qx1) {
            if (c->qtype1 == GGUF_TYPE_Q8_0) {
                const block_q8_0 *xq = (const block_q8_0 *)((const char *)c->qx1_buf + (size_t)b * c->qx_stride1);
                const float *xqd = c->qx1_d + (size_t)b * (c->n / 32);
                c->out1[b * c->d + i] = vec_dot_q8_0_q8_0_deltas(xq, xqd, (const block_q8_0*)wr1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_Q4_0) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_q4_0_q8_0(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_Q4_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_q4_K_q8_K(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_Q6_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_q6_K_q8_K(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_Q3_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_q3_K_q8_K(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_Q5_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_q5_K_q8_K(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_Q1_0) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_q1_0_q8_0(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_Q2_0) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_q2_0_q8_0(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_Q2_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_q2_K_q8_K(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_IQ4_NL) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_iq4_nl_q8_0(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_IQ2_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_iq2_k_q8_k(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_IQ3_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_iq3_k_q8_k(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_IQ4_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_iq4_k_q8_k(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_IQ6_K) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_iq6_k_q8_k(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_IQ4_XS) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_iq4_xs_q8_k(wr1, xb1, c->n);
            } else if (c->qtype1 == GGUF_TYPE_IQ3_XXS) {
                const char *xb1 = (const char *)c->qx1_buf + (size_t)b * c->qx_stride1;
                c->out1[b * c->d + i] = vec_dot_iq3_xxs_q8_k(wr1, xb1, c->n);
            } else {
                c->out1[b * c->d + i] = vec_dot(wr1, c->x + b * c->n, c->n, c->qtype1);
            }
        } else if (!c->out1_done) {
            c->out1[b * c->d + i] = vec_dot(wr1, c->x + b * c->n, c->n, c->qtype1);
        }
        if (!c->out2_done && c->have_qx2) {
            if (c->qtype2 == GGUF_TYPE_Q8_0) {
                const block_q8_0 *xq = (const block_q8_0 *)((const char *)c->qx2_buf + (size_t)b * c->qx_stride2);
                const float *xqd = c->qx2_d + (size_t)b * (c->n / 32);
                c->out2[b * c->d + i] = vec_dot_q8_0_q8_0_deltas(xq, xqd, (const block_q8_0*)wr2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_Q4_0) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_q4_0_q8_0(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_Q4_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_q4_K_q8_K(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_Q6_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_q6_K_q8_K(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_Q3_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_q3_K_q8_K(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_Q5_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_q5_K_q8_K(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_Q1_0) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_q1_0_q8_0(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_Q2_0) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_q2_0_q8_0(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_Q2_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_q2_K_q8_K(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_IQ4_NL) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_iq4_nl_q8_0(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_IQ2_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_iq2_k_q8_k(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_IQ3_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_iq3_k_q8_k(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_IQ4_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_iq4_k_q8_k(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_IQ6_K) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_iq6_k_q8_k(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_IQ4_XS) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_iq4_xs_q8_k(wr2, xb2, c->n);
            } else if (c->qtype2 == GGUF_TYPE_IQ3_XXS) {
                const char *xb2 = (const char *)c->qx2_buf + (size_t)b * c->qx_stride2;
                c->out2[b * c->d + i] = vec_dot_iq3_xxs_q8_k(wr2, xb2, c->n);
            } else {
                c->out2[b * c->d + i] = vec_dot(wr2, c->x + b * c->n, c->n, c->qtype2);
            }
        } else if (!c->out2_done) {
            c->out2[b * c->d + i] = vec_dot(wr2, c->x + b * c->n, c->n, c->qtype2);
        }
    }
}

/* Q4_0_8_8 GEMM helpers for dual-batch (used under PICOLM_AVX2, not tied to GCC intrinsics) */
#if defined(PICOLM_AVX2)
static void qgemm_q4x8_dual_single(const float *x, int n_batch, int d, int n,
                                    const void *W, float *out)
{
    int n_batch_padded = (n_batch + 15) & ~15;
    int n_act_rg = (n_batch_padded + 3) / 4;
    int nb = n / 32;
    size_t abuf_size = (size_t)n_act_rg * nb * sizeof(block_q8_0x4);
    void *abuf = malloc(abuf_size);
    if (!abuf) return;
    for (int rg = 0; rg < n_act_rg; rg++) {
        if (rg * 4 + 4 <= n_batch) {
            float *xr = (float *)x + (size_t)(rg * 4) * n;
            block_q8_0x4 *y = (block_q8_0x4 *)abuf + rg * nb;
            quantize_mat_q8_0x4(xr, y, n, n);
        } else if (rg * 4 < n_batch) {
            /* Tail row-group: see the matching comment in matmul()'s
             * Q4I_0_8_8/Q4_0_8_8 GEMM branches -- zeroing the whole
             * group here would silently drop 1..3 real rows. */
            int real = n_batch - rg * 4;
            float *scratch = (float *)calloc(4 * (size_t)n, sizeof(float));
            if (scratch) {
                memcpy(scratch, x + (size_t)(rg * 4) * n, (size_t)real * n * sizeof(float));
                block_q8_0x4 *y = (block_q8_0x4 *)abuf + rg * nb;
                quantize_mat_q8_0x4(scratch, y, n, n);
                free(scratch);
            } else {
                memset((block_q8_0x4 *)abuf + rg * nb, 0, (size_t)nb * sizeof(block_q8_0x4));
            }
        } else {
            memset((block_q8_0x4 *)abuf + rg * nb, 0, (size_t)nb * sizeof(block_q8_0x4));
        }
    }
    float *tmp = calloc(1, (size_t)n_batch_padded * d * sizeof(float));
    if (!tmp) { free(abuf); return; }
    int nth = pool_total_threads(1);
    /* sgemm_q4_0x8_q8_0x4's AVX2 kernel tiles 4 activation-rows x 8
     * weight-cols (see sgemm_q4_0x8.c), not the 16x16 AVX-512 tile size
     * this throttling heuristic was originally written for. */
    int n_tiles = (n_batch_padded / 4) * (d / 8);
    if (n_tiles < nth * 2) nth = n_tiles / 2;
    if (nth < 1) nth = 1;
    memset(tmp, 0, (size_t)n_batch_padded * d * sizeof(float));
    qgemm_q4x8_ctx_t ctx = {
        .nr = n_batch_padded, .nc = d, .k = n,
        .w = W, .abuf = abuf, .out = tmp, .bs = d,
    };
    tensor_parallel_for(nth, qgemm_q4x8_task, &ctx);
    for (int t = 0; t < n_batch; t++)
        memcpy(out + (size_t)t * d, tmp + (size_t)t * d, (size_t)d * sizeof(float));
    free(tmp); free(abuf);
}

/* Q4I_0_8_8 version: same structure but uses the Q4I GEMM kernel */
static void qgemm_q4ix8_dual_single(const float *x, int n_batch, int d, int n,
                                    const void *W, float *out)
{
    int n_batch_padded = (n_batch + 15) & ~15;
    int n_act_rg = (n_batch_padded + 3) / 4;
    int nb = n / 32;
    size_t abuf_size = (size_t)n_act_rg * nb * sizeof(block_q8_0x4);
    void *abuf = malloc(abuf_size);
    if (!abuf) return;
    for (int rg = 0; rg < n_act_rg; rg++) {
        if (rg * 4 + 4 <= n_batch) {
            float *xr = (float *)x + (size_t)(rg * 4) * n;
            block_q8_0x4 *y = (block_q8_0x4 *)abuf + rg * nb;
            quantize_mat_q8_0x4(xr, y, n, n);
        } else if (rg * 4 < n_batch) {
            int real = n_batch - rg * 4;
            float *scratch = (float *)calloc(4 * (size_t)n, sizeof(float));
            if (scratch) {
                memcpy(scratch, x + (size_t)(rg * 4) * n, (size_t)real * n * sizeof(float));
                block_q8_0x4 *y = (block_q8_0x4 *)abuf + rg * nb;
                quantize_mat_q8_0x4(scratch, y, n, n);
                free(scratch);
            } else {
                memset((block_q8_0x4 *)abuf + rg * nb, 0, (size_t)nb * sizeof(block_q8_0x4));
            }
        } else {
            memset((block_q8_0x4 *)abuf + rg * nb, 0, (size_t)nb * sizeof(block_q8_0x4));
        }
    }
    float *tmp = calloc(1, (size_t)n_batch_padded * d * sizeof(float));
    if (!tmp) { free(abuf); return; }
    int nth = pool_total_threads(1);
    int n_tiles = (n_batch_padded / 16) * (d / 16);
    if (n_tiles < nth * 2) nth = n_tiles / 2;
    if (nth < 1) nth = 1;
    memset(tmp, 0, (size_t)n_batch_padded * d * sizeof(float));
    qgemm_q4ix8_ctx_t ctx = {
        .nr = n_batch_padded, .nc = d, .k = n,
        .w = W, .abuf = abuf, .out = tmp, .bs = d,
    };
    tensor_parallel_for(nth, qgemm_q4ix8_task, &ctx);
    for (int t = 0; t < n_batch; t++)
        memcpy(out + (size_t)t * d, tmp + (size_t)t * d, (size_t)d * sizeof(float));
    free(tmp); free(abuf);
}

static void qgemm_q4x8_fallback(const float *x, int n_batch, int d, int n,
                                 const void *W, float *out, gguf_type_t qtype)
{
    size_t rb = gguf_type_row_size(qtype, n);
    for (int i = 0; i < d; i++) {
        const char *wr = (const char *)W + (size_t)i * rb;
        for (int b = 0; b < n_batch; b++)
            out[b * d + i] = vec_dot(wr, x + b * n, n, qtype);
    }
}
#endif /* PICOLM_AVX2 */

/* ---- Generalized R4-interleaved dispatch (matmul_dual_batch) ----
 * IQ2_K_R4/IQ3_K_R4/IQ4_K_R4 (and possibly more added later) all share the
 * same on-disk shape: 4 logical rows interleaved per shared block, so a
 * row's true byte offset is (row/4)*block_stride, NOT row*row_bytes. The
 * generic vec_dot(W + i*row_bytes, ...) fallback used for ordinary
 * (non-interleaved) quant types is silently wrong for any of these.
 *
 * Earlier fixes patched this one (type1, type2) pair at a time (see
 * commit 0a4e769, which added IQ4_K_R4-specific branches only inside the
 * IQ2_K_R4-triggered gate blocks). That approach doesn't generalize: e.g.
 * K=IQ3_K_R4 + V=IQ4_K_R4 still falls through to the broken generic
 * vec_dot for whichever side isn't IQ3_K_R4, silently reproducing the
 * exact "wrong stride -> huge garbage values -> INF in F16 KV cache ->
 * NaN cascade" failure -- and it does so *before* reaching the protective
 * assertion further down in this function, so it wouldn't even print a
 * warning. Any newly added R4 type would need the same manual patching
 * across every (type1, type2) ordering and every AVX2/scalar branch.
 *
 * This table-driven dispatch handles any combination of R4 types (and any
 * R4 type paired with a non-R4 type) uniformly, so adding a new R4 type
 * only requires one entry here instead of N new special cases. */
typedef void (*r4_vecdot4_fn)(const void *, const void *, int, float *, int);
typedef void (*r4_dequant_row_fn)(const void *, float *, int, int);

/* R4 dual-batch lookup: returns vecdot kernel, dequant function, and activation format.
 * The activation format is authoritative for choosing which buffer to pass.
 * Adding a new R4 type requires exactly one entry here. */
/* ARM trampolines: correct (dequant-based) 4-row R4 dots. See the comment on
 * vec_dot_r4_q8_k_dequant_ref() in quant.c for why the fused NEON kernels are
 * not used here. */
static void r4_dot_iq2_k_deqref(const void *vx, const void *vy, int n, float *o, int nr) {
    vec_dot_r4_q8_k_dequant_ref(vx, vy, n, o, nr,
        (void (*)(const void *, float *, int, int))dequantize_row_iq2_k_r4_single,
        sizeof(block_iq2_k_r4));
}
static void r4_dot_iq3_k_deqref(const void *vx, const void *vy, int n, float *o, int nr) {
    vec_dot_r4_q8_k_dequant_ref(vx, vy, n, o, nr,
        (void (*)(const void *, float *, int, int))dequantize_row_iq3_k_r4_single,
        sizeof(block_iq3_k_r4));
}
static void r4_dot_iq4_k_deqref(const void *vx, const void *vy, int n, float *o, int nr) {
    vec_dot_r4_q8_k_dequant_ref(vx, vy, n, o, nr,
        (void (*)(const void *, float *, int, int))dequantize_row_iq4_k_r4_single,
        sizeof(block_iq4_k_r4));
}
static void r4_dot_q4_k_deqref(const void *vx, const void *vy, int n, float *o, int nr) {
    vec_dot_r4_q8_k_dequant_ref(vx, vy, n, o, nr,
        (void (*)(const void *, float *, int, int))dequantize_row_q4_k_r4_single,
        sizeof(block_q4_k_r4));
}

static int r4_dual_lookup(gguf_type_t qtype, r4_vecdot4_fn *vd, r4_dequant_row_fn *dq,
                           act_fmt_t *act_fmt) {
    /* IMPORTANT: the *_avx2 entry points are compiled to EMPTY function bodies
     * on non-AVX2 builds (their whole body is inside
     * `#if defined(__AVX2__) && defined(__F16C__)`), so handing them to the R4
     * dual path on ARM silently leaves the output unwritten and produces
     * garbage tokens. Select the NEON kernels instead when AVX2 is absent.
     * Both families share the (vx, wy, n, out, nrows) ABI. */
#if defined(__AVX2__) && defined(__F16C__)
#  define R4_VD_IQ2_K    vec_dot_iq2_k_r4_q8_k_avx2
#  define R4_VD_IQ3_K    vec_dot_iq3_k_r4_q8_k_avx2
#  define R4_VD_IQ4_K    vec_dot_iq4_k_r4_q8_k_avx2
#  define R4_VD_IQ4_NL   vec_dot_iq4_nl_r4_q8_0_avx2
#  define R4_VD_Q4_K     vec_dot_q4_k_r4_q8_k_avx2
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
/* The fused *_neon R4 kernels do not agree with their own dequantizers
 * (verified: they differ from dequant+F32 by 1e2-1e3 on random blocks, while
 * dequant+F32 matches vec_dot_q4_K_q8_K to 5e-5). Use the dequant-based path
 * until those kernels are fixed. */
#  define R4_VD_IQ2_K    r4_dot_iq2_k_deqref
#  define R4_VD_IQ3_K    r4_dot_iq3_k_deqref
#  define R4_VD_IQ4_K    r4_dot_iq4_k_deqref
#  define R4_VD_IQ4_NL   vec_dot_iq4_nl_r4_q8_0_neon
#  define R4_VD_Q4_K     r4_dot_q4_k_deqref
#else
#  define R4_VD_IQ2_K    vec_dot_iq2_k_r4_q8_k_avx2
#  define R4_VD_IQ3_K    vec_dot_iq3_k_r4_q8_k_avx2
#  define R4_VD_IQ4_K    vec_dot_iq4_k_r4_q8_k_avx2
#  define R4_VD_IQ4_NL   vec_dot_iq4_nl_r4_q8_0_avx2
#  define R4_VD_Q4_K     vec_dot_q4_k_r4_q8_k_avx2
#endif

    switch (qtype) {
    case GGUF_TYPE_IQ2_K_R4:
        *vd = R4_VD_IQ2_K;
        *dq = (r4_dequant_row_fn)dequantize_row_iq2_k_r4_single;
        *act_fmt = ACT_FMT_Q8_K;
        return 1;
    case GGUF_TYPE_IQ3_K_R4:
        *vd = R4_VD_IQ3_K;
        *dq = (r4_dequant_row_fn)dequantize_row_iq3_k_r4_single;
        *act_fmt = ACT_FMT_Q8_K;
        return 1;
    case GGUF_TYPE_IQ4_K_R4:
        *vd = R4_VD_IQ4_K;
        *dq = (r4_dequant_row_fn)dequantize_row_iq4_k_r4_single;
        *act_fmt = ACT_FMT_Q8_K;
        return 1;
    case GGUF_TYPE_Q2_K_R4:
        *vd = vec_dot_q2_k_r4_q8_k_batch4;
        *dq = (r4_dequant_row_fn)dequantize_row_q2_k_r4_single;
        *act_fmt = ACT_FMT_Q8_K;
        return 1;
    case GGUF_TYPE_IQ4_NL_R4:
        *vd = R4_VD_IQ4_NL;
        *dq = (r4_dequant_row_fn)dequantize_row_iq4_nl_r4_single;
        *act_fmt = ACT_FMT_Q8_0;
        return 1;
    case GGUF_TYPE_Q4_K_R4:
        *vd = R4_VD_Q4_K;
        *dq = (r4_dequant_row_fn)dequantize_row_q4_k_r4_single;
        *act_fmt = ACT_FMT_Q8_K;
        return 1;
    default:
        return 0;
    }
}

static int is_r4_dual_type(gguf_type_t qtype) {
    r4_vecdot4_fn vd; r4_dequant_row_fn dq; act_fmt_t af;
    return r4_dual_lookup(qtype, &vd, &dq, &af);
}

/* Generic R4 serial helper: dispatches to the correct vecdot kernel based on
 * activation format. The act_fmt parameter tells us whether to cast qx as
 * Q8_K or Q8_0. This eliminates the need for separate r4_dual_side_avx2 and
 * r4_dual_side_q8_0_avx2 functions. */
static void r4_dual_side_avx2(float *out_col, const void *W, gguf_type_t qtype,
                               const void *qx, int n, int d, act_fmt_t act_fmt) {
    r4_vecdot4_fn vd; r4_dequant_row_fn dq; act_fmt_t af;
    r4_dual_lookup(qtype, &vd, &dq, &af);
    assert(af == act_fmt);  /* Caller must pass the right buffer type */
    size_t block_stride = gguf_type_row_size(qtype, n) * 4;
    int d4 = (d / 4) * 4;
    for (int i = 0; i < d4; i += 4) {
        float results[4] = {0, 0, 0, 0};
        vd((const char *)W + (i / 4) * block_stride, qx, n, results, 4);
        for (int r = 0; r < 4; r++) out_col[i + r] = results[r];
    }
    for (int i = d4; i < d; i++) {
        float results[4] = {0, 0, 0, 0};
        vd((const char *)W + (i / 4) * block_stride, qx, n, results, 4);
        out_col[i] = results[i % 4];
    }
}

/* Generic R4 threaded task: activation buffer type is opaque, row bytes
 * are pre-computed by the dispatcher. One struct type for both Q8_K and Q8_0. */
typedef struct {
    const void *W;         /* weight matrix (R4 interleaved) */
    float *out;            /* output column (d floats per token) */
    const char *qbuf;      /* quantized activations, n_batch rows */
    int n;                 /* input dim (per token) */
    int d;                 /* output dim (per token) */
    int n_batch;           /* number of token rows */
    size_t q8_rb;          /* activation row size in bytes (Q8_K or Q8_0) */
    size_t block_stride;   /* R4 block-group stride (row_size * 4) */
    r4_vecdot4_fn vd;      /* 4-row vec_dot kernel */
} r4_dual_thread_task_t;

static void r4_dual_thread_task(int idx, void *ctxp) {
    r4_dual_thread_task_t *c = (r4_dual_thread_task_t *)ctxp;
    int i = idx * 4;
    const char *wgrp = (const char *)c->W + (size_t)idx * c->block_stride;
    for (int b = 0; b < c->n_batch; b++) {
        const void *qx = (const void *)(c->qbuf + (size_t)b * c->q8_rb);
        float results[4] = {0, 0, 0, 0};
        c->vd(wgrp, qx, c->n, results, 4);
        for (int r = 0; r < 4; r++)
            c->out[(size_t)b * c->d + i + r] = results[r];
    }
}

/* Threaded one-side R4 matmul: parallelize over d/4 row groups.
 * The activation format is looked up from the type table, so the right
 * buffer (Q8_K or Q8_0) is passed automatically. */
static int r4_dual_side_threaded(float *out_col, const void *W, gguf_type_t qtype,
                                  const char *qbuf, int n, int d, int n_batch) {
    r4_vecdot4_fn vd; r4_dequant_row_fn dq; act_fmt_t af;
    if (!r4_dual_lookup(qtype, &vd, &dq, &af)) return 0;
    size_t q8_rb = af == ACT_FMT_Q8_0 ?
        gguf_type_row_size(GGUF_TYPE_Q8_0, n) :
        (size_t)(n / 256) * sizeof(block_q8_K);
    size_t block_stride = gguf_type_row_size(qtype, n) * 4;
    if (d < 4 || d % 4 != 0) return 0;

    r4_dual_thread_task_t ctx = {
        .W = W, .out = out_col, .qbuf = qbuf,
        .n = n, .d = d, .n_batch = n_batch,
        .q8_rb = q8_rb, .block_stride = block_stride, .vd = vd,
    };
    int ngroups = d / 4;
    int nth = pool_total_threads(1);
    int want = n_threads < nth ? n_threads : nth;
    int active = want > ngroups ? ngroups : want;
    if (active < 2) {
        for (int g = 0; g < ngroups; g++) r4_dual_thread_task(g, &ctx);
    } else {
        tensor_parallel_for(ngroups, r4_dual_thread_task, &ctx);
    }
    return 1;
}

/* Portable scalar fallback: dequantize each row, plain F32 dot product. */
static void r4_dual_side_scalar(float *out_col, const void *W, gguf_type_t qtype,
                                 const float *xrow, int n, int d) {
    r4_vecdot4_fn vd; r4_dequant_row_fn dq; act_fmt_t af;
    r4_dual_lookup(qtype, &vd, &dq, &af);
    size_t block_stride = gguf_type_row_size(qtype, n) * 4;
    int d4 = (d / 4) * 4;
    float *tmp = (float *)malloc((size_t)n * sizeof(float));
    if (!tmp) return;
    for (int i = 0; i < d4; i += 4) {
        const char *wblock = (const char *)W + (i / 4) * block_stride;
        for (int r = 0; r < 4; r++) {
            dq(wblock, tmp, n, r);
            out_col[i + r] = vec_dot_f32_f32(tmp, xrow, n);
        }
    }
    for (int i = d4; i < d; i++) {
        const char *wblock = (const char *)W + (i / 4) * block_stride;
        dq(wblock, tmp, n, i % 4);
        out_col[i] = vec_dot_f32_f32(tmp, xrow, n);
    }
    free(tmp);
}

/* Q8_K_R8 threaded batch worker: one task = one 8-row group for one batch
 * token. Dequantizes to F32, then vec_dot_f32_f32 (AVX-optimized). */
static void q8kr8_batch_task(int idx, void *cp) {
    q8kr8_batch_ctx_t *c = (q8kr8_batch_ctx_t *)cp;
    int b = idx / c->ng;
    int g = idx % c->ng;
    const float *xb = c->x + (size_t)b * c->n;
    int i = g * 8;
    float *o = c->out + (size_t)b * c->d + i;
    const char *wblock = (const char *)c->W + (size_t)g * c->block_stride;
    float *tmp = (float *)malloc((size_t)c->n * sizeof(float));
    if (g * 8 < c->d8) {
        for (int r = 0; r < 8; r++) {
            dequantize_row_q8_k_r8_single(wblock, tmp, c->n, r);
            o[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
    } else {
        for (int r = 0; i + r < c->d; r++) {
            dequantize_row_q8_k_r8_single(wblock, tmp, c->n, r);
            o[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
    }
    free(tmp);
}

/* Q4_0_R8 threaded batch worker: one task = one 8-row group for one batch
 * token. Dequantizes to F32, then vec_dot_f32_f32 (AVX-optimized). */
static void q4r8_batch_task(int idx, void *cp) {
    q4r8_batch_ctx_t *c = (q4r8_batch_ctx_t *)cp;
    int b = idx / c->ng;
    int g = idx % c->ng;
    const float *xb = c->x + (size_t)b * c->n;
    int i = g * 8;
    float *o = c->out + (size_t)b * c->d + i;
    const char *wblock = (const char *)c->W + (size_t)g * c->block_stride;
    float *tmp = (float *)malloc((size_t)c->n * sizeof(float));
    if (g * 8 < c->d8) {
        for (int r = 0; r < 8; r++) {
            dequantize_row_q4_0_r8_single(wblock, tmp, c->n, r);
            o[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
    } else {
        for (int r = 0; i + r < c->d; r++) {
            dequantize_row_q4_0_r8_single(wblock, tmp, c->n, r);
            o[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
    }
    free(tmp);
}

/* Q8_K_R8 / Q4_0_R8 threaded dual-batch worker: one task = one 8-row group
 * for one batch token. Handles both W1 and W2, supports mixed R8/non-R8. */
static void r8_dual_task(int idx, void *cp) {
    r8_dual_ctx_t *c = (r8_dual_ctx_t *)cp;
    int b = idx / c->ng;
    int g = idx % c->ng;
    const float *xb = c->x + (size_t)b * c->n;
    int i = g * 8;
    float *o1 = c->out1 + (size_t)b * c->d + i;
    float *o2 = c->out2 + (size_t)b * c->d + i;
    float *tmp = (float *)malloc((size_t)c->n * sizeof(float));

    if (c->qtype1 == GGUF_TYPE_Q8_K_R8) {
        size_t bs = c->rb1 * 8;
        const char *wb = (const char *)c->W1 + (size_t)g * bs;
        int rows = (g * 8 < c->d8) ? 8 : (c->d - i);
        for (int r = 0; r < rows; r++) {
            dequantize_row_q8_k_r8_single(wb, tmp, c->n, r);
            o1[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
    } else if (c->qtype1 == GGUF_TYPE_Q4_0_R8) {
        size_t bs = c->rb1 * 8;
        const char *wb = (const char *)c->W1 + (size_t)g * bs;
        int rows = (g * 8 < c->d8) ? 8 : (c->d - i);
        for (int r = 0; r < rows; r++) {
            dequantize_row_q4_0_r8_single(wb, tmp, c->n, r);
            o1[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
    } else {
        for (int ri = 0; i + ri < c->d; ri++)
            o1[ri] = vec_dot((const char *)c->W1 + (i + ri) * c->rb1, xb, c->n, c->qtype1);
    }

    if (c->qtype2 == GGUF_TYPE_Q8_K_R8) {
        size_t bs = c->rb2 * 8;
        const char *wb = (const char *)c->W2 + (size_t)g * bs;
        int rows = (g * 8 < c->d8) ? 8 : (c->d - i);
        for (int r = 0; r < rows; r++) {
            dequantize_row_q8_k_r8_single(wb, tmp, c->n, r);
            o2[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
    } else if (c->qtype2 == GGUF_TYPE_Q4_0_R8) {
        size_t bs = c->rb2 * 8;
        const char *wb = (const char *)c->W2 + (size_t)g * bs;
        int rows = (g * 8 < c->d8) ? 8 : (c->d - i);
        for (int r = 0; r < rows; r++) {
            dequantize_row_q4_0_r8_single(wb, tmp, c->n, r);
            o2[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
    } else {
        for (int ri = 0; i + ri < c->d; ri++)
            o2[ri] = vec_dot((const char *)c->W2 + (i + ri) * c->rb2, xb, c->n, c->qtype2);
    }

    free(tmp);
}

/* Threaded scalar R4 dual-batch worker: one task = one 4-row group for one
 * batch token. Processes both W1 and W2 sides. */
static void r4_scalar_dual_task(int idx, void *cp) {
    r4_scalar_dual_ctx_t *c = (r4_scalar_dual_ctx_t *)cp;
    int d4 = c->d / 4;
    int b = idx / d4;
    int gr = idx % d4;
    const float *xb = c->x + (size_t)b * c->n;
    int i = gr * 4;
    float *o1 = c->out1 + (size_t)b * c->d + i;
    float *o2 = c->out2 + (size_t)b * c->d + i;

    if (c->is_r4_1) {
        r4_dequant_row_fn dq; r4_vecdot4_fn vd; act_fmt_t af;
        r4_dual_lookup(c->qtype1, &vd, &dq, &af);
        size_t block_stride = c->rb1 * 4;
        const char *wblock = (const char *)c->W1 + (size_t)gr * block_stride;
        float *tmp = (float *)malloc((size_t)c->n * sizeof(float));
        for (int r = 0; r < 4; r++) {
            dq(wblock, tmp, c->n, r);
            o1[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
        free(tmp);
    } else {
        for (int ri = 0; ri < 4; ri++)
            o1[ri] = vec_dot((const char *)c->W1 + (i + ri) * c->rb1, xb, c->n, c->qtype1);
    }

    if (c->is_r4_2) {
        r4_dequant_row_fn dq; r4_vecdot4_fn vd; act_fmt_t af;
        r4_dual_lookup(c->qtype2, &vd, &dq, &af);
        size_t block_stride = c->rb2 * 4;
        const char *wblock = (const char *)c->W2 + (size_t)gr * block_stride;
        float *tmp = (float *)malloc((size_t)c->n * sizeof(float));
        for (int r = 0; r < 4; r++) {
            dq(wblock, tmp, c->n, r);
            o2[r] = vec_dot_f32_f32(tmp, xb, c->n);
        }
        free(tmp);
    } else {
        for (int ri = 0; ri < 4; ri++)
            o2[ri] = vec_dot((const char *)c->W2 + (i + ri) * c->rb2, xb, c->n, c->qtype2);
    }
}

/* Threaded scalar vec_dot for non-interleaved types in dual-batch.
 * One task per (batch, row) pair. */
typedef struct { const void *W; float *out; const float *x; int n; int d; int n_batch; size_t rb; gguf_type_t qt; } nr8_batch_ctx_t;

static void nr8_batch_task(int idx, void *cp) {
    nr8_batch_ctx_t *c = (nr8_batch_ctx_t *)cp;
    int b = idx / c->d;
    int i = idx % c->d;
    c->out[b * c->d + i] = vec_dot((const char *)c->W + (size_t)i * c->rb, c->x + (size_t)b * c->n, c->n, c->qt);
}

static void matmul_batch_scalar_threaded(float *out, const float *x, int n_batch, const void *W, int n, int d, gguf_type_t qtype, size_t rb) {
    nr8_batch_ctx_t ctx = { .W = W, .out = out, .x = x, .n = n, .d = d, .n_batch = n_batch, .rb = rb, .qt = qtype };
    tensor_parallel_for(n_batch * d, nr8_batch_task, &ctx);
}

void matmul_dual_batch(float *out1, float *out2, const float *x, int n_batch,
                        const void *W1, const void *W2,
                        int n, int d, gguf_type_t qtype1, gguf_type_t qtype2) {
    static const char *_dispatch_env2 = NULL;
    if (!_dispatch_env2) _dispatch_env2 = getenv("PICOLM_DISPATCH");
    #define __DISPATCH2_UNIQ_N(x, y) x##y
    #define __DISPATCH2_UNIQ(x, y) __DISPATCH2_UNIQ_N(x, y)
    #define DISPATCH2(fmt) do { static int __DISPATCH2_UNIQ(_d, __LINE__); if (_dispatch_env2 && !__DISPATCH2_UNIQ(_d, __LINE__)) { __DISPATCH2_UNIQ(_d, __LINE__)=1; fprintf(stderr, "DISPATCH matmul_dual_batch: d=%d n=%d batch=%d qtype1=%d qtype2=%d -> " fmt "\n", d, n, n_batch, qtype1, qtype2); } } while(0)

    /* Null weight handling: zero-fill output and skip that side. */
    int out1_done = 0, out2_done = 0;
    if (!W1 && out1) { memset(out1, 0, (size_t)n_batch * d * sizeof(float)); out1_done = 1; DISPATCH2("NULL (W1 zero-filled)"); }
    if (!W2 && out2) { memset(out2, 0, (size_t)n_batch * d * sizeof(float)); out2_done = 1; DISPATCH2("NULL (W2 zero-filled)"); }
    if (!W1 && !W2) return;

#ifdef PICOLM_GPU
    {
        static int dual_cpu_warn;
        if (!dual_cpu_warn && getenv("PICOLM_GPU")) {
            dual_cpu_warn = 1;
            fprintf(stderr,
                "INFO: matmul_dual_batch is CPU-only (no fused GPU path); "
                "this is expected and harmless for NGL splits\n");
        }
    }
#endif

    /* Table-driven dispatch for both sides.
     * Strategy: check if both sides are "standard" types (qgemm_d compatible).
     * If yes, quantize activations once and dispatch both sides via qgemm_d.
     * If one or both sides are specialized (R4, R8, Q4_0_8_8, etc.), fall back
     * to the old implementation which handles those cases correctly. */
    const type_info_t *ti1 = typeinfo(qtype1);
    const type_info_t *ti2 = typeinfo(qtype2);

    /* Both sides standard Q8_0-activation types: use qgemm_d for both. */
#if (defined(__AVX2__) && defined(__F16C__)) || defined(__ARM_NEON)
    if (ti1 && ti2 && ti1->has_qgemm_d && ti2->has_qgemm_d && n_batch >= 8 && d >= 4 && n > 0) {
        /* PICOLM_SGEMM guard */
        { static const char *_sgemm_env = NULL;
          if (!_sgemm_env) _sgemm_env = getenv("PICOLM_SGEMM");
          int _sgemm_off = _sgemm_env && (_sgemm_env[0] == '0' || (_sgemm_env[0] == 'f' && _sgemm_env[1] == 'a'));
          if (!_sgemm_off) {
            size_t q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, n);
            int nb = n / 32;
            /* Scratch buffer cache: avoid repeated malloc/free for activation quantization */
            static void *qbuf_cache = NULL;
            static size_t qbuf_cache_size = 0;
            static float *dbuf_cache = NULL;
            static size_t dbuf_cache_size = 0;
            size_t qbuf_need = (size_t)n_batch * q8_rb;
            size_t dbuf_need = (size_t)n_batch * nb * sizeof(float);
            if (qbuf_need > qbuf_cache_size) {
                free(qbuf_cache);
                qbuf_cache = malloc(qbuf_need);
                qbuf_cache_size = qbuf_need ? qbuf_need : 1;
            }
            if (dbuf_need > dbuf_cache_size) {
                free(dbuf_cache);
                dbuf_cache = malloc(dbuf_need);
                dbuf_cache_size = dbuf_need ? dbuf_need : 1;
            }
            void *qbuf = qbuf_cache;
            float *dbuf = dbuf_cache;
            if (qbuf && dbuf) {
                for (int b = 0; b < n_batch; b++) {
                    quantize_row_q8_0(x + (size_t)b * n, (char *)qbuf + (size_t)b * q8_rb, n);
                    const block_q8_0 *blk = (const block_q8_0 *)((char *)qbuf + (size_t)b * q8_rb);
                    for (int k = 0; k < nb; k++) dbuf[(size_t)b * nb + k] = fp16_to_fp32(blk[k].d);
                }
                int nth = pool_total_threads(1);
                /* Fused dual dispatch: treat W1[0..d) and W2[0..d) as a single
                 * 2*d-row GEMM. Rows [0,d) write to out1, rows [d,2d) to out2.
                 * This halves the number of barrier dispatches per FFN layer. */
                qgemm_d_dual_ctx_t dctx = {
                    .m = d, .n = n_batch, .k_blocks = nb,
                    .A1 = W1, .A2 = W2, .lda = nb,
                    .B = (const block_q8_0*)qbuf, .ldb = nb,
                    .B_d = dbuf, .ldb_d = nb,
                    .C1 = out1, .C2 = out2, .ldc = d,
                    .Atype1 = qtype1, .Atype2 = qtype2, .nth = nth,
                };
                tensor_parallel_for(nth, qgemm_d_dual_task, &dctx);
                /* Buffers kept in cache for reuse */
                DISPATCH2("GEMM_d_dual_table");
                return;
            }
          }
        }
    }
#endif

    /* Fused dual GEMM via the type table's fn_gemm.
     *
     * This is the path the interleaved R4/R8 types actually take (Q8_0_R8,
     * Q4_0_R8, Q6_K_R4, IQ4_NL_R4, ...) as well as any other type that has a
     * table GEMM but no picolm_sgemm_d support (IQ6_K, IQ5_K, ...). Those types
     * have has_qgemm_d == 0, so the block above cannot serve them and the code
     * used to fall through to two separate matmul_batch() calls: the same
     * activation block quantised twice, plus two barrier dispatches.
     *
     * Requirements: both sides present, same shape (they are always called as a
     * pair for FFN gate+up), same activation format, and a table GEMM.
     * qb is quantised ONCE here and shared by both GEMMs. */
#if (defined(__AVX2__) && defined(__F16C__)) || defined(__ARM_NEON)
    if (W1 && W2 && out1 && out2 && ti1 && ti2 &&
        ti1->fn_gemm && ti2->fn_gemm &&
        ti1->act_fmt == ti2->act_fmt &&
        n_batch >= 4 && d >= 4 && n > 0) {
        static const char *_sgemm_env3 = NULL;
        if (!_sgemm_env3) _sgemm_env3 = getenv("PICOLM_SGEMM");
        int _sgemm_off3 = _sgemm_env3 && (_sgemm_env3[0] == '0' || (_sgemm_env3[0] == 'f' && _sgemm_env3[1] == 'a'));
        if (!_sgemm_off3) {
            quant_buf_t qbd = quant_activations(qtype1, x, n_batch, n, NULL, 0);
            if (qbd.qbuf) {
                int nth = n_threads;   /* row-partitioned kernels: full pool */
                gemm_table_dual_ctx_t gd = { d, n_batch, n, W1, W2, qbd.qbuf,
                                             out1, out2, (size_t)d,
                                             ti1->fn_gemm, ti2->fn_gemm, nth };
                tensor_parallel_for(nth, gemm_table_dual_task, &gd);
                free_quant_buf(&qbd, NULL);
                DISPATCH2("GEMM_table_dual_fused");
                return;
            }
        }
    }
#endif

    /* Fall back: per-row dispatch matching the old dual-batch's scalar_vec_dot path.
     * The old code quantized activations to Q8_0/Q8_K and dispatched across
     * output rows using tensor_parallel_for(d, dual_q8_row_task, &ctx).
     * This was ~4x faster than single-threaded fn_gemv loops for large d.
     * We restore that behavior here. */
    if (ti1 && ti2 && ti1->fn_gemv && ti2->fn_gemv && ti1->has_dual_scalar_path && ti2->has_dual_scalar_path) {
        act_fmt_t af1 = ti1->act_fmt;
        act_fmt_t af2 = ti2->act_fmt;

        /* Quantize side1: separate qs + delta buffers (matching dual_q8_row_task layout) */
        size_t qstride1 = 0;
        void *qbuf1 = NULL;
        float *dbuf1 = NULL;
        if (af1 == ACT_FMT_Q8_0) {
            size_t q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, n);
            int nb = n / 32;
            qstride1 = q8_rb;
            qbuf1 = malloc((size_t)n_batch * q8_rb);
            dbuf1 = (float *)malloc((size_t)n_batch * nb * sizeof(float));
            if (qbuf1 && dbuf1) {
                for (int b = 0; b < n_batch; b++) {
                    quantize_row_q8_0(x + b * n, (char *)qbuf1 + b * q8_rb, n);
                    const block_q8_0 *blk = (const block_q8_0 *)((char *)qbuf1 + b * q8_rb);
                    for (int k = 0; k < nb; k++)
                        dbuf1[(size_t)b * nb + k] = fp16_to_fp32(blk[k].d);
                }
            } else { free(qbuf1); free(dbuf1); qbuf1 = NULL; dbuf1 = NULL; }
        } else if (af1 == ACT_FMT_Q8_K) {
            qstride1 = gguf_type_row_size(PICOLM_ACT_Q8_K, n);
            qbuf1 = malloc((size_t)n_batch * qstride1);
            if (qbuf1) {
                for (int b = 0; b < n_batch; b++)
                    quantize_row_q8_K(x + b * n, (char *)qbuf1 + b * qstride1, n);
            }
        }

        /* Quantize side2 (reuse side1 if same format) */
        size_t qstride2 = 0;
        void *qbuf2 = NULL;
        float *dbuf2 = NULL;
        if (af1 == af2 && qbuf1) {
            qbuf2 = qbuf1; qstride2 = qstride1; dbuf2 = dbuf1;
        } else if (af2 == ACT_FMT_Q8_0) {
            size_t q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, n);
            int nb = n / 32;
            qstride2 = q8_rb;
            qbuf2 = malloc((size_t)n_batch * q8_rb);
            dbuf2 = (float *)malloc((size_t)n_batch * nb * sizeof(float));
            if (qbuf2 && dbuf2) {
                for (int b = 0; b < n_batch; b++) {
                    quantize_row_q8_0(x + b * n, (char *)qbuf2 + b * q8_rb, n);
                    const block_q8_0 *blk = (const block_q8_0 *)((char *)qbuf2 + b * q8_rb);
                    for (int k = 0; k < nb; k++)
                        dbuf2[(size_t)b * nb + k] = fp16_to_fp32(blk[k].d);
                }
            } else { free(qbuf2); free(dbuf2); qbuf2 = NULL; dbuf2 = NULL; }
        } else if (af2 == ACT_FMT_Q8_K) {
            qstride2 = gguf_type_row_size(PICOLM_ACT_Q8_K, n);
            qbuf2 = malloc((size_t)n_batch * qstride2);
            if (qbuf2) {
                for (int b = 0; b < n_batch; b++)
                    quantize_row_q8_K(x + b * n, (char *)qbuf2 + b * qstride2, n);
            }
        }

        /* Threaded dispatch across output rows using dual_q8_row_task.
         * Each thread processes a chunk of rows, calling vec_dot per-type
         * for all n_batch activation columns. This restores the rc2 behavior
         * which was ~4x faster than the single-threaded fn_gemv loop. */
        {
            size_t rb1 = gguf_type_row_size(qtype1, n);
            size_t rb2 = gguf_type_row_size(qtype2, n);

            dual_q8_row_ctx_t ctx;
            ctx.out1 = out1; ctx.out2 = out2;
            ctx.W1 = W1; ctx.W2 = W2;
            ctx.x = x;
            ctx.qx1_buf = qbuf1; ctx.qx2_buf = qbuf2;
            ctx.qx1_d = dbuf1; ctx.qx2_d = dbuf2;
            ctx.row_bytes1 = rb1; ctx.row_bytes2 = rb2;
            ctx.qx_stride1 = qstride1; ctx.qx_stride2 = qstride2;
            ctx.n = n; ctx.d = d; ctx.n_batch = n_batch;
            ctx.have_qx1 = qbuf1 != NULL; ctx.have_qx2 = qbuf2 != NULL;
            ctx.qtype1 = qtype1; ctx.qtype2 = qtype2;
            ctx.out1_done = 0; ctx.out2_done = 0;

            tensor_parallel_for(d, dual_q8_row_task, &ctx);
        }

        free(qbuf1); free(dbuf1);
        if (qbuf2 && qbuf2 != qbuf1) free(qbuf2);
        if (dbuf2 && dbuf2 != dbuf1) free(dbuf2);
        DISPATCH2("dual_fallback_gemv");
    } else {
        /* Fall back: dispatch each side independently via matmul_batch.
         *
         * SLOW PATH: two whole GEMM dispatches where the fused path does one, and
         * each matmul_batch call re-quantises the same n_batch x n activations
         * from scratch (the fused paths above quantise once and share the result).
         *
         * Measured caveat, so nobody chases the wrong thing: the duplicate
         * quantise is NOT where the time goes. For Qwen3.6-27B FFN gate+up the
         * activation block is 253x5120 f32 = 4.9 MB (1.3 MB quantised) against
         * 135 GFLOP of gate+up+down, so sharing it bought only ~6% (FFN 3554 ->
         * 3357 ms). The real FFN problem is kernel throughput at this shape:
         * ~1.7 GFLOPS/thread against a VNNI peak near 300 GOPS/thread. Fusing
         * saves a barrier and a 1.3 MB write; it does not make the GEMM faster.
         *
         * This fires when neither fused path is reachable -- historically because
         * Q8_0_R8 and the other interleaved R4/R8 types have has_qgemm_d == 0 and
         * has_dual_scalar_path == 0. gemm_table_dual_task now covers any type with
         * a table GEMM, so reaching here again means a genuine regression. */
        {
            static int dual_slow_warn;
            if (!dual_slow_warn && n_batch >= 32) {
                dual_slow_warn = 1;
                fprintf(stderr,
                    "WARN: matmul_dual_batch fell back to 2x matmul_batch "
                    "(qtype1=%d qtype2=%d, n=%d d=%d batch=%d) -- 2 dispatch barriers "
                    "instead of 1, and the activations are quantised twice.\n"
                    "      The fused path is gemm_table_dual_task(); reaching here means that\n"
                    "      path declined (no fn_gemm for this type, mismatched act_fmt, or\n"
                    "      PICOLM_SGEMM disabled). Note the duplicate quantise is NOT a\n"
                    "      large cost -- measure the GEMM kernel, do not assume this is it.\n",
                    (int)qtype1, (int)qtype2, n, d, n_batch);
            }
        }
        matmul_batch(out1, x, n_batch, W1, n, d, qtype1);
        matmul_batch(out2, x, n_batch, W2, n, d, qtype2);
        DISPATCH2("dual_fallback_matmul_batch");
    }
}

/* ================================================================
 * SIMD-accelerated basic operations
 * ================================================================ */

void rmsnorm(float *out, const float *x, const float *weight, int size, float eps) {
    float ss = 0.0f;
    int i;

#ifdef PICOLM_AVX512
    __m512 acc = _mm512_setzero_ps();
    i = 0;
    for (; i + 15 < size; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    ss = _mm512_reduce_add_ps(acc);
    for (; i < size; i++) ss += x[i] * x[i];
#elif defined(PICOLM_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    i = 0;
    for (; i + 3 < size; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        acc = vmlaq_f32(acc, v, v);
    }
    ss = vaddvq_f32_compat(acc);
    for (; i < size; i++) ss += x[i] * x[i];
#elif defined(PICOLM_AVX)
    __m256 acc = _mm256_setzero_ps();
    i = 0;
    for (; i + 7 < size; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(v, v));
    }
    ss = hsum_avx(acc);
    for (; i < size; i++) ss += x[i] * x[i];
#elif defined(PICOLM_SSE2)
    __m128 acc = _mm_setzero_ps();
    i = 0;
    for (; i + 3 < size; i += 4) {
        __m128 v = _mm_loadu_ps(x + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(v, v));
    }
    ss = hsum_sse(acc);
    for (; i < size; i++) ss += x[i] * x[i];
#elif defined(PICOLM_ALTIVEC)
    {        static char __rnbuf[192];
        unsigned long ba = (unsigned long)__rnbuf + 63;
        ba = ba / 64 * 64;
        vector float zero = (vector float)vec_splat_u32(0);
        vector float acc = zero;
        i = 0;
        for (; i + 3 < size; i += 4) {
            memcpy((void*)ba, x + i, 16);
            vector float v = vec_ld(0, (float*)ba);
            acc = vec_madd(v, v, acc);
        }
        ss = hsum_altivec(acc);
        for (; i < size; i++) ss += x[i] * x[i];
    }
#else
    for (i = 0; i < size; i++) ss += x[i] * x[i];
#endif

    ss = 1.0f / sqrtf(ss / (float)size + eps);

#ifdef PICOLM_AVX512
    __m512 scale = _mm512_set1_ps(ss);
    i = 0;
    for (; i + 15 < size; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 w = _mm512_loadu_ps(weight + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(v, scale), w));
    }
    for (; i < size; i++) out[i] = x[i] * ss * weight[i];
#elif defined(PICOLM_NEON)
    float32x4_t scale = vdupq_n_f32(ss);
    i = 0;
    for (; i + 3 < size; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t w = vld1q_f32(weight + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(v, scale), w));
    }
    for (; i < size; i++) out[i] = x[i] * ss * weight[i];
#elif defined(PICOLM_AVX)
    __m256 scale = _mm256_set1_ps(ss);
    i = 0;
    for (; i + 7 < size; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 w = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(v, scale), w));
    }
    for (; i < size; i++) out[i] = x[i] * ss * weight[i];
#elif defined(PICOLM_SSE2)
    __m128 scale = _mm_set1_ps(ss);
    i = 0;
    for (; i + 3 < size; i += 4) {
        __m128 v = _mm_loadu_ps(x + i);
        __m128 w = _mm_loadu_ps(weight + i);
        _mm_storeu_ps(out + i, _mm_mul_ps(_mm_mul_ps(v, scale), w));
    }
    for (; i < size; i++) out[i] = x[i] * ss * weight[i];
#elif defined(PICOLM_ALTIVEC)
    {
        static char __rnbuf2[192];
        unsigned long ba = (unsigned long)__rnbuf2 + 63;
        ba = ba / 64 * 64;
        unsigned long bs = ba;
        ((float*)(void*)bs)[0] = ss;
        vector float sc = vec_splat(vec_ld(0, (float*)bs), 0);
        vector float zero = (vector float)vec_splat_u32(0);
        i = 0;
        for (; i + 3 < size; i += 4) {
            memcpy((void*)(ba + 16), x + i, 16);
            memcpy((void*)(ba + 32), weight + i, 16);
            vector float vx2 = vec_ld(0, (float*)(ba + 16));
            vector float wx = vec_ld(0, (float*)(ba + 32));
            vector float result = vec_madd(vx2, sc, zero);
            result = vec_madd(result, wx, zero);
            vec_st(result, 0, (float*)(ba + 48));
            memcpy(out + i, (void*)(ba + 48), 16);
        }
        for (; i < size; i++) out[i] = x[i] * ss * weight[i];
    }
#else
    for (int i = 0; i < size; i++) out[i] = x[i] * ss * weight[i];
#endif
}

/* LayerNorm (with weight and bias) - GPT-2 style.
 * out = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias */
void layernorm(float *out, const float *x, const float *weight, const float *bias, int size, float eps) {
    float ss = 0.0f;
    int i;

    /* Compute mean */
#ifdef PICOLM_AVX512
    __m512 acc = _mm512_setzero_ps();
    i = 0;
    for (; i + 15 < size; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        acc = _mm512_add_ps(acc, v);
    }
    ss = _mm512_reduce_add_ps(acc);
    for (; i < size; i++) ss += x[i];
#elif defined(PICOLM_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    i = 0;
    for (; i + 3 < size; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        acc = vaddq_f32(acc, v);
    }
    ss = vaddvq_f32_compat(acc);
    for (; i < size; i++) ss += x[i];
#elif defined(PICOLM_AVX)
    __m256 acc = _mm256_setzero_ps();
    i = 0;
    for (; i + 7 < size; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_add_ps(acc, v);
    }
    ss = hsum_avx(acc);
    for (; i < size; i++) ss += x[i];
#elif defined(PICOLM_SSE2)
    __m128 acc = _mm_setzero_ps();
    i = 0;
    for (; i + 3 < size; i += 4) {
        __m128 v = _mm_loadu_ps(x + i);
        acc = _mm_add_ps(acc, v);
    }
    ss = hsum_sse(acc);
    for (; i < size; i++) ss += x[i];
#else
    for (i = 0; i < size; i++) ss += x[i];
#endif
    float mean = ss / (float)size;

    /* Compute variance and apply normalization */
    ss = 0.0f;
#ifdef PICOLM_AVX512
    __m512 mean_v = _mm512_set1_ps(mean);
    __m512 acc2 = _mm512_setzero_ps();
    i = 0;
    for (; i + 15 < size; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 d = _mm512_sub_ps(v, mean_v);
        acc2 = _mm512_fmadd_ps(d, d, acc2);
    }
    ss = _mm512_reduce_add_ps(acc2);
    for (; i < size; i++) { float d = x[i] - mean; ss += d * d; }
    __m512 scale = _mm512_set1_ps(1.0f / sqrtf(ss / (float)size + eps));
    i = 0;
    for (; i + 15 < size; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 w = _mm512_loadu_ps(weight + i);
        __m512 b = _mm512_loadu_ps(bias + i);
        __m512 d = _mm512_sub_ps(v, mean_v);
        _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(d, scale), w), b));
    }
    for (; i < size; i++) out[i] = (x[i] - mean) * (float)(1.0f / sqrtf(ss / (float)size + eps)) * weight[i] + bias[i];
#elif defined(PICOLM_NEON)
    float32x4_t mean_v = vdupq_n_f32(mean);
    float32x4_t acc2 = vdupq_n_f32(0);
    i = 0;
    for (; i + 3 < size; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t d = vsubq_f32(v, mean_v);
        acc2 = vmlaq_f32(acc2, d, d);
    }
    ss = vaddvq_f32_compat(acc2);
    for (; i < size; i++) { float d = x[i] - mean; ss += d * d; }
    float scale = 1.0f / sqrtf(ss / (float)size + eps);
    float32x4_t scale_v = vdupq_n_f32(scale);
    i = 0;
    for (; i + 3 < size; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t w = vld1q_f32(weight + i);
        float32x4_t b = vld1q_f32(bias + i);
        float32x4_t d = vsubq_f32(v, mean_v);
        vst1q_f32(out + i, vaddq_f32(vmulq_f32(vmulq_f32(d, scale_v), w), b));
    }
    for (; i < size; i++) out[i] = (x[i] - mean) * scale * weight[i] + bias[i];
#elif defined(PICOLM_AVX)
    __m256 mean_v = _mm256_set1_ps(mean);
    __m256 acc2 = _mm256_setzero_ps();
    i = 0;
    for (; i + 7 < size; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 d = _mm256_sub_ps(v, mean_v);
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(d, d));
    }
    ss = hsum_avx(acc2);
    for (; i < size; i++) { float d = x[i] - mean; ss += d * d; }
    float scale = 1.0f / sqrtf(ss / (float)size + eps);
    __m256 scale_v = _mm256_set1_ps(scale);
    __m256 mean_v2 = _mm256_set1_ps(mean);
    i = 0;
    for (; i + 7 < size; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 w = _mm256_loadu_ps(weight + i);
        __m256 b = _mm256_loadu_ps(bias + i);
        __m256 d = _mm256_sub_ps(v, mean_v2);
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(d, scale_v), w), b));
    }
    for (; i < size; i++) out[i] = (x[i] - mean) * scale * weight[i] + bias[i];
#elif defined(PICOLM_SSE2)
    __m128 mean_v = _mm_set1_ps(mean);
    __m128 acc2 = _mm_setzero_ps();
    i = 0;
    for (; i + 3 < size; i += 4) {
        __m128 v = _mm_loadu_ps(x + i);
        __m128 d = _mm_sub_ps(v, mean_v);
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(d, d));
    }
    ss = hsum_sse(acc2);
    for (; i < size; i++) { float d = x[i] - mean; ss += d * d; }
    float scale = 1.0f / sqrtf(ss / (float)size + eps);
    __m128 scale_v = _mm_set1_ps(scale);
    __m128 mean_v2 = _mm_set1_ps(mean);
    i = 0;
    for (; i + 3 < size; i += 4) {
        __m128 v = _mm_loadu_ps(x + i);
        __m128 w = _mm_loadu_ps(weight + i);
        __m128 b = _mm_loadu_ps(bias + i);
        __m128 d = _mm_sub_ps(v, mean_v2);
        _mm_storeu_ps(out + i, _mm_add_ps(_mm_mul_ps(_mm_mul_ps(d, scale_v), w), b));
    }
    for (; i < size; i++) out[i] = (x[i] - mean) * scale * weight[i] + bias[i];
#else
    /* Scalar variance accumulation (missing from SSSE3 path below) */
    for (i = 0; i < size; i++) { float d = x[i] - mean; ss += d * d; }
    float variance = ss / (float)size;
    float inv_std = 1.0f / sqrtf(variance + eps);
    for (i = 0; i < size; i++) {
        out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
#endif
}

void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv = 1.0f / sum;

#ifdef PICOLM_AVX512
    __m512 inv_v = _mm512_set1_ps(inv);
    int i = 0;
    for (; i + 15 < size; i += 16) {
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), inv_v));
    }
    for (; i < size; i++) x[i] *= inv;
#elif defined(PICOLM_NEON)
    float32x4_t inv_v = vdupq_n_f32(inv);
    int i = 0;
    for (; i + 3 < size; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), inv_v));
    }
    for (; i < size; i++) x[i] *= inv;
#elif defined(PICOLM_AVX)
    __m256 inv_v = _mm256_set1_ps(inv);
    int i = 0;
    for (; i + 7 < size; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv_v));
    }
    for (; i < size; i++) x[i] *= inv;
#elif defined(PICOLM_SSE2)
    __m128 inv_v = _mm_set1_ps(inv);
    int i = 0;
    for (; i + 3 < size; i += 4) {
        _mm_storeu_ps(x + i, _mm_mul_ps(_mm_loadu_ps(x + i), inv_v));
    }
    for (; i < size; i++) x[i] *= inv;
#else
    for (int i = 0; i < size; i++) x[i] *= inv;
#endif
}

/* AVX RoPE: 4 complex pairs/iter; addsub handles r*cos-i*sin / r*sin+i*cos in one op */
#if defined(PICOLM_AVX) && !defined(PICOLM_AVX512)
static void rope_avx(float *h, int half, const float *cos_pos, const float *sin_pos) {
    int i = 0;
    for (; i + 3 < half; i += 4) {
        __m256 v   = _mm256_loadu_ps(h + i * 2);
        __m128 c4  = _mm_loadu_ps(cos_pos + i);
        __m128 s4  = _mm_loadu_ps(sin_pos + i);
        __m256 cv  = _mm256_set_m128(_mm_unpackhi_ps(c4, c4), _mm_unpacklo_ps(c4, c4));
        __m256 sv  = _mm256_set_m128(_mm_unpackhi_ps(s4, s4), _mm_unpacklo_ps(s4, s4));
        __m256 sw  = _mm256_permute_ps(v, 0xB1); /* swap r,i within each pair */
        _mm256_storeu_ps(h + i * 2,
            _mm256_addsub_ps(_mm256_mul_ps(v, cv), _mm256_mul_ps(sw, sv)));
    }
    for (; i < half; i++) {
        float r = h[i * 2], im = h[i * 2 + 1];
        h[i * 2]     = r * cos_pos[i] - im * sin_pos[i];
        h[i * 2 + 1] = r * sin_pos[i] + im * cos_pos[i];
    }
}
#endif

/* AVX-512 RoPE: 8 complex pairs/iter */
#ifdef PICOLM_AVX512
static void rope_avx512(float *h, int half, const float *cos_pos, const float *sin_pos) {
    int i = 0;
    for (; i + 7 < half; i += 8) {
        __m512 v = _mm512_loadu_ps(h + i * 2);
        __m256 c8 = _mm256_loadu_ps(cos_pos + i);
        __m256 s8 = _mm256_loadu_ps(sin_pos + i);
        /* Broadcast each cos/sin to 2 copies: [c0,c0,c1,c1,...,c7,c7] */
        __m128 c03 = _mm256_castps256_ps128(c8);
        __m128 c47 = _mm256_extractf128_ps(c8, 1);
        __m128 c00 = _mm_unpacklo_ps(c03, c03); /* [c0,c0,c1,c1] */
        __m128 c22 = _mm_unpackhi_ps(c03, c03); /* [c2,c2,c3,c3] */
        __m128 c44 = _mm_unpacklo_ps(c47, c47); /* [c4,c4,c5,c5] */
        __m128 c66 = _mm_unpackhi_ps(c47, c47); /* [c6,c6,c7,c7] */
        __m512 cv = _mm512_castps128_ps512(c00);
        cv = _mm512_insertf32x4(cv, c22, 1);
        cv = _mm512_insertf32x4(cv, c44, 2);
        cv = _mm512_insertf32x4(cv, c66, 3);
        __m128 s03 = _mm256_castps256_ps128(s8);
        __m128 s47 = _mm256_extractf128_ps(s8, 1);
        __m128 s00 = _mm_unpacklo_ps(s03, s03); /* [s0,s0,s1,s1] */
        __m128 s22 = _mm_unpackhi_ps(s03, s03); /* [s2,s2,s3,s3] */
        __m128 s44 = _mm_unpacklo_ps(s47, s47); /* [s4,s4,s5,s5] */
        __m128 s66 = _mm_unpackhi_ps(s47, s47); /* [s6,s6,s7,s7] */
        __m512 sv = _mm512_castps128_ps512(s00);
        sv = _mm512_insertf32x4(sv, s22, 1);
        sv = _mm512_insertf32x4(sv, s44, 2);
        sv = _mm512_insertf32x4(sv, s66, 3);
        __m512 sw = _mm512_shuffle_ps(v, v, 0xB1);
        /* addsub replacement: a + xor(b, sign_mask) where sign_mask negates odd lanes */
        __m512 a = _mm512_mul_ps(v, cv);
        __m512 b = _mm512_mul_ps(sw, sv);
        __m512i mask = _mm512_set_epi32(0,0x80000000,0,0x80000000,0,0x80000000,0,0x80000000,
                                        0,0x80000000,0,0x80000000,0,0x80000000,0,0x80000000);
        _mm512_storeu_ps(h + i * 2,
            _mm512_add_ps(a, _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(b), mask))));
    }
    for (; i < half; i++) {
        float r = h[i * 2], im = h[i * 2 + 1];
        h[i * 2]     = r * cos_pos[i] - im * sin_pos[i];
        h[i * 2 + 1] = r * sin_pos[i] + im * cos_pos[i];
    }
}
#endif

/* SSE2/SSE3 RoPE: 2 pairs/iter; SSE3 uses addsub, SSE2 uses sign-mask to negate even lanes */
#if defined(PICOLM_SSE2) && !defined(PICOLM_AVX)
static void rope_sse(float *h, int half, const float *cos_pos, const float *sin_pos) {
    int i = 0;
#ifdef PICOLM_SSE3
    for (; i + 1 < half; i += 2) {
        __m128 v  = _mm_loadu_ps(h + i * 2);
        __m128 c2 = _mm_unpacklo_ps(_mm_load_ss(cos_pos + i), _mm_load_ss(cos_pos + i + 1));
        __m128 s2 = _mm_unpacklo_ps(_mm_load_ss(sin_pos + i), _mm_load_ss(sin_pos + i + 1));
        __m128 cv = _mm_shuffle_ps(c2, c2, _MM_SHUFFLE(1,1,0,0));
        __m128 sv = _mm_shuffle_ps(s2, s2, _MM_SHUFFLE(1,1,0,0));
        __m128 sw = _mm_shuffle_ps(v,  v,  _MM_SHUFFLE(2,3,0,1));
        _mm_storeu_ps(h + i * 2, _mm_addsub_ps(_mm_mul_ps(v, cv), _mm_mul_ps(sw, sv)));
    }
#else
    const __m128 sign = _mm_set_ps(1.0f, -1.0f, 1.0f, -1.0f);
    for (; i + 1 < half; i += 2) {
        __m128 v  = _mm_loadu_ps(h + i * 2);
        __m128 c2 = _mm_unpacklo_ps(_mm_load_ss(cos_pos + i), _mm_load_ss(cos_pos + i + 1));
        __m128 s2 = _mm_unpacklo_ps(_mm_load_ss(sin_pos + i), _mm_load_ss(sin_pos + i + 1));
        __m128 cv = _mm_shuffle_ps(c2, c2, _MM_SHUFFLE(1,1,0,0));
        __m128 sv = _mm_shuffle_ps(s2, s2, _MM_SHUFFLE(1,1,0,0));
        __m128 sw = _mm_shuffle_ps(v,  v,  _MM_SHUFFLE(2,3,0,1));
        __m128 a  = _mm_mul_ps(v, cv);
        __m128 b  = _mm_mul_ps(_mm_mul_ps(sign, sw), sv);
        _mm_storeu_ps(h + i * 2, _mm_add_ps(a, b));
    }
#endif
    for (; i < half; i++) {
        float r = h[i * 2], im = h[i * 2 + 1];
        h[i * 2]     = r * cos_pos[i] - im * sin_pos[i];
        h[i * 2 + 1] = r * sin_pos[i] + im * cos_pos[i];
    }
}
#endif

/* Rotary position encoding using pre-computed cos/sin tables */
void rope(float *q, float *k, int head_dim, int n_heads, int n_kv_heads,
          const float *cos_pos, const float *sin_pos, int rope_type, int half) {

    if (rope_type) {
        /* Qwen2 interleaved style: q[i] and q[i+half] are paired */
        for (int h = 0; h < n_heads; h++) {
            float *qh = q + h * head_dim;
            for (int i = 0; i < half; i++) {
                float q0 = qh[i], q1 = qh[i + half];
                qh[i]     = q0 * cos_pos[i] - q1 * sin_pos[i];
                qh[i + half] = q0 * sin_pos[i] + q1 * cos_pos[i];
            }
        }
        for (int h = 0; h < n_kv_heads; h++) {
            float *kh = k + h * head_dim;
            for (int i = 0; i < half; i++) {
                float k0 = kh[i], k1 = kh[i + half];
                kh[i]     = k0 * cos_pos[i] - k1 * sin_pos[i];
                kh[i + half] = k0 * sin_pos[i] + k1 * cos_pos[i];
            }
        }
    } else {
        /* Llama pairwise style: (q[2i], q[2i+1]) paired */
        for (int h = 0; h < n_heads; h++) {
            float *qh = q + h * head_dim;
#ifdef PICOLM_NEON
            int i = 0;
            for (; i + 3 < half; i += 4) {
                float32x4x2_t qv = vld2q_f32(qh + i * 2);
                float32x4_t cv = vld1q_f32(cos_pos + i);
                float32x4_t sv = vld1q_f32(sin_pos + i);
                float32x4_t new_even = vmlsq_f32(vmulq_f32(qv.val[0], cv), qv.val[1], sv);
                float32x4_t new_odd  = vmlaq_f32(vmulq_f32(qv.val[0], sv), qv.val[1], cv);
                float32x4x2_t result = {{ new_even, new_odd }};
                vst2q_f32(qh + i * 2, result);
            }
            for (; i < half; i++) {
                float q0 = qh[i * 2], q1 = qh[i * 2 + 1];
                qh[i * 2]     = q0 * cos_pos[i] - q1 * sin_pos[i];
                qh[i * 2 + 1] = q0 * sin_pos[i] + q1 * cos_pos[i];
            }
#elif defined(PICOLM_AVX512)
            rope_avx512(qh, half, cos_pos, sin_pos);
#elif defined(PICOLM_AVX)
            rope_avx(qh, half, cos_pos, sin_pos);
#elif defined(PICOLM_SSE2)
            rope_sse(qh, half, cos_pos, sin_pos);
#else
            for (int i = 0; i < half; i++) {
                float q0 = qh[i * 2], q1 = qh[i * 2 + 1];
                qh[i * 2]     = q0 * cos_pos[i] - q1 * sin_pos[i];
                qh[i * 2 + 1] = q0 * sin_pos[i] + q1 * cos_pos[i];
            }
#endif
        }
        for (int h = 0; h < n_kv_heads; h++) {
            float *kh = k + h * head_dim;
#ifdef PICOLM_NEON
            int i = 0;
            for (; i + 3 < half; i += 4) {
                float32x4x2_t kv = vld2q_f32(kh + i * 2);
                float32x4_t cv = vld1q_f32(cos_pos + i);
                float32x4_t sv = vld1q_f32(sin_pos + i);
                float32x4_t new_even = vmlsq_f32(vmulq_f32(kv.val[0], cv), kv.val[1], sv);
                float32x4_t new_odd  = vmlaq_f32(vmulq_f32(kv.val[0], sv), kv.val[1], cv);
                float32x4x2_t result = {{ new_even, new_odd }};
                vst2q_f32(kh + i * 2, result);
            }
            for (; i < half; i++) {
                float k0 = kh[i * 2], k1 = kh[i * 2 + 1];
                kh[i * 2]     = k0 * cos_pos[i] - k1 * sin_pos[i];
                kh[i * 2 + 1] = k0 * sin_pos[i] + k1 * cos_pos[i];
            }
#elif defined(PICOLM_AVX512)
            rope_avx512(kh, half, cos_pos, sin_pos);
#elif defined(PICOLM_AVX)
            rope_avx(kh, half, cos_pos, sin_pos);
#elif defined(PICOLM_SSE2)
            rope_sse(kh, half, cos_pos, sin_pos);
#else
            for (int i = 0; i < half; i++) {
                float k0 = kh[i * 2], k1 = kh[i * 2 + 1];
                kh[i * 2]     = k0 * cos_pos[i] - k1 * sin_pos[i];
                kh[i * 2 + 1] = k0 * sin_pos[i] + k1 * cos_pos[i];
            }
#endif
        }
    }
}

void silu(float *x, int size) {
    /* swish/silu: x / (1 + exp(-x))
     *
     * Pointwise, like GELU, and just as hot: the 48-layer Fimbulvetr prefill evaluates
     * 48 * 92 * 14336 = 63M SiLUs. Scalar expf made that ~4.8 ns/element (~300 ms);
     * the shared vector exp brings it to ~1 ns. PICOLM_SILU_F32=0 forces the scalar
     * path (for bit-exact comparisons).
     *
     * There is no hardware exp in SSE/AVX, so picolm_exp256_ps() builds it from a
     * 2^n split plus a Horner polynomial (see quant.c). */
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("PICOLM_SILU_F32");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
#if defined(PICOLM_HAVE_EXP256)
    if (mode) {
        int i = 0;
        const __m256 one = _mm256_set1_ps(1.0f);
        for (; i + 7 < size; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            __m256 e = picolm_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), v));  /* exp(-x) */
            _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, e)));
        }
        for (; i < size; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
        return;
    }
#endif
    for (int i = 0; i < size; i++) {
        x[i] = x[i] / (1.0f + expf(-x[i]));
    }
}

void gelu(float *x, int size) {
    /* Always use F32 GELU for numerical accuracy.
     * The F16 table lookup introduces quantization error that compounds
     * over 48 layers, especially problematic for GPT-2 on GPU where the
     * GPU GELU uses F32 tanh approximation. Matching GELU ensures GPU
     * and CPU produce consistent intermediate values. */
    picolm_gelu_f32(x, size);
}
/* Fused swiGLU: out = silu(gate) * up, one pass over the data.
 *
 * The unfused sequence in the FFN does:
 *     silu(gate, n);                  read gate,  write gate
 *     elemwise_mul(out, gate, up, n); read gate, read up, write out
 * i.e. 5 array touches for 1 element of useful work. Fusing does
 *     read gate, read up, write out  = 3 touches.
 * At the Qwen3.6-27B prefill shape (512 x 17408) that removes ~70 MB of
 * per-layer traffic, 48 times per ubatch.
 *
 * Uses the same picolm_exp256_ps() vector exp as silu(), so the arithmetic
 * per element is bit-identical to the unfused path. */
void silu_mul(float *out, const float *gate, const float *up, int size) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("PICOLM_SILU_F32");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
#if defined(PICOLM_HAVE_EXP256)
    if (mode) {
        int i = 0;
        const __m256 one = _mm256_set1_ps(1.0f);
        for (; i + 7 < size; i += 8) {
            __m256 g = _mm256_loadu_ps(gate + i);
            __m256 u = _mm256_loadu_ps(up + i);
            __m256 e = picolm_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), g));
            __m256 act = _mm256_div_ps(g, _mm256_add_ps(one, e));
            _mm256_storeu_ps(out + i, _mm256_mul_ps(act, u));
        }
        for (; i < size; i++) {
            float g = gate[i];
            out[i] = (g / (1.0f + expf(-g))) * up[i];
        }
        return;
    }
#endif
#if defined(PICOLM_NEON)
    /* NEON has no vector exp in this codebase (silu() is scalar on ARM too),
     * but the gate*up multiply can still be vectorised, which is what the
     * unfused elemwise_mul() path did. Keeps ARM from regressing. */
    if (mode) {
        int i = 0;
        for (; i + 3 < size; i += 4) {
            float act[4];
            for (int k = 0; k < 4; k++) {
                float g = gate[i + k];
                act[k] = g / (1.0f + expf(-g));
            }
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(act), vld1q_f32(up + i)));
        }
        for (; i < size; i++) {
            float g = gate[i];
            out[i] = (g / (1.0f + expf(-g))) * up[i];
        }
        return;
    }
#endif
    for (int i = 0; i < size; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

/* spark_gate_scale: batched per-head sigmoid gate for Spark-2.5 attention.
 *
 * out[i][h][d] = in[i][h][d] * sigmoid(gate[i][h])
 *   out:   [n_tokens][n_heads * head_dim]  (attention output, will be modified in-place)
 *   gate:  [n_tokens][n_heads]             (raw gate matmul output)
 *   in == out (the attention output is scaled in-place)
 *
 * Vectorised with picolm_exp256_ps() where available (8 sigmoids per iter),
 * scalar expf() fallback otherwise. The per-head multiply is a strided
 * broadcast scale (head_dim contiguous floats per head).
 */
void spark_gate_scale(float *attn, const float *gate, int n_tokens, int n_heads, int head_dim) {
#ifdef PICOLM_HAVE_EXP256
    /* Vectorised: process 8 heads at a time for the sigmoid, then
     * broadcast-scale head_dim floats per head. */
    const __m256 one = _mm256_set1_ps(1.0f);
    for (int bi = 0; bi < n_tokens; bi++) {
        const float *grow = gate + (size_t)bi * n_heads;
        float *arow = attn + (size_t)bi * n_heads * head_dim;
        int h = 0;
        for (; h + 7 < n_heads; h += 8) {
            __m256 g = _mm256_loadu_ps(grow + h);
            __m256 e = picolm_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), g));
            __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
            float sig8[8];
            _mm256_storeu_ps(sig8, sig);
            for (int k = 0; k < 8; k++) {
                __m256 scale = _mm256_set1_ps(sig8[k]);
                float *ah = arow + (size_t)(h + k) * head_dim;
                { int d = 0;
                for (; d + 7 < head_dim; d += 8)
                    _mm256_storeu_ps(ah + d, _mm256_mul_ps(_mm256_loadu_ps(ah + d), scale));
                for (; d < head_dim; d++) ah[d] *= sig8[k]; }
            }
        }
        for (; h < n_heads; h++) {
            float g = grow[h];
            float sig = 1.0f / (1.0f + expf(-g));
            __m256 scale = _mm256_set1_ps(sig);
            float *ah = arow + (size_t)h * head_dim;
            { int d = 0;
            for (; d + 7 < head_dim; d += 8)
                _mm256_storeu_ps(ah + d, _mm256_mul_ps(_mm256_loadu_ps(ah + d), scale));
            for (; d < head_dim; d++) ah[d] *= sig; }
        }
    }
#elif defined(PICOLM_NEON)
    /* NEON: vectorised sigmoid via exp(-g) approximation (4-wide),
     * using the same 2^n split as picolm_exp256_ps.
     * Then broadcast-scale head_dim floats per head (4-wide vmulq). */
    for (int bi = 0; bi < n_tokens; bi++) {
        const float *grow = gate + (size_t)bi * n_heads;
        float *arow = attn + (size_t)bi * n_heads * head_dim;
        int h = 0;
        for (; h + 3 < n_heads; h += 4) {
            float32x4_t gv = vld1q_f32(grow + h);
            /* exp(-g) via 2^n split: z = -g, n = z/ln2, f = z - n*ln2 */
            float32x4_t z = vnegq_f32(gv);
            z = vminq_f32(vmaxq_f32(z, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
            float32x4_t n = vdivq_f32(z, vdupq_n_f32(0.6931471805599453f));
            float32x4_t nr = vrndnq_f32(n);
            float32x4_t f = vsubq_f32(z, vmulq_f32(nr, vdupq_n_f32(0.6931471805599453f)));
            /* Taylor: e^f = 1 + f + f^2/2 + f^3/6 + f^4/24 + f^5/120 */
            float32x4_t q = vdupq_n_f32(1.0f / 120.0f);
            q = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), q, f);
            q = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  q, f);
            q = vfmaq_f32(vdupq_n_f32(0.5f),         q, f);
            q = vfmaq_f32(vdupq_n_f32(1.0f),         q, f);
            float32x4_t e = vfmaq_f32(vdupq_n_f32(1.0f), q, f);
            int32x4_t ni = vcvtq_s32_f32(nr);
            int32x4_t ei = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
            e = vmulq_f32(e, vreinterpretq_f32_s32(ei));
            /* sigmoid = 1 / (1 + exp(-g)) */
            float32x4_t sig = vrecpeq_f32(vaddq_f32(vdupq_n_f32(1.0f), e));
            sig = vmulq_f32(sig, vsubq_f32(vdupq_n_f32(2.0f), vmulq_f32(vaddq_f32(e, vdupq_n_f32(1.0f)), sig)));
            float sig4[4];
            vst1q_f32(sig4, sig);
            for (int k = 0; k < 4; k++) {
                float32x4_t scale = vdupq_n_f32(sig4[k]);
                float *ah = arow + (size_t)(h + k) * head_dim;
                int d = 0;
                for (; d + 3 < head_dim; d += 4) {
                    vst1q_f32(ah + d, vmulq_f32(vld1q_f32(ah + d), scale));
                }
                for (; d < head_dim; d++) ah[d] *= sig4[k];
            }
        }
        for (; h < n_heads; h++) {
            float g = grow[h];
            float sig = 1.0f / (1.0f + expf(-g));
            float32x4_t scale = vdupq_n_f32(sig);
            float *ah = arow + (size_t)h * head_dim;
            int d = 0;
            for (; d + 3 < head_dim; d += 4) {
                vst1q_f32(ah + d, vmulq_f32(vld1q_f32(ah + d), scale));
            }
            for (; d < head_dim; d++) ah[d] *= sig;
        }
    }
#else
    for (int bi = 0; bi < n_tokens; bi++) {
        const float *grow = gate + (size_t)bi * n_heads;
        float *arow = attn + (size_t)bi * n_heads * head_dim;
        for (int h = 0; h < n_heads; h++) {
            float sig = 1.0f / (1.0f + expf(-grow[h]));
            float *ah = arow + (size_t)h * head_dim;
            for (int d = 0; d < head_dim; d++) ah[d] *= sig;
        }
    }
#endif
}

void elemwise_mul(float *out, const float *a, const float *b, int size) {
#ifdef PICOLM_AVX512
    int i = 0;
    for (; i + 15 < size; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
    for (; i < size; i++) out[i] = a[i] * b[i];
#elif defined(PICOLM_NEON)
    int i = 0;
    for (; i + 3 < size; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < size; i++) out[i] = a[i] * b[i];
#elif defined(PICOLM_AVX)
    int i = 0;
    for (; i + 7 < size; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < size; i++) out[i] = a[i] * b[i];
#elif defined(PICOLM_SSE2)
    int i = 0;
    for (; i + 3 < size; i += 4) {
        _mm_storeu_ps(out + i, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    for (; i < size; i++) out[i] = a[i] * b[i];
#else
    for (int i = 0; i < size; i++) out[i] = a[i] * b[i];
#endif
}

void vec_add(float *a, const float *b, int size) {
#ifdef PICOLM_AVX512
    int i = 0;
    for (; i + 15 < size; i += 16) {
        _mm512_storeu_ps(a + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
    for (; i < size; i++) a[i] += b[i];
#elif defined(PICOLM_NEON)
    int i = 0;
    for (; i + 3 < size; i += 4) {
        vst1q_f32(a + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < size; i++) a[i] += b[i];
#elif defined(PICOLM_AVX)
    int i = 0;
    for (; i + 7 < size; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < size; i++) a[i] += b[i];
#elif defined(PICOLM_SSE2)
    int i = 0;
    for (; i + 3 < size; i += 4) {
        _mm_storeu_ps(a + i, _mm_add_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    for (; i < size; i++) a[i] += b[i];
#else
    for (int i = 0; i < size; i++) a[i] += b[i];
#endif
}
/* tensor_parallel_for: dispatches [0, count) across the thread pool.
 *
 * IMPORTANT: pool_wake() broadcasts unconditionally to every worker thread
 * that was ever spawned (pool_nworkers, fixed at startup by
 * tensor_threadpool_init()), not just the first `nt` of them. If this
 * function only filled generic_tasks[0..nt-1] and nt < pool_nworkers+1
 * (which happens any time count < n_threads -- e.g. attention with
 * n_heads=24 on a 32-thread build), the remaining worker threads still
 * wake up and execute whatever *stale* generic_tasks[] entry is sitting
 * in their slot from a previous, unrelated call -- often a dangling
 * pointer to a stack frame that has already returned. Worse, pool_wait()
 * only waits for `nt-1` completions total, counted across *all* workers
 * that happen to finish first; if a stale-slot worker finishes its
 * garbage task quickly, it can satisfy that count before a real worker
 * on a valid slot has finished writing its output -- a silent data race,
 * not just wasted CPU. This is the same hazard the matmul dispatchers in
 * this file have (they also only fill [0, nt)); it matters more here
 * because n_heads is usually smaller than n_threads on multi-core boxes,
 * so this path hits the stale case on every single token, whereas most
 * matmuls have output dims larger than the thread count and rarely do.
 *
 * Fix: always refresh every slot in [0, n_threads), giving unused slots
 * an empty (start == end) range so they safely no-op instead of running
 * leftover data. */
#if !defined(PICOLM_DOS)
/* Barrier profiling (enabled by PICOLM_BARRIER_PROF env var) */
static inline double barrier_now(void) {
#if defined(_MSC_VER)
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
#ifdef CLOCK_MONOTONIC
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
#endif
}
#else
static inline double barrier_now(void) { return 0.0; }
#endif
static int barrier_prof_on = -1;
static long barrier_dispatch_count;
static double barrier_ns_total;

/* ---- Multi-matmul dispatch --------------------------------------------- *
 *
 * Run N independent matmuls in ONE pool wake.
 *
 * GLM decode issues ~3000 matmul() calls per token: a MoE layer does 8 experts
 * x (gate, up, down) and a KDA layer does q,k,v,f,g,out. Each call is its own
 * wake/barrier, and each pays the same fixed cost. Batching independent
 * matmuls removes that cost for all but the first.
 *
 * Jobs in one call MUST be independent (different outputs; no job reads what
 * another writes).
 *
 * Distribution: a flat queue of (job, row-block) items claimed atomically, so
 * a slow job cannot stall the others. Blocks are contiguous and BLOCK rows
 * long, which keeps DRAM streams long (contiguous beats interleaved by ~34% on
 * this box) while spreading the threads' starting points across each matrix.
 *
 * Bit-identical to sequential matmul(): every output row is written exactly
 * once, by the same per-row kernel, in the same order. */
typedef struct {
    const float *xq;      /* quantized activations (job-independent storage) */
    const float *x_d;     /* fp32 deltas, for the Q8_0 path */
    int          owned;   /* 1 = malloc'd, free after the dispatch */
    int          usable;  /* 0 = fall back to per-row vec_dot on the raw x */
} mm_job_q_t;

typedef struct {
    const mm_job_t *jobs;
    mm_job_q_t     *q;      /* per-job quantized activations */
    int   n_jobs;
    int   block;
    int   nblocks;     /* sum over jobs of ceil(d / block) */
    int   cursor;
} mm_multi_t;

/* Per-job pre-quantized activations, computed once before the dispatch.
 *
 * Each job used to quantize its own activation inside mm_multi_run(), i.e. once
 * per (job, row-block) work item. In the MoE batch all 8 gate jobs share the
 * same `cur`, so that was the same 4096 floats quantized 16 times per layer --
 * it showed up as ~4% of decode (quantize_row_q8_K + q8_0_row_task).
 *
 * Quantizing once per job outside the parallel region removes the duplication
 * without serialising anything meaningful: `n` per job is small, and the old
 * code paid for it *inside* the pool anyway. */
static void mm_multi_run(mm_multi_t *c, int item) {
    int rem = item;
    for (int j = 0; j < c->n_jobs; j++) {
        const mm_job_t *jb = &c->jobs[j];
        const int nb = (jb->d + c->block - 1) / c->block;
        if (rem >= nb) { rem -= nb; continue; }

        int r0 = rem * c->block;
        int r1 = r0 + c->block;
        if (r1 > jb->d) r1 = jb->d;

        const type_info_t *ti = typeinfo(jb->qtype);
        const size_t row_bytes = gguf_type_row_size(jb->qtype, jb->n);
        const char *w = (const char *)jb->W;
        const mm_job_q_t *q = &c->q[j];

        if (!ti || ti->act_fmt == ACT_FMT_F32 || !q->usable) {
            for (int i = r0; i < r1; i++)
                jb->out[i] = vec_dot(w + (size_t)i * row_bytes, jb->x, jb->n, jb->qtype);
            return;
        }
        matmul_task_t t;
        memset(&t, 0, sizeof t);
        t.out = jb->out; t.x = q->xq; t.x_d = q->x_d;
        t.W = w; t.row_bytes = row_bytes; t.n = jb->n; t.d = jb->d;
        t.start = r0; t.end = r1; t.qtype = jb->qtype; t.n_batch = 0;
        t.x_is_q8k = (ti->act_fmt == ACT_FMT_Q8_K) ? 1 : 0;
        matmul_worker_f(&t);
        return;
    }
}

static void mm_multi_task(int tid, void *ctx) {
    mm_multi_t *c = (mm_multi_t *)ctx;
    (void)tid;
    for (;;) {
        int it = PICOLM_ATOMIC_FETCH_ADD(&c->cursor, 1);
        if (it >= c->nblocks) break;
        mm_multi_run(c, it);
    }
}

int tensor_matmul_multi(const mm_job_t *jobs, int n_jobs) {
    if (!jobs || n_jobs <= 0) return 1;
    if (n_threads <= 1 || tl_in_parallel) return 0;   /* caller runs them */
    mm_multi_t c;
    c.jobs = jobs;
    c.n_jobs = n_jobs;
    c.block = matmul_chunk_rows() > 0 ? matmul_chunk_rows() : 32;
    c.nblocks = 0;
    for (int j = 0; j < n_jobs; j++)
        c.nblocks += (jobs[j].d + c.block - 1) / c.block;
    c.cursor = 0;
    if (c.nblocks < 2) return 0;     /* not worth a dispatch */

    /* Quantize each UNIQUE activation once, here, instead of per work item.
     *
     * The MoE batch passes 2 jobs per expert (gate + up) that share the same
     * `cur`, and the deepseek2 batched attention passes T*128 absorb jobs
     * whose activations are all distinct -- so dedup by (x pointer, n,
     * qtype): the MoE case quantizes 8 times instead of 16, everything else
     * is unchanged. */
    mm_job_q_t qbufs[64];
    mm_job_q_t *q = n_jobs <= 64 ? qbufs : (mm_job_q_t *)malloc((size_t)n_jobs * sizeof *q);
    if (!q) return 0;
    int first_of[256];                     /* first job index with same activation */
    int n_first = 0;
    for (int j = 0; j < n_jobs; j++) {
        q[j].xq = NULL; q[j].x_d = NULL; q[j].owned = 0; q[j].usable = 0;
        const type_info_t *ti = typeinfo(jobs[j].qtype);
        if (!ti || ti->act_fmt == ACT_FMT_F32) { first_of[j] = -1; continue; }
        int hit = -1;
        for (int u = 0; u < n_first; u++) {
            const int f = first_of[u];
            if (jobs[f].x == jobs[j].x && jobs[f].n == jobs[j].n &&
                jobs[f].qtype == jobs[j].qtype) { hit = f; break; }
        }
        if (hit >= 0) {
            first_of[j] = hit;
            q[j] = q[hit];                 /* share the quantized buffers */
            q[j].owned = 0;                /* only the first occurrence frees */
            continue;
        }
        first_of[j] = j; n_first++;
        quant_buf_t qb = quant_activations_ex(jobs[j].qtype, jobs[j].x, 1, jobs[j].n,
                                              NULL, 0, 1);
        if (!qb.qbuf) continue;
        /* qb is already heap-owned (we passed no scratch); take it over. */
        q[j].xq = qb.qbuf; q[j].x_d = qb.dbuf; q[j].owned = 1; q[j].usable = 1;
    }

    c.q = q;
    tensor_parallel_for(n_threads, mm_multi_task, &c);

    for (int j = 0; j < n_jobs; j++)
        if (q[j].owned) free((void *)q[j].xq);
    if (q != qbufs) free(q);
    return 1;
}

void tensor_parallel_for(int count, void (*fn)(int idx, void *ctx), void *ctx) {
    if (n_threads <= 1 || count < 2 || tl_in_parallel) {
        for (int i = 0; i < count; i++) fn(i, ctx);
        return;
    }
    if (barrier_prof_on < 0) {
        barrier_prof_on = getenv("PICOLM_BARRIER_PROF") ? 1 : 0;
        region_prof_on = getenv("PICOLM_REGION_PROF") ? 1 : 0;
        if (region_prof_on) atexit(region_prof_print);
        if (getenv("PICOLM_THREAD_PROF")) tensor_thread_profile_set(1);
    }
    int prof = barrier_prof_on;
    const int thp_on = (thprof_on == 1);
    double t0 = (prof || region_prof_on || thp_on) ? barrier_now() : 0;
    int nt = pool_total_threads(n_threads);
    int want = n_threads < nt ? n_threads : nt;
    int active = want > count ? count : want;
    int thp = thp_on ? thprof_slot(fn) : -1;
    if (thp >= 0) memset(thprof_tl_used, 0, sizeof thprof_tl_used);
    int chunk = (count + active - 1) / active;
    for (int t = 0; t < active; t++) {
        generic_tasks[t].fn = fn;
        generic_tasks[t].ctx = ctx;
        generic_tasks[t].start = t * chunk;
        generic_tasks[t].end = (t + 1) * chunk;
        if (generic_tasks[t].end > count) generic_tasks[t].end = count;
        /* Contiguous chunk: MUST reset stride. tensor_parallel_for_strided()
         * leaves stride = active in these (static) slots; generic_worker_f()
         * would otherwise walk the chunk with that stale stride and silently
         * skip every index but the first whenever count > active. */
        generic_tasks[t].stride = 1;
    }
    for (int t = active; t < nt; t++) {
        generic_tasks[t].start = 0;
        generic_tasks[t].end = 0;
        generic_tasks[t].stride = 1;
    }
    pool_mode = 1;
    pool_wake(nt);
    /* main thread does task 0 */
    tl_in_parallel = 1;
    if (thp >= 0) thprof_task_begin(0);
    generic_worker_f(&generic_tasks[0]);
    if (thp >= 0) thprof_task_end(0);
    tl_in_parallel = 0;
    pool_wait(nt);
    pool_mode = 0;
    if (thp >= 0) {
        double wall = barrier_now() - t0, cpu = thprof_tl_s[0], tmax = thprof_tl_s[0];
        for (int t = 1; t < active; t++) {
            cpu += thprof_tl_s[t];
            if (thprof_tl_s[t] > tmax) tmax = thprof_tl_s[t];
        }
        thprof_t *p = &thprof[thp];
        p->wall_s += wall; p->cpu_s += cpu;
        if (wall > p->wall_max_s) p->wall_max_s = wall;
        if (tmax > p->cpu_max_s) p->cpu_max_s = tmax;
        p->calls++; p->threads_used += active; p->items += count;
    }
    if (prof) {
        barrier_dispatch_count++;
        barrier_ns_total += (barrier_now() - t0) * 1e9;
        if (barrier_dispatch_count == 48*8) {
            fprintf(stderr, "[BARRIER] %ld dispatches, total %.1f ms\n",
                    barrier_dispatch_count, barrier_ns_total / 1e6);
        }
    }
    /* Per-dispatch-site wall-time profile (PICOLM_REGION_PROF=1).
     * Keyed by task fn pointer + dispatch size, to attribute parallel-region
     * wall time to the caller (attention tiles vs FFN qgemm vs dual etc). */
    if (region_prof_on) {
        int slot = -1;
        for (int i = 0; i < region_prof_n; i++) {
            if (region_prof_fn[i] == fn) { slot = i; break; }
        }
        if (slot < 0 && region_prof_n < 32) {
            slot = region_prof_n++;
            region_prof_fn[slot] = fn;
            region_prof_name[slot] = fn_name_hint(fn);
            region_prof_d[slot] = 0;
            region_prof_cnt[slot] = 0;
            region_prof_max[slot] = 0;
        }
        if (slot >= 0) {
            double dt = barrier_now() - t0;
            region_prof_d[slot] += dt;
            region_prof_cnt[slot]++;
            if (dt > region_prof_max[slot]) region_prof_max[slot] = dt;
        }
    }
}

/* Strided variant of tensor_parallel_for: thread t processes indices
 * t, t+active, t+2*active, ... instead of a contiguous chunk.
 *
 * Use when per-index work grows (or shrinks) monotonically with the index -
 * e.g. causal attention tiling, where task index maps to (kv_head, token
 * group) and the number of visible KV tiles grows linearly with the group
 * index. Contiguous chunking then hands the last thread ~count/active
 * consecutive heavy tasks while the first thread gets only light ones
 * (max/min load ratio ~ chunk for triangular workloads); striding
 * interleaves heavy and light tasks so every thread's total converges to
 * the mean (max/min ~1.05 for the triangular case at 24 threads).
 *
 * For uniform-cost workloads both schedules are equivalent; stride > 1
 * only costs a tiny bit of cache locality (consecutive indices tend to
 * share source data).
 *
 * Scratch-safety: callers that allocate per-task scratch slots indexed by
 * "task_idx % max_concurrent" stay safe, since striding preserves the
 * invariant that concurrently running tasks (one per active thread, the
 * first `active` indices in wave w are t=w*active+t for t<active) touch
 * distinct slots. Wave 0 runs indices 0..active-1 = slot per thread;
 * wave w runs indices w*active + t, all distinct modulo max_concurrent
 * as long as max_concurrent >= active (guaranteed by the caller). */
/* ---- Dynamic claiming over the pool ------------------------------------------------------
 * Uses PICOLM_ATOMIC_FETCH_ADD for cross-platform portability (GCC builtins,
 * MSVC Interlocked, or non-atomic fallback). */
typedef struct { int count; int next; void (*fn)(int, void *); void *ctx; } dyn_claim_t;

static void dyn_claim_worker(int idx, void *p) {
    (void)idx;
    dyn_claim_t *d = (dyn_claim_t *)p;
    for (;;) {
        const int i = PICOLM_ATOMIC_FETCH_ADD(&d->next, 1);
        if (i >= d->count) break;
        d->fn(i, d->ctx);
    }
}

void tensor_parallel_for_dyn(int count, void (*fn)(int idx, void *ctx), void *ctx) {
    if (n_threads <= 1 || count < 2 || tl_in_parallel) {
        for (int i = 0; i < count; i++) fn(i, ctx);
        return;
    }
    dyn_claim_t d = { count, 0, fn, ctx };
    const int nt = pool_total_threads(n_threads);
    int want = n_threads < nt ? n_threads : nt;
    if (want > count) want = count;
    tensor_parallel_for(want, dyn_claim_worker, &d);
}

/* ---- Many batched GEMMs, one pool dispatch ----------------------------------------------- */
#if (defined(__AVX2__) && defined(__F16C__)) || defined(__ARM_NEON)
#define PICOLM_BMULTI 1
#endif

int tensor_matmul_batch_multi_ok(gguf_type_t qtype, int n, int d) {
#ifdef PICOLM_BMULTI
    /* Trust list: quant types whose table GEMM has been PROVEN safe to call on
     * a row sub-range, i.e. fn_gemm(nr, ncols, n, W + r0*row_bytes, acts,
     * out + r0, bs=d, 0, 1) computes exactly rows [r0, r0+nr) and writes
     * nothing else. See tests/test_bmulti_chunk.c, which compares that call
     * against a dequantise-and-dot oracle over the MoE FFN shapes.
     *
     * TODO(bmulti coverage): every quant type a user can put in a GGUF is a
     * legitimate MoE expert type, and a MoE model whose experts are NOT on this
     * list silently gets no expert batching (and, on the expert-parallel path,
     * is measurably SLOWER than the sequential reference). Verified with
     * `make check-bmulti-chunk` (1440 cases, all passing):
     *
     *   chunk-safe, table GEMM:  iq6_k, iq3_xxs, iq3_s, iq3_k, q6_k, q5_k,
     *                            q3_k, q2_k, iq4_xs, iq2_k
     *   listed here:             iq6_k, iq3_xxs, iq3_s
     *   not yet listed, but SHOULD BE TRIED (has a fn_gemm, untested):
     *     iq4_k      -- sgemm_iq4_k_q8_k_best, same kq_best shape as the rest.
     *                    Add "iq4_k" to tests/test_bmulti_chunk.c's type table
     *                    first; it is missing there, so it has never been run.
     *
     *   structurally CANNOT use this engine: rows_per_block > 1
     *     (iq2_k_r4, iq3_k_r4, iq4_k_r4, iq4_nl_r4, q5_k_r4, q4_k_r4, q2_k_r4,
     *      iq3_xxs_r4, iq4_xs_r8, q6_k_r4, q4_0_r8, q8_k_r8, q4_0_4_4,
     *      q4_0_4_8, q4_0_8_8, q4i_0_8_8, q8_0_r8)
     *     These interleave 4 (or 8) logical rows inside every block, so the byte
     *     offset of logical row r is NOT r * gguf_type_row_size(); it is
     *     (r / rpb) * row_size * rpb + (r % rpb) within that group.
     *     bmulti_gemm_task computes `W + r0 * row_bytes` and `out + r0`, which
     *     is wrong for them by construction -- they would read the wrong rows
     *     rather than merely split them badly. Supporting them needs the job
     *     list to carry rows_per_block and the task to translate a logical row
     *     range into whole interleaved groups. Real work; do not "just add them".
     *
     *   no fn_gemm at all (their GEMM lives in a dedicated matmul_batch branch,
     *   or they have no table GEMM at all):
     *     q4_1, q5_1, q1_0, q2_0, q6_0, q4_0_4_4/4_8/8_8, q8_k, and the
     *     F32/F16/BF16 family (no quantisation).
     *     (iq1_s, iq2_xxs, iq2_xs and iq2_s used to be on this list; they all
     *      reach a table GEMM now and have been verified chunk-safe, so they are
     *      in the switch below. The comment was the only place that said
     *      otherwise.)
     *
     * To add one:
     *   1. run `PICOLM_BMULTI_TEST_TYPES=<name> make check-bmulti-chunk`
     *   2. if it reports chunk-safe, add the type here
     *   3. if it reports DATA-BAD, fix make_weights() in the test (a format
     *      that keeps `d` somewhere other than offset 0) -- that is a test bug,
     *      not a chunk-safety verdict
     *   4. if it reports CHUNK-UNSAFE, leave it out and either fix the kernel's
     *      row-slicing or record here why it cannot be chunked */
    const type_info_t *ti = typeinfo(qtype);
    if (!ti || !ti->fn_gemm) return 0;
    /* Activation format is NOT restricted to Q8_K any more: the Q8_0-activation
     * family (Q8_0/Q4_0/Q5_0/IQ4_NL) is supported through the adapters, and the
     * multi engine sizes and strides its scratch from qtype_act_format(). */
    if (n < 32 || (n % 32) != 0 || d < 8 || (d % 8) != 0) return 0;
    /* The K-quant / IQ kernels still need whole 256-value superblocks. */
    if (ti->act_fmt != ACT_FMT_Q8_0 && (n % 256) != 0) return 0;
    switch (qtype) {
    case GGUF_TYPE_IQ6_K:    /* original entry (GLM-5 experts) */
    case GGUF_TYPE_IQ3_XXS:  /* verified for DeepSeek-V3 routed experts */
    case GGUF_TYPE_IQ3_S:    /* verified; DeepSeek-V3 attention projections */
    case GGUF_TYPE_IQ2_XXS:  /* verified (make check-bmulti-chunk); Ergo routed experts (up) */
    case GGUF_TYPE_IQ2_S:    /* verified (make check-bmulti-chunk); Ergo IQ2_S routed experts */
    case GGUF_TYPE_IQ1_S:    /* verified (make check-bmulti-chunk); DeepSeek-V4.1 experts,
                              * gate/up on layers 0-19 and down on 0-4. Reaches its GEMM
                              * through sgemm_iq1_s_q8_k_best (kq_best shape, same as IQ6_K). */
    case GGUF_TYPE_IQ2_XS:   /* verified (make check-bmulti-chunk); DeepSeek-V4.1 down
                              * projections on layers 30-39. This type had NO fn_gemm at all
                              * until vec_dot_iq2_xs_q8_k_cols was added, so every IQ2_XS
                              * expert ran the row-parallel GEMV instead. */
    case GGUF_TYPE_IQ3_K:
    case GGUF_TYPE_Q6_K:
    case GGUF_TYPE_Q5_K:
    case GGUF_TYPE_Q3_K:
    case GGUF_TYPE_Q2_K:
    case GGUF_TYPE_IQ4_XS:
    case GGUF_TYPE_IQ2_K:
    case GGUF_TYPE_IQ4_K:
    /* These four/five reach their GEMM through the adapters at the bottom of
     * sgemm_iq6_k.c: picolm_sgemm_d for the Q8_0-activation family, and
     * picolm_sgemm_d_q4k for Q4_K (whose table entry was NULL on non-NEON). */
    case GGUF_TYPE_Q8_0:
    case GGUF_TYPE_Q4_0:
    case GGUF_TYPE_Q5_0:
    case GGUF_TYPE_IQ4_NL:
    case GGUF_TYPE_MXFP4:  /* verified (make check-bmulti-chunk); DeepSeek-V4.1 experts (down) */
    case GGUF_TYPE_Q4_K:
        return 1;
    default:
        return 0;
    }
#else
    (void)qtype; (void)n; (void)d;
    return 0;
#endif
}

#ifdef PICOLM_BMULTI
typedef struct {
    const mm_bjob_t *jobs;
    int n_jobs;
    char **qbuf;             /* per job: quantized activations (Q8_K rows) */
    const type_info_t **ti;
    size_t *row_bytes;       /* per job: weight row bytes */
    size_t *q_off;           /* per job: offset into the scratch */
    const float **q_d;       /* per job: fp32 per-block deltas (Q8_0-family only, else NULL) */
    size_t *q_dstride;       /* per job: delta stride per activation row, in floats */
    char *scratch;           /* malloc'd block (freed/grown here) */
    char *qbase;             /* 64-byte aligned start of the usable area */
    size_t scratch_cap;
    int *t_job, *t_r0, *t_nr; /* chunk task list */
    int n_tasks;
    volatile int failed;
} bmulti_t;

/* Activation-buffer bytes for one job's quantized activations.
 *
 * This used to hardcode block_q8_K, which is the format for the K-quant / IQ
 * weight families. Types on the ACT_FMT_Q8_0 side (Q8_0, Q4_0, Q5_0, IQ4_NL) use
 * the smaller block_q8_0, so the hardcoded size over-allocated by ~8x -- harmless
 * in itself, but it also meant qtype_act_format() was never consulted here and
 * those types could not participate at all. Everything that sizes or strides the
 * scratch now goes through this one function, so the two cannot drift apart.
 *
 * It MUST mirror quant_activations_ex() term for term, including the separate
 * per-block float delta plane that sits after the blocks in the Q8_0 layout.
 * It did not (blocks only), and the consequence was a heap overflow rather than
 * a crash at the point of the error: quant_activations_ex() only mallocs its
 * own buffer when `total > scratch_size`, so with the deltas unaccounted for a
 * job's `total` still fitted inside the sum of the rounded-up slices, took
 * `scratch` as its buffer, and then wrote its delta plane straight over the
 * NEXT job's blocks (and past the end of the allocation for the last job).
 * That surfaced as `free(): invalid next size` inside this file's own
 * realloc block, one MoE layer later -- i.e. as a mysterious abort far from
 * the bug. Sizes here are per job; the caller rounds each up to 64 bytes. */
static size_t bmulti_act_bytes(gguf_type_t qtype, int n_batch, int n)
{
    switch (qtype_act_format(qtype)) {
    case ACT_FMT_Q8_0:
        /* blocks, then one float delta per 32-value block (qb.dbuf) */
        return (size_t)n_batch * (size_t)(n / 32)  * (sizeof(block_q8_0) + sizeof(float));
    case ACT_FMT_Q8_K: return (size_t)n_batch * (size_t)(n / 256) * sizeof(block_q8_K);
    case ACT_FMT_Q8_2: return (size_t)n_batch * (size_t)(n / 32)  * sizeof(block_q8_2);
    default:           return 0;   /* F32: no table GEMM, never reaches here */
    }
}

/* ---- One-time runtime cross-check per quant type -------------------------
 *
 * The chunk contract (fn_gemm computes exactly rows [r0,r0+nr)) is verified
 * offline by tests/test_bmulti_chunk.c for every type on the trust list. That
 * test cannot see a user's actual GGUF, though: a build/platform with a
 * different SIMD tier compiles DIFFERENT kernels under the same type id, and a
 * kernel bug in one of those paths would be silent -- tensor_matmul_batch_multi
 * only notices fn_gemm returning 0, not a kernel that writes the wrong rows.
 *
 * So the first time a type is used, recompute ONE job through matmul_batch (the
 * proven path, already validated against a float oracle) and compare. A
 * mismatch disables the type for the rest of the process and says so, rather
 * than silently producing wrong logits. Cost: one extra GEMM per type per run.
 *
 * PICOLM_BMULTI_VERIFY=0 skips the check (not recommended);
 * PICOLM_BMULTI_VERIFY=strict aborts instead of falling back.
 *
 * State is per-process and monotonic (0 = untried, 1 = ok, -1 = failed), so it
 * needs no locking: tensor_matmul_batch_multi runs on the orchestrator thread.
 */
#define BMULTI_VERIFY_TYPES 64
static int bmulti_verify_state[BMULTI_VERIFY_TYPES];

static int bmulti_verify_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("PICOLM_BMULTI_VERIFY");
        if (!e) m = 1;
        else if (e[0] == '0') m = 0;
        else if (e[0] == 's' || e[0] == 'S') m = 2;   /* strict */
        else m = 1;
    }
    return m;
}

/* Returns 1 to proceed with the multi engine, 0 to make the caller fall back. */
static int bmulti_verify(const mm_bjob_t *J)
{
    const int mode = bmulti_verify_mode();
    if (!mode) return 1;
    const int qt = (int)J->qtype;
    if (qt < 0 || qt >= BMULTI_VERIFY_TYPES) return 1;

    if (bmulti_verify_state[qt] == 0) {
        const size_t row_bytes = gguf_type_row_size(J->qtype, J->n);
        float *ref = (float *)malloc((size_t)J->n_batch * (size_t)J->d * sizeof(float));
        if (!ref) { bmulti_verify_state[qt] = 1; return 1; }
        matmul_batch(ref, J->x, J->n_batch, J->W, J->n, J->d, J->qtype);

        double worst = 0.0, scale = 0.0, sum = 0.0;
        for (size_t i = 0; i < (size_t)J->n_batch * (size_t)J->d; i++) {
            const double a = (double)ref[i], b = (double)J->out[i];
            if (isnan(a) != isnan(b)) { worst = INFINITY; break; }
            const double df = fabs(a - b);
            if (df > worst) worst = df;
            /* Compare against the mean magnitude, not the max: a max element
             * can be orders of magnitude above the rest and would hide a
             * relative error that matters. */
            sum += fabs(a);
        }
        scale = sum / (double)((size_t)J->n_batch * (size_t)J->d);
        if (scale < 1e-9) scale = 1.0;
        /* Chunked vs full-batch differ only by fp32 association order, ~1e-6
         * relative. 1e-3 relative to the mean leaves a wide margin for
         * different tiling while still catching structural corruption (wrong
         * row, unwritten chunk, neighbour clobber), which is O(1). */
        const int bad = !(worst / scale <= 1e-3);
        if (bad) {
            bmulti_verify_state[qt] = -1;
            fprintf(stderr,
                    "ERROR: multi-GEMM self-check FAILED for qtype %d (n=%d d=%d ncols=%d):\n"
                    "       max deviation %.3e vs mean magnitude %.3e.\n"
                    "       This build's kernel for that type does not produce the same rows as\n"
                    "       matmul_batch, so expert batching is DISABLED for it.\n"
                    "       Device: please report; workaround PICOLM_GLM5_MOE_EP=0.\n",
                    qt, J->n, J->d, J->n_batch, worst, scale);
            if (mode == 2) abort();
            free(ref);
            return 0;
        }
        bmulti_verify_state[qt] = 1;
        free(ref);
    }
    return bmulti_verify_state[qt] > 0;
}

static void bmulti_quant_task(int j, void *p) {
    bmulti_t *c = (bmulti_t *)p;
    const mm_bjob_t *J = &c->jobs[j];
    const size_t sz = bmulti_act_bytes(J->qtype, J->n_batch, J->n);
    quant_buf_t qb = quant_activations_ex(J->qtype, J->x, J->n_batch, J->n, c->qbase + c->q_off[j], sz, 1);
    /* `owned` means quant_activations_ex() did NOT fit in the slice we handed
     * it and allocated its own buffer. That is a sizing bug in
     * bmulti_act_bytes() -- and one that used to be silent, because the job's
     * own total did fit while its delta plane overran the next slice. Treat it
     * as a hard failure so the caller recomputes the layer through the proven
     * path instead of returning corrupted activations. */
    if (!qb.qbuf || qb.owned) {      /* must have used our slice (it fits exactly) */
        if (qb.qbuf && qb.owned) free(qb.qbuf);
        if (getenv("PICOLM_BMULTI_DBG"))
            fprintf(stderr, "[bmulti] job %d qtype=%d fmt=%d nb=%d n=%d owned=%d -> failed\n",
                    j, (int)J->qtype, (int)qtype_act_format(J->qtype), J->n_batch, J->n,
                    qb.qbuf ? (int)qb.owned : -1);
        c->failed = 1;
        return;
    }
    c->qbuf[j] = (char *)qb.qbuf;
    c->q_d[j] = qb.dbuf;
    /* deltas are one float per 32-value block for Q8_0-family; 0 when absent */
    c->q_dstride[j] = qb.dbuf ? (size_t)(J->n / 32) : 0;
}

static void bmulti_gemm_task(int i, void *p) {
    bmulti_t *c = (bmulti_t *)p;
    if (c->failed) return;
    const int j = c->t_job[i], r0 = c->t_r0[i], nr = c->t_nr[i];
    const mm_bjob_t *J = &c->jobs[j];
    const int r = c->ti[j]->fn_gemm(nr, J->n_batch, J->n,
                                    (const char *)J->W + (size_t)r0 * c->row_bytes[j],
                                    c->qbuf[j], J->out + r0, (size_t)J->d, 0, 1);
    if (r == 0) c->failed = 1;
}

/* Rows of a weight matrix per dispatch task.
 *
 * This was 64, which is right for ONE big job (a dense projection: you want ~24
 * tasks to fill a 24-thread pool, no more) but wrong for the MoE job list. With
 * 256 experts each having ~2000 rows, a 64-row chunk produces 250+ tasks for
 * gate alone; the constant per-task cost (job-index load, kernel entry, its own
 * row-partition arithmetic) stops being amortised and throughput drops.
 *
 * Measured on DeepSeek-V3 IQ3_XXS, 86-token prefill, gate+up+down:
 *   64 rows  -> 22.4 s    128 -> 18.9 s    256 -> 17.1 s    384 -> 17.3 s
 * The sequential reference for the same run is 21.4 s. 256 is the knee; larger
 * only reduces the task count further and starts to hurt tail balance when a
 * single expert has few rows.
 *
 * PICOLM_BMULTI_ROWS overrides it (rounded down to a multiple of 8, min 8). */
static int bmulti_chunk_rows(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PICOLM_BMULTI_ROWS");
        v = e ? atoi(e) : 256;
        if (v < 8) v = 8;
        v &= ~7;
    }
    return v;
}
#endif

int tensor_matmul_batch_multi(const mm_bjob_t *jobs, int n_jobs) {
#ifdef PICOLM_BMULTI
    if (!jobs || n_jobs <= 0 || tl_in_parallel) return 0;
    /* n_batch == 1: decode MoE groups the per-expert GEMVs of one layer
     * (6 experts x gate+up, then 6 downs) into one dispatch each. With
     * n_batch=1 per job the old code fell back to the serial per-expert
     * matmul() path: 18 pool dispatches per layer, each with only 9-20
     * row-chunk tasks on a 24-thread pool. The bmulti machinery itself
     * is nb-agnostic (per-job quantize + fn_gemm rows), and the one-time
     * bmulti_verify self-check compares against the matmul_batch
     * reference for the exact (qtype, n, d, nb) seen, so nb=1 is checked
     * like any other shape. PICOLM_BMULTI_NB1=0 restores the old
     * rejection. */
    static int nb1_ok = -1;
    if (nb1_ok < 0) {
        const char *e = getenv("PICOLM_BMULTI_NB1");
        nb1_ok = (e && e[0] == '0') ? 0 : 1;
    }
    for (int j = 0; j < n_jobs; j++)
        if (!jobs[j].W || !jobs[j].out || !jobs[j].x ||
            jobs[j].n_batch < (nb1_ok ? 1 : 2) ||
            !tensor_matmul_batch_multi_ok(jobs[j].qtype, jobs[j].n, jobs[j].d)) return 0;

    static bmulti_t c;                       /* main thread only; arrays grown and kept */
    static size_t cap_jobs, cap_tasks;
    const int R = bmulti_chunk_rows();
    size_t n_tasks = 0, q_total = 0;
    for (int j = 0; j < n_jobs; j++) {
        n_tasks += (size_t)(jobs[j].d + R - 1) / R;
        q_total += ((bmulti_act_bytes(jobs[j].qtype, jobs[j].n_batch, jobs[j].n) + 63) & ~(size_t)63);
    }
    if ((size_t)n_jobs > cap_jobs) {
        free(c.qbuf); free(c.ti); free(c.row_bytes); free(c.q_off);
        free(c.q_d); free(c.q_dstride);
        c.qbuf = (char **)malloc(n_jobs * sizeof(char *));
        c.ti = (const type_info_t **)malloc(n_jobs * sizeof(void *));
        c.row_bytes = (size_t *)malloc(n_jobs * sizeof(size_t));
        c.q_off = (size_t *)malloc(n_jobs * sizeof(size_t));
        c.q_d = (const float **)malloc(n_jobs * sizeof(float *));
        c.q_dstride = (size_t *)malloc(n_jobs * sizeof(size_t));
        cap_jobs = (c.qbuf && c.ti && c.row_bytes && c.q_off && c.q_d && c.q_dstride)
                   ? (size_t)n_jobs : 0;
    }
    if (n_tasks > cap_tasks) {
        free(c.t_job); free(c.t_r0); free(c.t_nr);
        c.t_job = (int *)malloc(n_tasks * sizeof(int));
        c.t_r0  = (int *)malloc(n_tasks * sizeof(int));
        c.t_nr  = (int *)malloc(n_tasks * sizeof(int));
        cap_tasks = (c.t_job && c.t_r0 && c.t_nr) ? n_tasks : 0;
    }
    /* qbase is 64-byte ALIGNED UP from c.scratch, so the usable window is
     * [qbase, qbase + q_total) and qbase can be as much as 63 bytes past
     * c.scratch. The capacity test must account for that shift.
     *
     * It did not: the buffer was allocated at `q_total + 64` and the growth
     * test was a bare `q_total > scratch_cap`. That leaves only 64 - shift
     * usable bytes of headroom, so a later call whose q_total was within 64 of
     * the previous one skipped the realloc while its slices ended up to
     * `shift` bytes past the end of the allocation --
     *   q_total = 578880, shift = 48, alloc_end = scratch + 578928,
     *   last slice ends at qbase + q_total = scratch + 578928 ... +48.
     * Measured live: the last slice ended 48 bytes past alloc_end. That is a
     * heap smash whose only visible symptom is `free(): invalid next size`
     * inside this very function, one MoE layer later. */
    if (q_total + 64 > c.scratch_cap) {
        free(c.scratch);
        c.scratch = (char *)malloc(q_total + 64);
        c.scratch_cap = c.scratch ? q_total + 64 : 0;
    }
    if (!cap_jobs || !cap_tasks || !c.scratch_cap || (size_t)n_jobs > cap_jobs || n_tasks > cap_tasks ||
        q_total + 64 > c.scratch_cap) return 0;

    /* 64-byte-align the scratch base, then hand each job a 64-byte-aligned slice */
    c.qbase = (char *)(((uintptr_t)c.scratch + 63) & ~(uintptr_t)63);
    c.jobs = jobs; c.n_jobs = n_jobs; c.failed = 0;
    size_t off = 0; int t = 0;
    for (int j = 0; j < n_jobs; j++) {
        c.ti[j] = typeinfo(jobs[j].qtype);
        c.row_bytes[j] = gguf_type_row_size(jobs[j].qtype, jobs[j].n);
        c.q_off[j] = off;
        off += ((bmulti_act_bytes(jobs[j].qtype, jobs[j].n_batch, jobs[j].n) + 63) & ~(size_t)63);
        for (int r0 = 0; r0 < jobs[j].d; r0 += R) {
            c.t_job[t] = j; c.t_r0[t] = r0;
            c.t_nr[t] = (jobs[j].d - r0 < R) ? jobs[j].d - r0 : R;
            t++;
        }
    }
    c.n_tasks = t;
    /* PICOLM_BMULTI_CANARY=1: put a canary in the unused tail of every slice,
     * so an activation-quantisation overflow is reported by the call that
     * caused it instead of by glibc one realloc later ("free(): invalid next
     * size"), which is how the bmulti_act_bytes() deltas bug presented. The
     * tail is empty by construction (each slice is rounded up to 64 bytes and
     * is written only up to act_bytes), so skipping slices with no slack keeps
     * this from colliding with the next slice's first block. */
    const int canary = getenv("PICOLM_BMULTI_CANARY") != NULL;
    if (canary) {
        for (int j = 0; j < n_jobs; j++) {
            const size_t ab = bmulti_act_bytes(jobs[j].qtype, jobs[j].n_batch, jobs[j].n);
            const size_t slack = ((ab + 63) & ~(size_t)63) - ab;
            if (slack) memset(c.qbase + c.q_off[j] + ab, 0xA5, slack);
        }
    }
    tensor_parallel_for_dyn(n_jobs, bmulti_quant_task, &c);
    if (!c.failed) tensor_parallel_for_dyn(c.n_tasks, bmulti_gemm_task, &c);
    if (canary && !c.failed) {
        for (int j = 0; j < n_jobs; j++) {
            const size_t ab = bmulti_act_bytes(jobs[j].qtype, jobs[j].n_batch, jobs[j].n);
            const size_t slack = ((ab + 63) & ~(size_t)63) - ab;
            const unsigned char *k = (const unsigned char *)(c.qbase + c.q_off[j] + ab);
            for (size_t b = 0; b < slack; b++)
                if (k[b] != 0xA5) {
                    fprintf(stderr, "ERROR: BMULTI activation slice overrun: job %d/%d "
                            "qtype=%d n_batch=%d n=%d d=%d wrote past %lu bytes\n",
                            j, n_jobs, (int)jobs[j].qtype, jobs[j].n_batch,
                            jobs[j].n, jobs[j].d, (unsigned long) ab);
                    abort();
                }
        }
    }

    /* One-time per-type cross-check against matmul_batch. Runs AFTER the
     * dispatch, so it compares the real output this build produced. On failure
     * it disables the type and we report "not handled" so the caller recomputes
     * everything through the proven path. */
    if (!c.failed) {
        for (int j = 0; j < n_jobs; j++) {
            if (!bmulti_verify(&jobs[j])) {
                for (int q = 0; q < n_jobs; q++)
                    matmul_batch(jobs[q].out, jobs[q].x, jobs[q].n_batch, jobs[q].W,
                                 jobs[q].n, jobs[q].d, jobs[q].qtype);
                return 0;
            }
        }
    }
    if (c.failed) {      /* never expected; recompute through the proven path so the result is right */
        for (int j = 0; j < n_jobs; j++)
            matmul_batch(jobs[j].out, jobs[j].x, jobs[j].n_batch, jobs[j].W, jobs[j].n, jobs[j].d, jobs[j].qtype);
    }
    return 1;
#else
    (void)jobs; (void)n_jobs;
    return 0;
#endif
}

void tensor_parallel_for_strided(int count, void (*fn)(int idx, void *ctx), void *ctx) {
    if (n_threads <= 1 || count < 2 || tl_in_parallel) {
        for (int i = 0; i < count; i++) fn(i, ctx);
        return;
    }
    if (barrier_prof_on < 0) {
        barrier_prof_on = getenv("PICOLM_BARRIER_PROF") ? 1 : 0;
        region_prof_on = getenv("PICOLM_REGION_PROF") ? 1 : 0;
        if (region_prof_on) atexit(region_prof_print);
    }
    int prof = barrier_prof_on;
    double t0 = (prof || region_prof_on) ? barrier_now() : 0;
    int nt = pool_total_threads(n_threads);
    int want = n_threads < nt ? n_threads : nt;
    int active = want > count ? count : want;
    int i;
    for (i = 0; i < nt; i++) {
        generic_tasks[i].fn = fn;
        generic_tasks[i].ctx = ctx;
        if (i < active) {
            generic_tasks[i].start = i;
            generic_tasks[i].end = count;
            generic_tasks[i].stride = active;
        } else {
            generic_tasks[i].start = 0;
            generic_tasks[i].end = 0;
            generic_tasks[i].stride = 1;
        }
    }
    pool_mode = 1;
    pool_wake(nt);
    /* main thread does task 0 */
    tl_in_parallel = 1;
    generic_worker_f(&generic_tasks[0]);
    tl_in_parallel = 0;
    pool_wait(nt);
    pool_mode = 0;
    if (prof) {
        barrier_dispatch_count++;
        barrier_ns_total += (barrier_now() - t0) * 1e9;
    }
    if (region_prof_on) {
        int slot = -1;
        for (int s = 0; s < region_prof_n; s++)
            if (region_prof_fn[s] == fn) { slot = s; break; }
        if (slot < 0 && region_prof_n < 32) {
            slot = region_prof_n++;
            region_prof_fn[slot] = fn;
            region_prof_name[slot] = fn_name_hint(fn);
            region_prof_d[slot] = 0;
            region_prof_cnt[slot] = 0;
            region_prof_max[slot] = 0;
        }
        if (slot >= 0) {
            double dt = barrier_now() - t0;
            region_prof_d[slot] += dt;
            region_prof_cnt[slot]++;
            if (dt > region_prof_max[slot]) region_prof_max[slot] = dt;
        }
    }
}
