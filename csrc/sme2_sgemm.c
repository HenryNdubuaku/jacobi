#include <arm_sme.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

__arm_locally_streaming
static uint64_t query_svcntw(void) {
    return svcntw();
}

int jacobi_has_sme2(void) {
    static dispatch_once_t once;
    static int supported = 0;
    dispatch_once(&once, ^{
        const char *disable = getenv("JACOBI_DISABLE_SME2");
        if (disable && (strcmp(disable, "1") == 0 || strcmp(disable, "true") == 0)) {
            supported = 0;
            return;
        }
        int val = 0;
        size_t len = sizeof(val);
        if (sysctlbyname("hw.optional.arm.FEAT_SME2", &val, &len, NULL, 0) == 0 && val == 1) {
            if (query_svcntw() == 16) {
                supported = 1;
            }
        }
    });
    return supported;
}

typedef void (*WorkFn)(void *ctx, size_t idx);

#define MAX_POOL_THREADS 32

typedef struct {
    int num_threads;
    pthread_t threads[MAX_POOL_THREADS];
    _Atomic uint64_t gen;
    _Atomic size_t next_item;
    _Atomic int done_count;
    size_t total_items;
    WorkFn fn;
    void *ctx;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    _Atomic int sleeping;
} Sme2Pool;

static Sme2Pool g_pool;
static pthread_mutex_t g_call_mu = PTHREAD_MUTEX_INITIALIZER;

static void pool_run_items(void) {
    size_t total = g_pool.total_items;
    WorkFn fn = g_pool.fn;
    void *ctx = g_pool.ctx;
    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&g_pool.next_item, 1, memory_order_relaxed);
        if (idx >= total) break;
        fn(ctx, idx);
    }
}

static void *pool_worker_main(void *arg) {
    (void)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t my_gen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_pool.gen, memory_order_acquire);
        if (cur == my_gen) {
            for (int spin = 0; spin < 60000; spin++) {
                __asm__ volatile("yield");
                cur = atomic_load_explicit(&g_pool.gen, memory_order_acquire);
                if (cur != my_gen) break;
            }
        }
        if (cur == my_gen) {
            pthread_mutex_lock(&g_pool.mu);
            atomic_fetch_add_explicit(&g_pool.sleeping, 1, memory_order_seq_cst);
            while ((cur = atomic_load_explicit(&g_pool.gen, memory_order_seq_cst)) == my_gen) {
                pthread_cond_wait(&g_pool.cv, &g_pool.mu);
            }
            atomic_fetch_sub_explicit(&g_pool.sleeping, 1, memory_order_relaxed);
            pthread_mutex_unlock(&g_pool.mu);
        }
        my_gen = cur;
        pool_run_items();
        atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_release);
    }
    return NULL;
}

static void pool_ensure_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        int ncpu = 8;
        size_t sz = sizeof(ncpu);
        if (sysctlbyname("hw.ncpu", &ncpu, &sz, NULL, 0) != 0 || ncpu < 1) {
            ncpu = 8;
        }
        if (ncpu > MAX_POOL_THREADS) ncpu = MAX_POOL_THREADS;
        g_pool.num_threads = ncpu;
        atomic_store(&g_pool.gen, 0);
        atomic_store(&g_pool.sleeping, 0);
        pthread_mutex_init(&g_pool.mu, NULL);
        pthread_cond_init(&g_pool.cv, NULL);
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
        for (int i = 1; i < ncpu; i++) {
            pthread_create(&g_pool.threads[i], &attr, pool_worker_main, NULL);
        }
        pthread_attr_destroy(&attr);
    });
}

static void pool_dispatch(size_t total_items, WorkFn fn, void *ctx) {
    if (g_pool.num_threads <= 1 || total_items <= 1) {
        for (size_t i = 0; i < total_items; i++) fn(ctx, i);
        return;
    }
    g_pool.total_items = total_items;
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    atomic_store_explicit(&g_pool.next_item, 0, memory_order_relaxed);
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_pool.sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_pool.mu);
        pthread_cond_broadcast(&g_pool.cv);
        pthread_mutex_unlock(&g_pool.mu);
    }
    pool_run_items();
    int expected = g_pool.num_threads - 1;
    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < expected) {
        __asm__ volatile("yield");
    }
}

// Hardware SME2 ZA 16x16 transpose for full 32 x K16 blocks.
__arm_locally_streaming __arm_new("za")
static void pack_trans_za_blocks(
    const float * restrict src,
    size_t k_blocks_end,
    size_t ld,
    size_t row0,
    float * restrict dst
) {
    svbool_t p = svptrue_b32();
    for (size_t k = 0; k < k_blocks_end; k += 16) {
        const float *s0 = src + row0 * ld + k;
        const float *s1 = src + (row0 + 16) * ld + k;
        for (int r = 0; r < 16; r++) {
            svld1_hor_za32(0, r, p, s0 + (size_t)r * ld);
            svld1_hor_za32(1, r, p, s1 + (size_t)r * ld);
        }
        float *d = dst + k * 32;
        for (int c = 0; c < 16; c++) {
            svst1_ver_za32(0, c, p, d + (size_t)c * 32);
            svst1_ver_za32(1, c, p, d + (size_t)c * 32 + 16);
        }
    }
}

static void pack_panel_transposed(
    const float * restrict src,
    size_t dim,
    size_t K,
    size_t K_pad,
    size_t ld,
    size_t row0,
    float * restrict dst
) {
    size_t valid_r = (row0 + 32 <= dim) ? 32 : (dim > row0 ? dim - row0 : 0);
    if (valid_r == 32) {
        size_t k16 = K & ~(size_t)15;
        if (k16 > 0) {
            pack_trans_za_blocks(src, k16, ld, row0, dst);
        }
        for (size_t k = k16; k < K; k++) {
            float *dk = dst + k * 32;
            for (size_t r = 0; r < 32; r++) {
                dk[r] = src[(row0 + r) * ld + k];
            }
        }
    } else {
        for (size_t k = 0; k < K; k++) {
            float *dk = dst + k * 32;
            for (size_t r = 0; r < valid_r; r++) {
                dk[r] = src[(row0 + r) * ld + k];
            }
            for (size_t r = valid_r; r < 32; r++) {
                dk[r] = 0.0f;
            }
        }
    }
    if (K_pad > K) {
        memset(dst + K * 32, 0, (K_pad - K) * 32 * sizeof(float));
    }
}

static void pack_panel_direct(
    const float * restrict src,
    size_t dim,
    size_t K,
    size_t K_pad,
    size_t ld,
    size_t col0,
    float * restrict dst
) {
    size_t valid_c = (col0 + 32 <= dim) ? 32 : (dim > col0 ? dim - col0 : 0);
    if (valid_c == 32) {
        for (size_t k = 0; k < K; k++) {
            memcpy(dst + k * 32, src + k * ld + col0, 32 * sizeof(float));
        }
    } else {
        for (size_t k = 0; k < K; k++) {
            float *dk = dst + k * 32;
            memcpy(dk, src + k * ld + col0, valid_c * sizeof(float));
            memset(dk + valid_c, 0, (32 - valid_c) * sizeof(float));
        }
    }
    if (K_pad > K) {
        memset(dst + K * 32, 0, (K_pad - K) * 32 * sizeof(float));
    }
}

__arm_locally_streaming __arm_new("za")
static void sme2_compute_strip_full(
    const float * restrict Ap_i,
    const float * restrict Bp,
    float * restrict C_row,
    size_t ldc,
    size_t K_pad,
    size_t j0,
    size_t j1
) {
    svbool_t p = svptrue_b32();
    for (size_t tj = j0; tj < j1; tj++) {
        svzero_za();
        const float *a = Ap_i;
        const float *b = Bp + tj * K_pad * 32;
        for (size_t k = 0; k < K_pad; k += 4) {
            svfloat32_t a0 = svld1_f32(p, a);
            svfloat32_t a1 = svld1_f32(p, a + 16);
            svfloat32_t b0 = svld1_f32(p, b);
            svfloat32_t b1 = svld1_f32(p, b + 16);
            svmopa_za32_f32_m(0, p, p, a0, b0);
            svmopa_za32_f32_m(1, p, p, a0, b1);
            svmopa_za32_f32_m(2, p, p, a1, b0);
            svmopa_za32_f32_m(3, p, p, a1, b1);

            svfloat32_t a2 = svld1_f32(p, a + 32);
            svfloat32_t a3 = svld1_f32(p, a + 48);
            svfloat32_t b2 = svld1_f32(p, b + 32);
            svfloat32_t b3 = svld1_f32(p, b + 48);
            svmopa_za32_f32_m(0, p, p, a2, b2);
            svmopa_za32_f32_m(1, p, p, a2, b3);
            svmopa_za32_f32_m(2, p, p, a3, b2);
            svmopa_za32_f32_m(3, p, p, a3, b3);

            svfloat32_t a4 = svld1_f32(p, a + 64);
            svfloat32_t a5 = svld1_f32(p, a + 80);
            svfloat32_t b4 = svld1_f32(p, b + 64);
            svfloat32_t b5 = svld1_f32(p, b + 80);
            svmopa_za32_f32_m(0, p, p, a4, b4);
            svmopa_za32_f32_m(1, p, p, a4, b5);
            svmopa_za32_f32_m(2, p, p, a5, b4);
            svmopa_za32_f32_m(3, p, p, a5, b5);

            svfloat32_t a6 = svld1_f32(p, a + 96);
            svfloat32_t a7 = svld1_f32(p, a + 112);
            svfloat32_t b6 = svld1_f32(p, b + 96);
            svfloat32_t b7 = svld1_f32(p, b + 112);
            svmopa_za32_f32_m(0, p, p, a6, b6);
            svmopa_za32_f32_m(1, p, p, a6, b7);
            svmopa_za32_f32_m(2, p, p, a7, b6);
            svmopa_za32_f32_m(3, p, p, a7, b7);

            a += 128;
            b += 128;
        }
        float *C_ij = C_row + tj * 32;
        for (int r = 0; r < 16; r++) {
            svst1_hor_za32(0, r, p, C_ij + (size_t)r * ldc);
            svst1_hor_za32(1, r, p, C_ij + (size_t)r * ldc + 16);
            svst1_hor_za32(2, r, p, C_ij + (size_t)(16 + r) * ldc);
            svst1_hor_za32(3, r, p, C_ij + (size_t)(16 + r) * ldc + 16);
        }
    }
}

__arm_locally_streaming __arm_new("za")
static void sme2_panel_32x32_single(
    const float * restrict Ap,
    const float * restrict Bp,
    float * restrict C,
    size_t ldc,
    size_t K_pad
) {
    svbool_t p = svptrue_b32();
    svzero_za();
    const float *a = Ap;
    const float *b = Bp;
    for (size_t k = 0; k < K_pad; k += 4) {
        svfloat32_t a0 = svld1_f32(p, a);
        svfloat32_t a1 = svld1_f32(p, a + 16);
        svfloat32_t b0 = svld1_f32(p, b);
        svfloat32_t b1 = svld1_f32(p, b + 16);
        svmopa_za32_f32_m(0, p, p, a0, b0);
        svmopa_za32_f32_m(1, p, p, a0, b1);
        svmopa_za32_f32_m(2, p, p, a1, b0);
        svmopa_za32_f32_m(3, p, p, a1, b1);

        svfloat32_t a2 = svld1_f32(p, a + 32);
        svfloat32_t a3 = svld1_f32(p, a + 48);
        svfloat32_t b2 = svld1_f32(p, b + 32);
        svfloat32_t b3 = svld1_f32(p, b + 48);
        svmopa_za32_f32_m(0, p, p, a2, b2);
        svmopa_za32_f32_m(1, p, p, a2, b3);
        svmopa_za32_f32_m(2, p, p, a3, b2);
        svmopa_za32_f32_m(3, p, p, a3, b3);

        svfloat32_t a4 = svld1_f32(p, a + 64);
        svfloat32_t a5 = svld1_f32(p, a + 80);
        svfloat32_t b4 = svld1_f32(p, b + 64);
        svfloat32_t b5 = svld1_f32(p, b + 80);
        svmopa_za32_f32_m(0, p, p, a4, b4);
        svmopa_za32_f32_m(1, p, p, a4, b5);
        svmopa_za32_f32_m(2, p, p, a5, b4);
        svmopa_za32_f32_m(3, p, p, a5, b5);

        svfloat32_t a6 = svld1_f32(p, a + 96);
        svfloat32_t a7 = svld1_f32(p, a + 112);
        svfloat32_t b6 = svld1_f32(p, b + 96);
        svfloat32_t b7 = svld1_f32(p, b + 112);
        svmopa_za32_f32_m(0, p, p, a6, b6);
        svmopa_za32_f32_m(1, p, p, a6, b7);
        svmopa_za32_f32_m(2, p, p, a7, b6);
        svmopa_za32_f32_m(3, p, p, a7, b7);

        a += 128;
        b += 128;
    }
    for (int r = 0; r < 16; r++) {
        svst1_hor_za32(0, r, p, C + (size_t)r * ldc);
        svst1_hor_za32(1, r, p, C + (size_t)r * ldc + 16);
        svst1_hor_za32(2, r, p, C + (size_t)(16 + r) * ldc);
        svst1_hor_za32(3, r, p, C + (size_t)(16 + r) * ldc + 16);
    }
}

typedef struct {
    const float *A;
    const float *B;
    float *C;
    float *Ap;
    float *Bp;
    size_t M, N, K, K_pad;
    size_t lda, ldb, ldc;
    size_t tiles_m, tiles_n;
    size_t n_groups;
    int trans_a, trans_b;
} Sme2Task;

static void pack_worker(void *ctx, size_t idx) {
    const Sme2Task *t = (const Sme2Task *)ctx;
    if (idx < t->tiles_m) {
        float *dst = t->Ap + idx * t->K_pad * 32;
        if (t->trans_a) {
            pack_panel_direct(t->A, t->M, t->K, t->K_pad, t->lda, idx * 32, dst);
        } else {
            pack_panel_transposed(t->A, t->M, t->K, t->K_pad, t->lda, idx * 32, dst);
        }
    } else {
        size_t tj = idx - t->tiles_m;
        float *dst = t->Bp + tj * t->K_pad * 32;
        if (t->trans_b) {
            pack_panel_transposed(t->B, t->N, t->K, t->K_pad, t->ldb, tj * 32, dst);
        } else {
            pack_panel_direct(t->B, t->N, t->K, t->K_pad, t->ldb, tj * 32, dst);
        }
    }
}

static void compute_worker(void *ctx, size_t idx) {
    const Sme2Task *t = (const Sme2Task *)ctx;
    size_t ti = idx / t->n_groups;
    size_t g = idx % t->n_groups;
    size_t j0 = (g * t->tiles_n) / t->n_groups;
    size_t j1 = ((g + 1) * t->tiles_n) / t->n_groups;
    size_t row0 = ti * 32;
    size_t valid_r = (row0 + 32 <= t->M) ? 32 : (t->M - row0);
    const float *Ap_i = t->Ap + ti * t->K_pad * 32;
    float *C_row = t->C + row0 * t->ldc;

    if (valid_r == 32) {
        size_t full_n_tiles = t->N / 32;
        size_t full_j1 = (j1 <= full_n_tiles) ? j1 : full_n_tiles;
        if (j0 < full_j1) {
            sme2_compute_strip_full(Ap_i, t->Bp, C_row, t->ldc, t->K_pad, j0, full_j1);
        }
        for (size_t tj = (full_j1 > j0 ? full_j1 : j0); tj < j1; tj++) {
            size_t col0 = tj * 32;
            size_t valid_c = t->N - col0;
            float tmp[32 * 32];
            sme2_panel_32x32_single(Ap_i, t->Bp + tj * t->K_pad * 32, tmp, 32, t->K_pad);
            float *C_ij = C_row + col0;
            for (size_t r = 0; r < 32; r++) {
                memcpy(C_ij + r * t->ldc, tmp + r * 32, valid_c * sizeof(float));
            }
        }
    } else {
        for (size_t tj = j0; tj < j1; tj++) {
            size_t col0 = tj * 32;
            size_t valid_c = (col0 + 32 <= t->N) ? 32 : (t->N - col0);
            float tmp[32 * 32];
            sme2_panel_32x32_single(Ap_i, t->Bp + tj * t->K_pad * 32, tmp, 32, t->K_pad);
            float *C_ij = C_row + col0;
            for (size_t r = 0; r < valid_r; r++) {
                memcpy(C_ij + r * t->ldc, tmp + r * 32, valid_c * sizeof(float));
            }
        }
    }
}

static float *g_pack_buf = NULL;
static size_t g_pack_cap = 0;

int jacobi_sme2_sgemm(
    int trans_a,
    int trans_b,
    size_t M,
    size_t N,
    size_t K,
    const float *A,
    size_t lda,
    const float *B,
    size_t ldb,
    float *C,
    size_t ldc
) {
    if (!jacobi_has_sme2()) {
        return 0;
    }
    if (M < 64 || N < 64 || K < 64 || (uint64_t)M * N * K < 2000000ULL) {
        return 0;
    }

    pool_ensure_init();
    pthread_mutex_lock(&g_call_mu);

    size_t M_pad = (M + 31) & ~(size_t)31;
    size_t N_pad = (N + 31) & ~(size_t)31;
    size_t K_pad = (K + 3) & ~(size_t)3;
    size_t need = (M_pad + N_pad) * K_pad;
    if (need > g_pack_cap) {
        void *mem = NULL;
        if (posix_memalign(&mem, 64, need * sizeof(float)) != 0 || !mem) {
            pthread_mutex_unlock(&g_call_mu);
            return 0;
        }
        free(g_pack_buf);
        g_pack_buf = (float *)mem;
        g_pack_cap = need;
    }

    size_t tiles_m = M_pad / 32;
    size_t tiles_n = N_pad / 32;
    size_t n_groups = 1;
    if (tiles_n >= 2) {
        n_groups = (128 + tiles_m - 1) / tiles_m;
        if (n_groups < 1) n_groups = 1;
        if (n_groups > tiles_n) n_groups = tiles_n;
        if (n_groups > 8) n_groups = 8;
    }

    Sme2Task task = {
        .A = A,
        .B = B,
        .C = C,
        .Ap = g_pack_buf,
        .Bp = g_pack_buf + M_pad * K_pad,
        .M = M,
        .N = N,
        .K = K,
        .K_pad = K_pad,
        .lda = lda,
        .ldb = ldb,
        .ldc = ldc,
        .tiles_m = tiles_m,
        .tiles_n = tiles_n,
        .n_groups = n_groups,
        .trans_a = trans_a,
        .trans_b = trans_b,
    };

    pool_dispatch(tiles_m + tiles_n, pack_worker, &task);
    pool_dispatch(tiles_m * n_groups, compute_worker, &task);
    pthread_mutex_unlock(&g_call_mu);
    return 1;
}
