// The src1 conversion of mul_mat / mul_mat_id (F32 rows packed into the vec_dot type of a quantized src0) must give
// the same bytes however the rows are divided among threads. Run once per value of GGML_CPU_MM_SRC1_ROW (see
// tests/CMakeLists.txt): each run compares many threads against one thread, and a batched src1 against the same rows
// computed one slice at a time, which the row index arithmetic of the per-row mode cannot get wrong (one slice, one
// thread: row index = i11).

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(42);

static void fill_f32(ggml_tensor * t) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    float * p = (float *) t->data;
    for (int64_t i = 0; i < ggml_nelements(t); i++) {
        p[i] = d(rng);
    }
}

static void fill_quant(ggml_tensor * t) {
    std::vector<float> f(ggml_nelements(t));
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto & x : f) {
        x = d(rng);
    }
    const int64_t n_per_row = t->ne[0];
    ggml_quantize_chunk(t->type, f.data(), t->data, 0, ggml_nelements(t) / n_per_row, n_per_row, nullptr);
}

static std::vector<uint8_t> run(ggml_context * ctx, ggml_tensor * out, int n_threads) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    const uint8_t * p = (const uint8_t *) out->data;
    return std::vector<uint8_t>(p, p + ggml_nbytes(out));
}

static int n_fail = 0;

static void check(bool ok, const char * what, ggml_type type, int64_t k, int64_t n1, int64_t n2, int64_t n3) {
    if (!ok) {
        n_fail++;
        printf("FAIL %s: %s k=%d rows=%d x %d x %d\n", what, ggml_type_name(type), (int) k, (int) n1, (int) n2, (int) n3);
    }
}

// src0 [k, m] quantized, src1 [k, n1, n2, n3] F32
static void test_mul_mat(ggml_type type, int64_t k, int64_t m, int64_t n1, int64_t n2, int64_t n3) {
    ggml_init_params ip = { (size_t) 256 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, k, m);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n1, n2, n3);
    fill_quant(a);
    fill_f32(b);

    const std::vector<uint8_t> r1 = run(ctx, ggml_mul_mat(ctx, a, b), 1);
    for (int nth : { 2, 3, 6, 7 }) {
        check(run(ctx, ggml_mul_mat(ctx, a, b), nth) == r1, "mul_mat threads", type, k, n1, n2, n3);
    }

    // slice by slice, one thread: dst is [m, n1, n2, n3]
    std::vector<uint8_t> rs;
    for (int64_t i3 = 0; i3 < n3; i3++) {
        for (int64_t i2 = 0; i2 < n2; i2++) {
            ggml_tensor * bs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n1);
            memcpy(bs->data, (const char *) b->data + (i3 * n2 + i2) * ggml_nbytes(bs), ggml_nbytes(bs));
            const std::vector<uint8_t> r = run(ctx, ggml_mul_mat(ctx, a, bs), 1);
            rs.insert(rs.end(), r.begin(), r.end());
        }
    }
    check(rs == r1, "mul_mat slices", type, k, n1, n2, n3);

    ggml_free(ctx);
}

// as [k, m, n_as] quantized, b [k, n_b1, n_tok] F32 with n_b1 = 1 (one row for all the experts of a token: up / gate)
// or n_used (one row per expert: down), ids [n_used, n_tok]
static void test_mul_mat_id(ggml_type type, int64_t k, int64_t m, int n_as, int n_b1, int n_used, int n_tok) {
    ggml_init_params ip = { (size_t) 256 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * as  = ggml_new_tensor_3d(ctx, type, k, m, n_as);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_b1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    fill_quant(as);
    fill_f32(b);
    for (int t = 0; t < n_tok; t++) {
        for (int u = 0; u < n_used; u++) {
            ((int32_t *) ids->data)[t * n_used + u] = (t * 5 + u * 3) % n_as;
        }
    }

    const std::vector<uint8_t> r1 = run(ctx, ggml_mul_mat_id(ctx, as, b, ids), 1);
    for (int nth : { 2, 3, 6, 7 }) {
        check(run(ctx, ggml_mul_mat_id(ctx, as, b, ids), nth) == r1, "mul_mat_id threads", type, k, n_b1, n_used, n_tok);
    }

    // token by token, one thread: dst is [m, n_used, n_tok]
    std::vector<uint8_t> rs;
    for (int t = 0; t < n_tok; t++) {
        ggml_tensor * bt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_b1, 1);
        ggml_tensor * it = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        memcpy(bt->data, (const char *) b->data + t * ggml_nbytes(bt), ggml_nbytes(bt));
        memcpy(it->data, (const char *) ids->data + t * ggml_nbytes(it), ggml_nbytes(it));
        const std::vector<uint8_t> r = run(ctx, ggml_mul_mat_id(ctx, as, bt, it), 1);
        rs.insert(rs.end(), r.begin(), r.end());
    }
    check(rs == r1, "mul_mat_id tokens", type, k, n_b1, n_used, n_tok);

    ggml_free(ctx);
}

int main() {
    const char * env = getenv("GGML_CPU_MM_SRC1_ROW");
    printf("GGML_CPU_MM_SRC1_ROW=%s\n", env ? env : "(unset)");

    // K quants only: their rows are packed into Q8_K and read by ggml's own dot products, one dst element per dot. Q4_0 and
    // Q8_0 go through the tiled gemm kernels, whose float sums depend on the thread count with or without this switch.
    for (ggml_type type : { GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
        for (int64_t n1 : { 1, 2, 5, 8, 13 }) {
            test_mul_mat(type, 512, 24, n1, 1, 1);
            test_mul_mat(type, 256, 24, n1, 3, 2);
        }
        // one token (1 row into up / gate, n_used rows into down), a small batch, and rows that do not divide by the threads
        test_mul_mat_id(type, 512, 24, 16, 1, 8, 1);
        test_mul_mat_id(type, 256, 24, 16, 8, 8, 1);
        test_mul_mat_id(type, 512, 24, 16, 1, 8, 7);
        test_mul_mat_id(type, 256, 24, 16, 8, 8, 5);
        test_mul_mat_id(type, 256, 24, 16, 1, 1, 13);
    }

    if (n_fail) {
        printf("%d failures\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
