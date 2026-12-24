// Checks the device MoE routing of the CUDA/HIP backend (ggml-cuda/moe-devsort.cu) against
// the host routing loop of ggml_cuda_mul_mat_id (GGML_MOE_HOST_ROUTE=1).
//
// The per-expert GEMMs of the sorted MUL_MAT_ID path are not invariant to the order of their
// columns, so the rows of each expert must come out in the host loop's order (by token, then
// by used slot) on every run, or the results change from run to run. Every run of every case
// is compared with the host loop exactly: ids_to_sorted, ids_from_sorted and the per-expert
// counts. Canaries around each device buffer catch writes out of bounds.
//
// ggml_cuda_moe_build_sorted_ids is internal to the backend, so this test only builds where
// the backend's symbols are exported (see tests/CMakeLists.txt). It exits with 77 (skipped)
// when there is no device.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if defined(TEST_MOE_DEVSORT_HIP)
#include <hip/hip_runtime_api.h>
typedef hipStream_t dev_stream_t;
#define DEV(name) hip##name
#else
#include <cuda_runtime_api.h>
typedef cudaStream_t dev_stream_t;
#define DEV(name) cuda##name
#endif

// from ggml/src/ggml-cuda/moe-devsort.cuh
void ggml_cuda_moe_build_sorted_ids(
    const void * ids, int ne12, int n_expert_used, int ne02, int ne11,
    size_t ids_nb0, size_t ids_nb1,
    int32_t * ids_to_sorted, int32_t * ids_from_sorted,
    int32_t * tokens_per_expert_dev,
    int32_t * scratch,
    dev_stream_t stream);
size_t ggml_cuda_moe_sorted_ids_scratch_size(int ne12, int n_expert_used, int ne02);

// GGML_CUDA_MOE_DEVSORT_MAX_EXPERTS: the caller takes the host loop above this
static const int MAX_EXPERTS = 8192;

#define CHECK(x)                                                                               \
    do {                                                                                       \
        const auto err_ = (x);                                                                 \
        if (err_ != DEV(Success)) {                                                            \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, DEV(GetErrorString)(err_)); \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

static const int32_t CANARY = 0x5ca1ab1e;
static const int32_t UNSET  = 0x7eadbeef;
static const size_t  GUARD  = 256; // int32 canaries before and after each buffer

struct host_route {
    std::vector<int32_t> to_sorted, from_sorted, tokens_per_expert;
};

// the host loop of ggml_cuda_mul_mat_id
static host_route route_on_host(const std::vector<char> & ids, int ne12, int n_used, int ne02, int ne11,
                                size_t nb0, size_t nb1) {
    host_route r;
    r.from_sorted.assign((size_t) ne12 * n_used, UNSET);
    r.tokens_per_expert.assign(ne02, 0);
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t iex = 0; iex < n_used; ++iex) {
                int32_t e;
                memcpy(&e, ids.data() + i12*nb1 + iex*nb0, sizeof(e));
                if (e == i02) {
                    r.from_sorted[i12*n_used + iex] = (int32_t) r.to_sorted.size();
                    r.to_sorted.push_back((int32_t) (i12*ne11 + iex % ne11));
                    r.tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    return r;
}

struct dev_buf {
    int32_t * p = nullptr;
    size_t    n = 0;

    explicit dev_buf(size_t n_elem) : n(n_elem) {
        CHECK(DEV(Malloc)((void **) &p, (n + 2*GUARD) * sizeof(int32_t)));
    }
    ~dev_buf() { (void) DEV(Free)(p); }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;

    int32_t * data() const { return p + GUARD; }

    void fill(int32_t v) {
        std::vector<int32_t> h(n + 2*GUARD, CANARY);
        std::fill(h.begin() + GUARD, h.begin() + GUARD + n, v);
        CHECK(DEV(Memcpy)(p, h.data(), h.size() * sizeof(int32_t), DEV(MemcpyHostToDevice)));
    }

    // false if a canary was overwritten
    bool get(std::vector<int32_t> & out) const {
        std::vector<int32_t> h(n + 2*GUARD);
        CHECK(DEV(Memcpy)(h.data(), p, h.size() * sizeof(int32_t), DEV(MemcpyDeviceToHost)));
        bool ok = true;
        for (size_t i = 0; i < GUARD; i++) {
            ok = ok && h[i] == CANARY && h[GUARD + n + i] == CANARY;
        }
        out.assign(h.begin() + GUARD, h.begin() + GUARD + n);
        return ok;
    }
};

// Each token picks n_used distinct experts. mode 0: random experts; mode 1: every token
// picks experts 0..n_used-1, so each of them gets a row from every block; mode 2: half
// the tokens pick the same hot experts at the top of the range, the rest are random.
// The bytes between the used slots hold garbage, as in a top-k view of an argsort.
static std::vector<char> make_ids(std::mt19937 & rng, int ne12, int n_used, int ne02, size_t nb0, size_t nb1, int mode) {
    std::vector<char> ids((size_t) ne12 * nb1 + 16);
    std::uniform_int_distribution<int32_t> garbage(-100000, 100000);
    for (size_t i = 0; i + sizeof(int32_t) <= ids.size(); i += sizeof(int32_t)) {
        const int32_t v = garbage(rng);
        memcpy(ids.data() + i, &v, sizeof(v));
    }
    std::vector<int32_t> perm(ne02);
    for (int t = 0; t < ne12; t++) {
        const bool hot = mode == 1 || (mode == 2 && t % 2 == 0);
        if (hot) {
            for (int i = 0; i < n_used; i++) {
                perm[i] = mode == 1 ? i : ne02 - 1 - i;
            }
        } else {
            for (int i = 0; i < ne02; i++) {
                perm[i] = i;
            }
            for (int i = 0; i < n_used; i++) {
                std::uniform_int_distribution<int> pick(i, ne02 - 1);
                std::swap(perm[i], perm[pick(rng)]);
            }
        }
        for (int i = 0; i < n_used; i++) {
            memcpy(ids.data() + (size_t) t*nb1 + (size_t) i*nb0, &perm[i], sizeof(int32_t));
        }
    }
    return ids;
}

struct test_case {
    int ne12, n_used, ne02;
};

int main(int argc, char ** argv) {
    int reps = 10;
    if (argc > 1) {
        reps = atoi(argv[1]);
    }

    int n_dev = 0;
    if (DEV(GetDeviceCount)(&n_dev) != DEV(Success) || n_dev == 0) {
        printf("test-moe-devsort: no device, skipped\n");
        return 77;
    }
    CHECK(DEV(SetDevice)(0));
    dev_stream_t stream;
    CHECK(DEV(StreamCreate)(&stream));

    // 128 slots fill one block of the rank and scatter kernels; most cases need many blocks,
    // and the expert counts cover one and several chunks of the expert scan (1024 per chunk)
    const test_case cases[] = {
        {    1, 1,    8 }, {   3, 2,    8 }, {  64, 2,   8 }, {  65, 2,    8 },
        {  512, 8,  128 }, { 512, 8,  256 }, {1000, 6,  64 }, {2048, 8,  128 },
        { 8192, 8,  128 }, {4096, 4,  512 }, { 777, 8, 1024 }, { 300, 8, 3001 },
        {   64, 8, MAX_EXPERTS }, {8192, 1,   8 },
    };

    std::mt19937 rng(42);
    int n_runs = 0;
    int n_fail = 0;

    for (const test_case & tc : cases) {
        for (int layout = 0; layout < 3; layout++) {
            for (int mode = 0; mode < 3; mode++) {
                const int ne12 = tc.ne12, n_used = tc.n_used, ne02 = tc.ne02;
                const int ne11 = (layout + mode) % 2 == 0 ? n_used : 1;
                // 0: packed; 1: rows as wide as an argsort of all experts; 2: strided slots and rows
                size_t nb0 = sizeof(int32_t);
                size_t nb1 = (size_t) n_used * sizeof(int32_t);
                if (layout == 1) {
                    nb1 = (size_t) ne02 * sizeof(int32_t);
                } else if (layout == 2) {
                    nb0 = 2*sizeof(int32_t);
                    nb1 = (size_t) n_used * nb0 + sizeof(int32_t);
                }

                const std::vector<char> ids = make_ids(rng, ne12, n_used, ne02, nb0, nb1, mode);
                const host_route ref = route_on_host(ids, ne12, n_used, ne02, ne11, nb0, nb1);
                const size_t n_rows = (size_t) ne12 * n_used;
                if (ref.to_sorted.size() != n_rows) {
                    fprintf(stderr, "bad test ids\n");
                    return 1;
                }

                char * ids_dev = nullptr;
                CHECK(DEV(Malloc)((void **) &ids_dev, ids.size()));
                CHECK(DEV(Memcpy)(ids_dev, ids.data(), ids.size(), DEV(MemcpyHostToDevice)));
                dev_buf to(n_rows), from(n_rows), tpe(ne02);
                dev_buf scratch(ggml_cuda_moe_sorted_ids_scratch_size(ne12, n_used, ne02));

                int case_fail = 0;
                std::string why;
                for (int rep = 0; rep < reps; rep++) {
                    // stale values from the previous run must not leak into this one
                    to.fill(UNSET);
                    from.fill(UNSET);
                    tpe.fill(UNSET);
                    scratch.fill(rep % 2 ? UNSET : 0);

                    ggml_cuda_moe_build_sorted_ids(ids_dev, ne12, n_used, ne02, ne11, nb0, nb1,
                        to.data(), from.data(), tpe.data(), scratch.data(), stream);
                    CHECK(DEV(GetLastError)());
                    CHECK(DEV(StreamSynchronize)(stream));

                    std::vector<int32_t> to_h, from_h, tpe_h, scratch_h;
                    bool ok = to.get(to_h) && from.get(from_h) && tpe.get(tpe_h) && scratch.get(scratch_h);
                    if (!ok) {
                        why = "write out of bounds";
                    } else if (tpe_h != ref.tokens_per_expert) {
                        why = "tokens per expert";
                        ok = false;
                    } else if (to_h != ref.to_sorted) {
                        why = "ids_to_sorted (row order)";
                        ok = false;
                    } else if (from_h != ref.from_sorted) {
                        why = "ids_from_sorted";
                        ok = false;
                    }
                    n_runs++;
                    if (!ok) {
                        case_fail++;
                    }
                }
                CHECK(DEV(Free)(ids_dev));

                if (case_fail > 0) {
                    n_fail += case_fail;
                    printf("FAIL ne12=%d n_used=%d ne02=%d ne11=%d layout=%d mode=%d: %d/%d runs differ from the host loop (last: %s)\n",
                        ne12, n_used, ne02, ne11, layout, mode, case_fail, reps, why.c_str());
                }
            }
        }
    }

    CHECK(DEV(StreamDestroy)(stream));

    printf("test-moe-devsort: %d/%d runs match the host loop\n", n_runs - n_fail, n_runs);
    return n_fail == 0 ? 0 : 1;
}
