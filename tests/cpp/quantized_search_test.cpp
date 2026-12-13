// Tests for the optional quantized search (enableQuantizedSearch).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "../../hnswlib/hnswlib.h"

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (line %d)\n", #cond, __LINE__); exit(1); } } while (0)

typedef hnswlib::HierarchicalNSW<float> Index;

static double recallAt10(Index &index, hnswlib::BruteforceSearch<float> &bf, const std::vector<float> &queries, int dim) {
    int nq = queries.size() / dim, hits = 0;
    for (int q = 0; q < nq; q++) {
        auto truth = bf.searchKnnCloserFirst(queries.data() + q * dim, 10);
        auto got = index.searchKnnCloserFirst(queries.data() + q * dim, 10);
        CHECK(got.size() == 10);
        for (size_t i = 1; i < got.size(); i++) CHECK(got[i - 1].first <= got[i].first);
        for (auto &g : got)
            for (auto &t : truth)
                if (g.second == t.second) { hits++; break; }
    }
    return hits / (10.0 * nq);
}

static void runCase(bool ip, int dim, int bits) {
    const int n = 6000, nq = 200;
    std::mt19937 rng(42 + dim + ip);
    std::normal_distribution<float> gauss;
    auto make = [&](int count) {
        std::vector<float> v((size_t)count * dim);
        for (int i = 0; i < count; i++) {
            float norm = 0;
            for (int j = 0; j < dim; j++) { float x = gauss(rng) + (j % 3) * 0.5f; v[(size_t)i * dim + j] = x; norm += x * x; }
            if (ip) for (int j = 0; j < dim; j++) v[(size_t)i * dim + j] /= std::sqrt(norm);
        }
        return v;
    };
    std::vector<float> data = make(n), queries = make(nq);
    // Duplicates: the last 50 vectors repeat the first 50.
    std::copy(data.begin(), data.begin() + 50 * dim, data.end() - 50 * dim);

    std::unique_ptr<hnswlib::SpaceInterface<float>> space;
    if (ip) space.reset(new hnswlib::InnerProductSpace(dim)); else space.reset(new hnswlib::L2Space(dim));
    Index index(space.get(), n / 2, 16, 100);
    hnswlib::BruteforceSearch<float> bf(space.get(), n);
    index.setEf(100);

    for (int i = 0; i < n / 2; i++) { index.addPoint(data.data() + (size_t)i * dim, i); bf.addPoint(data.data() + (size_t)i * dim, i); }
    double exact_recall_half = recallAt10(index, bf, queries, dim);

    index.enableQuantizedSearch(ip ? Index::QUANT_IP : Index::QUANT_L2, bits);
    CHECK(index.quantizedSearchEnabled());
    double quant_recall_half = recallAt10(index, bf, queries, dim);
    CHECK(quant_recall_half > exact_recall_half - (bits == 8 ? 0.03 : 0.15));

    // Resize and insert with quantization enabled: new points must be encoded.
    index.resizeIndex(n);
    for (int i = n / 2; i < n; i++) { index.addPoint(data.data() + (size_t)i * dim, i); bf.addPoint(data.data() + (size_t)i * dim, i); }
    double quant_recall = recallAt10(index, bf, queries, dim);
    index.disableQuantizedSearch();
    double exact_recall = recallAt10(index, bf, queries, dim);
    index.enableQuantizedSearch(ip ? Index::QUANT_IP : Index::QUANT_L2, bits);
    printf("%s dim=%d bits=%d recall@10 exact=%.3f quantized=%.3f\n", ip ? "ip" : "l2", dim, bits, exact_recall, quant_recall);
    CHECK(exact_recall > 0.5);
    CHECK(quant_recall > exact_recall - (bits == 8 ? 0.03 : 0.15));

    // Returned distances are exact (re-ranked), not the quantized estimates.
    for (int q = 0; q < nq; q++) {
        auto res = index.searchKnnCloserFirst(queries.data() + (size_t)q * dim, 10);
        for (auto &r : res) {
            float ref = space->get_dist_func()(queries.data() + (size_t)q * dim, data.data() + r.second * dim, space->get_dist_func_param());
            CHECK(r.first == ref);
        }
    }

    // Update: the label must be found at its new position.
    std::vector<float> moved = make(1);
    index.addPoint(moved.data(), 7);  // existing label -> updatePoint
    auto res = index.searchKnnCloserFirst(moved.data(), 1);
    CHECK(res.size() == 1 && res[0].second == 7);

    // Filter and deletions fall back to the exact path and stay correct.
    index.markDelete(7);
    res = index.searchKnnCloserFirst(moved.data(), 5);
    for (auto &r : res) CHECK(r.second != 7);
    struct Even : hnswlib::BaseFilterFunctor { bool operator()(hnswlib::labeltype l) override { return l % 2 == 0; } } even;
    auto filtered = index.searchKnnCloserFirst(queries.data(), 10, &even);
    CHECK(filtered.size() == 10);
    for (auto &r : filtered) CHECK(r.second % 2 == 0);
}

static void smallIndex() {
    hnswlib::L2Space space(8);
    Index index(&space, 10);
    index.enableQuantizedSearch(Index::QUANT_L2);  // empty index
    std::vector<float> v(8, 1.0f);
    CHECK(index.searchKnnCloserFirst(v.data(), 3).empty());
    index.addPoint(v.data(), 5);
    index.addPoint(v.data(), 6);  // constant vectors, identical (delta == 0)
    auto res = index.searchKnnCloserFirst(v.data(), 5);  // k > number of elements
    CHECK(res.size() == 2);
    CHECK(res[0].first == 0.0f && res[1].first == 0.0f);
}

// Automatic bit choice: structured high-dimensional data should get 4 bits, unstructured
// (isotropic) data, where distances concentrate, must fall back to 8 bits.
static void autoBits() {
    const int dim = 256, n = 20000;
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss;
    for (int structured = 0; structured < 2; structured++) {
        std::vector<float> basis(8 * dim), data((size_t)n * dim);
        for (auto &b : basis) b = gauss(rng);
        for (int i = 0; i < n; i++) {
            float z[8];
            for (float &x : z) x = gauss(rng);
            for (int j = 0; j < dim; j++) {
                float x = 0.05f * gauss(rng);
                if (structured) { for (int r = 0; r < 8; r++) x += z[r] * basis[r * dim + j]; } else { x = gauss(rng); }
                data[(size_t)i * dim + j] = x;
            }
        }
        hnswlib::L2Space space(dim);
        Index index(&space, n, 16, 100);
        for (int i = 0; i < n; i++) index.addPoint(data.data() + (size_t)i * dim, i);
        // auto_k: the check runs at the given k; the choice follows the same rules.
        index.enableQuantizedSearch(Index::QUANT_L2, 0, 50);
        {
            float a = index.quantizedAutoAgreement(), sp = index.quantizedAutoSpeedup();
            printf("auto_k=50: structured=%d bits=%d agreement=%.3f speedup4=%.2f\n", structured, index.quantizedBits(), a, sp);
            CHECK(a >= 0.0f && a <= 1.0f);
            CHECK(index.quantizedBits() == (a >= 0.95f && sp >= Index::kQuantAutoMinSpeedup ? 4 : 8));
        }
        index.enableQuantizedSearch(Index::QUANT_L2, 0);
        float speed = index.quantizedAutoSpeedup();
        printf("auto: structured=%d bits=%d agreement=%.3f speedup4=%.2f\n", structured, index.quantizedBits(), index.quantizedAutoAgreement(), speed);
        if (!structured) {  // fails the agreement check, so no timing
            CHECK(index.quantizedBits() == 8 && index.quantizedAutoAgreement() < 0.95f && speed < 0);
        } else {  // passes the agreement check; the timing decides, consistently with the measured speedup
            CHECK(index.quantizedAutoAgreement() >= 0.95f && speed > 0);
            CHECK(index.quantizedBits() == (speed >= Index::kQuantAutoMinSpeedup ? 4 : 8));
        }
    }
    // Small dimension: checked like any other index.
    hnswlib::L2Space space(32);
    Index small(&space, 2000, 16, 100);
    std::vector<float> v(32);
    for (int i = 0; i < 2000; i++) { for (float &x : v) x = gauss(rng); small.addPoint(v.data(), i); }
    small.enableQuantizedSearch(Index::QUANT_L2, 0);
    {
        float a = small.quantizedAutoAgreement(), sp = small.quantizedAutoSpeedup();
        CHECK(a >= 0.0f && small.quantizedBits() == (a >= 0.95f && sp >= Index::kQuantAutoMinSpeedup ? 4 : 8));
    }
    // Tiny index: decided without measuring.
    Index tiny(&space, 500, 16, 100);
    for (int i = 0; i < 500; i++) { for (float &x : v) x = gauss(rng); tiny.addPoint(v.data(), i); }
    tiny.enableQuantizedSearch(Index::QUANT_L2, 0);
    CHECK(tiny.quantizedBits() == 8 && tiny.quantizedAutoAgreement() < 0);
}

// Integer kernels: exact against a 64-bit reference at the largest allowed query
// step and all-maximum codes (no int32 overflow), with odd lengths for the masked tail.
static void integerKernels() {
    std::mt19937 rng(7);
    for (size_t d : {1, 31, 33, 255, 256, 301, 768, 2048, 5000}) {
        for (int bits : {8, 4}) {
            int levels = bits == 8 ? 255 : 15;
            int16_t lim = (int16_t) Index::quantInt16Limit(d, (float) levels);
            std::vector<int16_t> q((d + 31) & ~(size_t) 31, 0);
            std::vector<unsigned char> c(bits == 8 ? d : (d + 1) / 2);
            for (int trial = 0; trial < 3; trial++) {
                for (size_t j = 0; j < d; j++) q[j] = trial == 0 ? lim : (int16_t) ((int) (rng() % (2 * lim + 1)) - lim);
                for (auto &x : c) x = trial == 0 ? 0xFF : (unsigned char) rng();
                if (bits == 4 && (d & 1)) c.back() &= 0x0F;
                long long ref = 0;
                for (size_t j = 0; j < d; j++) {
                    int code = bits == 8 ? c[j] : (c[j >> 1] >> ((j & 1) * 4)) & 15;
                    ref += (long long) q[j] * code;
                }
                long long got = bits == 8 ? Index::quantDot8I16(q.data(), c.data(), d) : Index::quantDot4(q.data(), c.data(), d);
                CHECK(got == ref);
            }
        }
    }
}

int main() {
    integerKernels();
    for (int ip = 0; ip < 2; ip++)
        for (int dim : {16, 100, 133, 67, 256, 301})
            for (int bits : {8, 4})
                runCase(ip, dim, bits);
    smallIndex();
    autoBits();
    printf("quantized search tests passed\n");
    return 0;
}
