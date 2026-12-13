#pragma once

#include "visited_list_pool.h"
#include "hnswlib.h"

#include <assert.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <type_traits>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <unordered_set>

#ifndef HNSWLIB_PREFETCH_LOOKAHEAD
#define HNSWLIB_PREFETCH_LOOKAHEAD 4  // neighbors prefetched ahead of the distance computation
#endif
#ifndef HNSWLIB_PREFETCH_MAX_LINES
#define HNSWLIB_PREFETCH_MAX_LINES 64  // cache lines prefetched per vector
#endif

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace hnswlib {
// Hint the kernel to back a large allocation with transparent huge pages
// (reduces TLB misses during the random accesses of graph traversal).
// No-op where unsupported; can be disabled with -DHNSWLIB_USE_HUGEPAGES=0.
#ifndef HNSWLIB_USE_HUGEPAGES
#define HNSWLIB_USE_HUGEPAGES 1
#endif
static inline void adviseHugePages(void *ptr, size_t size) {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && HNSWLIB_USE_HUGEPAGES
    const size_t huge = (size_t)2 << 20;
    if (ptr == nullptr || size < 2 * huge) return;
    size_t begin = ((size_t)ptr + huge - 1) & ~(huge - 1);
    size_t end = ((size_t)ptr + size) & ~(huge - 1);
    if (end > begin) madvise((void *)begin, end - begin, MADV_HUGEPAGE);
#else
    (void)ptr; (void)size;
#endif
}

typedef unsigned int tableint;
constexpr tableint kInvalidInternalId = std::numeric_limits<tableint>::max();
typedef unsigned int linklistsizeint;

template<typename dist_t>
class HierarchicalNSW : public AlgorithmInterface<dist_t> {
 public:
    static const tableint MAX_LABEL_OPERATION_LOCKS = 65536;
    static const unsigned char DELETE_MARK = 0x01;

    size_t max_elements_{0};
    mutable std::atomic<size_t> cur_element_count{0};  // current number of elements
    size_t size_data_per_element_{0};
    size_t size_links_per_element_{0};
    mutable std::atomic<size_t> num_deleted_{0};  // number of deleted elements
    size_t M_{0};
    size_t maxM_{0};
    size_t maxM0_{0};
    size_t ef_construction_{0};
    size_t ef_{ 0 };

    double mult_{0.0}, revSize_{0.0};
    int maxlevel_{0};

    std::unique_ptr<VisitedListPool> visited_list_pool_{nullptr};

    // Locks operations with element by label value
    mutable std::vector<std::mutex> label_op_locks_;

    std::mutex global;
    std::vector<std::mutex> link_list_locks_;

    tableint enterpoint_node_{0};

    size_t size_links_level0_{0};
    size_t offsetData_{0}, offsetLevel0_{0}, label_offset_{ 0 };

    char *data_level0_memory_{nullptr};
    char **linkLists_{nullptr};
    std::vector<int> element_levels_;  // keeps level of each element

    size_t data_size_{0};

    DISTFUNC<dist_t> fstdistfunc_;
    void *dist_func_param_{nullptr};

    mutable std::mutex label_lookup_lock;  // lock for label_lookup_
    std::unordered_map<labeltype, tableint> label_lookup_;

    std::default_random_engine level_generator_;
    std::default_random_engine update_probability_generator_;

    mutable std::atomic<long> metric_distance_computations{0};
    mutable std::atomic<long> metric_hops{0};

    bool allow_replace_deleted_ = false;  // flag to replace deleted elements (marked as deleted) during insertions

    std::mutex deleted_elements_lock;  // lock for deleted_elements
    std::unordered_set<tableint> deleted_elements;  // contains internal ids of deleted elements


    HierarchicalNSW(SpaceInterface<dist_t> *s) {
    }


    HierarchicalNSW(
        SpaceInterface<dist_t> *s,
        const std::string &location,
        bool nmslib = false,
        size_t max_elements = 0,
        bool allow_replace_deleted = false)
        : allow_replace_deleted_(allow_replace_deleted) {
        loadIndex(location, s, max_elements);
    }


    HierarchicalNSW(
        SpaceInterface<dist_t> *s,
        size_t max_elements,
        size_t M = 16,
        size_t ef_construction = 200,
        size_t random_seed = 100,
        bool allow_replace_deleted = false)
        : label_op_locks_(MAX_LABEL_OPERATION_LOCKS),
            link_list_locks_(max_elements),
            element_levels_(max_elements),
            allow_replace_deleted_(allow_replace_deleted) {
        max_elements_ = max_elements;
        num_deleted_ = 0;
        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();
        if ( M <= 10000 ) {
            M_ = M;
        } else {
            HNSWERR << "warning: M parameter exceeds 10000 which may lead to adverse effects." << std::endl;
            HNSWERR << "         Cap to 10000 will be applied for the rest of the processing." << std::endl;
            M_ = 10000;
        }
        maxM_ = M_;
        maxM0_ = M_ * 2;
        ef_construction_ = std::max(ef_construction, M_);
        ef_ = 10;

        level_generator_.seed(random_seed);
        update_probability_generator_.seed(random_seed + 1);

        size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
        size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(labeltype);
        offsetData_ = size_links_level0_;
        label_offset_ = size_links_level0_ + data_size_;
        offsetLevel0_ = 0;

        data_level0_memory_ = (char *) malloc(max_elements_ * size_data_per_element_);
        adviseHugePages(data_level0_memory_, max_elements_ * size_data_per_element_);
        if (data_level0_memory_ == nullptr) {
            HNSWLIB_THROW_RUNTIME_ERROR("Not enough memory to allocate for level 0");
        }

        cur_element_count = 0;

        visited_list_pool_ = std::unique_ptr<VisitedListPool>(new VisitedListPool(1, max_elements));

        // initializations for special treatment of the first node
        enterpoint_node_ = -1;
        maxlevel_ = -1;

        linkLists_ = (char **) malloc(sizeof(void *) * max_elements_);
        if (linkLists_ == nullptr) {
            HNSWLIB_THROW_RUNTIME_ERROR(
                "Not enough memory: HierarchicalNSW failed to allocate linklists");
        }

        size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);
        mult_ = 1 / log(1.0 * M_);
        revSize_ = 1.0 / mult_;
    }


    ~HierarchicalNSW() {
        clear();
    }

    void clear() {
        disableQuantizedSearch();
        free(data_level0_memory_);
        data_level0_memory_ = nullptr;
        for (tableint i = 0; i < cur_element_count; i++) {
            if (element_levels_[i] > 0)
                free(linkLists_[i]);
        }
        if (linkLists_) {
            free(linkLists_);
        }
        linkLists_ = nullptr;
        cur_element_count = 0;
        visited_list_pool_.reset(nullptr);
    }


    // ------------------------------------------------------------------
    // Optional quantized search (off by default, does not change the file
    // format): every vector additionally gets an 8-bit code with per-vector
    // scaling (LVQ-style, Aguerrebere et al., VLDB 2023). The base-layer
    // traversal reads only these compact codes (about 4x fewer cache lines
    // than float32); the final ef candidates are re-ranked with exact
    // distances. Only for float vectors with L2 or inner-product distance,
    // and only used when no filter and no deleted elements are involved.
    // Codes are not saved; call enableQuantizedSearch() again after loading.
    // ------------------------------------------------------------------
    enum QuantMetric { QUANT_L2 = 0, QUANT_IP = 1 };
    static const size_t kQuantHeader = 3 * sizeof(float);  // lo, delta, squared norm of the reconstruction

    unsigned char *quant_codes_{nullptr};
    size_t quant_stride_{0};
    size_t quant_dim_{0};
    int quant_metric_{QUANT_L2};
    int quant_bits_{8};
    float quant_auto_agreement_{-1.0f};
    static constexpr float kQuantAutoMinAgreement = 0.95f;
    static constexpr float kQuantAutoMinSpeedup = 1.05f;  // 4 bits must be at least 5 % faster
    float quant_auto_speedup_{-1.0f};
    static const int kQuantAutoTimingPairs = 7;
    static const size_t kQuantIntMinDim = 256;  // from this dimension on, 8-bit codes use the integer kernel
    std::vector<float> quant_mean_;
    // Number of candidates re-ranked exactly = k * factor (0 = all ef candidates, the default).
    size_t quant_rerank_factor_{0};
    void setQuantizedRerankFactor(size_t factor) { quant_rerank_factor_ = factor; }

    bool quantizedSearchEnabled() const { return quant_codes_ != nullptr; }
    size_t quantCodeBytes() const { return quant_bits_ == 8 ? quant_dim_ : (quant_dim_ + 1) / 2; }

    void disableQuantizedSearch() {
        free(quant_codes_);
        quant_codes_ = nullptr;
    }

    // Must not run concurrently with other operations on the index.
    // bits = 8 (default), 4, or 0 for an automatic choice.
    // 4-bit codes halve the memory read per vector during the traversal at the price of
    // coarser estimates. That pays off for high-dimensional data and hurts otherwise, so
    // bits = 0 picks 4 only if (a) a sample of searches shows that the 4-bit codes lose
    // almost no top-k results (quantizedAgreement at ef = 2k >= kQuantAutoMinAgreement)
    // and (b) a timing of top-k searches shows 4 bits to be at least kQuantAutoMinSpeedup
    // times as fast on this machine; otherwise 8. k = auto_k (default 10): pass the k you
    // search with, because the better choice can depend on it (on a 128-dimensional test
    // set both were equally fast at k = 10, but 4 bits were 1.1x faster at k = 100).
    // Because (b) is a measurement, the
    // choice can differ between runs when both variants are about equally fast; pass 4
    // or 8 explicitly for a fixed choice. Indexes with fewer than 1000 elements use 8.
    void enableQuantizedSearch(QuantMetric metric, int bits = 8, size_t auto_k = 10) {
        if (bits == 0) {
            auto_k = std::max<size_t>(1, auto_k);
            quant_auto_agreement_ = -1.0f;
            quant_auto_speedup_ = -1.0f;
            if (cur_element_count < 1000) {
                enableQuantizedSearchFixed(metric, 8);
                return;
            }
            enableQuantizedSearchFixed(metric, 4);
            quant_auto_agreement_ = quantizedAgreement(512, auto_k, 2 * auto_k);
            if (quant_auto_agreement_ < kQuantAutoMinAgreement) {
                enableQuantizedSearchFixed(metric, 8);
                return;
            }
            // (b) 4 bits must also be measurably faster on this machine: a slow kernel
            // (e.g. no SIMD path) would otherwise make the "smaller" codes slower.
            // Both code sets are kept while timing (temporarily d + d/2 bytes per vector),
            // so 4 and 8 bits can be timed in alternating pairs; the median ratio decides.
            unsigned char *codes4 = quant_codes_;
            const size_t stride4 = quant_stride_;
            quant_codes_ = nullptr;  // keep the 4-bit codes alive across the next call
            enableQuantizedSearchFixed(metric, 8);
            unsigned char *codes8 = quant_codes_;
            const size_t stride8 = quant_stride_;
            auto use = [&](int b) {
                quant_codes_ = b == 4 ? codes4 : codes8;
                quant_stride_ = b == 4 ? stride4 : stride8;
                quant_bits_ = b;
            };
            std::vector<double> ratios;
            for (int r = 0; r < kQuantAutoTimingPairs; r++) {
                double t[2];
                for (int k = 0; k < 2; k++) {
                    int b = (k == 0) == (r % 2 == 0) ? 4 : 8;  // alternate the order
                    use(b);
                    t[b == 4 ? 0 : 1] = quantizedSearchSeconds(1024, std::max<size_t>(50, 2 * auto_k), 1, auto_k);
                }
                if (t[0] > 0) ratios.push_back(t[1] / t[0]);
            }
            std::sort(ratios.begin(), ratios.end());
            quant_auto_speedup_ = ratios.empty() ? -1.0f : (float) ratios[ratios.size() / 2];
            const int chosen = quant_auto_speedup_ >= kQuantAutoMinSpeedup ? 4 : 8;
            free(chosen == 4 ? codes8 : codes4);
            use(chosen);
            return;
        }
        enableQuantizedSearchFixed(metric, bits);
    }

    int quantizedBits() const { return quant_codes_ ? quant_bits_ : 0; }
    // Agreement measured by the last automatic choice (-1 if it was decided without measuring).
    float quantizedAutoAgreement() const { return quant_auto_agreement_; }
    // Speedup of 4 over 8 bits measured by the last automatic choice (-1 if not measured).
    float quantizedAutoSpeedup() const { return quant_auto_speedup_; }

    // Fastest of `reps` timed passes over a fixed sample of indexed points as queries.
    double quantizedSearchSeconds(size_t samples, size_t ef, int reps, size_t k = 10) {
        size_t n = cur_element_count;
        if (!quant_codes_ || n == 0) return 0;
        size_t step = std::max<size_t>(1, n / samples);
        size_t saved_ef = ef_;
        ef_ = ef;
        double best = -1;
        size_t sink = 0;
        for (int r = -1; r < reps; r++) {  // r = -1: warm-up
            auto t0 = std::chrono::steady_clock::now();
            for (size_t id = 0; id < n; id += step) sink += this->searchKnn(getDataByInternalId((tableint) id), k).size();
            double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (r >= 0 && (best < 0 || t < best)) best = t;
        }
        ef_ = saved_ef;
        return sink ? best : 0;
    }

    void enableQuantizedSearchFixed(QuantMetric metric, int bits) {
        if (!std::is_same<dist_t, float>::value || data_size_ == 0 || data_size_ % sizeof(float) != 0)
            HNSWLIB_THROW_RUNTIME_ERROR("Quantized search requires float vectors");
        if (bits != 4 && bits != 8)
            HNSWLIB_THROW_RUNTIME_ERROR("Quantized search supports 4 or 8 bits");
        disableQuantizedSearch();
        quant_metric_ = metric;
        quant_bits_ = bits;
        quant_dim_ = data_size_ / sizeof(float);
        quant_stride_ = (kQuantHeader + quantCodeBytes() + 15) & ~(size_t)15;
        std::vector<double> acc(quant_dim_, 0.0);
        for (tableint i = 0; i < cur_element_count; i++) {
            const float *x = (const float *) getDataByInternalId(i);
            for (size_t j = 0; j < quant_dim_; j++) acc[j] += x[j];
        }
        quant_mean_.assign(quant_dim_, 0.0f);
        if (cur_element_count)
            for (size_t j = 0; j < quant_dim_; j++) quant_mean_[j] = (float)(acc[j] / cur_element_count);
        unsigned char *codes = (unsigned char *) malloc(max_elements_ * quant_stride_);
        if (codes == nullptr)
            HNSWLIB_THROW_RUNTIME_ERROR("Not enough memory: enableQuantizedSearch failed to allocate codes");
        adviseHugePages(codes, max_elements_ * quant_stride_);
        quant_codes_ = codes;
        for (tableint i = 0; i < cur_element_count; i++) encodeQuantized(i);
    }

    void encodeQuantized(tableint id) {
        const float *x = (const float *) getDataByInternalId(id);
        unsigned char *p = quant_codes_ + (size_t) id * quant_stride_;
        const size_t d = quant_dim_;
        float lo = std::numeric_limits<float>::max(), hi = std::numeric_limits<float>::lowest();
        for (size_t j = 0; j < d; j++) {
            float t = x[j] - quant_mean_[j];
            lo = std::min(lo, t);
            hi = std::max(hi, t);
        }
        const float levels = quant_bits_ == 8 ? 255.0f : 15.0f;
        float delta = (hi - lo) / levels;
        if (!(delta > 0)) delta = 1.0f;
        float norm2 = 0;
        unsigned char *codes = p + kQuantHeader;
        if (quant_bits_ == 4) memset(codes, 0, quantCodeBytes());
        for (size_t j = 0; j < d; j++) {
            float c = std::floor((x[j] - quant_mean_[j] - lo) / delta + 0.5f);
            c = std::min(levels, std::max(0.0f, c));
            if (quant_bits_ == 8) {
                codes[j] = (unsigned char) c;
            } else {  // two dimensions per byte: even one in the low nibble
                codes[j >> 1] |= (unsigned char) ((unsigned) c << ((j & 1) * 4));
            }
            float r = lo + delta * c;
            norm2 += r * r;
        }
        float header[3] = {lo, delta, quant_metric_ == QUANT_L2 ? norm2 : 0.0f};
        memcpy(p, header, sizeof(header));
    }

    static inline float quantDot(const float *q, const unsigned char *c, size_t d) {
        size_t i = 0;
        float res = 0;
#if defined(USE_AVX512) && defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (; i + 32 <= d; i += 32) {
            __m512 v0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (c + i))));
            __m512 v1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (c + i + 16))));
            acc0 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(q + i), acc0);
            acc1 = _mm512_fmadd_ps(v1, _mm512_loadu_ps(q + i + 16), acc1);
        }
        for (; i + 16 <= d; i += 16) {
            __m512 v0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (c + i))));
            acc0 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(q + i), acc0);
        }
        res = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(USE_AVX) && defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        for (; i + 8 <= d; i += 8) {
            __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (c + i))));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(v, _mm256_loadu_ps(q + i)));
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, acc);
        res = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
#endif
        for (; i < d; i++) res += q[i] * (float) c[i];
        return res;
    }

    // Kernel for 4-bit codes: packed nibbles times the query quantized to int16.
    // q must be zero-padded to a multiple of 32 entries.
    static inline int32_t quantDot4(const int16_t *q, const unsigned char *c, size_t d) {
#if defined(USE_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m256i nib = _mm256_set1_epi16(0x0F0F);
        __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
        size_t i = 0;
        for (; i + 64 <= d; i += 64) {
            __m256i x0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (c + (i >> 1))));
            __m256i x1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (c + (i >> 1) + 16)));
            x0 = _mm256_and_si256(_mm256_or_si256(x0, _mm256_slli_epi16(x0, 4)), nib);
            x1 = _mm256_and_si256(_mm256_or_si256(x1, _mm256_slli_epi16(x1, 4)), nib);
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_cvtepu8_epi16(x0), _mm512_loadu_si512((const void *) (q + i))));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_cvtepu8_epi16(x1), _mm512_loadu_si512((const void *) (q + i + 32))));
        }
        for (; i < d; i += 32) {
            size_t bytes = std::min<size_t>(16, (d - i + 1) >> 1);
            __mmask16 k = (__mmask16) ((1u << bytes) - 1);
            __m256i x0 = _mm256_cvtepu8_epi16(_mm_maskz_loadu_epi8(k, (const void *) (c + (i >> 1))));
            x0 = _mm256_and_si256(_mm256_or_si256(x0, _mm256_slli_epi16(x0, 4)), nib);
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_cvtepu8_epi16(x0), _mm512_loadu_si512((const void *) (q + i))));
        }
        return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#elif defined(__AVX2__)
        // 16 code bytes -> 32 nibbles in index order (even index = low nibble), then
        // two madd steps against the int16 query. The tail is copied into a zeroed
        // buffer, so nothing past the code is read.
        const __m256i nib = _mm256_set1_epi16(0x0F0F);
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0; i < d; i += 32) {
            __m128i raw;
            if (i + 32 <= d) {
                raw = _mm_loadu_si128((const __m128i *) (c + (i >> 1)));
            } else {
                alignas(16) unsigned char tail[16] = {0};
                memcpy(tail, c + (i >> 1), (d - i + 1) >> 1);
                raw = _mm_load_si128((const __m128i *) tail);
            }
            __m256i x = _mm256_cvtepu8_epi16(raw);
            x = _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi16(x, 4)), nib);
            __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(x));
            __m256i hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(x, 1));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(lo, _mm256_loadu_si256((const __m256i *) (q + i))));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(hi, _mm256_loadu_si256((const __m256i *) (q + i + 16))));
        }
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return _mm_cvtsi128_si32(s);
#else
        int32_t res = 0;
        for (size_t i = 0; i < d; i++) res += (int32_t) q[i] * (int32_t) ((c[i >> 1] >> ((i & 1) * 4)) & 15);
        return res;
#endif
    }

    // Kernel for 8-bit codes times the query quantized to int16 (used from
    // kQuantIntMinDim on). q must be zero-padded to a multiple of 32 entries; the
    // tail is loaded with a mask, so nothing past the code is read.
    static inline int32_t quantDot8I16(const int16_t *q, const unsigned char *c, size_t d) {
#if defined(USE_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
        __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
        size_t i = 0;
        for (; i + 64 <= d; i += 64) {
            __m512i v0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) (c + i)));
            __m512i v1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) (c + i + 32)));
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(v0, _mm512_loadu_si512((const void *) (q + i))));
            acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(v1, _mm512_loadu_si512((const void *) (q + i + 32))));
        }
        for (; i < d; i += 32) {
            size_t rem = std::min<size_t>(32, d - i);
            __mmask32 k = (__mmask32) (rem == 32 ? 0xFFFFFFFFu : ((1u << rem) - 1));
            __m512i v0 = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(k, (const void *) (c + i)));
            acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(v0, _mm512_loadu_si512((const void *) (q + i))));
        }
        return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#else
        int32_t res = 0;
        for (size_t i = 0; i < d; i++) res += (int32_t) q[i] * (int32_t) c[i];
        return res;
#endif
    }

    // Largest |q| step for the int16 query so that the int32 sum over d codes of
    // value <= levels cannot overflow (at most 32767).
    static inline float quantInt16Limit(size_t d, float levels) {
        double lim = 2147483647.0 / (levels * (double) std::max<size_t>(d, 1));
        return (float) std::min(32767.0, std::floor(lim));
    }

    // A query prepared for distance estimation against the quantized codes.
    struct QuantQuery {
        const unsigned char *codes;
        size_t stride, d;
        bool four_bit, int8;
        std::vector<float> qbuf;
        std::vector<int16_t> qi;
        const float *qv;
        float A, B, Sq{0}, inv_scale{1.0f};

        QuantQuery(const HierarchicalNSW *h, const void *data_point)
            : codes(h->quant_codes_), stride(h->quant_stride_), d(h->quant_dim_), four_bit(h->quant_bits_ == 4),
              int8(h->quant_bits_ == 8 && h->quant_dim_ >= kQuantIntMinDim) {
            const float *q = (const float *) data_point;
            const float *mean = h->quant_mean_.data();
            qv = q;
            if (h->quant_metric_ == QUANT_L2) {
                qbuf.resize(d);
                float qn = 0;
                for (size_t j = 0; j < d; j++) {
                    float t = q[j] - mean[j];
                    qbuf[j] = t;
                    Sq += t;
                    qn += t * t;
                }
                qv = qbuf.data();
                A = qn;
                B = -2.0f;
            } else {
                float qmu = 0;
                for (size_t j = 0; j < d; j++) {
                    Sq += q[j];
                    qmu += q[j] * mean[j];
                }
                A = 1.0f - qmu;
                B = -1.0f;
            }
            if (four_bit || int8) {  // integer kernels take the query quantized to int16
                float qmax = 0;
                for (size_t j = 0; j < d; j++) qmax = std::max(qmax, std::fabs(qv[j]));
                float scale = qmax > 0 ? quantInt16Limit(d, four_bit ? 15.0f : 255.0f) / qmax : 1.0f;
                inv_scale = 1.0f / scale;
                qi.assign((d + 31) & ~(size_t) 31, 0);
                for (size_t j = 0; j < d; j++) qi[j] = (int16_t) std::lrint(qv[j] * scale);
            }
        }

        enum Kernel { KERNEL_FLOAT = 0, KERNEL_I16_8BIT = 1, KERNEL_I16_4BIT = 2 };
        int kernel() const { return four_bit ? KERNEL_I16_4BIT : int8 ? KERNEL_I16_8BIT : KERNEL_FLOAT; }

        // Kernel fixed at compile time, so the hot loop has no per-distance dispatch.
        template <int K>
        inline float dist(tableint id) const {
            const unsigned char *p = codes + (size_t) id * stride;
            float h[3];
            memcpy(h, p, sizeof(h));
            float dot = K == KERNEL_I16_4BIT ? (float) quantDot4(qi.data(), p + kQuantHeader, d) * inv_scale
                      : K == KERNEL_I16_8BIT ? (float) quantDot8I16(qi.data(), p + kQuantHeader, d) * inv_scale
                                             : quantDot(qv, p + kQuantHeader, d);
            return A + B * (h[0] * Sq + h[1] * dot) + h[2];
        }

        inline float operator()(tableint id) const {
            switch (kernel()) {
                case KERNEL_I16_4BIT: return dist<KERNEL_I16_4BIT>(id);
                case KERNEL_I16_8BIT: return dist<KERNEL_I16_8BIT>(id);
                default: return dist<KERNEL_FLOAT>(id);
            }
        }
    };

    // Fraction of the exact search's top-k that the quantized search also returns at the
    // same ef, measured with stored elements as queries. 1.0 means the codes cost no recall.
    // Must not run concurrently with other operations on the index.
    float quantizedAgreement(size_t samples = 256, size_t k = 10, size_t ef = 50) {
        if (!quant_codes_ || cur_element_count <= k) return 1.0f;
        size_t n = cur_element_count;
        size_t step = std::max<size_t>(1, n / samples);
        size_t saved_ef = ef_;
        unsigned char *saved_codes = quant_codes_;
        ef_ = std::max(ef, k);
        size_t hits = 0, total = 0;
        for (size_t id = 0; id < n; id += step) {
            const void *q = getDataByInternalId((tableint) id);
            quant_codes_ = nullptr;
            auto exact = this->searchKnn(q, k);
            quant_codes_ = saved_codes;
            auto quant = this->searchKnn(q, k);
            std::vector<labeltype> a;
            while (!exact.empty()) { a.push_back(exact.top().second); exact.pop(); }
            while (!quant.empty()) {
                hits += std::find(a.begin(), a.end(), quant.top().second) != a.end();
                quant.pop();
            }
            total += a.size();
        }
        ef_ = saved_ef;
        return total ? (float) hits / total : 1.0f;
    }

    // Base-layer search over the quantized codes. Returns up to ef candidates
    // with approximate distances; the caller re-ranks them exactly.
    std::vector<std::pair<float, tableint>>
    searchBaseLayerSTQuant(tableint ep_id, const void *data_point, size_t ef) const {
        const QuantQuery q(this, data_point);
        switch (q.kernel()) {
            case QuantQuery::KERNEL_I16_4BIT: return searchBaseLayerSTQuantK<QuantQuery::KERNEL_I16_4BIT>(ep_id, q, ef);
            case QuantQuery::KERNEL_I16_8BIT: return searchBaseLayerSTQuantK<QuantQuery::KERNEL_I16_8BIT>(ep_id, q, ef);
            default: return searchBaseLayerSTQuantK<QuantQuery::KERNEL_FLOAT>(ep_id, q, ef);
        }
    }

    template <int K>
    std::vector<std::pair<float, tableint>>
    searchBaseLayerSTQuantK(tableint ep_id, const QuantQuery &q, size_t ef) const {
        auto qdist = [&q](tableint id) { return q.template dist<K>(id); };
        const unsigned char *codes = quant_codes_;
        const size_t stride = quant_stride_;
        const size_t code_bytes = kQuantHeader + quantCodeBytes();

        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;
        std::vector<tableint> unvisited(maxM0_ + 1);

        typedef std::pair<float, tableint> Item;
        std::priority_queue<Item> top_candidates;
        std::priority_queue<Item> candidate_set;

        float lowerBound = qdist(ep_id);
        top_candidates.emplace(lowerBound, ep_id);
        candidate_set.emplace(-lowerBound, ep_id);
        visited_array[ep_id] = visited_array_tag;

        while (!candidate_set.empty()) {
            Item current = candidate_set.top();
            if (-current.first > lowerBound) break;
            candidate_set.pop();

            int *data = (int *) get_linklist0(current.second);
            size_t size = getListCount((linklistsizeint *) data);
            size_t unvisited_count = 0;
            for (size_t j = 1; j <= size; j++) {
                tableint candidate_id = *(data + j);
                // branch-free: about half of the neighbors are already visited, which is hard to predict
                unvisited[unvisited_count] = candidate_id;
                unvisited_count += (visited_array[candidate_id] != visited_array_tag);
                visited_array[candidate_id] = visited_array_tag;
            }
#if defined(USE_SSE) && HNSWLIB_USE_PREFETCH
            for (size_t j = 0; j < unvisited_count && j < HNSWLIB_PREFETCH_LOOKAHEAD; j++) {
                const char *v = (const char *) codes + (size_t) unvisited[j] * stride;
                for (size_t l = 0; l < code_bytes; l += 64) _mm_prefetch(v + l, _MM_HINT_T0);
            }
#endif
            for (size_t j = 0; j < unvisited_count; j++) {
                tableint candidate_id = unvisited[j];
#if defined(USE_SSE) && HNSWLIB_USE_PREFETCH
                if (j + HNSWLIB_PREFETCH_LOOKAHEAD < unvisited_count) {
                    const char *v = (const char *) codes + (size_t) unvisited[j + HNSWLIB_PREFETCH_LOOKAHEAD] * stride;
                    for (size_t l = 0; l < code_bytes; l += 64) _mm_prefetch(v + l, _MM_HINT_T0);
                }
#endif
                float dist = qdist(candidate_id);
                if (top_candidates.size() < ef || lowerBound > dist) {
                    candidate_set.emplace(-dist, candidate_id);
#if defined(USE_SSE) && HNSWLIB_USE_PREFETCH
                    {  // prefetch the whole neighbor list of the new candidate (its vector is not touched here)
                        const char *ll = data_level0_memory_ + (size_t) candidate_id * size_data_per_element_ + offsetLevel0_;
                        for (size_t l = 0; l < size_links_level0_; l += 64) _mm_prefetch(ll + l, _MM_HINT_T0);
                    }
#endif
                    top_candidates.emplace(dist, candidate_id);
                    if (top_candidates.size() > ef) top_candidates.pop();
                    lowerBound = top_candidates.top().first;
                }
            }
        }
        visited_list_pool_->releaseVisitedList(vl);

        std::vector<Item> out(top_candidates.size());
        for (size_t i = out.size(); i-- > 0;) {
            out[i] = top_candidates.top();
            top_candidates.pop();
        }
        return out;  // ascending by approximate distance
    }


    struct CompareByFirst {
        constexpr bool operator()(std::pair<dist_t, tableint> const& a,
            std::pair<dist_t, tableint> const& b) const noexcept {
            return a.first < b.first;
        }
    };


    void setEf(size_t ef) {
        ef_ = ef;
    }


    inline std::mutex& getLabelOpMutex(labeltype label) const {
        // calculate hash
        size_t lock_id = label & (MAX_LABEL_OPERATION_LOCKS - 1);
        return label_op_locks_[lock_id];
    }


    // Labels sit at a packed offset that may be misaligned for labeltype
    // (size_links_level0_ is 4-mod-8). Load/store only via memcpy.
    inline labeltype getExternalLabel(tableint internal_id) const {
        labeltype return_label;
        memcpy(&return_label, (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), sizeof(labeltype));
        return return_label;
    }


    tableint getInternalIdByLabel(labeltype label) const {
        std::lock_guard<std::mutex> lock_table(label_lookup_lock);
        auto label_lookup_result = label_lookup_.find(label);
        if (label_lookup_result == label_lookup_.end() ||
            isMarkedDeleted(label_lookup_result->second)) {
            return kInvalidInternalId;
        }
        return label_lookup_result->second;
    }


    inline void setExternalLabel(tableint internal_id, labeltype label) const {
        memcpy((data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), &label, sizeof(labeltype));
    }


    inline char *getDataByInternalId(tableint internal_id) const {
        return (data_level0_memory_ + internal_id * size_data_per_element_ + offsetData_);
    }


    int getRandomLevel(double reverse_size) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double r = -log(distribution(level_generator_)) * reverse_size;
        return (int) r;
    }

    size_t getMaxElements() {
        return max_elements_;
    }

    size_t getCurrentElementCount() {
        return cur_element_count;
    }

    size_t getDeletedCount() {
        return num_deleted_;
    }

    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayer(tableint ep_id, const void *data_point, int layer) {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;
        std::vector<tableint> unvisited(std::max(maxM0_, maxM_) + 1);
        const size_t prefetch_bytes = std::min<size_t>(data_size_, (size_t)HNSWLIB_PREFETCH_MAX_LINES * 64);

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidateSet;

        dist_t lowerBound;
        if (!isMarkedDeleted(ep_id)) {
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            top_candidates.emplace(dist, ep_id);
            lowerBound = dist;
            candidateSet.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidateSet.emplace(-lowerBound, ep_id);
        }
        visited_array[ep_id] = visited_array_tag;

        while (!candidateSet.empty()) {
            std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
            if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_construction_) {
                break;
            }
            candidateSet.pop();

            tableint curNodeNum = curr_el_pair.second;

            std::unique_lock <std::mutex> lock(link_list_locks_[curNodeNum]);

            int *data;  // = (int *)(linkList0_ + curNodeNum * size_links_per_element0_);
            if (layer == 0) {
                data = (int*)get_linklist0(curNodeNum);
            } else {
                data = (int*)get_linklist(curNodeNum, layer);
//                    data = (int *) (linkLists_[curNodeNum] + (layer - 1) * size_links_per_element_);
            }
            size_t size = getListCount((linklistsizeint*)data);
            tableint *datal = (tableint *) (data + 1);

            // Same two-pass scheme as in searchBaseLayerST: collect the unvisited
            // neighbors branch-free, then compute distances while prefetching the
            // vector a few neighbors ahead. Neighbors are evaluated in the same order
            // as before, so the resulting graph is identical.
            size_t unvisited_count = 0;
            for (size_t j = 0; j < size; j++) {
                tableint candidate_id = datal[j];
                unvisited[unvisited_count] = candidate_id;
                unvisited_count += (visited_array[candidate_id] != visited_array_tag);
                visited_array[candidate_id] = visited_array_tag;
            }
#ifdef USE_SSE
#if HNSWLIB_USE_PREFETCH
            for (size_t j = 0; j < unvisited_count && j < HNSWLIB_PREFETCH_LOOKAHEAD; j++) {
                const char *v = data_level0_memory_ + (size_t)unvisited[j] * size_data_per_element_ + offsetData_;
                for (size_t l = 0; l < prefetch_bytes; l += 64) _mm_prefetch(v + l, _MM_HINT_T0);
            }
#endif
#endif

            for (size_t j = 0; j < unvisited_count; j++) {
                tableint candidate_id = unvisited[j];
#ifdef USE_SSE
#if HNSWLIB_USE_PREFETCH
                if (j + HNSWLIB_PREFETCH_LOOKAHEAD < unvisited_count) {
                    const char *v = data_level0_memory_ + (size_t)unvisited[j + HNSWLIB_PREFETCH_LOOKAHEAD] * size_data_per_element_ + offsetData_;
                    for (size_t l = 0; l < prefetch_bytes; l += 64) _mm_prefetch(v + l, _MM_HINT_T0);
                }
#endif
#endif
                char *currObj1 = (getDataByInternalId(candidate_id));

                dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);
                if (top_candidates.size() < ef_construction_ || lowerBound > dist1) {
                    candidateSet.emplace(-dist1, candidate_id);
#ifdef USE_SSE
#if HNSWLIB_USE_PREFETCH
                    if (layer == 0) {  // prefetch the whole neighbor list of the new candidate
                        const char *ll = data_level0_memory_ + (size_t) candidate_id * size_data_per_element_ + offsetLevel0_;
                        for (size_t l = 0; l < size_links_level0_; l += 64) _mm_prefetch(ll + l, _MM_HINT_T0);
                    }
#endif
#endif

                    if (!isMarkedDeleted(candidate_id))
                        top_candidates.emplace(dist1, candidate_id);

                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();

                    if (!top_candidates.empty())
                        lowerBound = top_candidates.top().first;
                }
            }
        }
        visited_list_pool_->releaseVisitedList(vl);

        return top_candidates;
    }


    // bare_bone_search means there is no check for deletions and stop condition is ignored in return of extra performance
    template <bool bare_bone_search = true, bool collect_metrics = false>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerST(
        tableint ep_id,
        const void *data_point,
        size_t ef,
        BaseFilterFunctor* isIdAllowed = nullptr,
        BaseSearchStopCondition<dist_t>* stop_condition = nullptr) const {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;
        std::vector<tableint> unvisited(maxM0_ + 1);
        const size_t prefetch_bytes = std::min<size_t>(data_size_, (size_t)HNSWLIB_PREFETCH_MAX_LINES * 64);

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

        dist_t lowerBound;
        if (bare_bone_search ||
            (!isMarkedDeleted(ep_id) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(ep_id))))) {
            char* ep_data = getDataByInternalId(ep_id);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            if (!bare_bone_search && stop_condition) {
                stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
            }
            candidate_set.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidate_set.emplace(-lowerBound, ep_id);
        }

        visited_array[ep_id] = visited_array_tag;

        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t candidate_dist = -current_node_pair.first;

            bool flag_stop_search;
            if (bare_bone_search) {
                flag_stop_search = candidate_dist > lowerBound;
            } else {
                if (stop_condition) {
                    flag_stop_search = stop_condition->should_stop_search(candidate_dist, lowerBound);
                } else {
                    flag_stop_search = candidate_dist > lowerBound && top_candidates.size() == ef;
                }
            }
            if (flag_stop_search) {
                break;
            }
            candidate_set.pop();

            tableint current_node_id = current_node_pair.second;
            int *data = (int *) get_linklist0(current_node_id);
            size_t size = getListCount((linklistsizeint*)data);
//                bool cur_node_deleted = isMarkedDeleted(current_node_id);
            if (collect_metrics) {
                metric_hops++;
                metric_distance_computations+=size;
            }

            // Pass 1: collect the not-yet-visited neighbors (and mark them visited).
            // Pass 2: compute distances while prefetching the complete vector of a
            // neighbor a few steps ahead, so that the memory fetch overlaps with the
            // distance computations instead of stalling each one.
            size_t unvisited_count = 0;
            for (size_t j = 1; j <= size; j++) {
                tableint candidate_id = *(data + j);
                // branch-free: about half of the neighbors are already visited, which is hard to predict
                unvisited[unvisited_count] = candidate_id;
                unvisited_count += (visited_array[candidate_id] != visited_array_tag);
                visited_array[candidate_id] = visited_array_tag;
            }
#ifdef USE_SSE
#if HNSWLIB_USE_PREFETCH
            for (size_t j = 0; j < unvisited_count && j < HNSWLIB_PREFETCH_LOOKAHEAD; j++) {
                const char *v = data_level0_memory_ + (size_t)unvisited[j] * size_data_per_element_ + offsetData_;
                for (size_t l = 0; l < prefetch_bytes; l += 64) _mm_prefetch(v + l, _MM_HINT_T0);
            }
#endif
#endif

            for (size_t j = 0; j < unvisited_count; j++) {
                tableint candidate_id = unvisited[j];
#ifdef USE_SSE
#if HNSWLIB_USE_PREFETCH
                if (j + HNSWLIB_PREFETCH_LOOKAHEAD < unvisited_count) {
                    const char *v = data_level0_memory_ + (size_t)unvisited[j + HNSWLIB_PREFETCH_LOOKAHEAD] * size_data_per_element_ + offsetData_;
                    for (size_t l = 0; l < prefetch_bytes; l += 64) _mm_prefetch(v + l, _MM_HINT_T0);
                }
#endif
#endif
                {
                    char *currObj1 = (getDataByInternalId(candidate_id));
                    dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);

                    bool flag_consider_candidate;
                    if (!bare_bone_search && stop_condition) {
                        flag_consider_candidate = stop_condition->should_consider_candidate(dist, lowerBound);
                    } else {
                        flag_consider_candidate = top_candidates.size() < ef || lowerBound > dist;
                    }

                    if (flag_consider_candidate) {
                        candidate_set.emplace(-dist, candidate_id);
#ifdef USE_SSE
#if HNSWLIB_USE_PREFETCH
                        {  // prefetch the whole neighbor list of the new candidate
                            const char *ll = data_level0_memory_ + (size_t) candidate_id * size_data_per_element_ + offsetLevel0_;
                            for (size_t l = 0; l < size_links_level0_; l += 64) _mm_prefetch(ll + l, _MM_HINT_T0);
                        }
#endif
#endif

                        if (bare_bone_search ||
                            (!isMarkedDeleted(candidate_id) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(candidate_id))))) {
                            top_candidates.emplace(dist, candidate_id);
                            if (!bare_bone_search && stop_condition) {
                                stop_condition->add_point_to_result(getExternalLabel(candidate_id), currObj1, dist);
                            }
                        }

                        bool flag_remove_extra = false;
                        if (!bare_bone_search && stop_condition) {
                            flag_remove_extra = stop_condition->should_remove_extra();
                        } else {
                            flag_remove_extra = top_candidates.size() > ef;
                        }
                        while (flag_remove_extra) {
                            tableint id = top_candidates.top().second;
                            top_candidates.pop();
                            if (!bare_bone_search && stop_condition) {
                                stop_condition->remove_point_from_result(getExternalLabel(id), getDataByInternalId(id), dist);
                                flag_remove_extra = stop_condition->should_remove_extra();
                            } else {
                                flag_remove_extra = top_candidates.size() > ef;
                            }
                        }

                        if (!top_candidates.empty())
                            lowerBound = top_candidates.top().first;
                    }
                }
            }
        }

        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }


    void getNeighborsByHeuristic2(
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M) {
        if (top_candidates.size() < M) {
            return;
        }

        std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
        std::vector<std::pair<dist_t, tableint>> return_list;
        while (top_candidates.size() > 0) {
            queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
            top_candidates.pop();
        }

        while (queue_closest.size()) {
            if (return_list.size() >= M)
                break;
            std::pair<dist_t, tableint> curent_pair = queue_closest.top();
            dist_t dist_to_query = -curent_pair.first;
            queue_closest.pop();
            bool good = true;

            for (std::pair<dist_t, tableint> second_pair : return_list) {
                dist_t curdist =
                        fstdistfunc_(getDataByInternalId(second_pair.second),
                                        getDataByInternalId(curent_pair.second),
                                        dist_func_param_);
                if (curdist < dist_to_query) {
                    good = false;
                    break;
                }
            }
            if (good) {
                return_list.push_back(curent_pair);
            }
        }

        for (std::pair<dist_t, tableint> curent_pair : return_list) {
            top_candidates.emplace(-curent_pair.first, curent_pair.second);
        }
    }


    linklistsizeint *get_linklist0(tableint internal_id) const {
        return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
    }


    linklistsizeint *get_linklist0(tableint internal_id, char *data_level0_memory_) const {
        return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
    }


    linklistsizeint *get_linklist(tableint internal_id, int level) const {
        return (linklistsizeint *) (linkLists_[internal_id] + (level - 1) * size_links_per_element_);
    }


    linklistsizeint *get_linklist_at_level(tableint internal_id, int level) const {
        return level == 0 ? get_linklist0(internal_id) : get_linklist(internal_id, level);
    }


    StatusOr<tableint> mutuallyConnectNewElement(
        const void *data_point,
        tableint cur_c,
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level,
        bool isUpdate) {
        size_t Mcurmax = level ? maxM_ : maxM0_;
        getNeighborsByHeuristic2(top_candidates, M_);
        if (top_candidates.size() > M_)
            return Status("Should be not be more than M_ candidates returned by the heuristic");

        std::vector<tableint> selectedNeighbors;
        selectedNeighbors.reserve(M_);
        while (top_candidates.size() > 0) {
            selectedNeighbors.push_back(top_candidates.top().second);
            top_candidates.pop();
        }

        tableint next_closest_entry_point = selectedNeighbors.back();

        {
            // lock only during the update
            // because during the addition the lock for cur_c is already acquired
            std::unique_lock <std::mutex> lock(link_list_locks_[cur_c], std::defer_lock);
            if (isUpdate) {
                lock.lock();
            }
            linklistsizeint *ll_cur;
            if (level == 0)
                ll_cur = get_linklist0(cur_c);
            else
                ll_cur = get_linklist(cur_c, level);

            if (*ll_cur && !isUpdate) {
                return Status("The newly inserted element should have blank link list");
            }
            setListCount(ll_cur, selectedNeighbors.size());
            tableint *data = (tableint *) (ll_cur + 1);
            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                if (data[idx] && !isUpdate)
                    return Status("Possible memory corruption");
                if (level > element_levels_[selectedNeighbors[idx]])
                    return Status("Trying to make a link on a non-existent level");

                data[idx] = selectedNeighbors[idx];
            }
        }

        for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
            std::unique_lock <std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

            linklistsizeint *ll_other;
            if (level == 0)
                ll_other = get_linklist0(selectedNeighbors[idx]);
            else
                ll_other = get_linklist(selectedNeighbors[idx], level);

            size_t sz_link_list_other = getListCount(ll_other);

            if (sz_link_list_other > Mcurmax)
                return Status("Bad value of sz_link_list_other");
            if (selectedNeighbors[idx] == cur_c)
                return Status("Trying to connect an element to itself");
            if (level > element_levels_[selectedNeighbors[idx]])
                return Status("Trying to make a link on a non-existent level");

            tableint *data = (tableint *) (ll_other + 1);

            bool is_cur_c_present = false;
            if (isUpdate) {
                for (size_t j = 0; j < sz_link_list_other; j++) {
                    if (data[j] == cur_c) {
                        is_cur_c_present = true;
                        break;
                    }
                }
            }

            // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
            if (!is_cur_c_present) {
                if (sz_link_list_other < Mcurmax) {
                    data[sz_link_list_other] = cur_c;
                    setListCount(ll_other, sz_link_list_other + 1);
                } else {
                    // finding the "weakest" element to replace it with the new one
                    dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                dist_func_param_);
                    // Heuristic:
                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                    candidates.emplace(d_max, cur_c);

                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        candidates.emplace(
                                fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                                dist_func_param_), data[j]);
                    }

                    getNeighborsByHeuristic2(candidates, Mcurmax);

                    int indx = 0;
                    while (candidates.size() > 0) {
                        data[indx] = candidates.top().second;
                        candidates.pop();
                        indx++;
                    }

                    setListCount(ll_other, indx);
                    // Nearest K:
                    /*int indx = -1;
                    for (int j = 0; j < sz_link_list_other; j++) {
                        dist_t d = fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(rez[idx]), dist_func_param_);
                        if (d > d_max) {
                            indx = j;
                            d_max = d;
                        }
                    }
                    if (indx >= 0) {
                        data[indx] = cur_c;
                    } */
                }
            }
        }

        return next_closest_entry_point;
    }

    void resizeIndex(size_t new_max_elements) {
        Status status = resizeIndexNoExceptions(new_max_elements);
        if (!status.ok()) {
            HNSWLIB_THROW_RUNTIME_ERROR(status.message());
        }
    }

    Status resizeIndexNoExceptions(size_t new_max_elements) {
        if (new_max_elements < cur_element_count)
            return Status("Cannot resize, max element is less than the current number of elements");

        visited_list_pool_.reset(new VisitedListPool(1, new_max_elements));

        element_levels_.resize(new_max_elements);

        std::vector<std::mutex>(new_max_elements).swap(link_list_locks_);

        // Reallocate base layer
        char * data_level0_memory_new = (char *) realloc(data_level0_memory_, new_max_elements * size_data_per_element_);
        if (data_level0_memory_new == nullptr)
            return Status("Not enough memory: resizeIndex failed to allocate base layer");
        if (quant_codes_) {
            unsigned char *codes_new = (unsigned char *) realloc(quant_codes_, new_max_elements * quant_stride_);
            if (codes_new == nullptr)
                return Status("Not enough memory: resizeIndex failed to allocate quantized codes");
            quant_codes_ = codes_new;
        }
        data_level0_memory_ = data_level0_memory_new;
        adviseHugePages(data_level0_memory_, new_max_elements * size_data_per_element_);

        // Reallocate all other layers
        char ** linkLists_new = (char **) realloc(linkLists_, sizeof(void *) * new_max_elements);
        if (linkLists_new == nullptr)
            return Status("Not enough memory: resizeIndex failed to allocate other layers");
        linkLists_ = linkLists_new;

        max_elements_ = new_max_elements;
        return OkStatus();
    }

    size_t indexFileSize() const {
        size_t size = 0;
        size += sizeof(offsetLevel0_);
        size += sizeof(max_elements_);
        size += sizeof(cur_element_count);
        size += sizeof(size_data_per_element_);
        size += sizeof(label_offset_);
        size += sizeof(offsetData_);
        size += sizeof(maxlevel_);
        size += sizeof(enterpoint_node_);
        size += sizeof(maxM_);

        size += sizeof(maxM0_);
        size += sizeof(M_);
        size += sizeof(mult_);
        size += sizeof(ef_construction_);

        size += cur_element_count * size_data_per_element_;

        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
            size += sizeof(linkListSize);
            size += linkListSize;
        }
        return size;
    }

    Status saveIndexNoExceptions(std::ostream &output) {
        StreamExceptionsOff guard(output);
        return invokeWithoutStreamThrow([&]() -> Status {
            if (!output) {
                return Status("Cannot save index: output stream is not open or in a failed state");
            }
            writeBinaryPOD(output, offsetLevel0_);
            writeBinaryPOD(output, max_elements_);
            writeBinaryPOD(output, cur_element_count);
            writeBinaryPOD(output, size_data_per_element_);
            writeBinaryPOD(output, label_offset_);
            writeBinaryPOD(output, offsetData_);
            writeBinaryPOD(output, maxlevel_);
            writeBinaryPOD(output, enterpoint_node_);
            writeBinaryPOD(output, maxM_);

            writeBinaryPOD(output, maxM0_);
            writeBinaryPOD(output, M_);
            writeBinaryPOD(output, mult_);
            writeBinaryPOD(output, ef_construction_);

            if (!output.good()) {
              return Status("Failed writing index metadata");
            }

            output.write(data_level0_memory_, cur_element_count * size_data_per_element_);
            if (!output.good()) {
              return Status("Failed writing level 0 memory block");
            }

            for (size_t i = 0; i < cur_element_count; i++) {
                unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
                writeBinaryPOD(output, linkListSize);
                if (linkListSize) {
                    output.write(linkLists_[i], linkListSize);
                }
                if (!output.good()) {
                    return Status("Failed writing link list elements");
                }
            }
            return OkStatus();
        });
    }

    Status saveIndexNoExceptions(const std::string &location) override {
        std::ofstream output(location, std::ios::binary);
        if (!output.is_open()) {
            return Status("Cannot save index: failed to open output file");
        }
        return saveIndexNoExceptions(output);
    }

    void saveIndex(const std::string &location) override {
        Status status = saveIndexNoExceptions(location);
        if (!status.ok()) {
            HNSWLIB_THROW_RUNTIME_ERROR(status.message());
        }
    }

    Status loadIndexNoExceptions(std::istream &input, SpaceInterface<dist_t> *s, size_t max_elements_i = 0) {
        // Must not destroy the live index until the stream is known to be readable.
        // An unopened / failed stream used to seek to -1, skip the empty-index
        // corruption loop, and return OkStatus() after clear().
        if (!input) {
            return Status("Cannot load index: input stream is not open or not readable");
        }

        StreamExceptionsOff guard(input);
        return invokeWithoutStreamThrow([&]() -> Status {
        // Default-constructed ifstreams are often still good() on libc++.
        // If we cannot peek a byte, there is no index to load — leave the
        // live index untouched.
        if (input.peek() == std::char_traits<char>::eof()) {
            return Status("Cannot load index: input stream is not open or not readable");
        }

        // get file size before mutating the in-memory index:
        input.seekg(0, input.end);
        std::streampos total_filesize = input.tellg();
        input.seekg(0, input.beg);
        if (!input || total_filesize < std::streampos(0)) {
            return Status("Cannot load index: failed to determine stream size");
        }

        clear();

        readBinaryPOD(input, offsetLevel0_);
        readBinaryPOD(input, max_elements_);
        readBinaryPOD(input, cur_element_count);

        size_t max_elements = max_elements_i;
        if (max_elements < cur_element_count)
            max_elements = max_elements_;
        max_elements_ = max_elements;
        if (max_elements_ < cur_element_count) {
            return Status("Index seems to be corrupted or unsupported");
        }
        readBinaryPOD(input, size_data_per_element_);
        readBinaryPOD(input, label_offset_);
        readBinaryPOD(input, offsetData_);
        readBinaryPOD(input, maxlevel_);
        readBinaryPOD(input, enterpoint_node_);

        readBinaryPOD(input, maxM_);
        readBinaryPOD(input, maxM0_);
        readBinaryPOD(input, M_);
        readBinaryPOD(input, mult_);
        readBinaryPOD(input, ef_construction_);
        if (!input) {
            return Status("Cannot load index: failed to read index header");
        }

        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();

        auto pos = input.tellg();

        /// Optional - check if index is ok:
        input.seekg(cur_element_count * size_data_per_element_, input.cur);
        for (size_t i = 0; i < cur_element_count; i++) {
            if (input.tellg() < 0 || input.tellg() >= total_filesize) {
                return Status("Index seems to be corrupted or unsupported");
            }

            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize != 0) {
                input.seekg(linkListSize, input.cur);
            }
        }

        // throw exception if it either corrupted or old index
        if (input.tellg() != total_filesize)
            return Status("Index seems to be corrupted or unsupported");

        input.clear();
        /// Optional check end

        input.seekg(pos, input.beg);

        data_level0_memory_ = (char *) malloc(max_elements * size_data_per_element_);
        adviseHugePages(data_level0_memory_, max_elements * size_data_per_element_);
        if (data_level0_memory_ == nullptr)
            return Status("Not enough memory: loadIndex failed to allocate level0");
        input.read(data_level0_memory_, cur_element_count * size_data_per_element_);

        size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);

        size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
        std::vector<std::mutex>(max_elements).swap(link_list_locks_);
        std::vector<std::mutex>(MAX_LABEL_OPERATION_LOCKS).swap(label_op_locks_);

        visited_list_pool_.reset(new VisitedListPool(1, max_elements));

        linkLists_ = (char **) malloc(sizeof(void *) * max_elements);
        if (linkLists_ == nullptr)
            return Status("Not enough memory: loadIndex failed to allocate linklists");
        element_levels_ = std::vector<int>(max_elements);
        revSize_ = 1.0 / mult_;
        ef_ = 10;
        for (size_t i = 0; i < cur_element_count; i++) {
            label_lookup_[getExternalLabel(i)] = i;
            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize == 0) {
                element_levels_[i] = 0;
                linkLists_[i] = nullptr;
            } else {
                element_levels_[i] = linkListSize / size_links_per_element_;
                linkLists_[i] = (char *) malloc(linkListSize);
                if (linkLists_[i] == nullptr)
                    return Status("Not enough memory: loadIndex failed to allocate linklist");
                input.read(linkLists_[i], linkListSize);
            }
        }

        for (size_t i = 0; i < cur_element_count; i++) {
            if (isMarkedDeleted(i)) {
                num_deleted_ += 1;
                if (allow_replace_deleted_) deleted_elements.insert(i);
            }
        }

        return OkStatus();
        });
    }



    void loadIndex(const std::string &location, SpaceInterface<dist_t> *s, size_t max_elements_i = 0) {
        std::ifstream input(location, std::ios::binary);

        if (!input.is_open())
            HNSWLIB_THROW_RUNTIME_ERROR("Cannot open file");

        Status status = loadIndexNoExceptions(input, s, max_elements_i);
        if (!status.ok()) {
            HNSWLIB_THROW_RUNTIME_ERROR(status.message());
        }

        input.close();

        return;
    }


    template<typename data_t>
    std::vector<data_t>
    getDataByLabel(labeltype label) const {
        auto result = getDataByLabelNoExceptions<data_t>(label);
        if (!result.ok()) {
            HNSWLIB_THROW_RUNTIME_ERROR(result.status().message());
        }
        return std::move(result).value();
    }

    template<typename data_t>
    StatusOr<std::vector<data_t>>
    getDataByLabelNoExceptions(labeltype label) const {
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        tableint internalId = getInternalIdByLabel(label);
        if (internalId == kInvalidInternalId) {
            return Status("Label not found");
        }

        char* data_ptrv = getDataByInternalId(internalId);
        size_t dim = *((size_t *) dist_func_param_);
        data_t* data_ptr = (data_t*) data_ptrv;
        return std::vector<data_t>(data_ptr, data_ptr + dim);
    }

    void markDelete(labeltype label) {
        Status status = markDeleteNoExceptions(label);
        if (!status.ok()) {
            HNSWLIB_THROW_RUNTIME_ERROR(status.message());
        }
    }

    /*
    * Marks an element with the given label deleted, does NOT really change the current graph.
    */
    Status markDeleteNoExceptions(labeltype label) {
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            return Status("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        return markDeletedInternal(internalId);
    }

    void unmarkDelete(labeltype label) {
        auto status = unmarkDeleteNoExceptions(label);
        if (!status.ok()) {
            HNSWLIB_THROW_RUNTIME_ERROR(status.message());
        }
    }

    /*
    * Removes the deleted mark of the node, does NOT really change the current graph.
    *
    * Note: the method is not safe to use when replacement of deleted elements is enabled,
    *  because elements marked as deleted can be completely removed by addPoint
    */
    Status unmarkDeleteNoExceptions(labeltype label) {
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            return Status("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        return unmarkDeletedInternal(internalId);
    }



    /*
    * Checks the first 16 bits of the memory to see if the element is marked deleted.
    */
    bool isMarkedDeleted(tableint internalId) const {
        unsigned char *ll_cur = ((unsigned char*)get_linklist0(internalId)) + 2;
        return *ll_cur & DELETE_MARK;
    }


    unsigned short int getListCount(linklistsizeint * ptr) const {
        return *((unsigned short int *)ptr);
    }


    void setListCount(linklistsizeint * ptr, unsigned short int size) const {
        *((unsigned short int*)(ptr))=*((unsigned short int *)&size);
    }


    /*
    * Adds point. Updates the point if it is already in the index.
    * If replacement of deleted elements is enabled: replaces previously deleted point if any, updating it with new point
    */
    Status addPointNoExceptions(
        const void *data_point, labeltype label, bool replace_deleted = false)
        override {
        if (!allow_replace_deleted_ && replace_deleted) {
          return Status("Replacement of deleted elements is disabled in constructor");
        }

        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));
        if (!replace_deleted) {
            auto status_or_new_point = addPointWithLevel(data_point, label, -1);
            if (!status_or_new_point.ok()) {
                return status_or_new_point.status();
            }
            return OkStatus();
        }
        // check if there is vacant place
        tableint internal_id_replaced;
        std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
        bool is_vacant_place = !deleted_elements.empty();
        if (is_vacant_place) {
            internal_id_replaced = *deleted_elements.begin();
            deleted_elements.erase(internal_id_replaced);
        }
        lock_deleted_elements.unlock();

        // if there is no vacant place then add or update point
        // else add point to vacant place
        if (!is_vacant_place) {
            auto status_or_new_point = addPointWithLevel(data_point, label, -1);
            if (!status_or_new_point.ok()) {
                return status_or_new_point.status();
            }
        } else {
            // we assume that there are no concurrent operations on deleted element
            labeltype label_replaced = getExternalLabel(internal_id_replaced);
            setExternalLabel(internal_id_replaced, label);

            std::unique_lock <std::mutex> lock_table(label_lookup_lock);
            label_lookup_.erase(label_replaced);
            label_lookup_[label] = internal_id_replaced;
            lock_table.unlock();

            Status delete_status = unmarkDeletedInternal(internal_id_replaced);
            if (!delete_status.ok()) {
                return delete_status;
            }
            Status update_status =
                updatePoint(data_point, internal_id_replaced, 1.0);
            if (!update_status.ok()) {
                return update_status;
            }
        }
        return OkStatus();
    }

    // Keep the bool addPoint from AlgorithmInterface visible. Without this,
    // the integer-level overload below would hide it and `addPoint(p, id, 1)`
    // would bind to replace_deleted=true.
    using AlgorithmInterface<dist_t>::addPoint;

    // Historic overload: insert at an explicit graph level.
    // `addPoint(data, label, 1)` must not become replace_deleted=true.
    tableint addPoint(const void *data_point, labeltype label, int level) {
        auto result = addPointWithLevel(data_point, label, level);
        if (!result.ok()) {
            HNSWLIB_THROW_RUNTIME_ERROR(result.status().message());
        }
        return std::move(result).value();
    }


    Status updatePoint(const void *dataPoint, tableint internalId, float updateNeighborProbability) {
        // update the feature vector associated with existing point with new vector
        memcpy(getDataByInternalId(internalId), dataPoint, data_size_);
        if (quant_codes_) encodeQuantized(internalId);

        int maxLevelCopy = maxlevel_;
        tableint entryPointCopy = enterpoint_node_;
        // If point to be updated is entry point and graph just contains single element then just return.
        if (entryPointCopy == internalId && cur_element_count == 1)
            return OkStatus();

        int elemLevel = element_levels_[internalId];
        std::uniform_real_distribution<float> distribution(0.0, 1.0);
        for (int layer = 0; layer <= elemLevel; layer++) {
            std::unordered_set<tableint> sCand;
            std::unordered_set<tableint> sNeigh;
            std::vector<tableint> listOneHop = getConnectionsWithLock(internalId, layer);
            if (listOneHop.size() == 0)
                continue;

            sCand.insert(internalId);

            for (auto&& elOneHop : listOneHop) {
                sCand.insert(elOneHop);

                if (distribution(update_probability_generator_) > updateNeighborProbability)
                    continue;

                sNeigh.insert(elOneHop);

                std::vector<tableint> listTwoHop = getConnectionsWithLock(elOneHop, layer);
                for (auto&& elTwoHop : listTwoHop) {
                    sCand.insert(elTwoHop);
                }
            }

            for (auto&& neigh : sNeigh) {
                // if (neigh == internalId)
                //     continue;

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                size_t size = sCand.find(neigh) == sCand.end() ? sCand.size() : sCand.size() - 1;  // sCand guaranteed to have size >= 1
                size_t elementsToKeep = std::min(ef_construction_, size);
                for (auto&& cand : sCand) {
                    if (cand == neigh)
                        continue;

                    dist_t distance = fstdistfunc_(getDataByInternalId(neigh), getDataByInternalId(cand), dist_func_param_);
                    if (candidates.size() < elementsToKeep) {
                        candidates.emplace(distance, cand);
                    } else {
                        if (distance < candidates.top().first) {
                            candidates.pop();
                            candidates.emplace(distance, cand);
                        }
                    }
                }

                // Retrieve neighbours using heuristic and set connections.
                getNeighborsByHeuristic2(candidates, layer == 0 ? maxM0_ : maxM_);

                {
                    std::unique_lock <std::mutex> lock(link_list_locks_[neigh]);
                    linklistsizeint *ll_cur;
                    ll_cur = get_linklist_at_level(neigh, layer);
                    size_t candSize = candidates.size();
                    setListCount(ll_cur, candSize);
                    tableint *data = (tableint *) (ll_cur + 1);
                    for (size_t idx = 0; idx < candSize; idx++) {
                        data[idx] = candidates.top().second;
                        candidates.pop();
                    }
                }
            }
        }

        return repairConnectionsForUpdate(dataPoint, entryPointCopy, internalId, elemLevel, maxLevelCopy);
    }


    Status repairConnectionsForUpdate(
        const void *dataPoint,
        tableint entryPointInternalId,
        tableint dataPointInternalId,
        int dataPointLevel,
        int maxLevel) {
        tableint currObj = entryPointInternalId;
        if (dataPointLevel < maxLevel) {
            dist_t curdist = fstdistfunc_(dataPoint, getDataByInternalId(currObj), dist_func_param_);
            for (int level = maxLevel; level > dataPointLevel; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    unsigned int *data;
                    std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                    data = get_linklist_at_level(currObj, level);
                    int size = getListCount(data);
                    tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
#if HNSWLIB_USE_PREFETCH
                    if (size > 0) _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
#endif
#endif
                    for (int i = 0; i < size; i++) {
#ifdef USE_SSE
#if HNSWLIB_USE_PREFETCH
                        if (i + 1 < size) _mm_prefetch(getDataByInternalId(*(datal + i + 1)), _MM_HINT_T0);
#endif
#endif
                        tableint cand = datal[i];
                        dist_t d = fstdistfunc_(dataPoint, getDataByInternalId(cand), dist_func_param_);
                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }
        }

        if (dataPointLevel > maxLevel)
            return Status("Level of item to be updated cannot be bigger than max level");

        for (int level = dataPointLevel; level >= 0; level--) {
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> topCandidates = searchBaseLayer(
                    currObj, dataPoint, level);

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> filteredTopCandidates;
            while (topCandidates.size() > 0) {
                if (topCandidates.top().second != dataPointInternalId)
                    filteredTopCandidates.push(topCandidates.top());

                topCandidates.pop();
            }

            // Since element_levels_ is being used to get `dataPointLevel`, there could be cases where `topCandidates` could just contains entry point itself.
            // To prevent self loops, the `topCandidates` is filtered and thus can be empty.
            if (filteredTopCandidates.size() > 0) {
                bool epDeleted = isMarkedDeleted(entryPointInternalId);
                if (epDeleted) {
                    filteredTopCandidates.emplace(fstdistfunc_(dataPoint, getDataByInternalId(entryPointInternalId), dist_func_param_), entryPointInternalId);
                    if (filteredTopCandidates.size() > ef_construction_)
                        filteredTopCandidates.pop();
                }

                auto statusOrCurObj = mutuallyConnectNewElement(dataPoint, dataPointInternalId, filteredTopCandidates, level, true);
                if (!statusOrCurObj.ok()) {
                    return statusOrCurObj.status();
                }
                currObj = statusOrCurObj.value();
            }
        }
        return OkStatus();
    }


    std::vector<tableint> getConnectionsWithLock(tableint internalId, int level) {
        std::unique_lock <std::mutex> lock(link_list_locks_[internalId]);
        unsigned int *data = get_linklist_at_level(internalId, level);
        int size = getListCount(data);
        std::vector<tableint> result(size);
        tableint *ll = (tableint *) (data + 1);
        if (size > 0) {
            memcpy(result.data(), ll, size * sizeof(tableint));
        }
        return result;
    }


    // This internal function adds a point at a specific level.
    StatusOr<tableint> addPointWithLevel(const void *data_point, labeltype label, int level) {
        tableint cur_c = 0;
        {
            // Checking if the element with the same label already exists
            // if so, updating it *instead* of creating a new element.
            std::unique_lock <std::mutex> lock_table(label_lookup_lock);
            auto search = label_lookup_.find(label);
            if (search != label_lookup_.end()) {
                tableint existingInternalId = search->second;
                if (allow_replace_deleted_) {
                    if (isMarkedDeleted(existingInternalId)) {
                        return Status(
                            "Can't use addPoint to update deleted elements if "
                            "replacement of deleted elements is enabled.");
                    }
                }
                lock_table.unlock();

                if (isMarkedDeleted(existingInternalId)) {
                    Status delete_status =
                        unmarkDeletedInternal(existingInternalId);
                    if (!delete_status.ok()) {
                        return delete_status;
                    }
                }
                Status update_status =
                    updatePoint(data_point, existingInternalId, 1.0);
                if (!update_status.ok()) {
                    return update_status;
                }

                return existingInternalId;
            }

            if (cur_element_count >= max_elements_) {
                return Status(
                    "The number of elements exceeds the specified limit");
            }

            cur_c = cur_element_count;
            cur_element_count++;
            label_lookup_[label] = cur_c;
        }

        std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
        int curlevel = getRandomLevel(mult_);
        if (level > 0)
            curlevel = level;

        element_levels_[cur_c] = curlevel;

        std::unique_lock <std::mutex> templock(global);
        int maxlevelcopy = maxlevel_;
        if (curlevel <= maxlevelcopy)
            templock.unlock();
        tableint currObj = enterpoint_node_;
        tableint enterpoint_copy = enterpoint_node_;

        memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

        // Initialisation of the data and label
        setExternalLabel(cur_c, label);
        memcpy(getDataByInternalId(cur_c), data_point, data_size_);
        if (quant_codes_) encodeQuantized(cur_c);

        if (curlevel) {
            linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
            if (linkLists_[cur_c] == nullptr) {
                return Status("Not enough memory: addPoint failed to allocate linklist");
            }
            memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
        }

        if ((signed)currObj != -1) {
            if (curlevel < maxlevelcopy) {
                dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                for (int level = maxlevelcopy; level > curlevel; level--) {
                    bool changed = true;
                    while (changed) {
                        changed = false;
                        unsigned int *data;
                        std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                        data = get_linklist(currObj, level);
                        int size = getListCount(data);

                        tableint *datal = (tableint *) (data + 1);
                        for (int i = 0; i < size; i++) {
                            tableint cand = datal[i];
                            if (cand < 0 || cand > max_elements_)
                                return Status("cand error");
                            dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }

            bool epDeleted = isMarkedDeleted(enterpoint_copy);
            for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                if (level > maxlevelcopy || level < 0)  // possible?
                    return Status("Level error");

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                        currObj, data_point, level);
                if (epDeleted) {
                    top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();
                }

                auto statusOrCurrObj =
                    mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
                if (!statusOrCurrObj.ok()) {
                    return statusOrCurrObj.status();
                }
                currObj = statusOrCurrObj.value();
            }
        } else {
            // Do nothing for the first element
            enterpoint_node_ = 0;
            maxlevel_ = curlevel;
        }

        // Releasing lock for the maximum level
        if (curlevel > maxlevelcopy) {
            enterpoint_node_ = cur_c;
            maxlevel_ = curlevel;
        }
        return cur_c;
    }

    using DistanceLabelPriorityQueue = typename AlgorithmInterface<dist_t>::DistanceLabelPriorityQueue;

    virtual StatusOr<DistanceLabelPriorityQueue>
    searchKnnNoExceptions(
            const void *query_data,
            size_t k,
            BaseFilterFunctor* isIdAllowed = nullptr) const override {
        std::priority_queue<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        tableint currObj = enterpoint_node_;
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

        for (int level = maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data;

                data = (unsigned int *) get_linklist(currObj, level);
                int size = getListCount(data);
                metric_hops++;
                metric_distance_computations+=size;

                tableint *datal = (tableint *) (data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand < 0 || cand > max_elements_)
                        return Status("cand error");
                    dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        bool bare_bone_search = !num_deleted_ && !isIdAllowed;
        if (bare_bone_search && quant_codes_) {
            // Traverse on compact codes, then re-rank the candidates exactly.
            std::vector<std::pair<float, tableint>> approx = searchBaseLayerSTQuant(currObj, query_data, std::max(ef_, k));
            // Optionally re-rank only the best k * factor candidates (by approximate distance).
            if (quant_rerank_factor_ > 0 && approx.size() > k * quant_rerank_factor_)
                approx.resize(k * quant_rerank_factor_);
            std::vector<std::pair<dist_t, tableint>> exact(approx.size());
            for (size_t i = 0; i < approx.size(); i++) {
#if defined(USE_SSE) && HNSWLIB_USE_PREFETCH
                if (i + HNSWLIB_PREFETCH_LOOKAHEAD < approx.size()) {
                    const char *v = getDataByInternalId(approx[i + HNSWLIB_PREFETCH_LOOKAHEAD].second);
                    for (size_t l = 0; l < data_size_ && l < (size_t)HNSWLIB_PREFETCH_MAX_LINES * 64; l += 64)
                        _mm_prefetch(v + l, _MM_HINT_T0);
                }
#endif
                exact[i] = std::make_pair(
                    fstdistfunc_(query_data, getDataByInternalId(approx[i].second), dist_func_param_), approx[i].second);
            }
            size_t keep = std::min(k, exact.size());
            std::partial_sort(exact.begin(), exact.begin() + keep, exact.end());
            for (size_t i = 0; i < keep; i++)
                result.push(std::pair<dist_t, labeltype>(exact[i].first, getExternalLabel(exact[i].second)));
            return result;
        }
        if (bare_bone_search) {
            top_candidates = searchBaseLayerST<true>(
                    currObj, query_data, std::max(ef_, k), isIdAllowed);
        } else {
            top_candidates = searchBaseLayerST<false>(
                    currObj, query_data, std::max(ef_, k), isIdAllowed);
        }

        while (top_candidates.size() > k) {
            top_candidates.pop();
        }
        while (top_candidates.size() > 0) {
            std::pair<dist_t, tableint> rez = top_candidates.top();
            result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
            top_candidates.pop();
        }
        return result;
    }

    using DistanceLabelVector = typename AlgorithmInterface<dist_t>::DistanceLabelVector;

    DistanceLabelVector searchStopConditionClosest(
            const void *query_data,
            BaseSearchStopCondition<dist_t>& stop_condition,
            BaseFilterFunctor* isIdAllowed = nullptr) const {
        auto result = searchStopConditionClosestNoExceptions(
            query_data, stop_condition, isIdAllowed);
        if (!result.ok()) {
            HNSWLIB_THROW_RUNTIME_ERROR(result.status().message());
        }
        return std::move(result).value();
    }

    StatusOr<DistanceLabelVector>
    searchStopConditionClosestNoExceptions(
            const void *query_data,
            BaseSearchStopCondition<dist_t>& stop_condition,
            BaseFilterFunctor* isIdAllowed = nullptr) const {
        std::vector<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        tableint currObj = enterpoint_node_;
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

        for (int level = maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data;

                data = (unsigned int *) get_linklist(currObj, level);
                int size = getListCount(data);
                metric_hops++;
                metric_distance_computations+=size;

                tableint *datal = (tableint *) (data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand < 0 || cand > max_elements_)
                        return Status("cand error");
                    dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        top_candidates = searchBaseLayerST<false>(currObj, query_data, 0, isIdAllowed, &stop_condition);

        size_t sz = top_candidates.size();
        result.resize(sz);
        while (!top_candidates.empty()) {
            result[--sz] = top_candidates.top();
            top_candidates.pop();
        }

        stop_condition.filter_results(result);

        return result;
    }


    void checkIntegrity() {
        int connections_checked = 0;
        std::vector <int > inbound_connections_num(cur_element_count, 0);
        for (int i = 0; i < cur_element_count; i++) {
            for (int l = 0; l <= element_levels_[i]; l++) {
                linklistsizeint *ll_cur = get_linklist_at_level(i, l);
                int size = getListCount(ll_cur);
                tableint *data = (tableint *) (ll_cur + 1);
                std::unordered_set<tableint> s;
                for (int j = 0; j < size; j++) {
                    assert(data[j] < cur_element_count);
                    assert(data[j] != i);
                    inbound_connections_num[data[j]]++;
                    s.insert(data[j]);
                    connections_checked++;
                }
                assert(s.size() == size);
            }
        }
        if (cur_element_count > 1) {
            int min1 = inbound_connections_num[0], max1 = inbound_connections_num[0];
            for (int i=0; i < cur_element_count; i++) {
                assert(inbound_connections_num[i] > 0);
                min1 = std::min(inbound_connections_num[i], min1);
                max1 = std::max(inbound_connections_num[i], max1);
            }
            std::cout << "Min inbound: " << min1 << ", Max inbound:" << max1 << "\n";
        }
        std::cout << "integrity ok, checked " << connections_checked << " connections\n";
    }

private:

    /*
    * Uses the last 16 bits of the memory for the linked list size to store the mark,
    * whereas maxM0_ has to be limited to the lower 16 bits, however, still large enough in almost all cases.
    */
    Status markDeletedInternal(tableint internalId) {
        assert(internalId < cur_element_count);
        if (!isMarkedDeleted(internalId)) {
            unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId))+2;
            *ll_cur |= DELETE_MARK;
            num_deleted_ += 1;
            if (allow_replace_deleted_) {
                std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
                deleted_elements.insert(internalId);
            }
        } else {
            return Status("The requested to delete element is already deleted");
        }
        return OkStatus();
    }

    /*
    * Remove the deleted mark of the node.
    */
    Status unmarkDeletedInternal(tableint internalId) {
        assert(internalId < cur_element_count);
        if (isMarkedDeleted(internalId)) {
            unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
            *ll_cur &= ~DELETE_MARK;
            num_deleted_ -= 1;
            if (allow_replace_deleted_) {
                std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
                deleted_elements.erase(internalId);
            }
        } else {
            return Status("The requested to undelete element is not deleted");
        }
        return OkStatus();
    }

};

}  // namespace hnswlib
