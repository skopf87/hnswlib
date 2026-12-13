// Regression test for prefetches that read the neighbor id one past the end of a
// full neighbor list (searchBaseLayer, searchBaseLayerST, repairConnectionsForUpdate).
// The lists of upper levels are separate heap blocks, so with AddressSanitizer the
// out-of-bounds read is reported as a heap-buffer-overflow. A small M fills the
// lists quickly; point updates exercise repairConnectionsForUpdate.

#include "../../hnswlib/hnswlib.h"

#include <assert.h>

#include <random>
#include <vector>
#include <iostream>

int main() {
    const int dim = 8, n = 4000, M = 2;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<float> data((size_t) n * dim);
    for (float &x : data) x = uni(rng);

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, n, M, 50);
    for (int i = 0; i < n; i++) index.addPoint(data.data() + (size_t) i * dim, i);

    // Updates of existing labels go through repairConnectionsForUpdate.
    for (int i = 0; i < n; i += 7) {
        for (int j = 0; j < dim; j++) data[(size_t) i * dim + j] = uni(rng);
        index.addPoint(data.data() + (size_t) i * dim, i);
    }

    index.setEf(50);
    size_t found = 0;
    for (int i = 0; i < n; i += 13) found += index.searchKnn(data.data() + (size_t) i * dim, 5).size();
    assert(found > 0);
    std::cout << "prefetch bounds test passed" << std::endl;
    return 0;
}
