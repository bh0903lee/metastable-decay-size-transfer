// Inputs of the verdict layer. For every block field (B x B counts of down spins,
// periodic) the component of 4-neighbour connected blocks with a count >= 1 that touches the region reg and holds the most
// down spins: out = (down spins, blocks, blocks with 4 down spins); ties go to more blocks, then more full blocks.
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

extern "C" void component(int B, long n, const uint8_t* f, const uint8_t* reg, int threads, int32_t* out) {
#pragma omp parallel num_threads(threads)
    {
        std::vector<uint8_t> seen(B * B);
        std::vector<int> st;
#pragma omp for schedule(static)
        for (long j = 0; j < n; j++) {
            const uint8_t* p = f + j * B * B;
            std::fill(seen.begin(), seen.end(), 0);
            std::tuple<int, int, int> best(0, 0, 0);
            for (int s = 0; s < B * B; s++) {
                if (!reg[s] || !p[s] || seen[s]) continue;
                int a = 0, m = 0, full = 0;
                st.assign(1, s);
                seen[s] = 1;
                while (!st.empty()) {
                    const int c = st.back(), y = c / B, x = c % B;
                    st.pop_back();
                    a += p[c]; m++; full += p[c] == 4;
                    for (int k : {y * B + (x + 1) % B, y * B + (x + B - 1) % B, (y + 1) % B * B + x, (y + B - 1) % B * B + x})
                        if (p[k] && !seen[k]) { seen[k] = 1; st.push_back(k); }
                }
                best = std::max(best, std::make_tuple(a, m, full));
            }
            std::tie(out[3 * j], out[3 * j + 1], out[3 * j + 2]) = best;
        }
    }
}
