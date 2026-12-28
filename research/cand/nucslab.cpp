// Candidate 3 on the planted slab: the slab 0 <= x < L/2 grows at speed vs on both
// sides from t = 0; nuclei arrive after t_i at rate I L^2 and grow from r0 at speed vn; one on a covered place is dropped.
// fa[j], fb[j]: share of the G x G points that nuclei have covered and the slab alone has not, at times ta and tb.
// The grid is shifted at random for every parent: its columns are parallel to the slab, so a fixed grid would count the
// uncovered strip in whole columns, with the same error for all parents. Draws depend on (seed, j) only.
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

extern "C" void nucslab(int L, int G, double I, double vn, double vs, double r0, double ti, double ta, double tb, long n,
                        uint64_t seed, int threads, int* team, double* fa, double* fb) {
    const double cell = (double)L / G, rate = I * L * L;
    auto wrap = [=](double d) { d = std::fabs(d); return d > 0.5 * L ? L - d : d; };
    auto slab = [=](double x) { return std::max(0.0, wrap(x - 0.25 * L) - 0.25 * L) / vs; };      // covering time by the slab
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
    *team = omp_get_num_threads();
#pragma omp for schedule(dynamic, 16)
    for (long j = 0; j < n; j++) {
        std::seed_seq q{(uint32_t)seed, (uint32_t)(seed >> 32), (uint32_t)j, (uint32_t)(j >> 32)};
        std::mt19937_64 g(q);
        auto u = [&]() { return std::generate_canonical<double, 53>(g); };
        const double gx = u(), gy = u();
        std::vector<double> X, Y, B;
        double t = ti;
        while (true) {
            t += -std::log1p(-u()) / rate;
            if (t > tb) break;
            double x = L * u(), y = L * u();
            bool covered = slab(x) <= t;
            for (size_t m = 0; m < B.size() && !covered; m++)
                covered = std::hypot(wrap(x - X[m]), wrap(y - Y[m])) <= r0 + vn * (t - B[m]);
            if (!covered) { X.push_back(x); Y.push_back(y); B.push_back(t); }
        }
        long ca = 0, cb = 0;
        if (!B.empty())
            for (int ix = 0; ix < G; ix++) {
                const double x = (ix + gx) * cell, s = slab(x);
                if (s <= ta) continue;                         // the slab has it at both times
                for (int iy = 0; iy < G; iy++) {
                    double c = INFINITY;
                    for (size_t m = 0; m < B.size(); m++)
                        c = std::min(c, B[m] + std::max(0.0, std::hypot(wrap(x - X[m]), wrap((iy + gy) * cell - Y[m])) - r0) / vn);
                    ca += c <= ta;
                    cb += c <= tb && s > tb;
                }
            }
        fa[j] = (double)ca / (G * G);
        fb[j] = (double)cb / (G * G);
    }
    }
}
