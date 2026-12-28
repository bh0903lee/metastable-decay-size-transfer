// Candidate 3 (NG model): Poisson nucleation and circular growth on a periodic L x L box.
// For each parent the covering time of every point of a regular G x G grid is the minimum over accepted nuclei n of
// t_n + max(0, (d - r0) / v); out[j] is the smallest time at which at least half of the points are covered.
// Nuclei arrive at rate I L^2 at uniform places; one that falls on an already covered place is dropped.
// Draws depend on (seed, j) only, in the order (waiting time, x, y) per nucleus, so runs with other I, v, r0 at the same
// L share them (common random numbers) and out(a I, a v, r0) = out(I, v, r0) / a up to rounding.
// Build: g++ -O3 -march=native -fopenmp -shared -fPIC nucgrow.cpp -o libnucgrow.so
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

extern "C" void nucgrow(int L, int G, double I, double v, double r0, long n, uint64_t seed, double* out, long* used,
                        int threads, int* team) {
    const int N = G * G, half = (N + 1) / 2;
    const double cell = (double)L / G, rate = I * L * L;
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
        *team = omp_get_num_threads();
        std::vector<float> T(N), tmp(N), dx2(G), dy2(G);
        std::vector<double> X, Y, B;
#pragma omp for schedule(dynamic, 16)
        for (long j = 0; j < n; j++) {
            std::seed_seq q{(uint32_t)seed, (uint32_t)(seed >> 32), (uint32_t)j, (uint32_t)(j >> 32)};
            std::mt19937_64 g(q);
            auto u = [&]() { return std::generate_canonical<double, 53>(g); };
            auto wrap = [&](double d) { d = std::fabs(d); return d > 0.5 * L ? L - d : d; };
            std::fill(T.begin(), T.end(), INFINITY);
            X.clear(); Y.clear(); B.clear();
            double t = 0, done = INFINITY;
            while (true) {
                t += -std::log1p(-u()) / rate;
                if (t >= done) break;
                double x = L * u(), y = L * u();
                bool covered = false;
                for (size_t m = 0; m < B.size() && !covered; m++) {
                    double a = wrap(x - X[m]), b = wrap(y - Y[m]), r = r0 + v * (t - B[m]);
                    covered = a * a + b * b <= r * r;
                }
                if (covered) continue;
                X.push_back(x); Y.push_back(y); B.push_back(t);
                for (int i = 0; i < G; i++) {
                    float a = (float)wrap((i + 0.5) * cell - x), b = (float)wrap((i + 0.5) * cell - y);
                    dx2[i] = a * a; dy2[i] = b * b;
                }
                const float ft = (float)t, fr = (float)r0, iv = (float)(1 / v);
                for (int iy = 0; iy < G; iy++) {
                    float* p = &T[(size_t)iy * G]; const float b = dy2[iy];
#pragma omp simd
                    for (int ix = 0; ix < G; ix++) {
                        float d = std::sqrt(dx2[ix] + b) - fr;
                        d = ft + (d > 0 ? d : 0.f) * iv;
                        p[ix] = d < p[ix] ? d : p[ix];
                    }
                }
                tmp = T;
                std::nth_element(tmp.begin(), tmp.begin() + half - 1, tmp.end());
                done = tmp[half - 1];
            }
            out[j] = done;
            if (used) used[j] = (long)B.size();
        }
    }
}
