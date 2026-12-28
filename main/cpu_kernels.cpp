// CPU kernels of the main runner.
// Output is raw little-endian binary on stdout; the Python caller knows the layout and checks its size.
// Parent j uses mt19937_64 seeded by seed_seq(key_lo, key_hi, j_lo, j_hi, phase); phase 0 run, 1 preparation.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

static void put(const void* p, size_t n) { if (fwrite(p, 1, n, stdout) != n) throw runtime_error("write"); }
template <class T> static void putv(const vector<T>& v) { put(v.data(), v.size() * sizeof(T)); }

struct Rng {
    mt19937_64 g;
    Rng(uint64_t key, uint64_t j, uint32_t phase) {
        seed_seq q{(uint32_t)key, (uint32_t)(key >> 32), (uint32_t)j, (uint32_t)(j >> 32), phase};
        g.seed(q);
    }
    double u() { return generate_canonical<double, 53>(g); }
    int below(int n) { return uniform_int_distribution<int>(0, n - 1)(g); }
};

struct Lat {
    int L, N;
    vector<int> s;
    vector<array<int, 4>> nb;  // left, right, up, down
    Lat(int l) : L(l), N(l * l), s(l * l, 1), nb(l * l) {
        for (int i = 0; i < N; i++) {
            int x = i % L, y = i / L;
            nb[i] = {{y * L + (x + L - 1) % L, y * L + (x + 1) % L, (y + L - 1) % L * L + x, (y + 1) % L * L + x}};
        }
    }
    int nbs(int i) const { auto& a = nb[i]; return s[a[0]] + s[a[1]] + s[a[2]] + s[a[3]]; }
    long mag() const { long m = 0; for (int v : s) m += v; return m; }
    double energy(const vector<double>& h) const {
        double e = 0;
        for (int i = 0; i < N; i++) e -= s[i] * (s[nb[i][1]] + s[nb[i][3]]) + h[i] * s[i];
        return e;
    }
};

// ---------------------------------------------------------------- checkerboard heat bath
struct HB {
    Lat a; array<double, 5> pr;
    HB(int L, double T, double h) : a(L) { set_field(T, h); }
    void set_field(double T, double h) { for (int k = 0; k <= 4; k++) pr[k] = 1 / (1 + exp(-2 * (2 * k - 4 + h) / T)); }
    void sweep(Rng& r) {
        int L = a.L;
        for (int c = 0; c < 2; c++) for (int y = 0; y < L; y++) for (int x = (c + y) % 2; x < L; x += 2) {
            int i = y * L + x;
            int k = (4 + a.nbs(i)) / 2;
            a.s[i] = r.u() < pr[k] ? 1 : -1;
        }
    }
    struct Comp { int size; bool wrap; bool region; };
    // label every negative component once: size, winding, and whether it overlaps the central disk region.
    // The disk arm needs several views of the same configuration (largest touching the region, largest background,
    // the component carrying the planted disk's lineage), so they come from one pass.
    void components(int R, vector<int>& lab, vector<Comp>& cs) const {
        int L = a.L, N = a.N;
        lab.assign(N, -1);
        cs.clear();
        vector<int> xx(N), yy(N), q(N);
        const int dx[] = {-1, 1, 0, 0}, dy[] = {0, 0, -1, 1};
        for (int i = 0; i < N; i++) if (a.s[i] < 0 && lab[i] < 0) {
            int id = (int)cs.size(), head = 0, n = 1;
            q[0] = i; lab[i] = id; xx[i] = 0; yy[i] = 0;
            bool w = false, ov = false;
            while (head < n) {
                int u = q[head++];
                if (R >= 0) { int x = u % L - L / 2, y = u / L - L / 2; ov |= x * x + y * y <= R * R; }
                for (int d = 0; d < 4; d++) {
                    int v = a.nb[u][d]; if (a.s[v] > 0) continue;
                    int x = xx[u] + dx[d], y = yy[u] + dy[d];
                    if (lab[v] < 0) { lab[v] = id; xx[v] = x; yy[v] = y; q[n++] = v; }
                    else if (xx[v] != x || yy[v] != y) w = true;
                }
            }
            cs.push_back({n, w, ov});
        }
    }
    // largest negative component: R < 0 all components; R >= 0 those overlapping the central disk region (outside =
    // false) or those not overlapping it (outside = true); winding by lifting to Z^2
    pair<int, bool> largest(int R = -1, bool outside = false) const {
        int L = a.L, N = a.N;
        vector<int> seen(N, 0), xx(N), yy(N), q(N);
        int best = 0; bool wr = false;
        const int dx[] = {-1, 1, 0, 0}, dy[] = {0, 0, -1, 1};
        for (int i = 0; i < N; i++) if (a.s[i] < 0 && !seen[i]) {
            int head = 0, n = 1; q[0] = i; seen[i] = 1; xx[i] = 0; yy[i] = 0; bool w = false, ov = false;
            while (head < n) {
                int u = q[head++];
                if (R >= 0) { int x = u % L - L / 2, y = u / L - L / 2; ov |= x * x + y * y <= R * R; }
                for (int d = 0; d < 4; d++) {
                    int v = a.nb[u][d]; if (a.s[v] > 0) continue;
                    int x = xx[u] + dx[d], y = yy[u] + dy[d];
                    if (!seen[v]) { seen[v] = 1; xx[v] = x; yy[v] = y; q[n++] = v; }
                    else if (xx[v] != x || yy[v] != y) w = true;
                }
            }
            if (R >= 0 && ov == outside) continue;
            if (n > best) { best = n; wr = w; } else if (n == best) wr |= w;
        }
        return {best, wr};
    }
};

static void prep_eq(HB& m, Rng& r, double T, double h, int n_eq) {
    if (n_eq <= 0) return;
    m.set_field(T, fabs(h));
    for (int t = 0; t < n_eq; t++) m.sweep(r);
    m.set_field(T, h);
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw runtime_error("mode");
        string mode = argv[1];
        auto I = [&](int k) { return stol(argv[k]); };
        auto D = [&](int k) { return stod(argv[k]); };
        auto U = [&](int k) { return (uint64_t)stoull(argv[k]); };
        bool trace = mode == "ab_disk_trace";   // test mode: ab_disk plus every configuration after each sweep
        if (trace) mode = "ab_disk";
        if (mode == "ab_nat" || mode == "ab_slab" || mode == "ab_disk") {
            // mode L T h n_eq r W key j0 j1 control confirm block_times series_stride ring_width grow_mult
            // grow_mult (disk only): growth threshold = grow_mult * 2*round(pi r^2) (1 = definition 1, 2 = definition 2);
            // other modes pass 0.
            // every mode first writes the magnetisation at the end of the preparation (int32), then the mode payload,
            // then (when block_times is not "-") the public observation: the 2x2 block field at each of those sweeps,
            // uint8 count of down spins per block, in (block_y, block_x) order, 255 for a parent already decided.
            // series_stride > 0 (disk only): no early exit; the disk payload is followed by W/series_stride
            // records of 7 int32 (touch, touch wrap, occupancy, outer ring occupancy, lineage, background, M).
            if (argc != 17)
                throw runtime_error("ab: L T h n_eq r W key j0 j1 control confirm block_times series_stride ring_width grow_mult");
            int L = I(2), n_eq = I(5), R = I(6), W = I(7); double T = D(3), h = D(4); uint64_t key = U(8);
            long j0 = I(9), j1 = I(10); int control = I(11), confirm = I(12);
            int SS = I(14), RW = I(15), GM = I(16);
            vector<int> bt;
            {
                string v = argv[13];
                if (v != "-") {
                    size_t i = 0;
                    while (i <= v.size()) {
                        size_t j = v.find(',', i);
                        bt.push_back(stoi(v.substr(i, j == string::npos ? string::npos : j - i)));
                        if (j == string::npos) break;
                        i = j + 1;
                    }
                }
                for (size_t k = 0; k < bt.size(); k++)
                    if (bt[k] < 1 || bt[k] > W || (k && bt[k] <= bt[k - 1])) throw runtime_error("block_times");
            }
            const int L2 = L / 2;
            const size_t BLK = (size_t)L2 * L2;
            if (control < 0 || control > 1 || confirm < 0 || (mode != "ab_disk" && (control || confirm)) ||
                (mode == "ab_disk" && confirm < 1))
                throw runtime_error("control / confirm");
            if (L % 2 || L < 4 || W < 1 || !(h < 0) || j1 <= j0) throw runtime_error("contract");
            if ((mode == "ab_disk" && GM != 1 && GM != 2) || (mode != "ab_disk" && GM != 0)) throw runtime_error("grow_mult");
            if (mode == "ab_disk" && (2 * R + 2 > L || GM * 2 * (int)lround(M_PI * R * R) >= L * L)) throw runtime_error("disk contract");
            if (SS < 0 || SS > W || (mode != "ab_disk" && SS) || (mode == "ab_disk" && (RW < 1 || R + RW >= L / 2)) ||
                (mode != "ab_disk" && RW))
                throw runtime_error("series_stride / ring_width");
            const int NSER = SS ? W / SS : 0;
            vector<uint8_t> blocks(bt.size() * BLK);
            for (long j = j0; j < j1; j++) {
                Rng r(key, j, 0), rp(key, j, 1); HB m(L, T, h);
                prep_eq(m, rp, T, h, n_eq);
                int32_t prep_m = (int32_t)m.a.mag();
                put(&prep_m, 4);
                fill(blocks.begin(), blocks.end(), (uint8_t)255);
                auto record_blocks = [&](int slot) {
                    for (int by = 0; by < L2; by++) for (int bx = 0; bx < L2; bx++) {
                        int c = 0;
                        for (int iy = 0; iy < 2; iy++) for (int ix = 0; ix < 2; ix++)
                            if (m.a.s[(2 * by + iy) * L + 2 * bx + ix] < 0) c++;
                        blocks[(size_t)slot * BLK + (size_t)by * L2 + bx] = (uint8_t)c;
                    }
                };
                auto slot_of = [&](int t) {
                    for (size_t k = 0; k < bt.size(); k++) if (bt[k] == t) return (int)k;
                    return -1;
                };
                if (mode == "ab_disk" && !control)
                    for (int y = 0; y < L; y++) for (int x = 0; x < L; x++)
                        if ((x - L / 2) * (x - L / 2) + (y - L / 2) * (y - L / 2) <= R * R) m.a.s[y * L + x] = -1;
                if (mode == "ab_slab")
                    for (int y = 0; y < L; y++) for (int x = 0; x < L / 2; x++) m.a.s[y * L + x] = -1;
                if (mode == "ab_slab") {
                    vector<int32_t> M(W + 1); M[0] = (int32_t)m.a.mag();
                    for (int t = 1; t <= W; t++) {
                        m.sweep(r); M[t] = (int32_t)m.a.mag();
                        int k = slot_of(t); if (k >= 0) record_blocks(k);
                    }
                    putv(M);
                } else if (mode == "ab_disk") {
                    // control = 1: same preparation and region, no disk planted; only growth decides (a false growth
                    // and its time; a lower bound of false decisions: it misses merges with the disk and reversals).
                    // 20 int32: side (-1 shrink, +1 grow, 0 undecided), exit sweep (-1 undecided), wrap on growth;
                    // the state at the exit (undecided: at the window end) as M, largest component not touching the
                    // region (background), largest component touching it; over the `confirm` (>= 1) sweeps after the
                    // exit the min, max and final size of that component (undecided: 0x7fffffff); then the same for
                    // the two other growth definitions, each as (exit, confirm min, max, end):
                    // region occupancy (down spins inside the planted region) and the lineage component (followed
                    // from the planted disk by largest overlap each sweep); last the sweep at which the lineage died
                    // (-1 alive, 0x7fffffff not defined); last the first sweep at which definition 2 and definition 3
                    // reach the growth threshold on their own (-1 not reached while the parent was observed: the run
                    // ends at definition 1's exit plus its confirm sweeps, so a later arrival cannot be seen).
                    // The control arm plants nothing: all its lineage fields, the death sweep and the lineage arrival
                    // included, are 0x7fffffff.
                    const int32_t SENT = 0x7fffffff;
                    int big = GM * 2 * (int)lround(M_PI * R * R);
                    int32_t out[20] = {0, -1, -1, 0, 0, 0, SENT, SENT, SENT,
                                       0, SENT, SENT, SENT, SENT, SENT, SENT, SENT, -1, -1, -1};
                    vector<int> region;
                    for (int y = 0; y < L; y++) for (int x = 0; x < L; x++)
                        if ((x - L / 2) * (x - L / 2) + (y - L / 2) * (y - L / 2) <= R * R) region.push_back(y * L + x);
                    vector<char> tracked(m.a.N, 0);
                    int tracked_n = 0;
                    if (!control) { for (int i : region) tracked[i] = 1; tracked_n = (int)region.size(); }
                    vector<int> lab, ovl; vector<HB::Comp> cs;
                    int sz = 0, bg = 0, occ = 0, lin = control ? SENT : 0; bool w = false;
                    auto measure = [&]() {
                        m.components(R, lab, cs);
                        sz = 0; bg = 0; w = false;
                        for (auto& c : cs) {
                            if (c.region) {
                                if (c.size > sz) { sz = c.size; w = c.wrap; } else if (c.size == sz) w = w || c.wrap;
                            } else if (c.size > bg) bg = c.size;
                        }
                        occ = 0;
                        for (int i : region) if (m.a.s[i] < 0) occ++;
                        if (control) { lin = SENT; return; }
                        if (tracked_n == 0) { lin = 0; return; }
                        ovl.assign(cs.size(), 0);
                        for (int i = 0; i < m.a.N; i++) if (tracked[i] && lab[i] >= 0) ovl[lab[i]]++;
                        int best = -1, bo = 0;
                        for (size_t k = 0; k < cs.size(); k++) {
                            if (ovl[k] == 0) continue;
                            if (ovl[k] > bo || (ovl[k] == bo && cs[k].size > cs[best].size)) { bo = ovl[k]; best = (int)k; }
                        }
                        if (best < 0) { fill(tracked.begin(), tracked.end(), 0); tracked_n = 0; lin = 0; return; }
                        for (int i = 0; i < m.a.N; i++) tracked[i] = (char)(lab[i] == best);
                        tracked_n = cs[best].size; lin = cs[best].size;
                    };
                    vector<int> ring;              // outer ring r < d <= r + RW: occupancy open upwards (definition 4)
                    if (SS)
                        for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) {
                            int d2 = (x - L / 2) * (x - L / 2) + (y - L / 2) * (y - L / 2);
                            if (d2 > R * R && d2 <= (R + RW) * (R + RW)) ring.push_back(y * L + x);
                        }
                    vector<int32_t> ser((size_t)NSER * 7, SENT);
                    bool decided = false;
                    int conf_left = 0, lo = SENT, hi = -1, last = 0, olo = SENT, ohi = -1, olast = 0;
                    int llo = SENT, lhi = -1, llast = 0;
                    vector<int8_t> tr;
                    auto snap = [&]() { if (trace) for (int v : m.a.s) tr.push_back((int8_t)v); };
                    snap();                                  // configuration 0: after planting, before sweep 1
                    // The decision run (SS = 0) sweeps until definition 1 decides, then `confirm` more
                    // sweeps, then stops. The series run (SS > 0) keeps going to the window end (and past it only to
                    // finish the confirm sweeps); the decision fields are the same, the three first-arrival fields
                    // (lineage death, definitions 2 and 3 reaching the threshold) then cover the whole run.
                    for (int t = 1;; t++) {
                        if (decided && conf_left == 0 && (!SS || t > W)) break;
                        if (!decided && t > W) break;
                        m.sweep(r); snap();
                        bool alive = tracked_n > 0;
                        measure();
                        if (alive && tracked_n == 0 && out[17] < 0) out[17] = t;
                        if (occ >= big && out[18] < 0) out[18] = t;
                        if (!control && lin >= big && out[19] < 0) out[19] = t;
                        if (conf_left > 0) {
                            last = sz; lo = min(lo, sz); hi = max(hi, sz);
                            olast = occ; olo = min(olo, occ); ohi = max(ohi, occ);
                            if (!control) { llast = lin; llo = min(llo, lin); lhi = max(lhi, lin); }
                            if (--conf_left == 0) {
                                out[6] = lo; out[7] = hi; out[8] = last;
                                out[10] = olo; out[11] = ohi; out[12] = olast;
                                if (!control) { out[14] = llo; out[15] = lhi; out[16] = llast; }
                            }
                        } else if (!decided && ((sz <= 3 && !control) || sz >= big)) {
                            out[0] = sz <= 3 ? -1 : 1; out[1] = t; out[2] = w; out[3] = (int32_t)m.a.mag();
                            out[4] = bg; out[5] = sz; out[9] = occ; out[13] = lin;
                            decided = true; conf_left = confirm;
                        } else if (!decided) {
                            int k = slot_of(t); if (k >= 0) record_blocks(k);
                        }
                        if (SS && t <= W && t % SS == 0) {
                            int ro = 0; for (int i : ring) if (m.a.s[i] < 0) ro++;
                            int32_t* q = &ser[(size_t)(t / SS - 1) * 7];
                            q[0] = sz; q[1] = w; q[2] = occ; q[3] = ro; q[4] = control ? SENT : lin; q[5] = bg;
                            q[6] = (int32_t)m.a.mag();
                        }
                    }
                    if (!decided) {
                        out[3] = (int32_t)m.a.mag(); out[4] = bg; out[5] = sz; out[9] = occ; out[13] = lin;
                    }
                    if (control) { out[17] = SENT; out[19] = SENT; }   // nothing planted: no lineage is defined
                    put(out, sizeof out);
                    if (SS) putv(ser);
                    if (trace) { int32_t ns = (int32_t)(tr.size() / m.a.N); put(&ns, 4); putv(tr); }
                } else {
                    int32_t tau = -1;
                    for (int t = 1; t <= W; t++) {
                        m.sweep(r);
                        if (m.a.mag() <= 0) { tau = t; break; }
                        int k = slot_of(t); if (k >= 0) record_blocks(k);
                    }
                    put(&tau, 4);
                }
                if (!bt.empty()) put(blocks.data(), blocks.size());
            }
        } else if (mode == "cluster_test") {
            // cluster_test L R count : reads count configurations of L*L int8 (+1/-1) from stdin, writes (size touching the
            // region, its wrap, largest not touching the region (-1 when R < 0), largest overall)
            if (argc != 5) throw runtime_error("cluster_test: L R count");
            int L = I(2), R = I(3); long cnt = I(4);
            HB m(L, 1.0, -0.1);
            vector<int8_t> buf(L * L);
            for (long c = 0; c < cnt; c++) {
                if (fread(buf.data(), 1, buf.size(), stdin) != buf.size()) throw runtime_error("read");
                for (int i = 0; i < L * L; i++) m.a.s[i] = buf[i];
                auto [sz, w] = m.largest(R);
                int32_t out[4] = {sz, w ? 1 : 0, R >= 0 ? m.largest(R, true).first : -1, m.largest(-1).first};
                put(out, sizeof out);
            }
        } else throw runtime_error("unknown mode");
    } catch (exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
    return 0;
}
