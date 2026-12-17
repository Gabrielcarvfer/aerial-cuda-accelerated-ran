/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Consistency tests of the system-level channel for TR 38.901 Sec. 7.6.3.2 Procedure A
// (enable_procedure_a), per-link site positions for wraparound (setLinkSiteLocations) and
// the regeneration of links whose LOS override changes (setLosOverride).
//
// Where possible the expected values come from the geometry the test itself sets up, not
// from a second implementation of the model equations: in LOS the first cluster is aligned
// with the LOS direction (Step 7) and its delay is the LOS distance, so Procedure A has to
// move it exactly as the geometric LOS direction moves, and the Doppler phase of the LOS ray
// has to advance by 2 pi / lambda times the reduction of the 3D distance.
//
// The spatially correlated random numbers (CRN) of the large-scale parameters are checked
// against eq. 7.4-5 directly: their autocorrelation must be exp(-d / dcor) in every
// direction, with a standard-normal marginal and independent fields on different floors.
//
// Usage: sls_chan_consistency_test [--seed N]. Exit code = number of failed checks.

#include "gpu3gppchanApi.hpp"
#include "sls_chan_src/sls_chan_crn_field.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kC = 3.0e8;          // speed of light used by the model [m/s]
constexpr double kFc = 3.5e9;         // carrier frequency [Hz]
constexpr double kIsd = 500.0;        // UMa inter-site distance [m]
constexpr double kHBs = 25.0;         // BS height [m]
constexpr double kHUt = 1.5;          // UT height [m]
constexpr double kSpeed = 30.0 / 3.6; // UT speed [m/s]
constexpr uint32_t kNSite = 7;
constexpr uint32_t kNUt = 210;
constexpr uint32_t kNLink = kNSite * kNUt;

int g_failures = 0;
uint32_t g_seed = 1;

void check(bool ok, const char* name, const std::string& detail)
{
    std::printf("[%s] %s: %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    if (!ok) {
        ++g_failures;
    }
}

std::string fmt(const char* f, double a, double b = 0.0, double c = 0.0, double d = 0.0)
{
    char buf[256];
    std::snprintf(buf, sizeof(buf), f, a, b, c, d);
    return buf;
}

double wrapDeg(double d)
{
    d = std::fmod(d + 180.0, 360.0);
    return (d < 0.0 ? d + 360.0 : d) - 180.0;
}

double wrapRad(double r)
{
    r = std::fmod(r + kPi, 2.0 * kPi);
    return (r < 0.0 ? r + 2.0 * kPi : r) - kPi;
}

struct Xy {
    double x;
    double y;
};

// Geometric LOS quantities of a BS at (site, kHBs) and a UT at (ut, kHUt), with the model's
// conventions: AOD from BS to UT, AOA opposite, ZOD from the height difference.
struct LosGeometry {
    double d2d, d3d, aod, aoa, zod, zoa;
};

LosGeometry losGeometry(const Xy& site, const Xy& ut)
{
    LosGeometry g;
    const double dx = ut.x - site.x;
    const double dy = ut.y - site.y;
    const double dz = kHBs - kHUt;
    g.d2d = std::hypot(dx, dy);
    g.d3d = std::hypot(g.d2d, dz);
    g.aod = std::atan2(dy, dx) * 180.0 / kPi;
    g.aoa = wrapDeg(g.aod + 180.0);
    g.zod = 180.0 - std::acos(dz / g.d3d) * 180.0 / kPi;
    g.zoa = 180.0 - g.zod;
    return g;
}

// The seven-site hexagonal cluster (centre plus first ring) and the six translations that
// wrap it around itself: the cluster tiles the plane with period 2 a1 + a2 and its rotations.
std::vector<Xy> sitePositions()
{
    std::vector<Xy> s{{0.0, 0.0}};
    for (int k = 0; k < 6; ++k) {
        s.push_back({kIsd * std::cos(k * kPi / 3.0), kIsd * std::sin(k * kPi / 3.0)});
    }
    return s;
}

std::vector<Xy> wrapTranslations()
{
    std::vector<Xy> t;
    const double bx = 2.5 * kIsd;
    const double by = std::sqrt(3.0) / 2.0 * kIsd;
    for (int k = 0; k < 6; ++k) {
        const double a = k * kPi / 3.0;
        t.push_back({bx * std::cos(a) - by * std::sin(a), bx * std::sin(a) + by * std::cos(a)});
    }
    return t;
}

struct Drop {
    std::vector<Xy> ut;               // UT positions at t = 0
    std::vector<std::array<float, 3>> vel;
};

// Outdoor UTs dropped uniformly in a disc around the centre site, at least 60 m from every
// site, moving at kSpeed in a random direction (or standing still)
Drop makeDrop(bool moving)
{
    std::mt19937 rng(12345u + g_seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const auto sites = sitePositions();
    Drop sc;
    while (sc.ut.size() < kNUt) {
        const double r = 650.0 * std::sqrt(u01(rng));
        const double a = 2.0 * kPi * u01(rng);
        const Xy p{r * std::cos(a), r * std::sin(a)};
        bool ok = true;
        for (const auto& s : sites) {
            ok = ok && std::hypot(p.x - s.x, p.y - s.y) > 60.0;
        }
        if (!ok) {
            continue;
        }
        const double h = 2.0 * kPi * u01(rng);
        sc.ut.push_back(p);
        sc.vel.push_back({moving ? static_cast<float>(kSpeed * std::cos(h)) : 0.0f,
                          moving ? static_cast<float>(kSpeed * std::sin(h)) : 0.0f,
                          0.0f});
    }
    return sc;
}

AntPanelConfig panel(uint16_t nAnt, std::array<uint16_t, 5> size, uint8_t model)
{
    AntPanelConfig p;
    p.nAnt = nAnt;
    for (int i = 0; i < 5; ++i) {
        p.antSize[i] = size[i];
    }
    p.antSpacing[0] = 0.0f;
    p.antSpacing[1] = 0.0f;
    p.antSpacing[2] = 0.5f;
    p.antSpacing[3] = 0.5f;
    p.antModel = model;
    return p;
}

// One channel model on the test topology, with the UTs moved along their velocities
class Harness {
public:
    Harness(const Drop& sc, bool procedureA)
        : m_sc(sc)
    {
        m_sim = SimConfig{};
        m_sim.center_freq_hz = static_cast<float>(kFc);
        m_sim.bandwidth_hz = 20e6f;
        m_sim.sc_spacing_hz = 30e3f;
        m_sim.fft_size = 1024;
        m_sim.n_prb = 51;
        m_sim.n_prbg = 51;
        m_sim.n_snapshot_per_slot = 1;
        m_sim.run_mode = 0;
        m_sim.internal_memory_mode = 1;

        m_sys = SystemLevelConfig{};
        m_sys.scenario = Scenario::UMa;
        m_sys.isd = static_cast<float>(kIsd);
        m_sys.n_site = kNSite;
        m_sys.n_sector_per_site = 1;
        m_sys.n_ut = kNUt;
        m_sys.o2i_building_penetr_loss_ind = 0;
        m_sys.enable_per_tti_lsp = 0;
        m_sys.enable_procedure_a = procedureA ? 1 : 0;

        m_link = LinkLevelConfig{};
        m_link.velocity[0] = 1.0e-3f;

        const auto sites = sitePositions();
        std::vector<CellParam> cells;
        for (uint32_t c = 0; c < kNSite; ++c) {
            cells.emplace_back(c, c, Coordinate(sites[c].x, sites[c].y, kHBs), 0);
        }
        std::vector<UtParamCfg> uts;
        for (uint32_t u = 0; u < kNUt; ++u) {
            UtParamCfg ut(u, Coordinate(sc.ut[u].x, sc.ut[u].y, kHUt), /*outdoor_ind=*/1, 1);
            ut.velocity[0] = sc.vel[u][0];
            ut.velocity[1] = sc.vel[u][1];
            ut.velocity[2] = sc.vel[u][2];
            uts.push_back(ut);
        }
        std::vector<AntPanelConfig> panels{panel(4, {1, 1, 1, 2, 2}, 1), panel(2, {1, 1, 1, 1, 2}, 0)};
        m_ext = ExternalConfig(cells, uts, panels);

        m_model.reset(createStatisChanModelFloat(&m_sim, &m_sys, &m_link, &m_ext, g_seed, nullptr));
        if (!m_model) {
            std::fprintf(stderr, "could not create the channel model\n");
            std::exit(1000);
        }
        for (uint32_t c = 0; c < kNSite; ++c) {
            m_cells.push_back(static_cast<uint16_t>(c));
        }
        std::vector<uint16_t> all(kNUt);
        for (uint32_t u = 0; u < kNUt; ++u) {
            all[u] = static_cast<uint16_t>(u);
        }
        m_uts.assign(kNSite, all);
    }

    // UT position at time t
    Xy utAt(uint32_t u, double t) const
    {
        return {m_sc.ut[u].x + m_sc.vel[u][0] * t, m_sc.ut[u].y + m_sc.vel[u][1] * t};
    }

    void run(float t)
    {
        std::vector<Coordinate> loc;
        for (uint32_t u = 0; u < kNUt; ++u) {
            const Xy p = utAt(u, t);
            loc.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(kHUt));
        }
        m_model->run(t, 1, m_cells, m_uts, loc);
        m_t = t;
    }

    bool setLos(const std::vector<uint8_t>& los)
    {
        return setStatisChanModelLosOverride(m_model.get(), los.data(), los.size());
    }

    bool setSites(const std::vector<float>& xy)
    {
        return setStatisChanModelLinkSiteLocations(m_model.get(), xy.empty() ? nullptr : xy.data(),
                                                   xy.size() / 2);
    }

    const LinkParams& link(uint32_t l) const { return getStatisChanModelLinkParamsHost(m_model.get())[l]; }
    const ClusterParams& clusters(uint32_t l) const
    {
        return getStatisChanModelClusterParamsHost(m_model.get())[l];
    }
    std::vector<ClusterParams> clusterSnapshot() const
    {
        const ClusterParams* p = getStatisChanModelClusterParamsHost(m_model.get());
        return std::vector<ClusterParams>(p, p + kNLink);
    }
    std::vector<LinkParams> linkSnapshot() const
    {
        const LinkParams* p = getStatisChanModelLinkParamsHost(m_model.get());
        return std::vector<LinkParams>(p, p + kNLink);
    }

private:
    struct Deleter {
        void operator()(StatisChanModelFloat* m) const { destroyStatisChanModelFloat(m); }
    };
    Drop m_sc;
    SimConfig m_sim;
    SystemLevelConfig m_sys;
    LinkLevelConfig m_link;
    ExternalConfig m_ext;
    std::unique_ptr<StatisChanModelFloat, Deleter> m_model;
    std::vector<uint16_t> m_cells;
    std::vector<std::vector<uint16_t>> m_uts;
    float m_t = 0.0f;
};

uint32_t siteOf(uint32_t l) { return l / kNUt; }
uint32_t utOf(uint32_t l) { return l % kNUt; }

// Index of the first (zero-delay) cluster, the one Step 7 aligns with the LOS direction
uint32_t firstCluster(const ClusterParams& cp)
{
    uint32_t best = 0;
    for (uint32_t n = 1; n < cp.nCluster; ++n) {
        if (cp.delays[n] < cp.delays[best]) {
            best = n;
        }
    }
    return best;
}

bool sameLink(const LinkParams& a, const LinkParams& b)
{
    const float fa[] = {a.d2d, a.d2d_in, a.d2d_out, a.d3d, a.d3d_in, a.d3d_out, a.phi_LOS_AOD,
                        a.theta_LOS_ZOD, a.phi_LOS_AOA, a.theta_LOS_ZOA, a.pathloss, a.SF, a.K, a.DS,
                        a.ASD, a.ASA, a.ZSD, a.ZSA, a.delta_tau};
    const float fb[] = {b.d2d, b.d2d_in, b.d2d_out, b.d3d, b.d3d_in, b.d3d_out, b.phi_LOS_AOD,
                        b.theta_LOS_ZOD, b.phi_LOS_AOA, b.theta_LOS_ZOA, b.pathloss, b.SF, b.K, b.DS,
                        b.ASD, b.ASA, b.ZSD, b.ZSA, b.delta_tau};
    return a.losInd == b.losInd && std::memcmp(fa, fb, sizeof(fa)) == 0;
}

bool sameClusters(const ClusterParams& a, const ClusterParams& b)
{
    if (a.nCluster != b.nCluster || a.nRayPerCluster != b.nRayPerCluster) {
        return false;
    }
    const size_t nc = a.nCluster * sizeof(float);
    const size_t nr = static_cast<size_t>(a.nCluster) * a.nRayPerCluster * sizeof(float);
    return std::memcmp(a.delays, b.delays, nc) == 0 && std::memcmp(a.powers, b.powers, nc) == 0 &&
           std::memcmp(a.phi_n_AoA, b.phi_n_AoA, nc) == 0 && std::memcmp(a.phi_n_AoD, b.phi_n_AoD, nc) == 0 &&
           std::memcmp(a.theta_n_ZOA, b.theta_n_ZOA, nc) == 0 &&
           std::memcmp(a.theta_n_ZOD, b.theta_n_ZOD, nc) == 0 &&
           std::memcmp(a.phi_n_m_AoA, b.phi_n_m_AoA, nr) == 0 &&
           std::memcmp(a.phi_n_m_AoD, b.phi_n_m_AoD, nr) == 0 &&
           std::memcmp(a.theta_n_m_ZOA, b.theta_n_m_ZOA, nr) == 0 &&
           std::memcmp(a.theta_n_m_ZOD, b.theta_n_m_ZOD, nr) == 0 &&
           std::memcmp(a.dopplerPhase, b.dopplerPhase, nr) == 0 &&
           std::memcmp(&a.losDopplerPhase, &b.losDopplerPhase, sizeof(float)) == 0;
}

// Largest deviation of the link geometry from the geometry of the given site positions
double geometryError(const Harness& h, const std::vector<Xy>& sitePerLink, double t)
{
    double err = 0.0;
    for (uint32_t l = 0; l < kNLink; ++l) {
        const LosGeometry g = losGeometry(sitePerLink[l], h.utAt(utOf(l), t));
        const LinkParams& lp = h.link(l);
        err = std::max({err, std::fabs(lp.d2d - g.d2d) / g.d2d * 1e3, std::fabs(lp.d3d - g.d3d) / g.d3d * 1e3,
                        std::fabs(wrapDeg(lp.phi_LOS_AOD - g.aod)), std::fabs(wrapDeg(lp.phi_LOS_AOA - g.aoa)),
                        std::fabs(lp.theta_LOS_ZOD - g.zod), std::fabs(lp.theta_LOS_ZOA - g.zoa)});
    }
    return err; // degrees, or per-mille of the distance
}

std::vector<Xy> cellSitesPerLink()
{
    const auto sites = sitePositions();
    std::vector<Xy> s(kNLink);
    for (uint32_t l = 0; l < kNLink; ++l) {
        s[l] = sites[siteOf(l)];
    }
    return s;
}

std::vector<float> flatten(const std::vector<Xy>& s)
{
    std::vector<float> xy;
    for (const auto& p : s) {
        xy.push_back(static_cast<float>(p.x));
        xy.push_back(static_cast<float>(p.y));
    }
    return xy;
}

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

double ksStatistic(std::vector<double> a, std::vector<double> b)
{
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    size_t i = 0;
    size_t j = 0;
    double d = 0.0;
    while (i < a.size() && j < b.size()) {
        const double x = std::min(a[i], b[j]);
        while (i < a.size() && a[i] <= x) ++i;
        while (j < b.size() && b[j] <= x) ++j;
        d = std::max(d, std::fabs(double(i) / a.size() - double(j) / b.size()));
    }
    return d;
}

// Power-weighted rms delay spread [ns] and circular arrival angle spread [deg] of a link
std::pair<double, double> spreads(const ClusterParams& cp)
{
    double p = 0.0, m1 = 0.0, m2 = 0.0, re = 0.0, im = 0.0;
    for (uint32_t n = 0; n < cp.nCluster; ++n) {
        p += cp.powers[n];
        m1 += cp.powers[n] * cp.delays[n];
        m2 += cp.powers[n] * cp.delays[n] * cp.delays[n];
        re += cp.powers[n] * std::cos(cp.phi_n_AoA[n] * kPi / 180.0);
        im += cp.powers[n] * std::sin(cp.phi_n_AoA[n] * kPi / 180.0);
    }
    const double ds = std::sqrt(std::max(0.0, m2 / p - (m1 / p) * (m1 / p)));
    const double r = std::min(1.0, std::hypot(re, im) / p);
    const double as = std::sqrt(-2.0 * std::log(std::max(r, 1e-12))) * 180.0 / kPi;
    return {ds, as};
}

std::vector<uint8_t> forced(uint8_t los) { return std::vector<uint8_t>(kNLink, los); }

// Largest value seen, with the link, cluster and quantity it came from
struct Worst {
    double value = 0.0;
    uint32_t link = 0;
    uint32_t cluster = 0;
    const char* what = "-";

    void add(double v, uint32_t l, uint32_t n, const char* w)
    {
        if (v > value) {
            value = v;
            link = l;
            cluster = n;
            what = w;
        }
    }

    std::string where() const
    {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "link %u (site %u, UT %u), cluster %u, %s", link, siteOf(link),
                      utOf(link), cluster, what);
        return buf;
    }
};

// Angle between two directions given as (azimuth, zenith) in degrees; unlike the azimuth
// difference it stays meaningful near the zenith poles
double directionAngle(double az1, double zen1, double az2, double zen2)
{
    const double d2r = kPi / 180.0;
    const double x1 = std::sin(zen1 * d2r) * std::cos(az1 * d2r), y1 = std::sin(zen1 * d2r) * std::sin(az1 * d2r);
    const double x2 = std::sin(zen2 * d2r) * std::cos(az2 * d2r), y2 = std::sin(zen2 * d2r) * std::sin(az2 * d2r);
    const double dot = x1 * x2 + y1 * y2 + std::cos(zen1 * d2r) * std::cos(zen2 * d2r);
    return std::acos(std::clamp(dot, -1.0, 1.0)) / d2r;
}

// ---------------------------------------------------------------------------------------
// Procedure A
// ---------------------------------------------------------------------------------------

void testZeroVelocity()
{
    Harness h(makeDrop(false), true);
    h.setLos(forced(0));
    h.run(0.0f);
    const auto drop = h.clusterSnapshot();
    for (int k = 1; k <= 20; ++k) {
        h.run(0.01f * k);
    }
    Worst w;
    for (uint32_t l = 0; l < kNLink; ++l) {
        const ClusterParams& a = drop[l];
        const ClusterParams& b = h.clusters(l);
        for (uint32_t n = 0; n < a.nCluster; ++n) {
            w.add(std::fabs(double(a.delays[n]) - b.delays[n]), l, n, "delay [ns]");
            w.add(std::fabs(double(a.powers[n]) - b.powers[n]) / a.powers[n], l, n, "relative power");
            w.add(directionAngle(a.phi_n_AoA[n], a.theta_n_ZOA[n], b.phi_n_AoA[n], b.theta_n_ZOA[n]), l, n,
                  "arrival direction [deg]");
            w.add(directionAngle(a.phi_n_AoD[n], a.theta_n_ZOD[n], b.phi_n_AoD[n], b.theta_n_ZOD[n]), l, n,
                  "departure direction [deg]");
        }
    }
    check(w.value < 1e-4, "procA_zero_velocity",
          fmt("UTs at rest keep the drop's clusters over 20 updates (max change %.2e at ", w.value) + w.where() +
              ")");
}

// Per-update invariants of (7.6-9), (7.6-10a) and Step 6, and the rays' offsets to the
// moved cluster means, on NLOS links
void testUpdateInvariants()
{
    Harness h(makeDrop(true), true);
    h.setLos(forced(0));
    h.run(0.0f);
    const double dt = 0.01;
    const double bound = 2.0 * kSpeed * dt / kC * 1e9; // ns
    double worstDelay = 0.0, worstPower = 0.0, worstMin = 0.0, worstRay = 0.0;
    auto prev = h.clusterSnapshot();
    for (int k = 1; k <= 50; ++k) {
        h.run(static_cast<float>(dt * k));
        for (uint32_t l = 0; l < kNLink; ++l) {
            const ClusterParams& a = prev[l];
            const ClusterParams& b = h.clusters(l);
            double pa = 0.0, pb = 0.0, mn = 1e30;
            for (uint32_t n = 0; n < a.nCluster; ++n) {
                worstDelay = std::max(worstDelay, std::fabs(double(b.delays[n]) - a.delays[n]) / bound);
                pa += a.powers[n];
                pb += b.powers[n];
                mn = std::min(mn, double(b.delays[n]));
                for (uint32_t m = 0; m < a.nRayPerCluster; ++m) {
                    const uint32_t i = n * a.nRayPerCluster + m;
                    worstRay = std::max({worstRay,
                                         std::fabs(wrapDeg((b.phi_n_m_AoA[i] - b.phi_n_AoA[n]) -
                                                           (a.phi_n_m_AoA[i] - a.phi_n_AoA[n]))),
                                         std::fabs(wrapDeg((b.phi_n_m_AoD[i] - b.phi_n_AoD[n]) -
                                                           (a.phi_n_m_AoD[i] - a.phi_n_AoD[n])))});
                }
            }
            worstPower = std::max(worstPower, std::fabs(pb - pa) / pa);
            worstMin = std::max(worstMin, std::fabs(mn));
        }
        prev = h.clusterSnapshot();
    }
    check(worstDelay <= 1.0 + 1e-3, "procA_delay_step",
          fmt("cluster delays move at most 2 |v| dt / c per update (worst %.3f of the bound)", worstDelay));
    check(worstMin < 1e-3, "procA_delay_origin",
          fmt("the first cluster stays at zero delay after (7.6-10a) (worst %.2e ns)", worstMin));
    check(worstPower < 1e-5, "procA_power_sum",
          fmt("the total cluster power is kept (worst relative change %.2e)", worstPower));
    check(worstRay < 1e-3, "procA_ray_offsets",
          fmt("the rays keep their azimuth offsets to the cluster means (worst %.2e deg)", worstRay));
}

// In LOS the first cluster must follow the geometric LOS direction, and the LOS Doppler phase
// must follow the 3D distance, as the UT moves 16.7 m
void testLosTracking()
{
    const Drop sc = makeDrop(true);
    Harness h(sc, true);
    h.setLos(forced(1));
    h.run(0.0f);
    const auto sites = cellSitesPerLink();

    // The LOS cluster is the zero-delay one at the drop; later another cluster's relative
    // delay may drop below it, so it is followed by index
    std::vector<uint32_t> losCluster(kNLink);
    double dropAlign = 0.0;
    for (uint32_t l = 0; l < kNLink; ++l) {
        const ClusterParams& cp = h.clusters(l);
        const uint32_t n = firstCluster(cp);
        losCluster[l] = n;
        const LosGeometry g = losGeometry(sites[l], h.utAt(utOf(l), 0.0));
        dropAlign = std::max({dropAlign, std::fabs(wrapDeg(cp.phi_n_AoD[n] - g.aod)),
                              std::fabs(wrapDeg(cp.phi_n_AoA[n] - g.aoa)), std::fabs(cp.theta_n_ZOD[n] - g.zod),
                              std::fabs(cp.theta_n_ZOA[n] - g.zoa)});
    }
    check(dropAlign < 1e-2, "procA_los_alignment_at_drop",
          fmt("the first LOS cluster points along the LOS direction at the drop (max %.2e deg)", dropAlign));

    const double dt = 0.01;
    const int steps = 200;
    const double k = 2.0 * kPi * kFc / kC;
    std::vector<double> riemann(kNLink, 0.0);
    for (int s = 1; s <= steps; ++s) {
        const double t0 = dt * (s - 1);
        for (uint32_t l = 0; l < kNLink; ++l) {
            // Phase of the LOS ray over the interval, with the direction that held at its start
            const LosGeometry g = losGeometry(sites[l], h.utAt(utOf(l), t0));
            const double zoa = g.zoa * kPi / 180.0;
            const double aoa = g.aoa * kPi / 180.0;
            const auto& v = sc.vel[utOf(l)];
            riemann[l] += k * (std::sin(zoa) * std::cos(aoa) * v[0] + std::sin(zoa) * std::sin(aoa) * v[1]) * dt;
        }
        h.run(static_cast<float>(dt * s));
    }
    const double tEnd = dt * steps;

    Worst track;
    double phase = 0.0, phaseExact = 0.0;
    std::vector<double> moved;
    for (uint32_t l = 0; l < kNLink; ++l) {
        const ClusterParams& cp = h.clusters(l);
        const uint32_t n = losCluster[l];
        const LosGeometry g0 = losGeometry(sites[l], h.utAt(utOf(l), 0.0));
        const LosGeometry g = losGeometry(sites[l], h.utAt(utOf(l), tEnd));
        track.add(directionAngle(cp.phi_n_AoD[n], cp.theta_n_ZOD[n], g.aod, g.zod), l, n, "departure direction");
        track.add(directionAngle(cp.phi_n_AoA[n], cp.theta_n_ZOA[n], g.aoa, g.zoa), l, n, "arrival direction");
        moved.push_back(directionAngle(g0.aod, g0.zod, g.aod, g.zod));
        phase = std::max(phase, std::fabs(wrapRad(cp.losDopplerPhase - riemann[l])));
        phaseExact = std::max(phaseExact, std::fabs(wrapRad(cp.losDopplerPhase - k * (g0.d3d - g.d3d))));
    }
    const double med = median(moved);
    check(med > 1.0 && track.value < 0.1, "procA_los_tracking",
          fmt("after 2 s at 30 km/h the first LOS cluster is within %.3f deg of the geometric LOS "
              "direction (median geometric change %.2f deg; worst at ",
              track.value, med) +
              track.where() + ")");
    check(phase < 0.02, "procA_los_doppler_phase",
          fmt("the LOS Doppler phase is the integral of k (r . v) dt along the trajectory (max error "
              "%.2e rad; against 2 pi / lambda times the 3D distance change: %.3f rad, the "
              "first-order step error)",
              phase, phaseExact));
}

// Halving the update period must barely change where the NLOS clusters end up
void testStepSize()
{
    const Drop sc = makeDrop(true);
    Harness a(sc, true);
    Harness b(sc, true);
    a.setLos(forced(0));
    b.setLos(forced(0));
    a.run(0.0f);
    b.run(0.0f);
    const auto drop = a.clusterSnapshot();
    for (int s = 1; s <= 100; ++s) {
        a.run(0.01f * s);
    }
    for (int s = 1; s <= 200; ++s) {
        b.run(0.005f * s);
    }
    Worst diff;
    std::vector<double> diffs;
    std::vector<double> change;
    for (uint32_t l = 0; l < kNLink; ++l) {
        const ClusterParams& ca = a.clusters(l);
        const ClusterParams& cb = b.clusters(l);
        for (uint32_t n = 0; n < ca.nCluster; ++n) {
            const double arrival =
                directionAngle(ca.phi_n_AoA[n], ca.theta_n_ZOA[n], cb.phi_n_AoA[n], cb.theta_n_ZOA[n]);
            const double departure =
                directionAngle(ca.phi_n_AoD[n], ca.theta_n_ZOD[n], cb.phi_n_AoD[n], cb.theta_n_ZOD[n]);
            diff.add(arrival, l, n, "arrival direction");
            diff.add(departure, l, n, "departure direction");
            diffs.push_back(arrival);
            diffs.push_back(departure);
            change.push_back(directionAngle(ca.phi_n_AoA[n], ca.theta_n_ZOA[n], drop[l].phi_n_AoA[n],
                                            drop[l].theta_n_ZOA[n]));
        }
    }
    // Procedure A is a first-order update, so a cluster whose scatterer is close to the UT
    // turns fast and keeps a step-size error of a few tenths of a degree in some drops; an
    // error in the update itself would move most clusters, so the bound is on the 99th
    // percentile over all clusters
    std::sort(diffs.begin(), diffs.end());
    const double p99 = diffs.empty() ? 0.0 : diffs[diffs.size() * 99 / 100];
    check(p99 < 0.02, "procA_step_size",
          fmt("10 ms and 5 ms updates over 1 s agree within %.3f deg for 99%% of the cluster directions "
              "(median arrival direction change %.2f deg; largest difference %.3f deg at ",
              p99, median(change), diff.value) +
              diff.where() + ")");
}

// The evolved clusters keep the drop's delay and angle spread distributions
void testStatistics()
{
    Harness h(makeDrop(true), true);
    h.setLos(forced(0));
    h.run(0.0f);
    std::vector<double> ds0, as0, ds1, as1;
    for (uint32_t l = 0; l < kNLink; ++l) {
        const auto s = spreads(h.clusters(l));
        ds0.push_back(s.first);
        as0.push_back(s.second);
    }
    for (int s = 1; s <= 200; ++s) {
        h.run(0.01f * s);
    }
    for (uint32_t l = 0; l < kNLink; ++l) {
        const auto s = spreads(h.clusters(l));
        ds1.push_back(s.first);
        as1.push_back(s.second);
    }
    // Two-sample KS critical value at the 1% level
    const double crit = 1.63 * std::sqrt(2.0 / kNLink);
    const double kds = ksStatistic(ds0, ds1);
    const double kas = ksStatistic(as0, as1);
    check(kds < crit && kas < crit, "procA_spread_statistics",
          fmt("delay and arrival angle spreads after 2 s match the drop (KS %.3f and %.3f, 1%% critical "
              "value %.3f)",
              kds, kas, crit));
}

// ---------------------------------------------------------------------------------------
// CRN fields of the large-scale parameters
// ---------------------------------------------------------------------------------------

// Pearson correlation of a field with itself shifted by (dx, dy), over independent fields
double fieldCorrelation(float corrDist, float dx, float dy, uint32_t regionA, uint32_t regionB)
{
    std::mt19937 gen(g_seed);
    std::uniform_real_distribution<float> pos(-2000.0f, 2000.0f);
    double sa = 0.0, sb = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0;
    const int nField = 400;
    const int nPerField = 50;
    for (int f = 0; f < nField; ++f) {
        const uint64_t base = crnFieldBaseKey(g_seed, static_cast<uint32_t>(f));
        const uint64_t keyA = crnFieldKey(base, 0, CRN_CLASS_O2I, 1, regionA);
        const uint64_t keyB = crnFieldKey(base, 0, CRN_CLASS_O2I, 1, regionB);
        for (int i = 0; i < nPerField; ++i) {
            const float x = pos(gen);
            const float y = pos(gen);
            const double a = crnFieldSample(keyA, x, y, corrDist);
            const double b = crnFieldSample(keyB, x + dx, y + dy, corrDist);
            sa += a;
            sb += b;
            saa += a * a;
            sbb += b * b;
            sab += a * b;
        }
    }
    const double n = static_cast<double>(nField) * nPerField;
    const double cov = sab / n - (sa / n) * (sb / n);
    return cov / std::sqrt((saa / n - (sa / n) * (sa / n)) * (sbb / n - (sb / n) * (sb / n)));
}

// The CRN fields have the exp(-d / dcor) autocorrelation of eq. 7.4-5 in every direction.
// Filtering white noise with exp(-|k| / dcor) along each axis gives (1 + d / dcor)
// exp(-d / dcor) instead, 0.74 at one correlation distance, about twice the target.
void testCrnFields()
{
    double worstAxis = 0.0;
    double worstDiag = 0.0;
    for (const float d : {10.0f, 50.0f}) {
        for (const float lag : {1.0f, 2.0f}) {
            const double expected = std::exp(-lag);
            worstAxis = std::max(worstAxis, std::abs(fieldCorrelation(d, lag * d, 0.0f, 0, 0) - expected));
            worstAxis = std::max(worstAxis, std::abs(fieldCorrelation(d, 0.0f, lag * d, 0, 0) - expected));
            const float c = lag * d / std::sqrt(2.0f);
            worstDiag = std::max(worstDiag, std::abs(fieldCorrelation(d, c, c, 0, 0) - expected));
        }
    }
    check(worstAxis < 0.04, "crn_autocorrelation_axis",
          fmt("autocorrelation at 1 and 2 correlation distances along x and y is exp(-d/dcor) (max "
              "error %.3f, d = 10 and 50 m)",
              worstAxis));
    check(worstDiag < 0.04, "crn_autocorrelation_diagonal",
          fmt("the same along the diagonal, the field is isotropic (max error %.3f)", worstDiag));

    std::mt19937 gen(g_seed);
    std::uniform_real_distribution<float> pos(-2000.0f, 2000.0f);
    double s = 0.0, ss = 0.0;
    const int n = 20000;
    for (int i = 0; i < n; ++i) {
        const uint64_t key = crnFieldKey(crnFieldBaseKey(g_seed, static_cast<uint32_t>(i)), 0,
                                         CRN_CLASS_LOS, 2, 0);
        const double v = crnFieldSample(key, pos(gen), pos(gen), 30.0f);
        s += v;
        ss += v * v;
    }
    const double mean = s / n;
    const double var = ss / n - mean * mean;
    check(std::abs(mean) < 0.04 && std::abs(var - 1.0) < 0.05, "crn_marginal",
          fmt("samples of independent fields are standard normal (mean %.3f, variance %.3f)", mean, var));

    const double acrossFloors = fieldCorrelation(10.0f, 0.0f, 0.0f, 1, 2);
    const double sameFloor = fieldCorrelation(10.0f, 0.0f, 0.0f, 2, 2);
    check(std::abs(acrossFloors) < 0.04 && sameFloor > 0.999, "crn_floors",
          fmt("indoor terminals on different floors read independent fields (correlation %.3f at the "
              "same x, y; %.3f on the same floor)",
              acrossFloors, sameFloor));
}

// ---------------------------------------------------------------------------------------
// Per-link site positions (wraparound)
// ---------------------------------------------------------------------------------------

void testSitePositions()
{
    const Drop sc = makeDrop(false);
    const auto cellSites = cellSitesPerLink();

    Harness plain(sc, false);
    plain.run(0.0f);
    const double e0 = geometryError(plain, cellSites, 0.0);
    check(e0 < 1e-2, "wrap_geometry_reference",
          fmt("without the override the link geometry is the cells' (max error %.2e)", e0));

    Harness same(sc, false);
    if (!same.setSites(flatten(cellSites))) {
        check(false, "wrap_identity", "setLinkSiteLocations rejected the cell positions");
        return;
    }
    same.run(0.0f);
    bool identical = true;
    for (uint32_t l = 0; l < kNLink; ++l) {
        identical = identical && sameLink(plain.link(l), same.link(l)) &&
                    sameClusters(plain.clusters(l), same.clusters(l));
    }
    check(identical, "wrap_identity",
          "site positions equal to the cells' reproduce the realization bit for bit");

    // Each link at the closest wrapped copy of its site
    const auto t = wrapTranslations();
    std::vector<Xy> wrapped = cellSites;
    uint32_t nWrapped = 0;
    for (uint32_t l = 0; l < kNLink; ++l) {
        const Xy ut = sc.ut[utOf(l)];
        double best = std::hypot(ut.x - wrapped[l].x, ut.y - wrapped[l].y);
        const Xy base = cellSites[l];
        for (const auto& d : t) {
            const Xy c{base.x + d.x, base.y + d.y};
            const double r = std::hypot(ut.x - c.x, ut.y - c.y);
            if (r < best) {
                best = r;
                wrapped[l] = c;
            }
        }
        nWrapped += (wrapped[l].x != base.x || wrapped[l].y != base.y) ? 1 : 0;
    }
    Harness wrap(sc, false);
    if (!wrap.setSites(flatten(wrapped))) {
        check(false, "wrap_geometry", "setLinkSiteLocations rejected the wrapped positions");
        return;
    }
    wrap.run(0.0f);
    const double e1 = geometryError(wrap, wrapped, 0.0);
    check(nWrapped > 0 && e1 < 1e-2, "wrap_geometry",
          fmt("%.0f of %.0f links see a wrapped site copy, and every link's distances and LOS angles "
              "are those of its own copy (max error %.2e)",
              nWrapped, kNLink, e1));

    // Clearing returns to the cells' geometry
    if (!wrap.setSites({})) {
        check(false, "wrap_clear", "setLinkSiteLocations rejected the clear");
        return;
    }
    wrap.run(0.01f);
    const double e2 = geometryError(wrap, cellSites, 0.0);
    check(e2 < 1e-2, "wrap_clear", fmt("clearing the override restores the cells' geometry (max error %.2e)", e2));
}

// ---------------------------------------------------------------------------------------
// LOS override regeneration under Procedure A
// ---------------------------------------------------------------------------------------

void testLosRegeneration()
{
    const Drop sc = makeDrop(true);
    const uint32_t flipped = 3 * kNUt + 17;

    // Reference: no override change. Test: one link's LOS state flips at the fifth update.
    Harness ref(sc, true);
    Harness flip(sc, true);
    std::vector<uint8_t> none(kNLink, SLS_LOS_OVERRIDE_NONE);
    ref.setLos(none);
    flip.setLos(none);
    for (int s = 0; s <= 10; ++s) {
        if (s == 5) {
            std::vector<uint8_t> o = none;
            o[flipped] = flip.link(flipped).losInd ? 0 : 1;
            flip.setLos(o);
        }
        ref.run(0.01f * s);
        flip.run(0.01f * s);
    }
    uint32_t differ = 0;
    for (uint32_t l = 0; l < kNLink; ++l) {
        if (l != flipped && !(sameLink(ref.link(l), flip.link(l)) && sameClusters(ref.clusters(l), flip.clusters(l)))) {
            ++differ;
        }
    }
    const bool redrawn = flip.link(flipped).losInd != ref.link(flipped).losInd &&
                         !sameClusters(ref.clusters(flipped), flip.clusters(flipped));
    check(differ == 0 && redrawn, "los_override_one_link",
          fmt("a LOS flip redraws that link only (other links differing from the reference: %.0f; "
              "flipped link redrawn: %.0f)",
              differ, redrawn ? 1.0 : 0.0));

    // A LOS flip followed by a site move in the same update: the site move arms a regeneration
    // of every link, which must not shrink to the flipped link. Pathloss depends only on the
    // geometry and the LOS state, so every link of the moved site whose LOS state agrees must
    // carry the same, recomputed pathloss as in a model that only saw the site move.
    Harness moveOnly(sc, true);
    Harness flipMove(sc, true);
    moveOnly.setLos(none);
    flipMove.setLos(none);
    auto sites = cellSitesPerLink();
    for (uint32_t l = 0; l < kNUt; ++l) {
        sites[l].x += 40.0; // site 0 moves 40 m east
    }
    std::vector<float> plBefore(kNUt);
    for (int s = 0; s <= 10; ++s) {
        if (s == 5) {
            for (uint32_t l = 0; l < kNUt; ++l) {
                plBefore[l] = flipMove.link(l).pathloss;
            }
            std::vector<uint8_t> o = none;
            o[flipped] = flipMove.link(flipped).losInd ? 0 : 1;
            flipMove.setLos(o);
            flipMove.setSites(flatten(sites));
            moveOnly.setSites(flatten(sites));
        }
        moveOnly.run(0.01f * s);
        flipMove.run(0.01f * s);
    }
    uint32_t compared = 0, stale = 0;
    std::vector<double> plChange;
    for (uint32_t l = 0; l < kNUt; ++l) {
        if (moveOnly.link(l).losInd != flipMove.link(l).losInd) {
            continue;
        }
        ++compared;
        stale += std::fabs(moveOnly.link(l).pathloss - flipMove.link(l).pathloss) > 1e-3f ? 1 : 0;
        plChange.push_back(std::fabs(flipMove.link(l).pathloss - plBefore[l]));
    }
    check(compared > 50 && stale == 0, "los_override_with_site_move",
          fmt("after a LOS flip and a site move in one update, %.0f of %.0f compared links of the moved "
              "site keep a stale pathloss (median pathloss change %.2f dB)",
              stale, compared, median(plChange)));
}

} // namespace

int main(int argc, char** argv)
{
    std::string only;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--seed") {
            g_seed = static_cast<uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
        } else if (std::string(argv[i]) == "--only") {
            only = argv[i + 1];
        }
    }
    std::printf("gpu3GPPChan consistency tests: UMa, %u sites, %u outdoor UTs, %.1f GHz, seed %u\n", kNSite,
                kNUt, kFc / 1e9, g_seed);
    const std::vector<std::pair<const char*, void (*)()>> tests{
        {"zero_velocity", testZeroVelocity}, {"invariants", testUpdateInvariants},
        {"los_tracking", testLosTracking},   {"step_size", testStepSize},
        {"statistics", testStatistics},      {"site_positions", testSitePositions},
        {"los_regeneration", testLosRegeneration}, {"crn_fields", testCrnFields}};
    for (const auto& t : tests) {
        if (only.empty() || only == t.first) {
            t.second();
        }
    }
    std::printf("%d check(s) failed\n", g_failures);
    return g_failures;
}
