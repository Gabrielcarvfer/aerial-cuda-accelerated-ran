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

#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define CRN_FIELD_HD __host__ __device__
#else
#define CRN_FIELD_HD
#endif

/**
 * Spatially correlated random numbers (CRN) of the large-scale parameters,
 * TR 38.901 Sec. 7.5 step 4 and 7.6.3.1: a zero-mean, unit-variance Gaussian
 * field per (drop, site, condition class, LSP) whose autocorrelation is
 * exp(-d / dcor) (eq. 7.4-5) with the correlation distances of Table 7.5-6.
 *
 * Filtering white noise with exp(-|k| / dcor) along each axis does not give
 * this autocorrelation: it gives (1 + d / dcor) exp(-d / dcor) along each axis,
 * about twice the correlation distance, and it is not isotropic. The field is
 * instead the sum of CRN_FIELD_NUM_SCALES independent components, each white
 * noise on a grid filtered by a separable Gaussian kernel. A Gaussian kernel of
 * width a gives the isotropic autocorrelation exp(-d^2 / (4 a^2)), and the
 * exponential is a scale mixture of Gaussians, so the weighted sum of
 * components of geometrically spread widths reproduces exp(-d / dcor) in every
 * direction (within 0.006 at every lag). Each component is L2-normalized and
 * the weights sum to one, so the marginal is exactly N(0, 1) at every position.
 *
 * The field is stateless: a sample is a pure function of the field key and the
 * position, with each grid cell drawn from a hash of the key and the cell
 * index. It needs no grid in memory and no bounds, so terminals anywhere, and
 * links re-evaluated at new positions under Procedure A, read the same
 * realization. This is the construction of ns-3 SpatialGaussianField, so the
 * fields of both simulators have the same statistics.
 */

/// Number of Gaussian-kernel components of the field
#define CRN_FIELD_NUM_SCALES 5
/// Grid cells per dimension of the filter window of a component
#define CRN_FIELD_WINDOW_CELLS 6

/// Condition classes of the CRN fields
enum CrnFieldClass : uint32_t
{
    CRN_CLASS_LOS = 0,
    CRN_CLASS_NLOS = 1,
    CRN_CLASS_O2I = 2,
};

/**
 * SplitMix64 finalizer, the cell hash of the field.
 *
 * @param x Input state
 * @return Mixed state
 */
CRN_FIELD_HD inline uint64_t crnFieldMix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/**
 * Key of the CRN field of one drop, site, condition class, LSP and floor.
 *
 * @param baseKey Key of the drop, see crnFieldBaseKey
 * @param site Site index
 * @param cls Condition class, see CrnFieldClass
 * @param lsp LSP index within the class (order of the CRN of the class)
 * @param region Floor region: 0 outdoors and on the ground floor; indoor
 *        terminals on different floors read independent fields
 * @return Field key
 */
CRN_FIELD_HD inline uint64_t crnFieldKey(uint64_t baseKey, uint32_t site, uint32_t cls,
                                         uint32_t lsp, uint32_t region)
{
    uint64_t h = crnFieldMix(baseKey ^ (static_cast<uint64_t>(site) + 0x100000000ULL));
    h = crnFieldMix(h ^ (static_cast<uint64_t>(cls) << 8 | lsp));
    return region == 0 ? h : crnFieldMix(h ^ crnFieldMix(region));
}

/**
 * Key of the CRN fields of one drop.
 *
 * @param seed Random seed of the simulation
 * @param generation Number of the drop (CRN generation) under this seed
 * @return Base key of the fields of the drop
 */
CRN_FIELD_HD inline uint64_t crnFieldBaseKey(uint32_t seed, uint32_t generation)
{
    return crnFieldMix(crnFieldMix(seed) ^ (static_cast<uint64_t>(generation) + 0x1000ULL));
}

/**
 * Floor region of a terminal: the floor of the UT height model
 * hUT = 3 (nfl - 1) + 1.5 of TR 38.901 Table 7.2-1 for indoor terminals, the
 * ground floor being region 0 as the outdoor terminals.
 *
 * @param indoor Whether the terminal is indoors
 * @param z Height of the terminal in meters
 * @return Floor region
 */
CRN_FIELD_HD inline uint32_t crnFieldRegion(bool indoor, float z)
{
    if (!indoor)
    {
        return 0;
    }
    const float floorIdx = roundf((z - 1.5f) / 3.0f);
    return floorIdx > 0.0f ? static_cast<uint32_t>(floorIdx) : 0;
}

/**
 * N(0, 1) value of one grid cell (Box-Muller of two 53-bit uniforms of the
 * hashed cell index).
 *
 * @param prefix Key of the component
 * @param ix Cell index along x
 * @param iy Cell index along y
 * @return Cell value
 */
CRN_FIELD_HD inline double crnFieldCell(uint64_t prefix, int64_t ix, int64_t iy)
{
    uint64_t h = crnFieldMix(prefix ^ static_cast<uint64_t>(static_cast<uint32_t>(ix)));
    h = crnFieldMix(h ^ static_cast<uint64_t>(static_cast<uint32_t>(iy)));
    const double inv = 1.0 / 9007199254740992.0; // 2^-53
    const double u1 = (static_cast<double>(crnFieldMix(h) >> 11) + 1.0) * inv;
    const double u2 = static_cast<double>(crnFieldMix(h + 1) >> 11) * inv;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/**
 * Sample a CRN field.
 *
 * @param key Field key, see crnFieldKey
 * @param x Position x in meters
 * @param y Position y in meters
 * @param corrDist Correlation distance in meters; a non-positive distance
 *        gives an uncorrelated draw, repeatable at the same position
 * @return Standard-normal sample
 */
CRN_FIELD_HD inline float crnFieldSample(uint64_t key, float x, float y, float corrDist)
{
    // Kernel widths, in correlation distances, and weights of the components:
    // least-squares fit of sum_s w_s exp(-d^2 / (4 a_s^2)) to exp(-d), weights
    // normalized to sum to one (ns-3 SpatialGaussianField).
    const double kWidth[CRN_FIELD_NUM_SCALES] = {0.0153703, 0.0765684, 0.2429810, 0.6088690,
                                                 1.2953600};
    const double kWeight[CRN_FIELD_NUM_SCALES] = {0.0362651, 0.1118550, 0.2667510, 0.3906800,
                                                  0.1944489};
    if (!(corrDist > 0.0f))
    {
        return static_cast<float>(
            crnFieldCell(crnFieldMix(key), static_cast<int64_t>(floor(x * 100.0)),
                         static_cast<int64_t>(floor(y * 100.0))));
    }
    double acc = 0.0;
    for (int s = 0; s < CRN_FIELD_NUM_SCALES; s++)
    {
        // A grid spacing equal to the kernel width resolves the kernel shape;
        // the 6-cell window keeps every cell within 3 widths of the position
        // (the truncated tail, below exp(-4.5), is absorbed by the L2 norm).
        const double width = kWidth[s] * corrDist;
        const double spacing = width;
        const int64_t ix = static_cast<int64_t>(floor(x / spacing)) - 2;
        const int64_t iy = static_cast<int64_t>(floor(y / spacing)) - 2;
        const double invTwoWidth2 = 1.0 / (2.0 * width * width);
        double wx[CRN_FIELD_WINDOW_CELLS];
        double wy[CRN_FIELD_WINDOW_CELLS];
        double wx2 = 0.0;
        double wy2 = 0.0;
        for (int k = 0; k < CRN_FIELD_WINDOW_CELLS; k++)
        {
            const double dx = (ix + k) * spacing - x;
            const double dy = (iy + k) * spacing - y;
            wx[k] = exp(-dx * dx * invTwoWidth2);
            wy[k] = exp(-dy * dy * invTwoWidth2);
            wx2 += wx[k] * wx[k];
            wy2 += wy[k] * wy[k];
        }
        // Independent white noise per component
        const uint64_t prefix = crnFieldMix(key ^ (0xA24BAED4963EE407ULL * (s + 1)));
        double scaleAcc = 0.0;
        for (int j = 0; j < CRN_FIELD_WINDOW_CELLS; j++)
        {
            double rowAcc = 0.0;
            for (int i = 0; i < CRN_FIELD_WINDOW_CELLS; i++)
            {
                rowAcc += wx[i] * crnFieldCell(prefix, ix + i, iy + j);
            }
            scaleAcc += wy[j] * rowAcc;
        }
        // The squared L2 norm of the separable 2D weights is the product of the 1D norms
        acc += sqrt(kWeight[s] / (wx2 * wy2)) * scaleAcc;
    }
    return static_cast<float>(acc);
}

