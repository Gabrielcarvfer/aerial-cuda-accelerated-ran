/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "sls_chan.cuh"
#include "sls_chan_crn_field.cuh"
#include "sls_table.h"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>
#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <random>

// Forward declarations of device functions
__device__ void calDistGPU(const CellParam& cellParam, const UtParam& utParam,
                          float& d_2d, float& d_3d, float& d_2d_in, float& d_2d_out,
                          float& d_3d_in, float& d_3d_out);

__device__ void calLosAngleGPU(const CellParam& cellParam, const UtParam& utParam,
                              float d_3d, float& phi_los_aod, float& phi_los_aoa,
                              float& theta_los_zod, float& theta_los_zoa);

__device__ float calLosProbGPU(Scenario scenario, float d_2d_out, float h_ut, const float force_los_prob[2], uint8_t outdoor_ind, bool is_aerial = false);

__device__ float calPLGPU(const CellParam& cellParam, const UtParam& utParam, Scenario scenario,
                         float fc, bool isLos, bool optionalPlInd, curandState* state,
                         float* h_e_state, bool is_aerial = false);

__device__ float calPenetrLosGPU(Scenario scenario, uint8_t outdoor_ind, float fc,
                                float d_2d_in, float d_2d_in_o2i,
                                uint8_t o2i_building_penetr_loss_ind,
                                uint8_t o2i_car_penetr_loss_ind, curandState* state);

__device__ float calSfStdGPU(Scenario scenario, bool isLos, bool isIndoor, float fc, float d_3d, float d_2d, float h_bs, float h_ut, bool optionalPlInd, bool is_aerial = false);

// GPU kernel to calculate link parameters. The bound keeps the registers of the CRN field
// sampling within the register file at the largest block of calLinkParamGPU (512 threads).
__global__ __launch_bounds__(512) void calLinkParamKernel(
    const CellParam* cellParams,
    const UtParam* utParams,
    const SystemLevelConfig* sysConfig,
    const SimConfig* simConfig,
    const CmnLinkParams* cmnLinkParams,
    uint64_t crnBaseKey,
    const float* corrDistLos,
    const float* corrDistNlos,
    const float* corrDistO2i,
    uint32_t nSite, uint32_t nUT, uint8_t nSectorPerSite,
    LinkParams* linkParams,
    bool updatePLAndPenetrationLoss,
    bool updateAllLSPs,
    bool updateLosState,
    curandState* curandStates,
    const uint8_t* losOverride,
    const float* linkSiteXy
)
{
    // Calculate thread index for site-UT pairs (co-sited sectors share link parameters)
    uint32_t siteIdx = blockIdx.x;
    uint32_t ueIdx = blockIdx.y * blockDim.x + threadIdx.x;
    uint32_t linkIdx = siteIdx * nUT + ueIdx;

    if (ueIdx >= nUT) return;

    // The site's first sector (sector 0) stands for the co-sited link; under
    // wraparound at the wrapped copy this terminal sees.
    CellParam site = cellParams[siteIdx * nSectorPerSite];
    if (linkSiteXy != nullptr) {
        site.loc.x = linkSiteXy[2 * linkIdx];
        site.loc.y = linkSiteXy[2 * linkIdx + 1];
    }

    // Calculate distances using the site's first sector (sector 0) for co-sited calculation
    float d_2d, d_3d, d_2d_in, d_2d_out, d_3d_in, d_3d_out;
    calDistGPU(site, utParams[ueIdx], 
               d_2d, d_3d, d_2d_in, d_2d_out, d_3d_in, d_3d_out);

    // Store distances in link parameters
    linkParams[linkIdx].d2d = d_2d;
    linkParams[linkIdx].d2d_in = d_2d_in;
    linkParams[linkIdx].d2d_out = d_2d_out;
    linkParams[linkIdx].d3d = d_3d;
    linkParams[linkIdx].d3d_in = d_3d_in;
    linkParams[linkIdx].d3d_out = d_3d_out;

    // Calculate LOS angles
    float phi_los_aod, phi_los_aoa, theta_los_zod, theta_los_zoa;
    calLosAngleGPU(site, utParams[ueIdx], d_3d,
                   phi_los_aod, phi_los_aoa, theta_los_zod, theta_los_zoa);

    // Store LOS angles in link parameters
    linkParams[linkIdx].phi_LOS_AOD = phi_los_aod;
    linkParams[linkIdx].phi_LOS_AOA = phi_los_aoa;
    linkParams[linkIdx].theta_LOS_ZOD = theta_los_zod;
    linkParams[linkIdx].theta_LOS_ZOA = theta_los_zoa;

    // Load curandState for this thread once at the beginning
    const uint32_t globalThreadId = blockIdx.x * gridDim.y * blockDim.x + 
                                   blockIdx.y * blockDim.x + 
                                   threadIdx.x;
    curandState localState = curandStates[globalThreadId];
    
    // Check if this is an aerial UE (used for LOS probability and path loss)
    bool is_aerial = (utParams[ueIdx].ue_type == UeType::AERIAL);
    
    // Calculate LOS probability and determine LOS/NLOS
    // Only regenerate LOS indicator when updateLosState is true (at start or after reset)
    // According to 3GPP TR 38.901, LOS/NLOS state should remain constant during a drop
    // For aerial UEs, use 3GPP TR 36.777 Table B-1 LOS probability
    if (updateLosState) {
        float losProb = calLosProbGPU(sysConfig->scenario, d_2d_out, utParams[ueIdx].loc.z, sysConfig->force_los_prob, utParams[ueIdx].outdoor_ind, is_aerial);
        // Preserve the random stream even when a caller overrides LOS.
        const uint8_t losDrawn = (curand_uniform(&localState) <= losProb) ? 1 : 0;
        const bool hasLosOverride =
            losOverride != nullptr && losOverride[linkIdx] != SLS_LOS_OVERRIDE_NONE;
        linkParams[linkIdx].losInd = hasLosOverride
            ? static_cast<uint8_t>(losOverride[linkIdx] != 0)
            : losDrawn;
        linkParams[linkIdx].h_e = 0.0f;  // re-arm the once-per-drop h_E draw with the LOS state
    }

    // Calculate path loss (always needed for mode 1 and 2)
    // For aerial UEs, use 3GPP TR 36.777 Table B-2 path loss models
    if (updatePLAndPenetrationLoss || updateAllLSPs) {
        float pl = calPLGPU(site, utParams[ueIdx], sysConfig->scenario,
                            simConfig->center_freq_hz / 1e9, linkParams[linkIdx].losInd,
                            sysConfig->optional_pl_ind != 0, &localState,
                            &linkParams[linkIdx].h_e, is_aerial);
        
        // Use pre-calculated O2I penetration loss from UE parameters
        // Per 3GPP TR 38.901 Section 7.4.3: O2I is UT-specifically generated, same for ALL BSs
        const float pl_pen = utParams[ueIdx].o2i_penetration_loss;
        
        // Add penetration loss to path loss
        pl += pl_pen;
#ifdef SLS_DEBUG_
        printf("linkIdx: %d, outdoor_ind: %d, fc: %f, d_2d_in: %f, o2i_building: %d, o2i_car: %d, pl: %f, pl_pen: %f\n", 
               linkIdx, utParams[ueIdx].outdoor_ind, simConfig->center_freq_hz / 1e9, d_2d_in,
               sysConfig->o2i_building_penetr_loss_ind, sysConfig->o2i_car_penetr_loss_ind, pl, pl_pen);
#endif
        linkParams[linkIdx].pathloss = pl;
    }

    // Generate LSPs (DS, ASD, ASA, SF, K, ZSD, ZSA)            
    // Get spatially correlated random numbers for each LSP
    float utX = utParams[ueIdx].loc.x;
    float utY = utParams[ueIdx].loc.y;
    uint8_t isLos = linkParams[linkIdx].losInd;
    uint8_t isO2I = (utParams[ueIdx].outdoor_ind == 0);  // 1 if indoor (O2I), 0 if outdoor
    
    // Determine the correct index for lgDS arrays based on priority:
    // O2I (indoor) has highest priority, then LOS, then NLOS
    uint8_t lspIdx = isO2I ? 2 : isLos;
    
    // Spatially correlated LSP variables of the site from the CRN fields
    // (sls_chan_crn_field.cuh); DT is the last field of each class when
    // propagation delay is enabled.
    const bool includeDeltaTau = sysConfig->enable_propagation_delay != 0;
    const float utZ = utParams[ueIdx].loc.z;

    // Create array of uncorrelated variables
    float uncorrVars[LOS_MATRIX_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Check if UE is indoor
    bool isIndoor = (utParams[ueIdx].outdoor_ind == 0);

    // For indoor UEs, always use O2I correlation regardless of LOS/NLOS
    const uint32_t crnClass = isIndoor ? CRN_CLASS_O2I : (isLos ? CRN_CLASS_LOS : CRN_CLASS_NLOS);
    const float* corrDist = isIndoor ? corrDistO2i : (isLos ? corrDistLos : corrDistNlos);
    const uint32_t region = crnFieldRegion(isIndoor, utZ);
    auto crn = [&](uint32_t lsp) {
        return crnFieldSample(crnFieldKey(crnBaseKey, siteIdx, crnClass, lsp, region), utX, utY,
                              corrDist[lsp]);
    };
    if (isIndoor || !isLos) {
        // O2I and NLOS order: SF, DS, ASD, ASA, ZSD, ZSA (no K-factor)
        uncorrVars[SF_IDX] = crn(0);
        uncorrVars[K_IDX] = 0.0f;
        uncorrVars[DS_IDX] = crn(1);
        uncorrVars[ASD_IDX] = crn(2);
        uncorrVars[ASA_IDX] = crn(3);
        uncorrVars[ZSD_IDX] = crn(4);
        uncorrVars[ZSA_IDX] = crn(5);
    } else {
        // LOS order: SF, K, DS, ASD, ASA, ZSD, ZSA
        for (int i = 0; i < LOS_MATRIX_SIZE; i++) {
            uncorrVars[i] = crn(i);
        }
    }

    float rDt = 0.0f;
    if (includeDeltaTau) {
        rDt = crn(isIndoor || !isLos ? 6 : 7);
    }
    
    // Perform matrix-vector multiplication to get correlated variables
    float corrVars[LOS_MATRIX_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    
    if (isIndoor) {
        // For indoor UEs, use O2I correlation matrix (6x6, no K-factor correlation)
        for (int i = 0; i < O2I_MATRIX_SIZE; i++) {
            for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                // Map indices to skip K-factor (O2I matrix is 6x6, LOS is 7x7)
                // O2I order: SF, DS, ASD, ASA, ZSD, ZSA (no K)
                // LOS order: SF, K,  DS, ASD, ASA, ZSD, ZSA
                const int src_i = (i >= K_IDX) ? i + 1 : i;  // Skip K index (1) in LOS array
                const int src_j = (j >= K_IDX) ? j + 1 : j;  // Skip K index (1) in LOS array
                corrVars[src_i] += cmnLinkParams->sqrtCorrMatO2i[i * O2I_MATRIX_SIZE + j] * uncorrVars[src_j];
            }
        }
    } else if (isLos) {
        // For outdoor LOS case, use all 7 variables
        for (int i = 0; i < LOS_MATRIX_SIZE; i++) {
            for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                corrVars[i] += cmnLinkParams->sqrtCorrMatLos[i * LOS_MATRIX_SIZE + j] * uncorrVars[j];
            }
        }
    } else {
        // For outdoor NLOS case, skip the K-factor (index 1)
        for (int i = 0; i < NLOS_MATRIX_SIZE; i++) {
            for (int j = 0; j <= i; j++) {  // sqrtCorrMatrix is lower triangular matrix
                // Map indices to skip K-factor (NLOS matrix is 6x6, LOS is 7x7)
                // NLOS order: SF, DS, ASD, ASA, ZSD, ZSA (no K)
                // LOS order:  SF, K,  DS, ASD, ASA, ZSD, ZSA
                const int src_i = (i >= K_IDX) ? i + 1 : i;  // Skip K index (1) in LOS array
                const int src_j = (j >= K_IDX) ? j + 1 : j;  // Skip K index (1) in LOS array
                corrVars[src_i] += cmnLinkParams->sqrtCorrMatNlos[i * NLOS_MATRIX_SIZE + j] * uncorrVars[src_j];
            }
        }
        // Set K-factor to 0 for NLOS
        corrVars[K_IDX] = 0.0f;
    }
    
    float mu, sigma;
    
    // 1. Shadow Fading (SF)
#ifdef SLS_DEBUG_
    printf("linkIdx: %d, center freq: %f, SF: %f, d_3d: %f, d_2d: %f\n", linkIdx, simConfig->center_freq_hz / 1e9, corrVars[SF_IDX], d_3d, d_2d);
    printf("uncorrVars: %f, %f, %f, %f, %f, %f, %f\n", uncorrVars[SF_IDX], uncorrVars[K_IDX], uncorrVars[DS_IDX], uncorrVars[ASD_IDX], uncorrVars[ASA_IDX], uncorrVars[ZSD_IDX], uncorrVars[ZSA_IDX]);
    printf("corrVars: %f, %f, %f, %f, %f, %f, %f\n", corrVars[SF_IDX], corrVars[K_IDX], corrVars[DS_IDX], corrVars[ASD_IDX], corrVars[ASA_IDX], corrVars[ZSD_IDX], corrVars[ZSA_IDX]);
#endif
    if (updatePLAndPenetrationLoss || updateAllLSPs) {
        linkParams[linkIdx].SF = corrVars[SF_IDX] * calSfStdGPU(sysConfig->scenario, isLos, isIndoor, simConfig->center_freq_hz, d_3d, d_2d,
                                                                cellParams[siteIdx * nSectorPerSite].loc.z, utParams[ueIdx].loc.z, sysConfig->optional_pl_ind != 0, is_aerial);
    }
    
    if (updateAllLSPs) {
        // 2. Ricean K-factor (K)
        mu = cmnLinkParams->mu_K[lspIdx];
        sigma = cmnLinkParams->sigma_K[lspIdx];
        linkParams[linkIdx].K = lspIdx == 1 ? corrVars[K_IDX] * sigma + mu : 0.0f;  // Only apply K-factor for LOS
        
        // 3. Delay Spread (DS)
        mu = cmnLinkParams->mu_lgDS[lspIdx];
        sigma = cmnLinkParams->sigma_lgDS[lspIdx];
        linkParams[linkIdx].DS = powf(10.0f, corrVars[DS_IDX] * sigma + mu + 9.0f);  // add 9.0f to convert from s to ns
    
#ifdef SLS_DEBUG_
        // Debug print CRN for DS
        printf("linkIdx: %d, DS CRN - uncorr: %f, corr: %f, mu: %f, sigma: %f, DS: %e\n", 
            linkIdx, uncorrVars[DS_IDX], corrVars[DS_IDX], mu, sigma, linkParams[linkIdx].DS);
#endif
    
        // 4. Azimuth Spread of Departure (ASD)
        mu = cmnLinkParams->mu_lgASD[lspIdx];
        sigma = cmnLinkParams->sigma_lgASD[lspIdx];
        float asd_temp = powf(10.0f, corrVars[ASD_IDX] * sigma + mu);
        linkParams[linkIdx].ASD = fminf(asd_temp, 104.0f);  // Limit to 104 degrees
        
        // 5. Azimuth Spread of Arrival (ASA)
        mu = cmnLinkParams->mu_lgASA[lspIdx];
        sigma = cmnLinkParams->sigma_lgASA[lspIdx];
        float asa_temp = powf(10.0f, corrVars[ASA_IDX] * sigma + mu);
        linkParams[linkIdx].ASA = fminf(asa_temp, 104.0f);  // Limit to 104 degrees
        
        // 6. Zenith Spread of Departure (ZSD)
        // Map to actual LSP values based on scenario and LOS/NLOS
        float h_ut = utParams[ueIdx].loc.z;
        float h_bs = cellParams[siteIdx * nSectorPerSite].loc.z;
        float lgfc = cmnLinkParams->lgfc;

        switch (sysConfig->scenario) {
            case Scenario::UMa:
                if (isLos) {  // LOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-0.5f, -2.1f * (d_2d/1000.0f) - 0.01f * (h_ut - 1.5f) + 0.75f);
                    linkParams[linkIdx].sigma_lgZSD = 0.4f;
                    linkParams[linkIdx].mu_offset_ZOD = 0.0f;
                } else {  // NLOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-0.5f, -2.1f * (d_2d/1000.0f) - 0.01f * (h_ut - 1.5f) + 0.9f);
                    linkParams[linkIdx].sigma_lgZSD = 0.49f;
                    linkParams[linkIdx].mu_offset_ZOD = 7.66f * lgfc - 5.96f - 
                        powf(10.0f, (0.208f * lgfc - 0.782f) * log10f(fmaxf(25.0f, d_2d)) + 
                        (2.03f - 0.13f * lgfc) - 0.07f * (h_ut - 1.5f));
                }
                break;
            case Scenario::UMi:
                if (isLos) {  // LOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-0.21f, -14.8f * (d_2d/1000.0f) - 0.01f * fabsf(h_ut - h_bs) + 0.83f);
                    linkParams[linkIdx].sigma_lgZSD = 0.35f;
                    linkParams[linkIdx].mu_offset_ZOD = 0.0f;
                } else {  // NLOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-0.5f, -3.1f * (d_2d/1000.0f) + 0.01f * fmaxf(h_ut - h_bs, 0.0f) + 0.2f);
                    linkParams[linkIdx].sigma_lgZSD = 0.35f;
                    linkParams[linkIdx].mu_offset_ZOD = -powf(10.0f, -1.5f * log10f(fmaxf(10.0f, d_2d)) + 3.3f);
                }
                break;
            case Scenario::RMa:
                if (isLos) {  // LOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-1.0f, -0.17f * (d_2d/1000.0f) - 0.01f * (h_ut - 1.5f) + 0.22f);
                    linkParams[linkIdx].sigma_lgZSD = 0.34f;
                    linkParams[linkIdx].mu_offset_ZOD = 0.0f;
                } else {  // NLOS
                    linkParams[linkIdx].mu_lgZSD = fmaxf(-1.0f, -0.19f * (d_2d/1000.0f) - 0.01f * (h_ut - 1.5f) + 0.28f);
                    linkParams[linkIdx].sigma_lgZSD = 0.30f;
                    linkParams[linkIdx].mu_offset_ZOD = atanf((35.0f - 3.5f)/d_2d) - atanf((35.0f - 1.5f)/d_2d);
                }
                break;
            default:
                assert(false && "Unknown scenario");
        }
        mu = linkParams[linkIdx].mu_lgZSD;
        sigma = linkParams[linkIdx].sigma_lgZSD;
        float zsd_temp = powf(10.0f, corrVars[ZSD_IDX] * sigma + mu);
        linkParams[linkIdx].ZSD = fminf(zsd_temp, 52.0f);  // Limit to 52 degrees
        
        // 7. Zenith Spread of Arrival (ZSA)
        mu = cmnLinkParams->mu_lgZSA[lspIdx];
        sigma = cmnLinkParams->sigma_lgZSA[lspIdx];
        float zsa_temp = powf(10.0f, corrVars[ZSA_IDX] * sigma + mu);
        linkParams[linkIdx].ZSA = fminf(zsa_temp, 52.0f);  // Limit to 52 degrees

        // 8. Delta Tau (Excess Delay) per 3GPP TR 38.901 Table 7.6.9-1
        if (sysConfig->enable_propagation_delay != 0) {
            if (isLos) {
                linkParams[linkIdx].delta_tau = 0.0f;
            } else {
                float mu_lg_dt, sigma_lg_dt;
                switch (sysConfig->scenario) {
                    case Scenario::UMi:  mu_lg_dt = -7.5f;  sigma_lg_dt = 0.5f;  break;
                    case Scenario::UMa:  mu_lg_dt = -7.4f;  sigma_lg_dt = 0.2f;  break;
                    case Scenario::RMa:  mu_lg_dt = -8.33f; sigma_lg_dt = 0.26f; break;
                    default:             mu_lg_dt = -7.5f;  sigma_lg_dt = 0.5f;  break;
                }
                float lg_delta_tau = mu_lg_dt + sigma_lg_dt * rDt;
                linkParams[linkIdx].delta_tau = powf(10.0f, lg_delta_tau);
            }
        } else {
            linkParams[linkIdx].delta_tau = 0.0f;
        }
    }
    
    // Store updated curandState back to global memory
    curandStates[globalThreadId] = localState;
}



// GPU helper functions
__device__ void calDistGPU(const CellParam& cellParam, const UtParam& utParam,
                          float& d_2d, float& d_3d, float& d_2d_in, float& d_2d_out,
                          float& d_3d_in, float& d_3d_out) {
    // Calculate total 2D distance
    d_2d = sqrtf(powf(cellParam.loc.x - utParam.loc.x, 2) + powf(cellParam.loc.y - utParam.loc.y, 2));
    
    // Use the pre-calculated indoor distance from UT parameters
    d_2d_in = utParam.d_2d_in;
    
    // Calculate outdoor 2D distance
    d_2d_out = d_2d - d_2d_in;
    
    // Calculate vertical distance
    float vertical_dist = cellParam.loc.z - utParam.loc.z;
    
    // Calculate all 3D distances
    d_3d = sqrtf(d_2d * d_2d + vertical_dist * vertical_dist);
    d_3d_in = (d_2d > 0.0f) ? d_3d * d_2d_in / d_2d : 0.0f;
    d_3d_out = d_3d - d_3d_in;
}

__device__ void calLosAngleGPU(const CellParam& cellParam, const UtParam& utParam,
                              float d_3d, float& phi_los_aod, float& phi_los_aoa,
                              float& theta_los_zod, float& theta_los_zoa) {
    float site2ut_x = utParam.loc.x - cellParam.loc.x;
    float site2ut_y = utParam.loc.y - cellParam.loc.y;
    
    // Calculate LOS AOD and AOA (azimuth angles)
    phi_los_aod = atan2f(site2ut_y, site2ut_x) * 180.0f / M_PI;  // Convert to degrees
    phi_los_aoa = phi_los_aod + 180.0f;  // AOA is opposite to AOD
    
    // Normalize angles to [-180, 180] range
    if (phi_los_aoa > 180.0f) {
        phi_los_aoa -= 360.0f;
    }
    
    // Calculate LOS ZOD and ZOA (zenith angles)
    float h_diff = cellParam.loc.z - utParam.loc.z;
    theta_los_zod = (M_PI - acosf(h_diff / d_3d)) * 180.0f / M_PI;  // Convert to degrees
    theta_los_zoa = 180.0f - theta_los_zod;  // ZOA is complementary to ZOD
}

__device__ float calLosProbGPU(Scenario scenario, float d_2d_out, float h_ut, const float force_los_prob[2], uint8_t outdoor_ind, bool is_aerial) {
    // Check if force_los_prob should be used instead of 3GPP calculations
    // force_los_prob[0] for indoor UTs, force_los_prob[1] for outdoor UEs
    float forced_prob = outdoor_ind ? force_los_prob[1] : force_los_prob[0];
    if (forced_prob >= 0.0f && forced_prob <= 1.0f) {
        return forced_prob;  // Use forced value instead of 3GPP calculation
    }
    
    // Use 3GPP LOS probability calculations
    // For aerial UEs: 3GPP TR 36.777 Table B-1
    // For terrestrial UEs: 3GPP TR 38.901 Table 7.4.2-1
    float losProb = 0.0f;
    
    if (is_aerial) {
        // Aerial UE LOS probability per 3GPP TR 36.777 Table B-1
        // P_LOS = 1 if d_2D <= d_1
        // P_LOS = d_1/d_2D + exp(-d_2D/p_1) * (1 - d_1/d_2D) if d_2D > d_1
        float d1 = 18.0f;
        float p1 = 1000.0f;
        
        switch (scenario) {
            case Scenario::RMa:
                if (h_ut <= 10.0f) {
                    // h_UT ≤ 10m: Use TR 38.901 RMa P_LOS (terrestrial formula)
                    if (d_2d_out <= 10.0f) {
                        losProb = 1.0f;
                    } else {
                        losProb = expf(-(d_2d_out - 10.0f) / 1000.0f);
                    }
                } else if (h_ut <= 40.0f) {
                    // 10m < h_UT ≤ 40m: Use aerial formula
                    d1 = fmaxf(1350.8f * log10f(h_ut) - 1602.0f, 18.0f);
                    p1 = fmaxf(15021.0f * log10f(h_ut) - 16053.0f, 1000.0f);
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + expf(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
                    }
                } else {
                    // h_UT > 40m: 100% LOS
                    losProb = 1.0f;
                }
                break;
            case Scenario::UMa:
                if (h_ut <= 22.5f) {
                    // h_UT ≤ 22.5m: Use TR 38.901 UMa P_LOS (terrestrial formula)
                    if (d_2d_out <= 18.0f) {
                        losProb = 1.0f;
                    } else {
                        float c_prime = h_ut <= 13.0f ? 0.0f : powf((h_ut - 13.0f) / 10.0f, 1.5f);
                        losProb = ((18.0f / d_2d_out) + expf(-d_2d_out / 63.0f) * (1.0f - 18.0f / d_2d_out)) *
                                 (1.0f + c_prime * 5.0f / 4.0f * powf(d_2d_out / 100.0f, 3.0f) * expf(-d_2d_out / 150.0f));
                    }
                } else if (h_ut <= 100.0f) {
                    // 22.5m < h_UT ≤ 100m: Use aerial formula
                    d1 = fmaxf(460.0f * log10f(h_ut) - 700.0f, 18.0f);
                    p1 = 4300.0f * log10f(h_ut) - 3800.0f;
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + expf(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
                    }
                } else {
                    // h_UT > 100m: 100% LOS
                    losProb = 1.0f;
                }
                break;
            case Scenario::UMi:
                if (h_ut <= 22.5f) {
                    // h_UT ≤ 22.5m: Use TR 38.901 UMi P_LOS (terrestrial formula)
                    if (d_2d_out <= 18.0f) {
                        losProb = 1.0f;
                    } else {
                        losProb = (18.0f / d_2d_out) + expf(-d_2d_out / 36.0f) * (1.0f - 18.0f / d_2d_out);
                    }
                } else {
                    // 22.5m < h_UT ≤ 300m: Use aerial formula
                    d1 = fmaxf(294.05f * log10f(h_ut) - 432.94f, 18.0f);
                    p1 = 233.98f * log10f(h_ut) - 0.95f;
                    if (d_2d_out <= d1) {
                        losProb = 1.0f;
                    } else {
                        losProb = (d1 / d_2d_out) + expf(-d_2d_out / p1) * (1.0f - d1 / d_2d_out);
                    }
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    } else {
        // Terrestrial UE LOS probability per 3GPP TR 38.901 Table 7.4.2-1
        switch (scenario) {
            case Scenario::UMa:
                assert(h_ut <= 23.0f && "UE height must be less than 23m for terrestrial UMa");
                if (d_2d_out <= 18.0f) {
                    losProb = 1.0f;
                } else {
                    float c_prime = h_ut <= 13.0f ? 0.0f : powf((h_ut - 13.0f) / 10.0f, 1.5f);
                    losProb = ((18.0f / d_2d_out) + expf(-d_2d_out / 63.0f) * (1.0f - 18.0f / d_2d_out)) *
                             (1.0f + c_prime * 5.0f / 4.0f * powf(d_2d_out / 100.0f, 3.0f) * expf(-d_2d_out / 150.0f));
                }
                break;
            case Scenario::UMi:
                if (d_2d_out <= 18.0f) {
                    losProb = 1.0f;
                } else {
                    losProb = (18.0f / d_2d_out) + expf(-d_2d_out / 36.0f) * (1.0f - 18.0f / d_2d_out);
                }
                break;
            case Scenario::RMa:
                if (d_2d_out <= 10.0f) {
                    losProb = 1.0f;
                } else {
                    losProb = expf(-(d_2d_out - 10.0f) / 1000.0f);
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    }
    return losProb;
}

// GPU version of UMa LOS path loss calculation (matches CPU implementation)
// h_e_state: persistent per-link effective environment height (Table 7.4.1-1 NOTE 1); the
// probabilistic h_E is drawn once per link and reused on every later PL evaluation
// (*h_e_state < 1 means "not drawn yet")
__device__ float calculateUMaLosPathlossGPU(float d_2d, float d_3d, float h_bs, float h_ut, float fc, curandState* state, float* h_e_state) {
    float d_2d_valid = fmaxf(d_2d, 10.0f);
    float g_d2d = d_2d_valid <= 18.0f ? 0.0f : 5.0f/4.0f * powf(d_2d_valid / 100.0f, 3.0f) * expf(-d_2d_valid / 150.0f);
    float c_d2d_hut = h_ut < 13.0f ? 0.0f : powf((h_ut - 13.0f) / 10.0f, 1.5f) * g_d2d;
    float prob_h_e = 1.0f / (1.0f + c_d2d_hut);
    
    float h_e;
    if (*h_e_state >= 1.0f) {
        h_e = *h_e_state;  // reuse the per-link draw (NOTE 1: h_E is drawn once per link)
    } else if (curand_uniform(state) <= prob_h_e) {
        h_e = 1.0f;  // With probability 1/(1+C(d2D, hUT))
        *h_e_state = h_e;
    } else {
        // Use random number for discrete uniform distribution. curand_uniform() returns
        // (0, 1] (unlike std::uniform_real_distribution's [0, 1)), so clamp the bucket
        // index: a draw of exactly 1.0 must not push h_e past max_h_e.
        float max_h_e = h_ut - 1.5f;
        int n_steps = (int)((max_h_e - 12.0f) / 3.0f) + 1;
        int step = (int)(curand_uniform(state) * n_steps);
        if (step >= n_steps) step = n_steps - 1;
        h_e = 12.0f + step * 3.0f;
        *h_e_state = h_e;
    }
    
    float d_bp_prime = 4.0f * (h_bs - h_e) * (h_ut - h_e) * fc * 10.0f/ 3.0f;  // fc is in GHz, fc*1e9/3e8 
    float pl1 = 28.0f + 22.0f * log10f(d_3d) + 20.0f * log10f(fc);
    float pl2 = 28.0f + 40.0f * log10f(d_3d) + 20.0f * log10f(fc) - 9.0f * log10f(d_bp_prime * d_bp_prime + powf(h_bs - h_ut, 2));
    
    return (d_2d_valid <= d_bp_prime) ? pl1 : pl2;
}

// GPU version of UMi LOS path loss calculation (matches CPU implementation)
__device__ float calculateUMiLosPathlossGPU(float d_2d, float d_3d, float h_bs, float h_ut, float fc) {
    float d_bp_prime = 4.0f * h_bs * h_ut * fc * 10.0f/ 3.0f;  // fc is in GHz, fc*1e9/3e8 = d_bp_prime
    float pl1 = 32.4f + 21.0f * log10f(d_3d) + 20.0f * log10f(fc);
    float pl2 = 32.4f + 40.0f * log10f(d_3d) + 20.0f * log10f(fc) - 9.5f * log10f(d_bp_prime * d_bp_prime + powf(h_bs - h_ut, 2));
    
    return (d_2d <= d_bp_prime) ? pl1 : pl2;
}

// GPU version of RMa LOS path loss calculation (matches CPU implementation)
__device__ float calculateRMaLosPathlossGPU(float d_2d, float d_3d, float h_bs, float h_ut, float fc) {
    float d_bp = 2.0f * M_PI * h_bs * h_ut * fc * 10.0f/ 3.0f;  // Breakpoint distance
    const float h = 5.0f;  // Average building height
    float pl1 = 20.0f * log10f(40.0f * M_PI * d_3d * fc / 3.0f) + 
                fminf(0.03f * powf(h, 1.72f), 10.0f) * log10f(d_3d) - 
                fminf(0.044f * powf(h, 1.72f), 14.77f) + 
                0.002f * log10f(h) * d_3d;
    float pl = d_2d <= d_bp ? pl1 : pl1 + 40.0f * log10f(d_3d / d_bp);
    
    return pl;
}

// ============================================================================
// Aerial UE Path Loss Functions (3GPP TR 36.777 Table B-2) - GPU versions
// Height-dependent formulas with applicability ranges
// ============================================================================

// Common term: 20*log10(40*π*fc/3) where fc is in GHz
// = 20*log10(40*π/3) + 20*log10(fc) ≈ 32.44 + 20*log10(fc)
__device__ float calcFreqTermGPU(float fc) {
    const float CONST_TERM = 32.44f;  // 20*log10(40*π/3)
    return CONST_TERM + 20.0f * log10f(fc);
}

// RMa-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 300m], d_2D ≤ 10km:
// PL = max(23.9 - 1.8*log10(h_UT), 20) * log10(d_3D) + 20*log10(40πfc/3)
__device__ float calculateRMaAvLosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range (10m, 300m]
    float n = fmaxf(23.9f - 1.8f * log10f(h_ut), 20.0f);
    return n * log10f(d_3d) + calcFreqTermGPU(fc);
}

// RMa-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 300m], d_2D ≤ 10km:
// PL = max(PL_RMa-AV-LOS, -12 + (35 - 5.3*log10(h_UT))*log10(d_3D) + 20*log10(40πfc/3))
__device__ float calculateRMaAvNlosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range (10m, 300m]
    float pl_los = calculateRMaAvLosPathlossGPU(d_3d, h_ut, fc);
    float n = 35.0f - 5.3f * log10f(h_ut);
    float pl_nlos = -12.0f + n * log10f(d_3d) + calcFreqTermGPU(fc);
    return fmaxf(pl_los, pl_nlos);
}

// UMa-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = 28.0 + 22*log10(d_3D) + 20*log10(fc)
__device__ float calculateUMaAvLosPathlossGPU(float d_3d, float fc) {
    return 28.0f + 22.0f * log10f(d_3d) + 20.0f * log10f(fc);
}

// UMa-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (10m, 100m], d_2D ≤ 4km:
// PL = -17.5 + (46 - 7*log10(h_UT))*log10(d_3D) + 20*log10(40πfc/3)
__device__ float calculateUMaAvNlosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range to avoid -inf/NaN from log10f(h_ut)
    float n = 46.0f - 7.0f * log10f(h_ut);
    return -17.5f + n * log10f(d_3d) + calcFreqTermGPU(fc);
}

// UMi-AV LOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = max{PL', 30.9 + (22.25 - 0.5*log10(h_UT))*log10(d_3D) + 20*log10(fc)}
// where PL' is free space path loss
__device__ float calculateUMiAvLosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range to avoid -inf/NaN from log10f(h_ut)
    // Free space path loss: PL' = 32.4 + 20*log10(d_3D) + 20*log10(fc)
    float pl_fspl = 32.4f + 20.0f * log10f(d_3d) + 20.0f * log10f(fc);
    float n = 22.25f - 0.5f * log10f(h_ut);
    float pl_av = 30.9f + n * log10f(d_3d) + 20.0f * log10f(fc);
    return fmaxf(pl_fspl, pl_av);
}

// UMi-AV NLOS path loss per 3GPP TR 36.777 Table B-2
// h_UT ∈ (22.5m, 300m], d_2D ≤ 4km:
// PL = max{PL_UMi-AV-LOS, 32.4 + (43.2 - 7.6*log10(h_UT))*log10(d_3D) + 20*log10(fc)}
__device__ float calculateUMiAvNlosPathlossGPU(float d_3d, float h_ut, float fc) {
    h_ut = fminf(fmaxf(h_ut, 10.001f), 300.0f);  // Clamp to valid range to avoid -inf/NaN from log10f(h_ut)
    float pl_los = calculateUMiAvLosPathlossGPU(d_3d, h_ut, fc);
    float n = 43.2f - 7.6f * log10f(h_ut);
    float pl_nlos = 32.4f + n * log10f(d_3d) + 20.0f * log10f(fc);
    return fmaxf(pl_los, pl_nlos);
}

__device__ float calPLGPU(const CellParam& cellParam, const UtParam& utParam, Scenario scenario,
                         float fc, bool isLos, bool optionalPlInd, curandState* state,
                         float* h_e_state, bool is_aerial) {
    float d_3d = sqrtf((cellParam.loc.x - utParam.loc.x)*(cellParam.loc.x - utParam.loc.x) +
                       (cellParam.loc.y - utParam.loc.y)*(cellParam.loc.y - utParam.loc.y) +
                       (cellParam.loc.z - utParam.loc.z)*(cellParam.loc.z - utParam.loc.z));
    
    float d_2d = sqrtf((cellParam.loc.x - utParam.loc.x)*(cellParam.loc.x - utParam.loc.x) +
                       (cellParam.loc.y - utParam.loc.y)*(cellParam.loc.y - utParam.loc.y));
    
    float h_bs = cellParam.loc.z;
    float h_ut = utParam.loc.z;
    if (is_aerial) {
        h_ut = fminf(fmaxf((isnan(h_ut) || h_ut <= 0.0f) ? 10.001f : h_ut, 10.001f), 300.0f);
    }
    
    float pl = 0.0f;
    
    // ========================================================================
    // 3GPP TR 36.777 Table B-2: Height-dependent path loss for aerial UEs
    // Falls back to TR 38.901 for low heights (terrestrial-like behavior)
    // ========================================================================
    
    if (isLos) {
        switch (scenario) {
            case Scenario::RMa:
                // RMa-AV LOS: h_UT ≤ 10m → terrestrial; h_UT > 10m → aerial
                if (is_aerial && h_ut > 10.0f) {
                    pl = calculateRMaAvLosPathlossGPU(d_3d, h_ut, fc);
                } else {
                    pl = calculateRMaLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc);
                }
                break;
            case Scenario::UMa:
                // UMa-AV LOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                if (is_aerial && h_ut > 22.5f) {
                    pl = calculateUMaAvLosPathlossGPU(d_3d, fc);
                } else {
                    pl = calculateUMaLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc, state, h_e_state);
                }
                break;
            case Scenario::UMi:
                // UMi-AV LOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                if (is_aerial && h_ut > 22.5f) {
                    pl = calculateUMiAvLosPathlossGPU(d_3d, h_ut, fc);
                } else {
                    pl = calculateUMiLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc);
                }
                break;
            default:
                break;
        }
    } else {
        // Table 7.4.1-1 defines the Optional NLOS model only for UMa/UMi/InH; RMa always
        // uses the standard max(PL_LOS, PL'_NLOS) even when optional_pl_ind is set
        if (optionalPlInd && scenario != Scenario::RMa) {
            // Optional NLOS formulas (simplified, not height-dependent)
            switch (scenario) {
                case Scenario::UMa:
                    pl = 32.4f + 20.0f * log10f(fc) + 30.0f * log10f(d_3d);
                    break;
                case Scenario::UMi:
                    pl = 32.4f + 20.0f * log10f(fc) + 31.9f * log10f(d_3d);
                    break;
                default:
                    break;
            }
        } else {
            // NLOS path loss per TR 36.777 Table B-2 (aerial) or TR 38.901 (terrestrial)
            switch (scenario) {
                case Scenario::RMa: {
                    // RMa-AV NLOS: h_UT ≤ 10m → terrestrial; h_UT > 10m → aerial
                    if (is_aerial && h_ut > 10.0f) {
                        pl = calculateRMaAvNlosPathlossGPU(d_3d, h_ut, fc);
                    } else {
                        float los_pl = calculateRMaLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc);
                        const float W = 20.0f;
                        const float h = 5.0f;
                        float nlos_pl = 161.04f - 7.1f * log10f(W) + 7.5f * log10f(h) - 
                                      (24.37f - 3.7f * powf(h/h_bs, 2)) * log10f(h_bs) + 
                                      (43.42f - 3.1f * log10f(h_bs)) * (log10f(d_3d) - 3.0f) + 
                                      20.0f * log10f(fc) - (3.2f * powf(log10f(11.75f * h_ut), 2) - 4.97f);
                        pl = fmaxf(los_pl, nlos_pl);
                    }
                    break;
                }
                case Scenario::UMa: {
                    // UMa-AV NLOS: h_UT <= 22.5m -> terrestrial; h_UT > 22.5m -> aerial (clamped to 100m)
                    if (is_aerial && h_ut > 22.5f) {
                        pl = calculateUMaAvNlosPathlossGPU(d_3d, fminf(h_ut, 100.0f), fc);
                    } else {
                        float los_pl = calculateUMaLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc, state, h_e_state);
                        pl = fmaxf(los_pl, 13.54f + 39.08f * log10f(d_3d) + 20.0f * log10f(fc) - 0.6f * (h_ut - 1.5f));
                    }
                    break;
                }
                case Scenario::UMi: {
                    // UMi-AV NLOS: h_UT ≤ 22.5m → terrestrial; h_UT > 22.5m → aerial
                    if (is_aerial && h_ut > 22.5f) {
                        pl = calculateUMiAvNlosPathlossGPU(d_3d, h_ut, fc);
                    } else {
                        float los_pl = calculateUMiLosPathlossGPU(d_2d, d_3d, h_bs, h_ut, fc);
                        pl = fmaxf(los_pl, 35.3f * log10f(d_3d) + 22.4f + 21.3f * log10f(fc) - 0.3f * (h_ut - 1.5f));
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
    return pl;
}

__device__ float calPenetrLosGPU(Scenario scenario, uint8_t outdoor_ind, float fc,
                                float d_2d_in, float d_2d_in_o2i,
                                uint8_t o2i_building_penetr_loss_ind,
                                uint8_t o2i_car_penetr_loss_ind, curandState* state) {
    float pl_pen = 0.0f;
    float L_glass, L_concreate, L_IRRglass;
    float pl_tw;
    
    if (!outdoor_ind) {
            switch (scenario) {
                case Scenario::UMa:
                case Scenario::UMi: {
                // Building penetration loss according to 7.4.3.1
                if (o2i_building_penetr_loss_ind == LEGACY_O2I_BUILDING_PENETR_LOSS_IND &&
                    fc * 1e9F < LEGACY_O2I_MAX_FREQUENCY_HZ) {
                    // Backward-compatible TR 36.873 model (Table 7.4.3-3).
                    {
                        float pl_tw = 20.0f;
                        float pl_in = 0.5f * d_2d_in_o2i;
                        pl_pen = pl_tw + pl_in;  // sigma_p = 0, no need to generate additional random variable
                    }
                } else {
                    // Use Table 7.4.3-2 for indicators 0-3 at every supported frequency.
                    // The host path rejects indicator 4 at >= 6 GHz before this kernel can launch.
                    switch (o2i_building_penetr_loss_ind) {
                        case 0:  // No penetration loss
                            pl_pen = 0.0f;
                            break;
                        case 1:  // Low-loss building
                            L_glass = 2.0f + 0.2f * fc;
                            L_concreate = 5.0f + 4.0f * fc;
                            pl_tw = 5.0f - 10.0f * log10f(0.3f * powf(10.0f, -0.1f * L_glass) + 0.7f * powf(10.0f, -0.1f * L_concreate));
                            pl_pen = pl_tw + 0.5f * d_2d_in + curand_normal(state) * 4.4f;
                            break;
                        case 2:  // 50% low-loss, 50% high-loss building
                            if (curand_uniform(state) < 0.5f) {
                                // Low-loss building
                                L_glass = 2.0f + 0.2f * fc;
                                L_concreate = 5.0f + 4.0f * fc;
                                pl_tw = 5.0f - 10.0f * log10f(0.3f * powf(10.0f, -0.1f * L_glass) + 0.7f * powf(10.0f, -0.1f * L_concreate));
                                pl_pen = pl_tw + 0.5f * d_2d_in + curand_normal(state) * 4.4f;
                            } else {
                                // High-loss building
                                #ifdef SLS_38901_REL18_PARAM
                                L_IRRglass = 23.0f + 0.3f * fc;   // Table 7.4.3-1 (Rel-18)
#else
                                L_IRRglass = 25.4f + 0.11f * fc;  // Table 7.4.3-1 (Rel-19, NOTE 2)
#endif
                                L_concreate = 5.0f + 4.0f * fc;    
                                pl_tw = 5.0f - 10.0f * log10f(0.7f * powf(10.0f, -0.1f * L_IRRglass) + 0.3f * powf(10.0f, -0.1f * L_concreate));
                                pl_pen = pl_tw + 0.5f * d_2d_in + curand_normal(state) * 6.5f;
                            }
                            break;
                        case 3:  // 100% high-loss building
                            #ifdef SLS_38901_REL18_PARAM
                                L_IRRglass = 23.0f + 0.3f * fc;   // Table 7.4.3-1 (Rel-18)
#else
                                L_IRRglass = 25.4f + 0.11f * fc;  // Table 7.4.3-1 (Rel-19, NOTE 2)
#endif
                            L_concreate = 5.0f + 4.0f * fc;    
                            pl_tw = 5.0f - 10.0f * log10f(0.7f * powf(10.0f, -0.1f * L_IRRglass) + 0.3f * powf(10.0f, -0.1f * L_concreate));
                            pl_pen = pl_tw + 0.5f * d_2d_in + curand_normal(state) * 6.5f;
                            break;
                        default:
                            // Unknown penetration loss index for UMa/UMi
                            break;
                    }
                }
                break;
            }
            case Scenario::RMa: {
                // Car penetration loss according to 7.4.3.2
                switch (o2i_car_penetr_loss_ind) {
                    case 0:  // No penetration loss
                        pl_pen = 0.0f;
                        break;
                    case 1:  // Low-loss building
                        L_glass = 2.0f + 0.2f * fc;
                        L_concreate = 5.0f + 4.0f * fc;
                        pl_tw = 5.0f - 10.0f * log10f(0.3f * powf(10.0f, -0.1f * L_glass) + 0.7f * powf(10.0f, -0.1f * L_concreate));
                        pl_pen = pl_tw + 0.5f * d_2d_in + curand_normal(state) * 4.4f;
                        break;
                    default:
                        // Unknown penetration loss index for RMa
                        break;
                }
                break;
            }
            default:
                // Unknown scenario
                break;
        }
    }
    else if (scenario == Scenario::RMa) {
        switch (o2i_car_penetr_loss_ind) {
            case 0:
                pl_pen = 0.0f;
                break;
            case 1:  // basic car penetration loss
                pl_pen = curand_normal(state) * 5.0f + 9.0f;
                // Note: frequency check (fc > 0.6e9f && fc <= 60e9f) should be done but omitted for GPU
                break;
            case 2:  // 50% basic, 50% metallized car penetration loss
                if (curand_uniform(state) < 0.5f) {
                    // Basic car penetration loss
                    pl_pen = curand_normal(state) * 5.0f + 9.0f;
                } else {
                    // Metallized car window penetration loss
                    pl_pen = curand_normal(state) * 20.0f + 9.0f;
                }
                // Note: frequency check (fc > 0.6e9f && fc <= 60e9f) should be done but omitted for GPU
                break;
            case 3:  // 100% metallized car window penetration loss
                pl_pen = curand_normal(state) * 20.0f + 9.0f;
                // Note: frequency check (fc > 0.6e9f && fc <= 60e9f) should be done but omitted for GPU
                break;
            default:
                // Unknown penetration loss index for RMa
                break;
        }
    }
    
    return pl_pen;
}

__device__ float calSfStdGPU(Scenario scenario, bool isLos, bool isIndoor, float fc, float d_3d, float d_2d,
                             float h_bs, float h_ut, bool optionalPlInd, bool is_aerial) {
    // O2I links use the sigma_SF of the O2I column (Table 7.5-6 / Table 7.4.3-2,-3): 7 dB for
    // UMa/UMi regardless of the outdoor-segment LOS state (RMa keeps 8 dB). O2I takes
    // precedence over the aerial branch below; the two cannot co-occur (aerial UTs are
    // outdoor by construction).
    assert(!(isIndoor && is_aerial));
    if (isIndoor && (scenario == Scenario::UMa || scenario == Scenario::UMi)) {
        return 7.0f;
    }
    if (isIndoor && scenario == Scenario::RMa) {
        return 8.0f;
    }
    if (is_aerial) {
        h_ut = fminf(fmaxf((isnan(h_ut) || h_ut <= 0.0f) ? 10.001f : h_ut, 10.001f), 300.0f);
    }
    float sf_std = 0.0f;
    if (isLos) {
        switch (scenario) {
            case Scenario::UMa:
                // 3GPP TR 36.777 Table B-3: UMa-AV LOS for h_UT > 22.5m,
                // else Table 7.4.1-1 of TR 38.901 (matches CPU calSfStd)
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 4.64f * expf(-0.0066f * h_ut);
                } else {
                    sf_std = 4.0f;  // Table 7.4.1-1 UMa LOS
                }
                break;
            case Scenario::UMi:
                // 3GPP TR 36.777 Table B-3: UMi-AV LOS for h_UT > 22.5m
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = fmaxf(5.0f * expf(-0.01f * h_ut), 2.0f);
                } else {
                    sf_std = 4.0f;  // Table 7.4.1-1 UMi LOS
                }
                break;
            case Scenario::RMa: {
                // 3GPP TR 36.777 Table B-3: RMa-AV LOS for h_UT > 10m
                if (is_aerial && h_ut > 10.0f) {
                    sf_std = 4.2f * expf(-0.0046f * h_ut);
                } else {
                    float d_bp = 2 * M_PI * h_bs * h_ut * fc / 3.0e8f;  // fc in Hz, matches CPU calSfStd
                    sf_std = d_2d <= d_bp ? 4.0f : 6.0f;
                }
                break;
            }
            default:
                assert(false && "Unknown scenario");
                break;
        }
    } else {
        switch (scenario) {
            case Scenario::UMa:
                // 3GPP TR 36.777 Table B-3: UMa-AV NLOS for h_UT > 22.5m
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 6.0f;
                } else {
                    sf_std = optionalPlInd ? 7.8f : 6.0f;  // Table 7.4.1-1 UMa NLOS
                }
                break;
            case Scenario::UMi:
                // 3GPP TR 36.777 Table B-3: UMi-AV NLOS for h_UT > 22.5m
                if (is_aerial && h_ut > 22.5f) {
                    sf_std = 8.0f;
                } else {
                    sf_std = optionalPlInd ? 8.2f : 7.82f;  // Table 7.4.1-1 UMi NLOS
                }
                break;
            case Scenario::RMa:
                // 3GPP TR 36.777 Table B-3: RMa-AV NLOS for h_UT > 10m
                if (is_aerial && h_ut > 10.0f) {
                    sf_std = 6.0f;
                } else {
                    sf_std = 8.0f;
                }
                break;
            default:
                assert(false && "Unknown scenario");
                break;
        }
    }
    return sf_std;
}

template <typename Tscalar, typename Tcomplex>
void slsChan<Tscalar, Tcomplex>::initializeLargeScaleGpuKernels()
{
    CHECK_CUDAERROR(cudaGetFuncBySymbol(
        &m_calLinkParamFunction, reinterpret_cast<const void*>(calLinkParamKernel)));
}

// Host function to launch the GPU kernel
template <typename Tscalar, typename Tcomplex>
void slsChan<Tscalar, Tcomplex>::calLinkParamGPU()
{
    if (m_d_corrDistLos == nullptr || m_d_corrDistNlos == nullptr || m_d_corrDistO2i == nullptr) {
        throw std::runtime_error("calLinkParamGPU requires generateCRNGPU to run first");
    }

    // Update data on pre-allocated GPU memory
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_cmnLinkParams), &m_cmnLinkParams,
        sizeof(CmnLinkParams), m_strm));
    CHECK_CURESULT(cuStreamSynchronize(m_strm));

    // Launch kernel
    const uint32_t maxThreadsPerBlock = 512;
    const uint32_t threadsPerBlock = std::min(maxThreadsPerBlock, m_topology.nUT);
    const uint32_t numBlocks = (m_topology.nUT + threadsPerBlock - 1) / threadsPerBlock;
    
    dim3 blockDim(threadsPerBlock);
    // Use nSite for link parameter calculation (co-sited sectors share link parameters)
    dim3 gridDim(m_topology.nSite, numBlocks);
    
#ifdef SLS_DEBUG_
    // Debug print kernel launch parameters
    printf("DEBUG: Launching calLinkParamKernel with:\n");
    printf("  Grid: (%d, %d, %d)\n", gridDim.x, gridDim.y, gridDim.z);
    printf("  Block: (%d, %d, %d)\n", blockDim.x, blockDim.y, blockDim.z);
    printf("  nLinks: %u, seed: %u\n", m_topology.nSite * m_topology.nUT, m_randSeed);
#endif

    // Driver launches copy each argument using the kernel parameter's size;
    // keep the host object type identical to calLinkParamKernel's uint8_t.
    if (m_topology.n_sector_per_site > std::numeric_limits<uint8_t>::max()) {
        throw std::overflow_error("n_sector_per_site does not fit the kernel uint8_t parameter");
    }
    uint8_t nSectorPerSite = static_cast<uint8_t>(m_topology.n_sector_per_site);

    // A topology change invalidates an override indexed by the old link list.
    if (!m_losOverride.empty() && m_losOverride.size() != m_linkParams.size()) {
        std::fprintf(
            stderr,
            "LOS override has %zu entries but the active link list has %zu; disabling it\n",
            m_losOverride.size(), m_linkParams.size());
        clearLosOverride();
    }

    // Upload only when the host override changes. Allocation and copies happen
    // before the kernel launch and use the caller-owned stream.
    if (m_losOverrideDirty) {
        if (!m_losOverride.empty()) {
            if (m_d_losOverride == nullptr ||
                m_losOverrideCapacity != m_linkParams.size()) {
                if (m_d_losOverride != nullptr) {
                    CHECK_CURESULT(cuMemFree(
                        reinterpret_cast<CUdeviceptr>(m_d_losOverride)));
                    m_d_losOverride = nullptr;
                    m_losOverrideCapacity = 0;
                }
                CUdeviceptr losOverrideAllocation{};
                CHECK_CURESULT(cuMemAlloc(
                    &losOverrideAllocation,
                    m_linkParams.size() * sizeof(uint8_t)));
                m_d_losOverride = reinterpret_cast<uint8_t*>(losOverrideAllocation);
                m_losOverrideCapacity = m_linkParams.size();
            }
            CHECK_CURESULT(cuMemcpyHtoDAsync(
                reinterpret_cast<CUdeviceptr>(m_d_losOverride),
                m_losOverride.data(),
                m_linkParams.size() * sizeof(uint8_t),
                m_strm));
        }
        m_losOverrideDirty = false;
    }
    const uint8_t* deviceLosOverride =
        m_losOverride.empty() ? nullptr : m_d_losOverride;

    // Per-link site positions (wraparound): same lifecycle as the LOS override.
    if (!m_linkSiteXy.empty() && m_linkSiteXy.size() != 2 * m_linkParams.size()) {
        std::fprintf(stderr,
                     "link site positions have %zu entries but the active link list has %zu; "
                     "disabling them\n",
                     m_linkSiteXy.size() / 2, m_linkParams.size());
        m_linkSiteXy.clear();
        m_linkSiteXyDirty = false;
    }
    if (m_linkSiteXyDirty) {
        if (!m_linkSiteXy.empty()) {
            if (m_d_linkSiteXy == nullptr || m_linkSiteXyCapacity != m_linkParams.size()) {
                if (m_d_linkSiteXy != nullptr) {
                    CHECK_CURESULT(cuMemFree(reinterpret_cast<CUdeviceptr>(m_d_linkSiteXy)));
                    m_d_linkSiteXy = nullptr;
                    m_linkSiteXyCapacity = 0;
                }
                CUdeviceptr allocation{};
                CHECK_CURESULT(cuMemAlloc(&allocation, m_linkSiteXy.size() * sizeof(float)));
                m_d_linkSiteXy = reinterpret_cast<float*>(allocation);
                m_linkSiteXyCapacity = m_linkParams.size();
            }
            CHECK_CURESULT(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(m_d_linkSiteXy),
                                             m_linkSiteXy.data(),
                                             m_linkSiteXy.size() * sizeof(float),
                                             m_strm));
        }
        m_linkSiteXyDirty = false;
    }
    const float* deviceLinkSiteXy = m_linkSiteXy.empty() ? nullptr : m_d_linkSiteXy;

    void* kernelArgs[] = {
        &m_d_cellParams, &m_d_utParams, &m_d_sysConfig, &m_d_simConfig,
        &m_d_cmnLinkParams, &m_crnBaseKey, &m_d_corrDistLos, &m_d_corrDistNlos, &m_d_corrDistO2i,
        &m_topology.nSite, &m_topology.nUT, &nSectorPerSite,
        &m_d_linkParams, &m_updatePLAndPenetrationLoss, &m_updateAllLSPs,
        &m_updateLosState, &m_d_curandStates, &deviceLosOverride, &deviceLinkSiteXy};
    CHECK_CURESULT(cuLaunchKernel(
        m_calLinkParamFunction,
        gridDim.x, gridDim.y, gridDim.z,
        blockDim.x, blockDim.y, blockDim.z,
        0, m_strm, kernelArgs, nullptr));
    CHECK_CURESULT(cuStreamSynchronize(m_strm));
    
    // After first call with LOS state generation, set flag to false
    // This ensures LOS state remains constant during the simulation run
    m_updateLosState = false;

    // Copy results back to host
    CHECK_CURESULT(cuMemcpyDtoHAsync(
        m_linkParams.data(), reinterpret_cast<CUdeviceptr>(m_d_linkParams),
        m_linkParams.size() * sizeof(LinkParams), m_strm));
    CHECK_CURESULT(cuStreamSynchronize(m_strm));
}

// Host function to generate CRN on GPU (following CPU reference)
// Generate Common Random Numbers for correlated LSP generation
template <typename Tscalar, typename Tcomplex>
void slsChan<Tscalar, Tcomplex>::generateCRNGPU() {
#ifdef SLS_DEBUG_
    printf("DEBUG: Starting proper CRN generation with correlation distances from sls_table.h\n");
#endif
    
    // Select appropriate correlation distances based on scenario from sls_table.h
    const CorrDist* corr_dist_los;
    const CorrDist* corr_dist_nlos;
    const CorrDist* corr_dist_o2i;
    const bool includeDeltaTau = m_sysConfig->enable_propagation_delay != 0;
    
    switch (m_sysConfig->scenario) {
        case scenario_t::UMa:
            corr_dist_los = &CORR_DIST_UMA_LOS;
            corr_dist_nlos = &CORR_DIST_UMA_NLOS;
            corr_dist_o2i = &CORR_DIST_UMA_O2I;
#ifdef SLS_DEBUG_
            printf("DEBUG: Using UMa correlation distances\n");
#endif
            break;
        case scenario_t::UMi:
            corr_dist_los = &CORR_DIST_UMI_LOS;
            corr_dist_nlos = &CORR_DIST_UMI_NLOS;
            corr_dist_o2i = &CORR_DIST_UMI_O2I;
#ifdef SLS_DEBUG_
            printf("DEBUG: Using UMi correlation distances\n");
#endif
            break;
        case scenario_t::RMa:
            corr_dist_los = &CORR_DIST_RMA_LOS;
            corr_dist_nlos = &CORR_DIST_RMA_NLOS;
            corr_dist_o2i = &CORR_DIST_RMA_O2I;
#ifdef SLS_DEBUG_
            printf("DEBUG: Using RMa correlation distances\n");
#endif
            break;
        default:
            printf("ERROR: Unknown scenario\n");
            return;
    }
    
    // Allocate correlation distance arrays
    if (m_d_corrDistLos == nullptr) {
        CUdeviceptr allocation{};
        CHECK_CURESULT(cuMemAlloc(&allocation, m_nCrnLosLsp * sizeof(float)));
        m_d_corrDistLos = reinterpret_cast<float*>(allocation);
    }
    if (m_d_corrDistNlos == nullptr) {
        CUdeviceptr allocation{};
        CHECK_CURESULT(cuMemAlloc(&allocation, m_nCrnNlosLsp * sizeof(float)));
        m_d_corrDistNlos = reinterpret_cast<float*>(allocation);
    }
    if (m_d_corrDistO2i == nullptr) {
        CUdeviceptr allocation{};
        CHECK_CURESULT(cuMemAlloc(&allocation, m_nCrnO2iLsp * sizeof(float)));
        m_d_corrDistO2i = reinterpret_cast<float*>(allocation);
    }
    
    // Set correlation distances for LOS case [SF, K, DS, ASD, ASA, ZSD, ZSA]
    std::vector<float> losCorr = {
        corr_dist_los->sf,
        corr_dist_los->k,
        corr_dist_los->ds,
        corr_dist_los->asd,
        corr_dist_los->asa,
        corr_dist_los->zsd,
        corr_dist_los->zsa
    };
    if (includeDeltaTau) {
        losCorr.push_back(corr_dist_los->dt);
    }
    
    // Set correlation distances for NLOS case [SF, DS, ASD, ASA, ZSD, ZSA] (no K)
    std::vector<float> nlosCorr = {
        corr_dist_nlos->sf,
        corr_dist_nlos->ds,
        corr_dist_nlos->asd,
        corr_dist_nlos->asa,
        corr_dist_nlos->zsd,
        corr_dist_nlos->zsa
    };
    if (includeDeltaTau) {
        nlosCorr.push_back(corr_dist_nlos->dt);
    }
    
    // Set correlation distances for O2I case [SF, DS, ASD, ASA, ZSD, ZSA] (no K)
    std::vector<float> o2iCorr = {
        corr_dist_o2i->sf,
        corr_dist_o2i->ds,
        corr_dist_o2i->asd,
        corr_dist_o2i->asa,
        corr_dist_o2i->zsd,
        corr_dist_o2i->zsa
    };
    if (includeDeltaTau) {
        o2iCorr.push_back(corr_dist_o2i->dt);
    }
    
    // Copy correlation distances to GPU memory
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_corrDistLos), losCorr.data(),
        losCorr.size() * sizeof(float), m_strm));
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_corrDistNlos), nlosCorr.data(),
        nlosCorr.size() * sizeof(float), m_strm));
    CHECK_CURESULT(cuMemcpyHtoDAsync(
        reinterpret_cast<CUdeviceptr>(m_d_corrDistO2i), o2iCorr.data(),
        o2iCorr.size() * sizeof(float), m_strm));
    
#ifdef SLS_DEBUG_
    printf("DEBUG: LOS correlation distances: SF=%.1f, K=%.1f, DS=%.1f, ASD=%.1f, ASA=%.1f, ZSD=%.1f, ZSA=%.1f\n",
           losCorr[0], losCorr[1], losCorr[2], losCorr[3], losCorr[4], losCorr[5], losCorr[6]);
    printf("DEBUG: NLOS correlation distances: SF=%.1f, DS=%.1f, ASD=%.1f, ASA=%.1f, ZSD=%.1f, ZSA=%.1f\n",
           nlosCorr[0], nlosCorr[1], nlosCorr[2], nlosCorr[3], nlosCorr[4], nlosCorr[5]);
    printf("DEBUG: O2I correlation distances: SF=%.1f, DS=%.1f, ASD=%.1f, ASA=%.1f, ZSD=%.1f, ZSA=%.1f\n",
           o2iCorr[0], o2iCorr[1], o2iCorr[2], o2iCorr[3], o2iCorr[4], o2iCorr[5]);
#endif
    
    // Host copy for the CPU paths (ISAC) and the key of the fields of the new drop
    std::copy(losCorr.begin(), losCorr.end(), m_crnCorrDist[CRN_CLASS_LOS]);
    std::copy(nlosCorr.begin(), nlosCorr.end(), m_crnCorrDist[CRN_CLASS_NLOS]);
    std::copy(o2iCorr.begin(), o2iCorr.end(), m_crnCorrDist[CRN_CLASS_O2I]);
    m_crnBaseKey = crnFieldBaseKey(m_randSeed, m_crnGeneration++);

    // The host vectors must outlive the asynchronous copies
    CHECK_CURESULT(cuStreamSynchronize(m_strm));
}

// Explicit template instantiations
template class slsChan<float, float2>;
