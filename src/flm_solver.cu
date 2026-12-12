// Dual-backend (C++17 CPU and CUDA GPU) finite-lattice ISAP transfer-matrix solver
// Compile for CPU (macOS / Linux):
//   clang++ -x c++ -std=c++17 -O3 src/flm_solver.cu -o build/flm_solver_cpu
// Compile for NVIDIA GPU (L20 sm_89):
//   nvcc -std=c++17 -O3 -arch=sm_89 src/flm_solver.cu -o build/flm_solver_gpu

#include "mont64.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(err__));                  \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)
#endif

[[maybe_unused]] static constexpr uint64_t EMPTY_KEY = 0xFFFFFFFFFFFFFFFFULL;
[[maybe_unused]] static constexpr uint32_t UNSET_VAL = 0xFFFFFFFFU;

#pragma pack(push, 1)
struct StepMeta {
    uint8_t pos;
    uint8_t d_in;
    uint8_t d_out;
    uint8_t F_after;
    uint8_t num_uniq_targets;
    uint8_t pad[3];
    uint8_t target_id[32];
    uint8_t fut_sub_deg[32];
    uint16_t dist_mat[32][32];
};
#pragma pack(pop)

static_assert(sizeof(StepMeta) == 8 + 32 + 32 + 2048, "StepMeta binary layout mismatch");

struct EvalPoint {
    Mont64 mont;
    uint64_t u_raw;
    uint64_t u_pow_mont[8]; // (u^c * 2^64) mod p for c = 0..7
};

struct TransitionOut {
    uint64_t cst;
    uint16_t delta_n;
    uint16_t max_allow;
    uint8_t contacts;
};

FLM_HD uint64_t splitmix64(uint64_t k) {
    uint64_t z = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

FLM_HD int deg_to_slot(int deg, int min_n, int even_only) {
    return even_only ? ((deg - min_n) >> 1) : (deg - min_n);
}

FLM_HD int num_deg_slots(int min_n, int max_allow, int even_only) {
    if (min_n > max_allow) return 0;
    return even_only ? (((max_allow - min_n) >> 1) + 1) : (max_allow - min_n + 1);
}

FLM_HD uint64_t splice_state(uint64_t st, int pos, int d_in, int d_out, uint64_t out_bits) {
    uint64_t low_mask = (pos == 0) ? 0ULL : ((1ULL << (2 * pos)) - 1ULL);
    uint64_t low = st & low_mask;
    uint64_t high = st >> (2 * (pos + d_in));
    return low | (out_bits << (2 * pos)) | (high << (2 * (pos + d_out)));
}

FLM_HD int find_matching_partner(uint64_t st, int F_before, int idx) {
    uint64_t val = (st >> (2 * idx)) & 3ULL;
    if (val == 1ULL) {
        int depth = 1;
        for (int j = idx + 1; j < F_before; ++j) {
            uint64_t vj = (st >> (2 * j)) & 3ULL;
            if (vj == 1ULL) ++depth;
            else if (vj == 2ULL) {
                if (--depth == 0) return j;
            }
        }
    } else if (val == 2ULL) {
        int depth = 1;
        for (int j = idx - 1; j >= 0; --j) {
            uint64_t vj = (st >> (2 * j)) & 3ULL;
            if (vj == 2ULL) ++depth;
            else if (vj == 1ULL) {
                if (--depth == 0) return j;
            }
        }
    }
    return -1;
}

FLM_HD bool super_canonicalize(
    uint64_t st,
    int cand_min_d,
    int max_n,
    const StepMeta& step,
    uint64_t& out_cst,
    int& out_n_rem
) {
    const int F = step.F_after;
    uint8_t bond_slots[32];
    uint8_t target_bonds[32];
    for (int i = 0; i < step.num_uniq_targets; ++i) target_bonds[i] = 0;

    int nb = 0;
    bool has_3 = false;
    for (int i = 0; i < F; ++i) {
        uint64_t v = (st >> (2 * i)) & 3ULL;
        if (v == 1ULL || v == 2ULL) {
            bond_slots[nb++] = static_cast<uint8_t>(i);
            uint8_t tid = step.target_id[i];
            target_bonds[tid]++;
        } else if (v == 3ULL) {
            has_3 = true;
        }
    }

    if (nb == 0) {
        out_cst = 0ULL;
        out_n_rem = 0;
        return true;
    }

    for (int r = 0; r < nb; ++r) {
        uint8_t tid = step.target_id[bond_slots[r]];
        if (target_bonds[tid] > 2 || int(target_bonds[tid]) + int(step.fut_sub_deg[tid]) < 2) {
            return false;
        }
    }

    int n_rem = 0;
    if (nb == 2) {
        uint8_t u0 = step.target_id[bond_slots[0]];
        uint8_t u1 = step.target_id[bond_slots[1]];
        n_rem = step.dist_mat[u0][u1];
        if (n_rem >= 9999 || cand_min_d + n_rem > max_n) return false;
    } else {
        uint8_t stack[16];
        uint8_t partner_r[32];
        int sp = 0;
        for (int r = 0; r < nb; ++r) {
            int idx = bond_slots[r];
            uint64_t v = (st >> (2 * idx)) & 3ULL;
            if (v == 1ULL) {
                stack[sp++] = static_cast<uint8_t>(r);
            } else {
                uint8_t pr = stack[--sp];
                partner_r[pr] = static_cast<uint8_t>(r);
                partner_r[r] = pr;
            }
        }
        int total_lb = 0;
        for (int r = 0; r < nb; ++r) {
            uint8_t ur = step.target_id[bond_slots[r]];
            uint8_t pr = partner_r[r];
            int best = 9999;
            for (int s = 0; s < nb; ++s) {
                if (s != r && s != pr) {
                    int d = step.dist_mat[ur][step.target_id[bond_slots[s]]];
                    if (d < best) best = d;
                }
            }
            if (best >= 9999) return false;
            total_lb += best;
        }
        n_rem = (total_lb + 1) >> 1;
        if (cand_min_d + n_rem > max_n) return false;
    }

    if (has_3) {
        for (int j = 0; j < F; ++j) {
            if (((st >> (2 * j)) & 3ULL) == 3ULL) {
                uint8_t w = step.target_id[j];
                bool dead = false;
                if (int(target_bonds[w]) + int(step.fut_sub_deg[w]) < 2) {
                    dead = true;
                } else {
                    int d1 = 9999, d2 = 9999;
                    for (int r = 0; r < nb; ++r) {
                        int d = step.dist_mat[w][step.target_id[bond_slots[r]]];
                        if (d < d1) {
                            d2 = d1;
                            d1 = d;
                        } else if (d < d2) {
                            d2 = d;
                        }
                    }
                    if (cand_min_d + d1 + d2 > max_n) {
                        dead = true;
                    }
                }
                if (dead) {
                    st &= ~(3ULL << (2 * j));
                }
            }
        }
    }

    out_cst = st;
    out_n_rem = n_rem;
    return true;
}

FLM_HD void enumerate_transitions(
    uint64_t st,
    int min_d_in,
    int max_n,
    int F_before,
    const StepMeta& step,
    TransitionOut out_list[16],
    int& out_cnt,
    int& closed_contacts
) {
    out_cnt = 0;
    closed_contacts = -1;

    const int pos = step.pos;
    const int d_in = step.d_in;
    const int d_out = step.d_out;
    const int total_deg = d_in + d_out;

    int num_in_bonds = 0;
    int k1 = -1, k2 = -1;
    uint64_t v1 = 0, v2 = 0;
    int extra_contacts = 0;

    for (int k = 0; k < d_in; ++k) {
        uint64_t v = (st >> (2 * (pos + k))) & 3ULL;
        if (v == 1ULL || v == 2ULL) {
            if (num_in_bonds == 0) { k1 = k; v1 = v; }
            else if (num_in_bonds == 1) { k2 = k; v2 = v; }
            ++num_in_bonds;
        } else if (v == 3ULL) {
            ++extra_contacts;
        }
    }

    // Option 0: v_t is unvisited
    if (num_in_bonds == 0) {
        uint64_t new_st = splice_state(st, pos, d_in, d_out, 0ULL);
        uint64_t cst;
        int n_rem;
        if (super_canonicalize(new_st, min_d_in, max_n, step, cst, n_rem)) {
            out_list[out_cnt++] = TransitionOut{cst, 0, static_cast<uint16_t>(max_n - n_rem), 0};
        }
    }

    // Option 1: v_t is visited
    if (num_in_bonds > 2 || total_deg < 2) return;

    const uint64_t all3 = (d_out == 0) ? 0ULL : ((1ULL << (2 * d_out)) - 1ULL);

    if (num_in_bonds == 0) {
        if (d_out >= 2 && min_d_in + 2 <= max_n) {
            for (int a = 0; a < d_out; ++a) {
                for (int b = a + 1; b < d_out; ++b) {
                    uint64_t out_bits = all3;
                    out_bits = (out_bits & ~(3ULL << (2 * a))) | (1ULL << (2 * a));
                    out_bits = (out_bits & ~(3ULL << (2 * b))) | (2ULL << (2 * b));
                    uint64_t new_st = splice_state(st, pos, d_in, d_out, out_bits);
                    uint64_t cst;
                    int n_rem;
                    if (super_canonicalize(new_st, min_d_in + 2, max_n, step, cst, n_rem)) {
                        out_list[out_cnt++] = TransitionOut{
                            cst, 2, static_cast<uint16_t>(max_n - n_rem), static_cast<uint8_t>(extra_contacts)
                        };
                    }
                }
            }
        }
    } else if (num_in_bonds == 1) {
        if (d_out >= 1 && min_d_in + 1 <= max_n) {
            for (int a = 0; a < d_out; ++a) {
                uint64_t out_bits = (all3 & ~(3ULL << (2 * a))) | (v1 << (2 * a));
                uint64_t new_st = splice_state(st, pos, d_in, d_out, out_bits);
                uint64_t cst;
                int n_rem;
                if (super_canonicalize(new_st, min_d_in + 1, max_n, step, cst, n_rem)) {
                    out_list[out_cnt++] = TransitionOut{
                        cst, 1, static_cast<uint16_t>(max_n - n_rem), static_cast<uint8_t>(extra_contacts)
                    };
                }
            }
        }
    } else if (num_in_bonds == 2) {
        int idx1 = pos + k1;
        int idx2 = pos + k2;
        if (v1 == 1ULL && v2 == 2ULL) {
            int total_bonds = 0;
            for (int i = 0; i < F_before; ++i) {
                uint64_t vv = (st >> (2 * i)) & 3ULL;
                if (vv == 1ULL || vv == 2ULL) ++total_bonds;
            }
            if (total_bonds == 2) {
                closed_contacts = extra_contacts;
            }
        } else if (v1 == 2ULL && v2 == 1ULL) {
            uint64_t new_st = splice_state(st, pos, d_in, d_out, all3);
            uint64_t cst;
            int n_rem;
            if (super_canonicalize(new_st, min_d_in, max_n, step, cst, n_rem)) {
                out_list[out_cnt++] = TransitionOut{
                    cst, 0, static_cast<uint16_t>(max_n - n_rem), static_cast<uint8_t>(extra_contacts)
                };
            }
        } else if (v1 == 1ULL && v2 == 1ULL) {
            int p2 = find_matching_partner(st, F_before, idx2);
            uint64_t st_mod = (st & ~(3ULL << (2 * p2))) | (1ULL << (2 * p2));
            uint64_t new_st = splice_state(st_mod, pos, d_in, d_out, all3);
            uint64_t cst;
            int n_rem;
            if (super_canonicalize(new_st, min_d_in, max_n, step, cst, n_rem)) {
                out_list[out_cnt++] = TransitionOut{
                    cst, 0, static_cast<uint16_t>(max_n - n_rem), static_cast<uint8_t>(extra_contacts)
                };
            }
        } else if (v1 == 2ULL && v2 == 2ULL) {
            int p1 = find_matching_partner(st, F_before, idx1);
            uint64_t st_mod = (st & ~(3ULL << (2 * p1))) | (2ULL << (2 * p1));
            uint64_t new_st = splice_state(st_mod, pos, d_in, d_out, all3);
            uint64_t cst;
            int n_rem;
            if (super_canonicalize(new_st, min_d_in, max_n, step, cst, n_rem)) {
                out_list[out_cnt++] = TransitionOut{
                    cst, 0, static_cast<uint16_t>(max_n - n_rem), static_cast<uint8_t>(extra_contacts)
                };
            }
        }
    }
}

#ifdef __CUDACC__
// ============================ GPU CUDA KERNELS ============================

__global__ void kernel_clear_ht(uint64_t* ht_keys, uint32_t* ht_vals, uint64_t ht_cap,
                                uint32_t* next_min_n, uint32_t states_cap) {
    uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < ht_cap) {
        ht_keys[i] = EMPTY_KEY;
        ht_vals[i] = UNSET_VAL;
    }
    if (i < states_cap) {
        next_min_n[i] = UNSET_VAL;
    }
}

__global__ void kernel_discover_states(
    uint32_t S_in,
    const uint64_t* __restrict__ cur_keys,
    const uint32_t* __restrict__ cur_min_n,
    int max_n,
    int F_before,
    StepMeta step_arg,
    uint64_t ht_mask,
    unsigned long long* ht_keys,
    uint32_t* ht_vals,
    uint32_t* d_next_count,
    uint64_t* next_keys,
    uint32_t* next_min_n,
    uint16_t* next_max_allow,
    uint32_t max_states_cap
) {
    __shared__ StepMeta smem_step;
    const uint32_t* src_words = reinterpret_cast<const uint32_t*>(&step_arg);
    uint32_t* dst_words = reinterpret_cast<uint32_t*>(&smem_step);
    for (int i = threadIdx.x; i < int(sizeof(StepMeta) / 4); i += blockDim.x) {
        dst_words[i] = src_words[i];
    }
    __syncthreads();

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S_in) return;

    uint64_t st = cur_keys[idx];
    int min_d = static_cast<int>(cur_min_n[idx]);
    if (min_d > max_n) return;

    TransitionOut outs[16];
    int out_cnt = 0;
    int closed_c = -1;
    enumerate_transitions(st, min_d, max_n, F_before, smem_step, outs, out_cnt, closed_c);

    for (int o = 0; o < out_cnt; ++o) {
        uint64_t cst = outs[o].cst;
        uint32_t cand_min = static_cast<uint32_t>(min_d + outs[o].delta_n);
        uint64_t slot = splitmix64(cst) & ht_mask;
        uint32_t probes = 0;
        while (true) {
            unsigned long long prev = atomicCAS(&ht_keys[slot], static_cast<unsigned long long>(EMPTY_KEY),
                                                static_cast<unsigned long long>(cst));
            if (prev == static_cast<unsigned long long>(EMPTY_KEY)) {
                uint32_t new_id = atomicAdd(d_next_count, 1U);
                if (new_id < max_states_cap) {
                    next_keys[new_id] = cst;
                    next_max_allow[new_id] = outs[o].max_allow;
                    atomicMin(&next_min_n[new_id], cand_min);
                    __threadfence();
                    atomicExch(&ht_vals[slot], new_id);
                } else {
                    atomicExch(&ht_vals[slot], 0U);
                    return;
                }
                break;
            } else if (static_cast<uint64_t>(prev) == cst) {
                uint32_t id;
                while ((id = *(volatile uint32_t*)&ht_vals[slot]) == UNSET_VAL) {}
                if (id < max_states_cap) {
                    atomicMin(&next_min_n[id], cand_min);
                }
                break;
            }
            if (++probes > 8192U) {
                atomicMax(d_next_count, max_states_cap + 1U);
                return;
            }
            slot = (slot + 1ULL) & ht_mask;
        }
    }
}

__global__ void kernel_compute_lengths(
    uint32_t S_next,
    const uint32_t* __restrict__ next_min_n,
    const uint16_t* __restrict__ next_max_allow,
    int even_only,
    uint64_t* next_offsets // length S_next + 1
) {
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < S_next) {
        int mn = static_cast<int>(next_min_n[id]);
        int mx = static_cast<int>(next_max_allow[id]);
        int slots = num_deg_slots(mn, mx, even_only);
        next_offsets[id] = static_cast<uint64_t>(slots);
    } else if (id == S_next) {
        next_offsets[S_next] = 0ULL;
    }
}

template <int TILE>
__global__ void kernel_transfer_poly(
    uint32_t S_in,
    const uint64_t* __restrict__ cur_keys,
    const uint32_t* __restrict__ cur_min_n,
    const uint16_t* __restrict__ cur_max_allow,
    const uint64_t* __restrict__ cur_offsets,
    const uint64_t* __restrict__ dp_in,
    int max_n,
    int even_only,
    int F_before,
    StepMeta step_arg,
    uint64_t ht_mask,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_vals,
    const uint32_t* __restrict__ next_min_n,
    const uint16_t* __restrict__ next_max_allow,
    const uint64_t* __restrict__ next_offsets,
    unsigned long long* dp_out,
    unsigned long long* d_closed_total, // size (max_n + 1) * B_batch
    int B_batch,
    const EvalPoint* __restrict__ d_eval_pts
) {
    __shared__ StepMeta smem_step;
    const uint32_t* src_words = reinterpret_cast<const uint32_t*>(&step_arg);
    uint32_t* dst_words = reinterpret_cast<uint32_t*>(&smem_step);
    for (int i = threadIdx.x; i < int(sizeof(StepMeta) / 4); i += blockDim.x) {
        dst_words[i] = src_words[i];
    }
    __syncthreads();

    const uint64_t global_tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t idx = static_cast<uint32_t>(global_tid / TILE);
    const int lane = static_cast<int>(global_tid % TILE);
    if (idx >= S_in) return;

    const int min_d = static_cast<int>(cur_min_n[idx]);
    const int max_d = static_cast<int>(cur_max_allow[idx]);
    const int n_slots = num_deg_slots(min_d, max_d, even_only);
    if (n_slots <= 0) return;

    const uint64_t st = cur_keys[idx];
    TransitionOut outs[16];
    int out_cnt = 0;
    int closed_c = -1;
    enumerate_transitions(st, min_d, max_n, F_before, smem_step, outs, out_cnt, closed_c);

    // Resolve destination indices in hash table once in registers
    uint32_t dst_ids[16];
    for (int o = 0; o < out_cnt; ++o) {
        uint64_t cst = outs[o].cst;
        uint64_t slot = splitmix64(cst) & ht_mask;
        while (ht_keys[slot] != cst) {
            slot = (slot + 1ULL) & ht_mask;
        }
        dst_ids[o] = ht_vals[slot];
    }

    const uint64_t in_base = cur_offsets[idx] * uint64_t(B_batch);
    const int total_items = n_slots * B_batch;
    const int step_deg = even_only ? 2 : 1;

    for (int item = lane; item < total_items; item += TILE) {
        const int s = item / B_batch;
        const int b = item % B_batch;
        const uint64_t val_in = dp_in[in_base + item];
        if (val_in == 0ULL) continue;

        const int deg = min_d + s * step_deg;
        const EvalPoint pt = d_eval_pts[b];

        if (closed_c >= 0 && deg <= max_n) {
            uint64_t contrib = (closed_c == 0) ? val_in : pt.mont.mul_mont(val_in, pt.u_pow_mont[closed_c]);
            atomic_add_mod(&d_closed_total[uint64_t(deg) * B_batch + b], contrib, pt.mont.p);
        }

        for (int o = 0; o < out_cnt; ++o) {
            const int ndeg = deg + outs[o].delta_n;
            const uint32_t nid = dst_ids[o];
            const int nmax = static_cast<int>(next_max_allow[nid]);
            if (ndeg <= nmax) {
                const int nmin = static_cast<int>(next_min_n[nid]);
                const int ns = deg_to_slot(ndeg, nmin, even_only);
                const uint8_t cc = outs[o].contacts;
                const uint64_t contrib = (cc == 0) ? val_in : pt.mont.mul_mont(val_in, pt.u_pow_mont[cc]);
                const uint64_t out_idx = (next_offsets[nid] + uint64_t(ns)) * uint64_t(B_batch) + uint64_t(b);
                atomic_add_mod(&dp_out[out_idx], contrib, pt.mont.p);
            }
        }
    }
}
#endif // __CUDACC__

// ============================ CPU REFERENCE SOLVER ============================

struct CpuResult {
    uint64_t peak_states = 0;
    uint64_t peak_words = 0;
    // snapshots[row_idx][deg][pt_idx]
    std::vector<std::vector<std::vector<uint64_t>>> snapshots;
};

CpuResult solve_cpu(
    const std::vector<StepMeta>& steps,
    const std::vector<uint32_t>& row_end_steps,
    int max_n,
    int even_only,
    const std::vector<EvalPoint>& eval_pts
) {
    const int P_tot = static_cast<int>(eval_pts.size());
    const int n_rows = static_cast<int>(row_end_steps.size());
    CpuResult res;
    res.snapshots.resize(n_rows, std::vector<std::vector<uint64_t>>(max_n + 1, std::vector<uint64_t>(P_tot, 0ULL)));

    std::unordered_map<uint32_t, int> step_to_row;
    for (int r = 0; r < n_rows; ++r) step_to_row[row_end_steps[r]] = r;

    std::vector<uint64_t> cur_keys = {0ULL};
    std::vector<uint32_t> cur_min_n = {0U};
    std::vector<uint16_t> cur_max_allow = {static_cast<uint16_t>(max_n)};
    std::vector<uint64_t> cur_offsets = {0ULL, static_cast<uint64_t>(num_deg_slots(0, max_n, even_only))};
    std::vector<uint64_t> dp_in(cur_offsets[1] * P_tot, 0ULL);
    for (int b = 0; b < P_tot; ++b) dp_in[b] = 1ULL; // deg = 0 has coefficient 1

    std::vector<unsigned long long> closed_total((max_n + 1) * P_tot, 0ULL);

    int F_before = 0;
    const int step_deg = even_only ? 2 : 1;

    for (size_t t = 0; t < steps.size(); ++t) {
        const StepMeta& step = steps[t];
        const uint32_t S_in = static_cast<uint32_t>(cur_keys.size());
        res.peak_states = std::max<uint64_t>(res.peak_states, S_in);

        // Sub-step A: discover states
        std::unordered_map<uint64_t, uint32_t> key_to_id;
        key_to_id.reserve(S_in * 2 + 16);
        std::vector<uint64_t> next_keys;
        std::vector<uint32_t> next_min_n;
        std::vector<uint16_t> next_max_allow;

        for (uint32_t idx = 0; idx < S_in; ++idx) {
            int min_d = static_cast<int>(cur_min_n[idx]);
            if (min_d > max_n) continue;
            TransitionOut outs[16];
            int out_cnt = 0, closed_c = -1;
            enumerate_transitions(cur_keys[idx], min_d, max_n, F_before, step, outs, out_cnt, closed_c);
            for (int o = 0; o < out_cnt; ++o) {
                uint32_t cand_min = static_cast<uint32_t>(min_d + outs[o].delta_n);
                auto it = key_to_id.find(outs[o].cst);
                if (it == key_to_id.end()) {
                    uint32_t nid = static_cast<uint32_t>(next_keys.size());
                    key_to_id.emplace(outs[o].cst, nid);
                    next_keys.push_back(outs[o].cst);
                    next_min_n.push_back(cand_min);
                    next_max_allow.push_back(outs[o].max_allow);
                } else {
                    uint32_t nid = it->second;
                    if (cand_min < next_min_n[nid]) next_min_n[nid] = cand_min;
                }
            }
        }

        const uint32_t S_next = static_cast<uint32_t>(next_keys.size());
        std::vector<uint64_t> next_offsets(S_next + 1, 0ULL);
        for (uint32_t nid = 0; nid < S_next; ++nid) {
            int slots = num_deg_slots(static_cast<int>(next_min_n[nid]), static_cast<int>(next_max_allow[nid]), even_only);
            next_offsets[nid + 1] = next_offsets[nid] + static_cast<uint64_t>(slots);
        }
        res.peak_words = std::max<uint64_t>(res.peak_words, cur_offsets.back() + next_offsets.back());

        std::vector<unsigned long long> dp_out(next_offsets.back() * P_tot, 0ULL);

        // Sub-step B: transfer polynomials
        for (uint32_t idx = 0; idx < S_in; ++idx) {
            int min_d = static_cast<int>(cur_min_n[idx]);
            int max_d = static_cast<int>(cur_max_allow[idx]);
            int n_slots = num_deg_slots(min_d, max_d, even_only);
            if (n_slots <= 0) continue;

            TransitionOut outs[16];
            int out_cnt = 0, closed_c = -1;
            enumerate_transitions(cur_keys[idx], min_d, max_n, F_before, step, outs, out_cnt, closed_c);

            uint32_t dst_ids[16];
            for (int o = 0; o < out_cnt; ++o) dst_ids[o] = key_to_id[outs[o].cst];

            const uint64_t in_base = cur_offsets[idx] * P_tot;
            for (int s = 0; s < n_slots; ++s) {
                int deg = min_d + s * step_deg;
                for (int b = 0; b < P_tot; ++b) {
                    uint64_t val_in = dp_in[in_base + s * P_tot + b];
                    if (val_in == 0ULL) continue;
                    const EvalPoint& pt = eval_pts[b];

                    if (closed_c >= 0 && deg <= max_n) {
                        uint64_t contrib = (closed_c == 0) ? val_in : pt.mont.mul_mont(val_in, pt.u_pow_mont[closed_c]);
                        atomic_add_mod(&closed_total[deg * P_tot + b], contrib, pt.mont.p);
                    }
                    for (int o = 0; o < out_cnt; ++o) {
                        int ndeg = deg + outs[o].delta_n;
                        uint32_t nid = dst_ids[o];
                        if (ndeg <= int(next_max_allow[nid])) {
                            int ns = deg_to_slot(ndeg, int(next_min_n[nid]), even_only);
                            uint8_t cc = outs[o].contacts;
                            uint64_t contrib = (cc == 0) ? val_in : pt.mont.mul_mont(val_in, pt.u_pow_mont[cc]);
                            uint64_t out_idx = (next_offsets[nid] + ns) * P_tot + b;
                            atomic_add_mod(&dp_out[out_idx], contrib, pt.mont.p);
                        }
                    }
                }
            }
        }

        cur_keys = std::move(next_keys);
        cur_min_n = std::move(next_min_n);
        cur_max_allow = std::move(next_max_allow);
        cur_offsets = std::move(next_offsets);
        dp_in.resize(dp_out.size());
        for (size_t i = 0; i < dp_out.size(); ++i) dp_in[i] = static_cast<uint64_t>(dp_out[i]);

        F_before = step.F_after;

        auto rit = step_to_row.find(static_cast<uint32_t>(t + 1));
        if (rit != step_to_row.end()) {
            int r = rit->second;
            for (int deg = 0; deg <= max_n; ++deg) {
                for (int b = 0; b < P_tot; ++b) {
                    res.snapshots[r][deg][b] = static_cast<uint64_t>(closed_total[deg * P_tot + b]);
                }
            }
        }
    }
    return res;
}

#ifdef __CUDACC__
// ============================ GPU ORCHESTRATOR ============================

CpuResult solve_gpu(
    const std::vector<StepMeta>& steps,
    const std::vector<uint32_t>& row_end_steps,
    int max_n,
    int even_only,
    const std::vector<EvalPoint>& eval_pts
) {
    const int P_tot = static_cast<int>(eval_pts.size());
    const int n_rows = static_cast<int>(row_end_steps.size());
    CpuResult res;
    res.snapshots.resize(n_rows, std::vector<std::vector<uint64_t>>(max_n + 1, std::vector<uint64_t>(P_tot, 0ULL)));

    std::unordered_map<uint32_t, int> step_to_row;
    for (int r = 0; r < n_rows; ++r) step_to_row[row_end_steps[r]] = r;

    // Phase 0: Symbolic dry-run on GPU to measure exact peak_states and peak_words
    uint32_t max_states_cap = 1U << 20; // starts at 1M, auto-grows if needed
    uint64_t ht_cap = 1ULL << 21;

    uint64_t *d_keys_a = nullptr, *d_keys_b = nullptr;
    uint32_t *d_min_a = nullptr, *d_min_b = nullptr;
    uint16_t *d_max_a = nullptr, *d_max_b = nullptr;
    uint64_t *d_off_a = nullptr, *d_off_b = nullptr;
    unsigned long long *d_ht_keys = nullptr;
    uint32_t *d_ht_vals = nullptr, *d_next_cnt = nullptr;

    auto alloc_symbolic = [&](uint32_t cap) {
        if (d_keys_a) {
            CUDA_CHECK(cudaFree(d_keys_a)); CUDA_CHECK(cudaFree(d_keys_b));
            CUDA_CHECK(cudaFree(d_min_a));  CUDA_CHECK(cudaFree(d_min_b));
            CUDA_CHECK(cudaFree(d_max_a));  CUDA_CHECK(cudaFree(d_max_b));
            CUDA_CHECK(cudaFree(d_off_a));  CUDA_CHECK(cudaFree(d_off_b));
            CUDA_CHECK(cudaFree(d_ht_keys)); CUDA_CHECK(cudaFree(d_ht_vals));
        }
        max_states_cap = cap;
        ht_cap = 1ULL;
        while (ht_cap < uint64_t(cap) * 4ULL) ht_cap <<= 1;
        CUDA_CHECK(cudaMalloc(&d_keys_a, uint64_t(cap) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_keys_b, uint64_t(cap) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_min_a,  uint64_t(cap) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_min_b,  uint64_t(cap) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_max_a,  uint64_t(cap) * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_max_b,  uint64_t(cap) * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_off_a,  uint64_t(cap + 1) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_off_b,  uint64_t(cap + 1) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_ht_keys, ht_cap * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_ht_vals, ht_cap * sizeof(uint32_t)));
    };

    CUDA_CHECK(cudaMalloc(&d_next_cnt, sizeof(uint32_t)));
    alloc_symbolic(max_states_cap);

    // Run symbolic pass (restarting with 4x cap if cap exceeded)
    uint64_t peak_states = 1;
    uint64_t peak_single_buf_words = static_cast<uint64_t>(num_deg_slots(0, max_n, even_only));
    uint64_t peak_pair_words = peak_single_buf_words * 2;

    while (true) {
        bool overflowed = false;
        peak_states = 1;
        uint64_t cur_words = static_cast<uint64_t>(num_deg_slots(0, max_n, even_only));
        peak_single_buf_words = cur_words;
        peak_pair_words = cur_words;

        uint64_t zero_key = 0ULL;
        uint32_t zero_min = 0U;
        uint16_t init_max = static_cast<uint16_t>(max_n);
        CUDA_CHECK(cudaMemcpy(d_keys_a, &zero_key, sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_min_a,  &zero_min, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_max_a,  &init_max, sizeof(uint16_t), cudaMemcpyHostToDevice));

        uint32_t S_cur = 1;
        int F_before = 0;

        for (size_t t = 0; t < steps.size(); ++t) {
            kernel_clear_ht<<<uint32_t((ht_cap + 255) / 256), 256>>>(
                reinterpret_cast<uint64_t*>(d_ht_keys), d_ht_vals, ht_cap, d_min_b, max_states_cap);
            CUDA_CHECK(cudaMemset(d_next_cnt, 0, sizeof(uint32_t)));

            if (S_cur > 0) {
                kernel_discover_states<<<(S_cur + 255) / 256, 256>>>(
                    S_cur, d_keys_a, d_min_a, max_n, F_before, steps[t],
                    ht_cap - 1ULL, d_ht_keys, d_ht_vals, d_next_cnt,
                    d_keys_b, d_min_b, d_max_b, max_states_cap
                );
            }
            uint32_t S_next = 0;
            CUDA_CHECK(cudaMemcpy(&S_next, d_next_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (S_next >= max_states_cap) {
                overflowed = true;
                break;
            }
            peak_states = std::max<uint64_t>(peak_states, S_next);

            kernel_compute_lengths<<<(S_next + 256) / 256, 256>>>(
                S_next, d_min_b, d_max_b, even_only, d_off_b
            );
            thrust::device_ptr<uint64_t> dev_off(d_off_b);
            thrust::exclusive_scan(dev_off, dev_off + S_next + 1, dev_off);

            uint64_t next_words = 0;
            CUDA_CHECK(cudaMemcpy(&next_words, d_off_b + S_next, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            peak_single_buf_words = std::max<uint64_t>(peak_single_buf_words, next_words);
            peak_pair_words = std::max<uint64_t>(peak_pair_words, cur_words + next_words);

            std::swap(d_keys_a, d_keys_b);
            std::swap(d_min_a,  d_min_b);
            std::swap(d_max_a,  d_max_b);
            std::swap(d_off_a,  d_off_b);
            S_cur = S_next;
            cur_words = next_words;
            F_before = steps[t].F_after;
        }

        if (!overflowed) break;
        uint32_t next_cap = (max_states_cap <= (1U << 27)) ? (max_states_cap * 4U) : (max_states_cap * 2U);
        std::fprintf(stderr, "  [GPU dry-run] growing max_states_cap -> %u ...\n", next_cap);
        alloc_symbolic(next_cap);
    }

    res.peak_states = peak_states;
    res.peak_words = peak_pair_words;

    // Trim symbolic buffers to (peak_states + 1024) to maximize free device memory for dp buffers
    uint32_t tight_cap = static_cast<uint32_t>(peak_states + 1024ULL);
    alloc_symbolic(tight_cap);

    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    // Reserve 512 MB headroom for Thrust temporary storage and closed_total
    size_t usable_bytes = (free_bytes > (512ULL << 20)) ? (free_bytes - (512ULL << 20)) : (free_bytes / 2);

    uint64_t words_per_buf = std::max<uint64_t>(1ULL, peak_single_buf_words + 16ULL);
    uint64_t bytes_per_pt = 2ULL * words_per_buf * sizeof(uint64_t);
    int B_batch = static_cast<int>(std::min<uint64_t>(uint64_t(P_tot), std::max<uint64_t>(1ULL, usable_bytes / bytes_per_pt)));

    if (uint64_t(B_batch) * bytes_per_pt > usable_bytes) {
        std::fprintf(stderr, "Error: single evaluation point requires %.2f GB > usable %.2f GB device memory\n",
                     double(bytes_per_pt) / 1e9, double(usable_bytes) / 1e9);
        std::exit(2);
    }

    int n_batches = (P_tot + B_batch - 1) / B_batch;
    std::fprintf(stderr,
                 "  [GPU plan] peak_states=%llu, peak_buf_words=%llu, free_VRAM=%.2f GB -> B_batch=%d (%d pass(es) for %d pts)\n",
                 static_cast<unsigned long long>(peak_states),
                 static_cast<unsigned long long>(peak_single_buf_words),
                 double(free_bytes) / 1e9, B_batch, n_batches, P_tot);

    unsigned long long *d_dp_a = nullptr, *d_dp_b = nullptr, *d_closed = nullptr;
    EvalPoint* d_pts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dp_a, words_per_buf * uint64_t(B_batch) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_dp_b, words_per_buf * uint64_t(B_batch) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_closed, uint64_t(max_n + 1) * uint64_t(B_batch) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_pts, uint64_t(B_batch) * sizeof(EvalPoint)));

    std::vector<uint64_t> h_closed((max_n + 1) * B_batch);

    for (int b_start = 0; b_start < P_tot; b_start += B_batch) {
        int B_cur = std::min(B_batch, P_tot - b_start);
        CUDA_CHECK(cudaMemcpy(d_pts, eval_pts.data() + b_start, uint64_t(B_cur) * sizeof(EvalPoint), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_closed, 0, uint64_t(max_n + 1) * uint64_t(B_cur) * sizeof(uint64_t)));

        // Initialize vacuum state at step 0
        uint64_t zero_key = 0ULL;
        uint32_t zero_min = 0U;
        uint16_t init_max = static_cast<uint16_t>(max_n);
        uint64_t init_offs[2] = {0ULL, static_cast<uint64_t>(num_deg_slots(0, max_n, even_only))};
        CUDA_CHECK(cudaMemcpy(d_keys_a, &zero_key, sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_min_a,  &zero_min, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_max_a,  &init_max, sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off_a,  init_offs, 2 * sizeof(uint64_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemset(d_dp_a, 0, init_offs[1] * uint64_t(B_cur) * sizeof(uint64_t)));
        std::vector<uint64_t> ones(B_cur, 1ULL);
        CUDA_CHECK(cudaMemcpy(d_dp_a, ones.data(), uint64_t(B_cur) * sizeof(uint64_t), cudaMemcpyHostToDevice));

        uint32_t S_cur = 1;
        int F_before = 0;

        for (size_t t = 0; t < steps.size(); ++t) {
            kernel_clear_ht<<<uint32_t((ht_cap + 255) / 256), 256>>>(
                reinterpret_cast<uint64_t*>(d_ht_keys), d_ht_vals, ht_cap, d_min_b, max_states_cap);
            CUDA_CHECK(cudaMemset(d_next_cnt, 0, sizeof(uint32_t)));

            if (S_cur > 0) {
                kernel_discover_states<<<(S_cur + 255) / 256, 256>>>(
                    S_cur, d_keys_a, d_min_a, max_n, F_before, steps[t],
                    ht_cap - 1ULL, d_ht_keys, d_ht_vals, d_next_cnt,
                    d_keys_b, d_min_b, d_max_b, tight_cap
                );
            }
            uint32_t S_next = 0;
            CUDA_CHECK(cudaMemcpy(&S_next, d_next_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));

            kernel_compute_lengths<<<(S_next + 256) / 256, 256>>>(
                S_next, d_min_b, d_max_b, even_only, d_off_b
            );
            thrust::device_ptr<uint64_t> dev_off(d_off_b);
            thrust::exclusive_scan(dev_off, dev_off + S_next + 1, dev_off);

            uint64_t next_words = 0;
            CUDA_CHECK(cudaMemcpy(&next_words, d_off_b + S_next, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (next_words > 0) {
                CUDA_CHECK(cudaMemset(d_dp_b, 0, next_words * uint64_t(B_cur) * sizeof(uint64_t)));
            }

            if (S_cur > 0) {
                if (B_cur >= 8) {
                    constexpr int TILE = 32;
                    uint64_t total_threads = uint64_t(S_cur) * TILE;
                    uint32_t grid = static_cast<uint32_t>((total_threads + 255) / 256);
                    kernel_transfer_poly<TILE><<<grid, 256>>>(
                        S_cur, d_keys_a, d_min_a, d_max_a, d_off_a, reinterpret_cast<const uint64_t*>(d_dp_a),
                        max_n, even_only, F_before, steps[t],
                        ht_cap - 1ULL, reinterpret_cast<const uint64_t*>(d_ht_keys), d_ht_vals,
                        d_min_b, d_max_b, d_off_b, d_dp_b, d_closed, B_cur, d_pts
                    );
                } else {
                    constexpr int TILE = 8;
                    uint64_t total_threads = uint64_t(S_cur) * TILE;
                    uint32_t grid = static_cast<uint32_t>((total_threads + 255) / 256);
                    kernel_transfer_poly<TILE><<<grid, 256>>>(
                        S_cur, d_keys_a, d_min_a, d_max_a, d_off_a, reinterpret_cast<const uint64_t*>(d_dp_a),
                        max_n, even_only, F_before, steps[t],
                        ht_cap - 1ULL, reinterpret_cast<const uint64_t*>(d_ht_keys), d_ht_vals,
                        d_min_b, d_max_b, d_off_b, d_dp_b, d_closed, B_cur, d_pts
                    );
                }
            }

            std::swap(d_keys_a, d_keys_b);
            std::swap(d_min_a,  d_min_b);
            std::swap(d_max_a,  d_max_b);
            std::swap(d_off_a,  d_off_b);
            std::swap(d_dp_a,   d_dp_b);
            S_cur = S_next;
            F_before = steps[t].F_after;

            auto rit = step_to_row.find(static_cast<uint32_t>(t + 1));
            if (rit != step_to_row.end()) {
                int r = rit->second;
                CUDA_CHECK(cudaMemcpy(h_closed.data(), d_closed,
                                      uint64_t(max_n + 1) * uint64_t(B_cur) * sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost));
                for (int deg = 0; deg <= max_n; ++deg) {
                    for (int b = 0; b < B_cur; ++b) {
                        res.snapshots[r][deg][b_start + b] = h_closed[deg * B_cur + b];
                    }
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaFree(d_dp_a)); CUDA_CHECK(cudaFree(d_dp_b));
    CUDA_CHECK(cudaFree(d_closed)); CUDA_CHECK(cudaFree(d_pts));
    CUDA_CHECK(cudaFree(d_keys_a)); CUDA_CHECK(cudaFree(d_keys_b));
    CUDA_CHECK(cudaFree(d_min_a));  CUDA_CHECK(cudaFree(d_min_b));
    CUDA_CHECK(cudaFree(d_max_a));  CUDA_CHECK(cudaFree(d_max_b));
    CUDA_CHECK(cudaFree(d_off_a));  CUDA_CHECK(cudaFree(d_off_b));
    CUDA_CHECK(cudaFree(d_ht_keys)); CUDA_CHECK(cudaFree(d_ht_vals));
    CUDA_CHECK(cudaFree(d_next_cnt));

    return res;
}
#endif

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <sched.bin> <max_n> <eval_pts.txt> <out.json> [--cpu]\n", argv[0]);
        return 1;
    }
    std::string sched_path = argv[1];
    int max_n = std::atoi(argv[2]);
    std::string pts_path = argv[3];
    std::string out_path = argv[4];
    bool force_cpu = false;
    for (int i = 5; i < argc; ++i) {
        if (std::string(argv[i]) == "--cpu") force_cpu = true;
    }

    // 1. Read binary schedule
    std::ifstream sf(sched_path, std::ios::binary);
    if (!sf) {
        std::fprintf(stderr, "Cannot open schedule file: %s\n", sched_path.c_str());
        return 1;
    }
    uint32_t magic = 0, n_steps = 0, max_cut = 0, n_rows = 0, even_only = 0;
    sf.read(reinterpret_cast<char*>(&magic), 4);
    sf.read(reinterpret_cast<char*>(&n_steps), 4);
    sf.read(reinterpret_cast<char*>(&max_cut), 4);
    sf.read(reinterpret_cast<char*>(&n_rows), 4);
    sf.read(reinterpret_cast<char*>(&even_only), 4);
    if (magic != 0x464C4D31U || max_cut > 31U) {
        std::fprintf(stderr, "Invalid schedule header (magic=0x%x, max_cut=%u)\n", magic, max_cut);
        return 1;
    }
    std::vector<uint32_t> row_end_steps(n_rows);
    sf.read(reinterpret_cast<char*>(row_end_steps.data()), n_rows * sizeof(uint32_t));
    std::vector<StepMeta> steps(n_steps);
    sf.read(reinterpret_cast<char*>(steps.data()), n_steps * sizeof(StepMeta));
    sf.close();

    // 2. Read evaluation points (each line: <prime> <u_val>)
    std::ifstream pf(pts_path);
    if (!pf) {
        std::fprintf(stderr, "Cannot open eval_pts file: %s\n", pts_path.c_str());
        return 1;
    }
    std::vector<EvalPoint> eval_pts;
    uint64_t p_val = 0, u_val = 0;
    while (pf >> p_val >> u_val) {
        EvalPoint ep{};
        ep.mont = Mont64::make(p_val);
        ep.u_raw = u_val % p_val;
        uint64_t cur = 1ULL;
        for (int c = 0; c < 8; ++c) {
            ep.u_pow_mont[c] = ep.mont.to_mont(cur);
            cur = static_cast<uint64_t>((__uint128_t(cur) * ep.u_raw) % p_val);
        }
        eval_pts.push_back(ep);
    }
    pf.close();

    auto t0 = std::chrono::steady_clock::now();
    CpuResult res;
#ifdef __CUDACC__
    if (!force_cpu) {
        res = solve_gpu(steps, row_end_steps, max_n, static_cast<int>(even_only), eval_pts);
    } else {
        res = solve_cpu(steps, row_end_steps, max_n, static_cast<int>(even_only), eval_pts);
    }
#else
    (void)force_cpu;
    res = solve_cpu(steps, row_end_steps, max_n, static_cast<int>(even_only), eval_pts);
#endif
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    // 3. Write compact JSON output
    std::ofstream of(out_path);
    of << "{\n";
    of << "  \"max_n\": " << max_n << ",\n";
    of << "  \"n_rows\": " << n_rows << ",\n";
    of << "  \"n_pts\": " << eval_pts.size() << ",\n";
    of << "  \"peak_states\": " << res.peak_states << ",\n";
    of << "  \"peak_words\": " << res.peak_words << ",\n";
    of << "  \"elapsed_sec\": " << elapsed << ",\n";
    of << "  \"snapshots\": [\n";
    for (uint32_t r = 0; r < n_rows; ++r) {
        of << "    [\n";
        for (int deg = 0; deg <= max_n; ++deg) {
            of << "      [";
            for (size_t b = 0; b < eval_pts.size(); ++b) {
                if (b > 0) of << ",";
                of << res.snapshots[r][deg][b];
            }
            of << "]" << (deg < max_n ? "," : "") << "\n";
        }
        of << "    ]" << (r + 1 < n_rows ? "," : "") << "\n";
    }
    of << "  ]\n}\n";
    of.close();
    return 0;
}
