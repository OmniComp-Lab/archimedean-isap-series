#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define FLM_HD __host__ __device__ __forceinline__
#else
#define FLM_HD inline
#endif

struct Mont64 {
    uint64_t p;        // Odd prime p < 2^62
    uint64_t neg_inv;  // -p^{-1} mod 2^64
    uint64_t r1;       // 2^64 mod p
    uint64_t r2;       // 2^128 mod p

    static Mont64 make(uint64_t prime) {
        Mont64 m{};
        m.p = prime;
        uint64_t inv = 1;
        for (int i = 0; i < 6; ++i) {
            inv *= (2ULL - prime * inv);
        }
        m.neg_inv = 0ULL - inv;
        __uint128_t two64 = (__uint128_t(1) << 64);
        m.r1 = static_cast<uint64_t>(two64 % prime);
        m.r2 = static_cast<uint64_t>((__uint128_t(m.r1) * m.r1) % prime);
        return m;
    }

    FLM_HD static uint64_t umul64hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
        return __umul64hi(a, b);
#else
        return static_cast<uint64_t>((__uint128_t(a) * b) >> 64);
#endif
    }

    // Given uint64_t x in [0, 2^64 - 1] and b_mont = (b * 2^64) mod p in [0, p - 1],
    // returns (x * b) mod p in [0, p - 1] without integer division.
    FLM_HD uint64_t mul_mont(uint64_t x, uint64_t b_mont) const {
        uint64_t lo = x * b_mont;
        uint64_t hi = umul64hi(x, b_mont);
        uint64_t m = lo * neg_inv;
        uint64_t mp_hi = umul64hi(m, p);
        uint64_t t = hi + mp_hi + (lo != 0ULL ? 1ULL : 0ULL);
        return (t >= p) ? (t - p) : t;
    }

    uint64_t to_mont(uint64_t b) const {
        return static_cast<uint64_t>((__uint128_t(b % p) * r1) % p);
    }
};

FLM_HD void atomic_add_mod(unsigned long long* addr, uint64_t val, uint64_t p) {
    if (val == 0ULL) return;
#ifdef __CUDA_ARCH__
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        uint64_t sum = static_cast<uint64_t>(assumed) + val;
        if (sum >= p) sum -= p;
        old = atomicCAS(addr, assumed, static_cast<unsigned long long>(sum));
    } while (assumed != old);
#else
    uint64_t sum = static_cast<uint64_t>(*addr) + val;
    if (sum >= p) sum -= p;
    *addr = sum;
#endif
}

// Six deterministic Miller-Rabin verified 61-bit primes (< 2^61)
[[maybe_unused]] static constexpr uint64_t FLM_PRIMES[6] = {
    2305843009213693951ULL,
    2305843009213693921ULL,
    2305843009213693907ULL,
    2305843009213693723ULL,
    2305843009213693693ULL,
    2305843009213693669ULL
};
