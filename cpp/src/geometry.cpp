#include "robotsim/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#if defined(_M_X64) || defined(__SSE2__)
#define ROBOTSIM_SSE2
#include <emmintrin.h>
#endif

namespace robotsim {

namespace {

// Clips the ray parameter interval [t_min, t_max] against one slab [lo, hi].
// Returns false if the interval becomes empty.
bool clip_slab(double origin, double dir, double lo, double hi, double& t_min, double& t_max) {
    if (dir == 0.0) {
        // Ray is parallel to the slab: it is either always inside or never.
        return origin >= lo && origin <= hi;
    }
    const double inv = 1.0 / dir;
    double t1 = (lo - origin) * inv;
    double t2 = (hi - origin) * inv;
    if (t1 > t2) {
        std::swap(t1, t2);
    }
    t_min = std::max(t_min, t1);
    t_max = std::min(t_max, t2);
    return t_min <= t_max;
}

double cast_ray(Vec2 origin, Vec2 dir, const std::vector<AABB>& boxes, double max_range) {
    double range = max_range;
    for (const AABB& box : boxes) {
        const std::optional<double> hit = ray_aabb(origin, dir, box);
        if (hit && *hit < range) {
            range = *hit;
        }
    }
    return range;
}

}  // namespace

double length(Vec2 v) {
    return std::sqrt(length_squared(v));
}

double wrap_angle(double angle) {
    double wrapped = std::fmod(angle + kPi, kTwoPi);
    if (wrapped < 0.0) {
        wrapped += kTwoPi;
    }
    if (wrapped >= kTwoPi) {
        // Adding 2*pi to a tiny negative value can round up to exactly 2*pi.
        wrapped = 0.0;
    }
    return wrapped - kPi;
}

Vec2 closest_point(const AABB& box, Vec2 p) {
    return {std::clamp(p.x, box.lo.x, box.hi.x), std::clamp(p.y, box.lo.y, box.hi.y)};
}

bool circle_intersects_aabb(Vec2 center, double radius, const AABB& box) {
    const Vec2 offset = center - closest_point(box, center);
    return length_squared(offset) <= radius * radius;
}

std::optional<double> ray_aabb(Vec2 origin, Vec2 dir, const AABB& box) {
    double t_min = 0.0;  // the ray starts at the origin
    double t_max = std::numeric_limits<double>::infinity();

    if (!clip_slab(origin.x, dir.x, box.lo.x, box.hi.x, t_min, t_max)) {
        return std::nullopt;
    }
    if (!clip_slab(origin.y, dir.y, box.lo.y, box.hi.y, t_min, t_max)) {
        return std::nullopt;
    }
    return t_min;
}

void cast_rays(Vec2 origin, const double* dir_x, const double* dir_y, std::size_t count,
               const std::vector<AABB>& boxes, double max_range, double* ranges) {
#ifdef ROBOTSIM_SSE2
    // The slab test of ray_aabb for two rays at a time. Compared with calling
    // it for every pair, the divisions are done once per ray instead of once
    // per ray and box, and there are no unpredictable branches.
    constexpr std::size_t kBlock = 64;  // even, so that rays can be paired
    alignas(16) double inv_x[kBlock];
    alignas(16) double inv_y[kBlock];
    alignas(16) double nearest[kBlock];

    const __m128d zero = _mm_setzero_pd();
    const __m128d no_hit = _mm_set1_pd(max_range);

    for (std::size_t first = 0; first < count; first += kBlock) {
        const std::size_t n = std::min(kBlock, count - first);
        for (std::size_t i = 0; i < n; ++i) {
            inv_x[i] = 1.0 / dir_x[first + i];
            inv_y[i] = 1.0 / dir_y[first + i];
        }
        if (n % 2 == 1) {
            // Fills up the last pair; its second result is not used.
            inv_x[n] = 1.0;
            inv_y[n] = 1.0;
        }
        std::fill(nearest, nearest + n + n % 2, max_range);

        for (const AABB& box : boxes) {
            const __m128d lo_x = _mm_set1_pd(box.lo.x - origin.x);
            const __m128d hi_x = _mm_set1_pd(box.hi.x - origin.x);
            const __m128d lo_y = _mm_set1_pd(box.lo.y - origin.y);
            const __m128d hi_y = _mm_set1_pd(box.hi.y - origin.y);
            for (std::size_t i = 0; i < n; i += 2) {
                const __m128d ix = _mm_load_pd(inv_x + i);
                const __m128d iy = _mm_load_pd(inv_y + i);
                const __m128d x1 = _mm_mul_pd(lo_x, ix);
                const __m128d x2 = _mm_mul_pd(hi_x, ix);
                const __m128d y1 = _mm_mul_pd(lo_y, iy);
                const __m128d y2 = _mm_mul_pd(hi_y, iy);

                // For equal operands the second one is returned. With this order
                // a hit at distance zero is +0.0, never -0.0, as in ray_aabb.
                __m128d t_min = _mm_max_pd(_mm_min_pd(x1, x2), zero);
                t_min = _mm_max_pd(_mm_min_pd(y1, y2), t_min);
                const __m128d t_max = _mm_min_pd(_mm_max_pd(x1, x2), _mm_max_pd(y1, y2));

                const __m128d hit = _mm_cmple_pd(t_min, t_max);
                const __m128d t =
                    _mm_or_pd(_mm_and_pd(hit, t_min), _mm_andnot_pd(hit, no_hit));
                _mm_store_pd(nearest + i, _mm_min_pd(t, _mm_load_pd(nearest + i)));
            }
        }

        for (std::size_t i = 0; i < n; ++i) {
            // Rays parallel to an axis can produce 0 * infinity above.
            const bool usable = std::isfinite(inv_x[i]) && std::isfinite(inv_y[i]);
            ranges[first + i] =
                usable ? nearest[i]
                       : cast_ray(origin, {dir_x[first + i], dir_y[first + i]}, boxes, max_range);
        }
    }
#else
    for (std::size_t i = 0; i < count; ++i) {
        ranges[i] = cast_ray(origin, {dir_x[i], dir_y[i]}, boxes, max_range);
    }
#endif
}

}  // namespace robotsim