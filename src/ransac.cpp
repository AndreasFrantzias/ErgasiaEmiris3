// RANSAC homography estimation: repeatedly fit H from 4 random matches, keep the model with the
// most inliers (reprojection error < tau), then refit on all inliers. See ransac_homography.
#include "ransac.hpp"
using namespace std;

// height of triangle abc over its longest side; also returns that longest side length.
// Small height means the three points are nearly collinear.
static double triangle_height(const Point& a, const Point& b, const Point& c, double& longest) {
    // height over the longest side = 2 * area / longest side
    double ab = hypot(b.x - a.x, b.y - a.y);
    double bc = hypot(c.x - b.x, c.y - b.y);
    double ca = hypot(a.x - c.x, a.y - c.y);
    longest = max({ab, bc, ca});
    double twice_area = abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
    return longest > 0 ? twice_area / longest : 0.0;
}

// a 4-point set is unusable if any two points nearly coincide or any three are nearly collinear
static bool degenerate_in_image(const array<Point,4>& pts) {
    // minimum distance and collinearity thresholds in pixels
    const double MIN_DIST = 1.0;
    const double MIN_HEIGHT = 1.0;
    const double MIN_REL = 0.01;

    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            if (hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y) < MIN_DIST) return true;

    static const int triplets[4][3] = {{0,1,2}, {0,1,3}, {0,2,3}, {1,2,3}};
    for (const auto& t : triplets) {
        double longest;
        double h = triangle_height(pts[t[0]], pts[t[1]], pts[t[2]], longest);
        if (h < max(MIN_HEIGHT, MIN_REL * longest)) return true;
    }
    return false;
}

// a sample is degenerate if it is degenerate in either image (no reliable homography from it)
bool is_degenerate(const array<Point,4>& src, const array<Point,4>& dst) {
    return degenerate_in_image(src) || degenerate_in_image(dst);
}

// median of v (sorts a copy); 0 for an empty vector
double compute_median(vector<double> v) {
    if (v.empty()) return 0.0;
    sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

// distance in pixels between H*src (dehomogenized) and dst; inf if the point maps to infinity
double reprojection_error(const Point& src, const Point& dst, const Homography& H) {
    double a = H(0,0)*src.x + H(0,1)*src.y + H(0,2);
    double b = H(1,0)*src.x + H(1,1)*src.y + H(1,2);
    double c = H(2,0)*src.x + H(2,1)*src.y + H(2,2);
    if (!(abs(c) > 1e-12)) return numeric_limits<double>::infinity();
    double dx = a/c - dst.x;
    double dy = b/c - dst.y;
    double e = sqrt(dx * dx + dy * dy);
    return isfinite(e) ? e : numeric_limits<double>::infinity();
}

// errors / indices of the matches with reprojection error < tau
static void collect_inliers(const vector<Point>& src, const vector<Point>& dst, const Homography& H, double tau,
                            vector<double>& errors, vector<int>& indices) {
    errors.clear();
    indices.clear();
    for (size_t i = 0; i < src.size(); ++i) {
        double e = reprojection_error(src[i], dst[i], H);
        if (e < tau) {
            errors.push_back(e);
            indices.push_back((int)i);
        }
    }
}

// Estimate the query->candidate homography from the given matches.
//   tau      inlier threshold (reprojection error in pixels)
//   T_max    maximum iterations; p, adaptive: optional early stop (see below)
// Returns the refitted model, its inliers and their errors; success=false if none is found.
GeometricResult ransac_homography(const vector<Match>& matches,
                                  const vector<Keypoint>& qkps,
                                  const vector<Keypoint>& ckps,
                                  double tau, int T_max, double p, bool adaptive, unsigned seed) {
    GeometricResult result;
    const int M = matches.size();
    if (M < 4) return result; // not enough matches for a homography

    // gather the pixel coordinates of each match's query and candidate keypoint
    vector<Point> src(M), dst(M);
    for (int i = 0; i < M; ++i) {
        src[i] = {qkps[matches[i].q].x, qkps[matches[i].q].y};
        dst[i] = {ckps[matches[i].p].x, ckps[matches[i].p].y};
    }

    mt19937 rng(seed);
    uniform_int_distribution<int> pick(0, M - 1);

    int best_count = 0;
    double best_median = numeric_limits<double>::infinity();
    vector<int> best_indices;
    vector<double> errors;
    vector<int> indices;

    long long T_current = T_max;
    for (long long t = 0; t < T_current; ++t) {
        // 4 distinct random correspondences
        array<int,4> sample;
        for (int i = 0; i < 4; ++i) {
            int s;
            do { s = pick(rng); } while (find(sample.begin(), sample.begin() + i, s) != sample.begin() + i);
            sample[i] = s;
        }

        array<Point,4> s_src, s_dst;
        for (int i = 0; i < 4; ++i) {
            s_src[i] = src[sample[i]];
            s_dst[i] = dst[sample[i]];
        }
        if (is_degenerate(s_src, s_dst)) continue;

        Homography H;
        if (!normalize_dlt(vector<Point>(s_src.begin(), s_src.end()),
                           vector<Point>(s_dst.begin(), s_dst.end()), H)) continue;

        collect_inliers(src, dst, H, tau, errors, indices);
        int count = indices.size();
        if (count == 0) continue;
        double median = compute_median(errors);
        // keep this model if it has more inliers, or the same count with a smaller median error
        if (count > best_count || (count == best_count && median < best_median)) {
            best_count = count;
            best_median = median;
            best_indices = indices;
        }

        // adaptive stop: shrink the iteration budget as the best inlier ratio w grows.
        // T = log(1 - p) / log(1 - w^4) iterations give probability p of hitting an all-inlier sample.
        if (adaptive && best_count > 0) {
            double w = (double)best_count / M;
            if (w >= 1.0) break;
            double w4 = pow(w, 4); // 4 independent inliers needed for one clean sample
            double denom = log1p(-w4);
            if (denom < 0) {
                double T_new = ceil(log(1.0 - p) / denom);
                if (T_new < (double)T_current) T_current = (long long)T_new;
            }
        }
    }

    if (best_count < 4) return result;

    // refit homography using all best inliers
    vector<Point> src_refit, dst_refit;
    for (int idx : best_indices) {
        src_refit.push_back(src[idx]);
        dst_refit.push_back(dst[idx]);
    }
    Homography H_refit;
    if (!normalize_dlt(src_refit, dst_refit, H_refit)) return result;

    // recompute final inliers over all M matches
    collect_inliers(src, dst, H_refit, tau, errors, indices);
    if (indices.size() < 4) return result;

    result.success = true;
    result.inlier_count = indices.size();
    result.median_error = compute_median(errors);
    result.homography = H_refit;
    result.inliers = errors;
    result.inlier_indices = indices;
    return result;
}
