#include "dlt.hpp"

bool normalize_points(const std::vector<Point>& pts, std::vector<Point>& out, Eigen::Matrix3d& T) {
    int n = pts.size();
    double mean_x = 0.0, mean_y = 0.0;
    for (const auto& pt : pts) {
        mean_x += pt.x;
        mean_y += pt.y;
    }
    mean_x /= n;
    mean_y /= n;

    double mean_dist = 0.0;
    for (const auto& pt : pts) {
        mean_dist += std::hypot(pt.x - mean_x, pt.y - mean_y);
    }
    mean_dist /= n;
    if (!(mean_dist > 1e-10)) return false; // all points coincide
    double scale = std::sqrt(2.0) / mean_dist;

    T << scale, 0, -scale * mean_x,
         0, scale, -scale * mean_y,
         0, 0, 1;

    out.resize(n);
    for (int i = 0; i < n; ++i) {
        out[i].x = scale * (pts[i].x - mean_x);
        out[i].y = scale * (pts[i].y - mean_y);
    }
    return true;
}

bool solve_homography(const std::vector<Point>& src, const std::vector<Point>& dst, Homography& H) {
    // solve Ah = 0 via SVD
    int n = src.size();
    Eigen::MatrixXd A(2 * n, 9);
    for (int i = 0; i < n; i++) {
        double x = src[i].x, y = src[i].y;
        double u = dst[i].x, v = dst[i].y;

        A(2*i,   0)=-x;  A(2*i,   1)=-y;  A(2*i,   2)=-1;
        A(2*i,   3)= 0;  A(2*i,   4)= 0;  A(2*i,   5)= 0;
        A(2*i,   6)=u*x; A(2*i,   7)=u*y; A(2*i,   8)=u;

        A(2*i+1, 0)= 0;  A(2*i+1, 1)= 0;  A(2*i+1, 2)= 0;
        A(2*i+1, 3)=-x;  A(2*i+1, 4)=-y;  A(2*i+1, 5)=-1;
        A(2*i+1, 6)=v*x; A(2*i+1, 7)=v*y; A(2*i+1, 8)=v;
    }
    // full V needed when n=4 (A is 8x9)
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    Eigen::VectorXd h = svd.matrixV().col(8);
    H << h(0), h(1), h(2),
         h(3), h(4), h(5),
         h(6), h(7), h(8);
    return H.allFinite();
}

bool valid_homography(const Homography& H) {
    if (!H.allFinite()) return false;
    Eigen::JacobiSVD<Homography> svd(H);
    const Eigen::Vector3d& s = svd.singularValues();
    if (!(s(0) > 0.0)) return false;
    return s(2) / s(0) > 1e-8; // reject nearly singular matrices
}

bool normalize_dlt(const std::vector<Point>& src, const std::vector<Point>& dst, Homography& H) {
    if (src.size() < 4 || src.size() != dst.size()) return false;
    std::vector<Point> norm_src, norm_dst;
    Eigen::Matrix3d T_src, T_dst;

    if (!normalize_points(src, norm_src, T_src)) return false;
    if (!normalize_points(dst, norm_dst, T_dst)) return false;

    Homography H_n;
    if (!solve_homography(norm_src, norm_dst, H_n)) return false;

    // denormalize
    H = T_dst.inverse() * H_n * T_src;
    double norm = H.norm();
    if (!std::isfinite(norm) || norm < 1e-12) return false;
    H /= norm;
    return valid_homography(H);
}
