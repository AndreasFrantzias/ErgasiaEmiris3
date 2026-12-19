#pragma once
#include <vector>
#include <cmath>
#include <Eigen/Dense>

using Homography = Eigen::Matrix3d;
struct Point{
    double x,y;
};
// Center points at origin and scale so mean distance is sqrt(2)
bool normalize_points(const std::vector<Point>& pts, std::vector<Point>& out, Eigen::Matrix3d& T);
bool solve_homography(const std::vector<Point>& src, const std::vector<Point>& dst, Homography& H);
bool valid_homography(const Homography& H);
// Normalized DLT: H = T'^-1 * H_n * T, scaled to unit Frobenius norm
bool normalize_dlt(const std::vector<Point>& src, const std::vector<Point>& dst, Homography& H);
