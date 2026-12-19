#pragma once
#include <vector>
#include <array>
#include "matches.hpp"
#include "dlt.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

struct GeometricResult {
    bool success=false;          // valid homography with >= 4 final inliers
    int inlier_count=0;          // final inliers (after the refit) among all M matches
    double median_error=0.0;     // median reprojection error of the final inliers (pixels)
    Homography homography;       // refitted homography, query -> candidate
    std::vector<double> inliers; // reprojection errors of the final inliers
    std::vector<int> inlier_indices; // indices (into the matches) of the final inliers
};

// True if 4 points are degenerate (coinciding or nearly collinear) in either image
bool is_degenerate(const std::array<Point,4>& src, const std::array<Point,4>& dst);

double reprojection_error(const Point& src,
                          const Point& dst,
                          const Homography& H);

double compute_median(std::vector<double> v);

GeometricResult ransac_homography(const std::vector<Match>& matches,
                                   const std::vector<Keypoint>& qkps,
                                   const std::vector<Keypoint>& ckps,
                                   double tau, int T_max, double p, bool adaptive, unsigned seed=1);
