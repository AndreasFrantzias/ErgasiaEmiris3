#pragma once
#include "parse_args.hpp"
#include "pipeline.hpp"
#include "matches.hpp"
#include "ransac.hpp"
#include "image_search/search.hpp"
#include <string>
#include <vector>

// One of the C candidates of a query after geometric verification
struct VerifiedCandidate {
    std::string id;
    int orig_rank = 0;     // 0-based position in the initial retrieval list
    int matches = 0;       // M: matches accepted by the Lowe ratio test
    GeometricResult geo;   // RANSAC result (geo.success == false -> no valid homography, 0 inliers)
};

// Run Lowe matching + RANSAC on each candidate and sort by inliers (desc), median error (asc), orig_rank (asc)
std::vector<VerifiedCandidate> verify_candidates(const std::vector<Keypoint>& query_kps,
                                                 const std::vector<SearchResult>& candidates,
                                                 const std::vector<std::vector<Keypoint>>& candidate_kps,
                                                 const Args& args);

// Evaluate Top-C retrieval, geometric verification, and write results to args.output
void evaluate_verification(SearchMethod* searcher, const Data& data, const Args& args);
