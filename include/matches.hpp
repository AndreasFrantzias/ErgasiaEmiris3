#pragma once
#include <vector>
#include <string>
struct Keypoint{
    double x,y; //raw coordinates
    std::vector<float> descriptor; // the 128-d descriptor vector for every img
};
struct Match{
    int q;//index of query point
    int p;//index of point in dataset
};

// Lowe ratio test: keep nearest neighbour if d1 < r * d2
std::vector<Match> lowe_matches(const std::vector<Keypoint>& query,const std::vector<Keypoint>& dataset,double r);

// Extract SIFT keypoints (max_features = 0 keeps all)
std::vector<Keypoint> extract_keypoints(const std::string& filename,int max_features);

// Load keypoints from cache or extract and cache them
std::vector<Keypoint> load_keypoints(const std::string& id,const std::string& filename,int max_features);
