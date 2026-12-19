#include "matches.hpp"
#include "image_search/index.hpp"
#include <filesystem>
#include <fstream>
#include <cstdint>
using namespace std;

vector<Keypoint> extract_keypoints(const string& filename,int max_features){
    cv::Mat img = cv::imread(filename, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        throw runtime_error("Could not open or find the image: " + filename);
    }
    // 0 keeps all keypoints; otherwise keep the strongest max_features by response
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(max(0, max_features));
    vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    sift->detectAndCompute(img, cv::noArray(), keypoints, descriptors);

    vector<Keypoint> keypoints_vec(keypoints.size());
    for (int r = 0; r < descriptors.rows; ++r) {
        Keypoint& kp = keypoints_vec[r];
        kp.x = keypoints[r].pt.x;
        kp.y = keypoints[r].pt.y;
        kp.descriptor.assign(descriptors.ptr<float>(r), descriptors.ptr<float>(r) + descriptors.cols);
    }
    return keypoints_vec;
}

vector<Match> lowe_matches(const vector<Keypoint>& query,const vector<Keypoint>& dataset,double r){
    vector<Match> matches;
    if(dataset.size()<2){
        return matches; // need at least 2 neighbours for ratio test
    }
    for(size_t i=0;i<query.size();++i){
        int best_idx = -1;
        float best_dist = numeric_limits<float>::max();
        float second_best_dist = numeric_limits<float>::max();
        for(size_t j=0;j<dataset.size();++j){
            float dist = squared_distance(query[i].descriptor,dataset[j].descriptor);
            if(dist < best_dist){
                second_best_dist = best_dist;
                best_dist = dist;
                best_idx = (int)j;
            }else if(dist < second_best_dist){
                second_best_dist = dist;
            }
        }
        // Lowe's ratio test using squared distances
        if(best_idx != -1 && best_dist < r * r * second_best_dist){
            matches.push_back({(int)i,best_idx});
        }
    }
    return matches;
}
