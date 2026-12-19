#include "matches.hpp"
#include "cache.hpp"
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

// File format: [count] then for every keypoint [x][y][128 floats]
vector<Keypoint> load_keypoints(const string& id,const string& filename,int max_features){
    string name = id;
    replace(name.begin(), name.end(), '/', '_'); // v_bird/2 -> v_bird_2
    filesystem::path path = filesystem::path(CACHE_DIR) / ("keypoints_N" + to_string(max_features)) / (name + ".bin");

    ifstream in(path, ios::binary);
    if (in) {
        uint32_t n;
        in.read(reinterpret_cast<char*>(&n), sizeof(n));
        vector<Keypoint> kps(n);
        for (auto& kp : kps) {
            in.read(reinterpret_cast<char*>(&kp.x), sizeof(double));
            in.read(reinterpret_cast<char*>(&kp.y), sizeof(double));
            kp.descriptor.resize(128);
            in.read(reinterpret_cast<char*>(kp.descriptor.data()), 128 * sizeof(float));
        }
        if (in) return kps;
        cerr << "Warning: corrupted keypoint cache " << path << ", recomputing" << endl;
    }

    vector<Keypoint> kps = extract_keypoints(filename, max_features);
    filesystem::create_directories(path.parent_path());
    // write atomically via a temp file
    filesystem::path tmp = path;
    tmp += ".tmp";
    {
        ofstream out(tmp, ios::binary);
        uint32_t n = kps.size();
        out.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (const auto& kp : kps) {
            out.write(reinterpret_cast<const char*>(&kp.x), sizeof(double));
            out.write(reinterpret_cast<const char*>(&kp.y), sizeof(double));
            out.write(reinterpret_cast<const char*>(kp.descriptor.data()), 128 * sizeof(float));
        }
        if (!out) throw runtime_error("could not write keypoint cache " + tmp.string());
    }
    filesystem::rename(tmp, path);
    return kps;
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
