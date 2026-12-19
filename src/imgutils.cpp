#include "include/image_search/index.hpp"

using namespace std;

float squared_distance(const vector<float>& a, const vector<float>& b) {
     float dist = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return dist;
    //cause we have 128 dimensions 
}
vector<vector<float>> extract_sift_descriptors(const string& image_path, int max_features, unsigned seed) {
    vector<vector<float>> descriptors_vec;

    // 1. Load the image in grayscale using cv::imread
    cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        throw std::runtime_error("Could not open or find the image: " + image_path);
    }
    // 2. Initialize SIFT detector
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create();
    vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    // 3. Detect and compute keypoints and descriptors
    sift->detectAndCompute(image, cv::noArray(), keypoints, descriptors);
    //pick which rows to keep (all of them, or a random subset of max_features)
    vector<int> rows(descriptors.rows);
    for (int i = 0; i < descriptors.rows; ++i) rows[i] = i;
    // 4. Sample a maximum of 'max_features' descriptors (e.g., take the first N, or randomly shuffle)
    if (max_features > 0 && descriptors.rows > max_features) {
        mt19937 rng(seed);
        shuffle(rows.begin(), rows.end(), rng);
        rows.resize(max_features);
    }
    // 5. Convert the cv::Mat rows into std::vector<float> and push to descriptors_vec
    for (int r : rows) {
        vector<float> descriptor_row(descriptors.cols);
        for (int j = 0; j < descriptors.cols; ++j) {
            descriptor_row[j] = descriptors.at<float>(r, j);
        }
        descriptors_vec.push_back(descriptor_row);
    }
    return descriptors_vec;
}
vector<float> compute_bovw_histogram(const vector<vector<float>>& image_descriptors,
                                     const vector<vector<float>>& vocabulary) {
    // The size of the histogram must match the vocabulary size (K)
    vector<float> histogram(vocabulary.size(), 0.0f);
    // Loop over every descriptor 
    for(size_t i=0; i<image_descriptors.size(); ++i){
        int closest_centroid = -1;
        float min_dist = std::numeric_limits<float>::max();
        // Find the index of the closest centroid in 'vocabulary'
        for(size_t j=0; j<vocabulary.size(); ++j){
            float dist = squared_distance(image_descriptors[i], vocabulary[j]);
            if(dist < min_dist){
                min_dist = dist;
                closest_centroid = (int)j;
            }
        }
        // Increment histogram[index]
        if(closest_centroid != -1){
            histogram[closest_centroid]++;
        }
    }
    // Normalize the histogram
    float total = 0.0f;
    for (float val : histogram) {
        total += val;
    }
    if (total > 0) {
        for (float& val : histogram) {
            val /= total;
        }
    }
    return histogram;
}