#include "verify.hpp"
#include "image_search/index.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
using namespace std;

// detect up to S SIFT keypoints and return RootSIFT descriptors(one row per kept keypoint)
ImageFeatures extract_rootsift(const string& path, int S) {
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) throw runtime_error("could not read image " + path);
    ImageFeatures f;
    f.W = img.cols;
    f.H = img.rows;

    vector<cv::KeyPoint> kps;
    cv::Mat desc;
    cv::SIFT::create(S)->detectAndCompute(img, cv::noArray(), kps, desc);

    // OpenCV may keep a few more than S (ties in response): keep the S strongest, deterministic order
    vector<int> order(kps.size());
    iota(order.begin(), order.end(), 0);
    stable_sort(order.begin(), order.end(), [&](int a, int b) { return kps[a].response > kps[b].response; });
    if ((int)order.size() > S) order.resize(S);

    for (int i : order) {
        const float* d = desc.ptr<float>(i);
        double sum = 0;
        for (int j = 0; j < 128; ++j) sum += d[j]; // SIFT values are >= 0, so this is the L1 norm
        if (sum <= 0) continue;                    // zero descriptor: drop it with its point
        f.rows.push_back(kps[i].pt.x);
        f.rows.push_back(kps[i].pt.y);
        f.rows.push_back(kps[i].size);
        f.rows.push_back(kps[i].angle * (float)(M_PI / 180.0)); // store angle in radians
        // RootSIFT = sqrt of the L1-normalised descriptor; L2 distance on it ~ Hellinger on SIFT
        for (int j = 0; j < 128; ++j) f.rows.push_back((float)sqrt(d[j] / sum));
    }
    return f;
}

//bag-of-visual-words: hard-assign each descriptor to its nearest vocabulary word
vector<float> bovw_histogram(const vector<float>& rows, const Matrix& vocab) {
    vector<float> h(vocab.rows, 0.0f);
    //count words, then L2-normalise the histogram (one bin per word)
    for (size_t r = 0; r < rows.size() / LOCAL_COLS; ++r) {
        const float* d = rows.data() + r * LOCAL_COLS + 4; // +4: skip x/y/size/angle, point at the descriptor
        size_t best = 0;
        float best_dist = numeric_limits<float>::max();
        for (size_t w = 0; w < vocab.rows; ++w) { // nearest word by squared L2 distance
            const float* c = vocab.row(w);
            float dist = 0;
            for (int j = 0; j < 128; ++j) { float x = d[j] - c[j]; dist += x * x; }
            if (dist < best_dist) { best_dist = dist; best = w; }
        }
        h[best] += 1;
    }
    double norm = 0;
    for (float v : h) norm += (double)v * v;
    if (norm > 0) for (float& v : h) v /= sqrt(norm);
    return h;
}

//wrap s in single quotes for a POSIX shell
string shell_quote(const string& s) {
    string q = "'";
    for (char c : s) q += (c == '\'') ? string("'\\''") : string(1, c);
    return q + "'";
}

void run_neural(const string& args) {
    string exe = filesystem::read_symlink("/proc/self/exe").parent_path().string();
    string cmd = "python3 " + shell_quote(exe + "/neural.py") + " " + args;
    cout << "$ " << cmd << endl;
    int rc = system(cmd.c_str());
    if (rc != 0) throw runtime_error("neural.py failed (exit status " + to_string(rc) + "): " + cmd);
}
