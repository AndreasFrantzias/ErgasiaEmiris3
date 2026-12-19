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
