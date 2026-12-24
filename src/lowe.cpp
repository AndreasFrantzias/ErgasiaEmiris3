#include "matches.hpp"
#include "image_search/index.hpp"
#include <limits>
using namespace std;

// Classic descriptor matcher: for each query keypoint find its two nearest dataset descriptors and
// keep the match only if the nearest is clearly closer than the second (Lowe's ratio test).
vector<Match> lowe_matches(const vector<Keypoint>& query,const vector<Keypoint>& dataset,double r){
    vector<Match> matches;
    if(dataset.size()<2){
        return matches; // need at least 2 neighbours for ratio test
    }
    for(size_t i=0;i<query.size();++i){
        // track the best (nearest) and second-best squared distances over all dataset points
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
