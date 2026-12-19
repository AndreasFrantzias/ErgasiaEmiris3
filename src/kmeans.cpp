#include "index.hpp"
using namespace std;

vector<vector<float>> kmeans(const vector<vector<float>>& points, int k, int max_iterations, int seed) {
    vector<vector<float>> centroids(k);

    // Edge case: if k > number of points, just return the points
    if (points.size() <= static_cast<size_t>(k)) {
        return points;
    }

    //1: Initialization
    // Pick K random vectors from 'points' and assign them to 'centroids'.
    mt19937 gen(seed); // fixed seed for reproducible results
    uniform_int_distribution<> dis(0, points.size() - 1);
    for (int i = 0; i < k; ++i) {
        centroids[i] = points[dis(gen)];
    } 
    // This array will hold the index of the centroid that each point is assigned to.
    vector<int> assignments(points.size(), -1);

    for (int iteration = 0; iteration < max_iterations; ++iteration) {

        bool changed = false;

        //2: Expectation (Assignment Step)
        // For every point in 'points', find the closest centroid using squared_distance.
        // Update 'assignments[i]'. If the assignment changes, set changed = true.
        #pragma omp parallel for reduction(||:changed) schedule(static)
        for(size_t i = 0; i < points.size(); ++i) {
            float min_dist = numeric_limits<float>::max();
            int closest_centroid = -1;
            for(int j = 0; j < k; ++j) {
                float dist = squared_distance(points[i], centroids[j]);
                if(dist < min_dist) {
                    min_dist = dist;
                    closest_centroid = j;
                }
            }
            if(assignments[i] != closest_centroid) {
                assignments[i] = closest_centroid;
                changed = true;
            }
        }
        // If no points changed clusters,break early.
        if(!changed)break;
        //3: Maximization (Update Step)
        // Calculate the new means for each centroid.
        size_t dim = points[0].size();
        std::vector<std::vector<float>> sum_centroids(k, std::vector<float>(dim, 0.0f));
        std::vector<int> count_centroids(k, 0);
        for (size_t i = 0; i < points.size(); ++i) {
            int c = assignments[i];
            for (size_t d = 0; d < dim; ++d) {
                sum_centroids[c][d] += points[i][d];
            }
            count_centroids[c]++;
        }
        for (int j = 0; j < k; ++j) {
            if (count_centroids[j] > 0) {
                for (size_t d = 0; d < centroids[j].size(); ++d) {
                    centroids[j][d] = sum_centroids[j][d] / count_centroids[j];
                }
            } else {
                // Re-initialize empty clusters to a random point
                centroids[j] = points[dis(gen)];
            }
        }
       
    }
    return centroids;
}