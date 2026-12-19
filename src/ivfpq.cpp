#include "include/image_search/search.hpp"
#include "include/image_search/index.hpp"
using namespace std;

void IVFPQSearch::build_index(const vector<vector<float>>& dataset, const vector<string>& image_ids) {
    dataset_ = dataset;
    image_ids_ = image_ids;
    if (dataset_.empty()) return;

    int D = dataset_[0].size();
    if (D % M_ != 0) {
        throw runtime_error("Vector dimension must be divisible by M for IVFPQ");
    }
    d_sub_ = D / M_;

    const vector<vector<float>>& train = training_set(dataset_);
    if ((size_t)k_sub_ > train.size())
        throw runtime_error("IVFPQ: 2^nbits = " + to_string(k_sub_) + " sub-centroids but only " +
                            to_string(train.size()) + " training vectors");

    auto closest_coarse = [&](const vector<float>& x) {
        int closest = 0;
        float min_dist = numeric_limits<float>::max();
        for (size_t c = 0; c < coarse_centroids_.size(); ++c) {
            float dist = squared_distance(x, coarse_centroids_[c]);
            if (dist < min_dist) { min_dist = dist; closest = c; }
        }
        return closest;
    };
    auto residual = [&](const vector<float>& x, int c) {
        vector<float> r(D);
        for (int j = 0; j < D; ++j) r[j] = x[j] - coarse_centroids_[c][j];
        return r;
    };

    //1. Coarse quantizer: k-means on the training vectors
    coarse_centroids_ = kmeans(train, kclusters_, 100, seed_);

    //2. PQ codebooks: k-means on each segment of the training residuals
    vector<vector<float>> train_residuals;
    for (const auto& x : train) train_residuals.push_back(residual(x, closest_coarse(x)));
    sub_centroids_.resize(M_);
    for (int m = 0; m < M_; ++m) {
        vector<vector<float>> segment_data(train_residuals.size(), vector<float>(d_sub_));
        for (size_t i = 0; i < train_residuals.size(); ++i)
            for (int j = 0; j < d_sub_; ++j) segment_data[i][j] = train_residuals[i][m * d_sub_ + j];
        sub_centroids_[m] = kmeans(segment_data, k_sub_, 100, seed_ + m);
    }

    //3. Inverted lists and residuals of the database vectors
    inverted_lists_.assign(coarse_centroids_.size(), {});
    vector<vector<float>> residuals(dataset_.size());
    for (size_t i = 0; i < dataset_.size(); ++i) {
        int c = closest_coarse(dataset_[i]);
        inverted_lists_[c].push_back(i);
        residuals[i] = residual(dataset_[i], c);
    }

    // 4. Encode each residual vector using the sub-centroids
    pq_codes_.assign(dataset_.size(), vector<int>(M_));
    for (size_t i = 0; i < dataset_.size(); ++i) {
        for (int m = 0; m < M_; ++m) {
            // Find closest sub-centroid for the m-th segment
            int closest_sub = 0;
            float min_dist = numeric_limits<float>::max();

            // Build the segment vector
            vector<float> segment(d_sub_);
            for (int j = 0; j < d_sub_; ++j) {
                segment[j] = residuals[i][m * d_sub_ + j];
            }

            for (int k = 0; k < k_sub_; ++k) {
                float dist = squared_distance(segment, sub_centroids_[m][k]);
                if (dist < min_dist) {
                    min_dist = dist;
                    closest_sub = k;
                }
            }
            pq_codes_[i][m] = closest_sub;
        }
    }
}

vector<SearchResult> IVFPQSearch::search(const vector<float>& query, int top_k) {
    vector<SearchResult> results;
    if (coarse_centroids_.empty()) return results;

    // 1. Rank coarse centroids by distance to the query
    vector<pair<float, int>> centroid_dists;
    for (size_t c = 0; c < coarse_centroids_.size(); ++c) {
        centroid_dists.push_back({squared_distance(query, coarse_centroids_[c]), (int)c});
    }
    int probes = min(nprobe_, (int)centroid_dists.size());
    partial_sort(centroid_dists.begin(), centroid_dists.begin() + probes, centroid_dists.end());

    // Compute asymmetric distances using precomputed distance tables
    for (int p = 0; p < probes; ++p) {
        int c = centroid_dists[p].second;

        // Calculate the residual query: r_q = query - q_c
        vector<float> query_residual(query.size());
        for (size_t j = 0; j < query.size(); ++j) {
            query_residual[j] = query[j] - coarse_centroids_[c][j];
        }

        // Precompute distance table for this residual query
        // dist_table[m][k] = squared distance between m-th segment of query_residual and k-th sub-centroid of m-th PQ
        vector<vector<float>> dist_table(M_, vector<float>(k_sub_));
        for (int m = 0; m < M_; ++m) {
            vector<float> segment(d_sub_);
            for (int j = 0; j < d_sub_; ++j) {
                segment[j] = query_residual[m * d_sub_ + j];
            }
            for (int k = 0; k < k_sub_; ++k) {
                dist_table[m][k] = squared_distance(segment, sub_centroids_[m][k]);
            }
        }

        // Scan points in the inverted list for cluster c using the PQ codes
        for (int i : inverted_lists_[c]) {
            float dist_sq = 0;
            for (int m = 0; m < M_; ++m) {
                dist_sq += dist_table[m][pq_codes_[i][m]];
            }
            results.push_back({image_ids_[i], sqrt(dist_sq)});
        }
    }

    // Keep the top_k closest
    sort(results.begin(), results.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    });
    results.resize(min(top_k, (int)results.size()));
    return results;
}