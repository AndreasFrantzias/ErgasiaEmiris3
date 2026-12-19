#ifndef image_search_index_hpp
#define image_search_index_hpp
#include <vector>
#include <array>
#include <string>
#include <limits>
#include <random>
#include <algorithm>
#include <iostream>

// Runs Lloyd's Algorithm on a dataset of high-dimensional vectors.
// Returns K centroids (the Visual Vocabulary).
std::vector<std::vector<float>> kmeans(const std::vector<std::vector<float>>& points, int k, int max_iterations = 100, int seed = 1);

// Helper function to calculate squared Euclidean distance between two vectors.
float squared_distance(const std::vector<float>& a, const std::vector<float>& b);                                         
#endif