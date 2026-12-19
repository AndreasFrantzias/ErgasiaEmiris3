#ifndef image_search_index_hpp
#define image_search_index_hpp
#include <vector>
#include <array>
#include <string>
#include <limits>
#include <random>
#include <algorithm>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>

// Extracts SIFT descriptors from an image. If the image has more than max_features,
// a random subset of max_features is chosen (using seed). max_features <= 0 keeps all of them.
// Returns a matrix (vector of vectors) where each inner vector is a 128D float vector.
std::vector<std::vector<float>> extract_sift_descriptors(const std::string& image_path, int max_features = 0, unsigned seed = 1);
// Given an image's descriptors and the pre-computed K-Means vocabulary,
// computes the normalized Bag of Visual Words (BoVW) histogram.
std::vector<float> compute_bovw_histogram(const std::vector<std::vector<float>>& image_descriptors,
                                          const std::vector<std::vector<float>>& vocabulary);
// Runs Lloyd's Algorithm on a dataset of high-dimensional vectors.
// Returns K centroids (the Visual Vocabulary).
std::vector<std::vector<float>> kmeans(const std::vector<std::vector<float>>& points, int k, int max_iterations = 100, int seed = 1);

// Helper function to calculate squared Euclidean distance between two vectors.
float squared_distance(const std::vector<float>& a, const std::vector<float>& b);                                         
#endif