#pragma once
#include "parse_args.hpp"
#include "dataset_loader.hpp"
#include "include/image_search/search.hpp"
#include "cache.hpp"
#include <vector>
#include <string>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <regex>
#include <algorithm>
#include <unordered_map>

// Build the Vocabulary (K-Means) using a subset of SIFT descriptors from the training images
std::vector<std::vector<float>> build_vocabulary(const std::vector<Image>& train_images, int k_vocab, int max_sift_features, int seed = 1);

// Load the vocabulary from the cache, or build it and store it in the cache
std::vector<std::vector<float>> load_vocabulary(const std::vector<Image>& train_images, const Args& args);

// Convert a set of raw images into BoVW normalized histograms using the vocabulary (all SIFT descriptors are used).
// Vectors already in the cache are reused, new ones are added to it.
std::vector<std::vector<float>> compute_dataset_bovw(const std::vector<Image>& images, const std::vector<std::vector<float>>& vocabulary, VectorCache& cache);

// Load the first D MIRFlickr images in ascending number order (im1.jpg, im2.jpg, ...).
// Images without any SIFT descriptor are skipped and replaced by the next one.
// Appends their ids and BoVW vectors to ids/bovw and returns how many were added.
// Vectors already in the cache are reused, new ones are added to it.
// The file path of every added image is stored in paths (id -> path).
int load_distractors(const std::string& mir_directory, int D, const std::vector<std::vector<float>>& vocabulary,
                     VectorCache& cache, std::vector<std::string>& ids, std::vector<std::vector<float>>& bovw,
                     std::unordered_map<std::string, std::string>& paths);

// Everything the search/verify executables need: queries, ground truth and the (shuffled) database
struct Data {
    std::vector<Image> queries;
    std::vector<std::vector<float>> query_bovw;
    std::vector<std::vector<std::string>> ground_truth;
    std::vector<std::string> db_ids;
    std::vector<std::vector<float>> db_bovw;
    std::unordered_map<std::string, std::string> paths; // image id -> file path (queries and database)
};

// Loads the split, builds/loads the vocabulary, computes the BoVW vectors and shuffles the database with -seed
Data prepare_data(const Args& args);

// Initialize the correct SearchMethod dynamically based on the parsed Arguments
SearchMethod* initialize_search_method(const Args& args);

// Evaluate all queries against the search index, compute Recall@5/@10, AP@10 and query time,
// and write the rankings and metrics to output_file
void evaluate_queries(SearchMethod* searcher, const std::string& method, const std::vector<Image>& query_images, const std::vector<std::vector<float>>& query_bovw, const std::vector<std::vector<std::string>>& ground_truth, const std::string& output_file);