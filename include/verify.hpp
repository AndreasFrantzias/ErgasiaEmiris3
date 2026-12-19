#pragma once
#include "cache.hpp"
#include "parse_args.hpp"
#include <string>
#include <vector>

// ---- features.cpp ----

// SIFT points of one image as local.f32 rows (x, y, scale, angle in radians, 128 RootSIFT)
struct ImageFeatures {
    int W = 0, H = 0;
    std::vector<float> rows; // m * LOCAL_COLS
    size_t m() const { return rows.size() / LOCAL_COLS; }
};

// Up to S strongest SIFT points; every non-zero descriptor becomes RootSIFT once,
// zero descriptors are dropped together with their point.
ImageFeatures extract_rootsift(const std::string& path, int S);

// L2-normalised BoVW histogram of the RootSIFT descriptors in `rows` (V = vocab.rows); all zeros if m == 0
std::vector<float> bovw_histogram(const std::vector<float>& rows, const Matrix& vocab);

// ---- prepare.cpp / run.cpp ----
void run_prepare(const Args& args);
void run_verify(const Args& args);

// Shell-quotes one argument
std::string shell_quote(const std::string& s);

// Runs `python3 neural.py <args>` (neural.py next to the executable); throws if it fails
void run_neural(const std::string& args);
