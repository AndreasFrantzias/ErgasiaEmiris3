#pragma once
#include "matches.hpp"
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

// Layout of the -cache directory (assignment 3, section 2):
//   images.tsv  id \t path \t W \t H \t start \t m     (written by C++)
//   local.f32   one row per keypoint: x y scale angle(rad) + 128 RootSIFT
//   vocab.f32   V rows x 128
//   bovw.f32    one row of V values per image, images.tsv order
//   dino.f32    one row of 384 values per image, images.tsv order (written by Python)
// .f32 files: raw little-endian float32, row after row, no header.

constexpr size_t LOCAL_COLS = 132;
constexpr size_t DINO_DIM = 384;

struct ImageRecord {
    std::string id;
    std::string path;   // absolute, or relative to the cache directory
    int W = 0, H = 0;   // size of the original image
    uint64_t start = 0; // first row in local.f32 (0-based)
    uint32_t m = 0;     // number of keypoints
};

// Row-major float32 matrix, as stored in a .f32 file
struct Matrix {
    std::vector<float> data;
    size_t rows = 0, cols = 0;
    const float* row(size_t i) const { return data.data() + i * cols; }
};

// Writes atomically (temp file + rename), so an interrupted prepare never leaves a broken file
void write_f32(const std::string& path, const float* data, size_t rows, size_t cols);
// Throws if the file size is not a multiple of cols floats
Matrix read_f32(const std::string& path, size_t cols);

void write_images_tsv(const std::string& cache_dir, const std::vector<ImageRecord>& images);
std::vector<ImageRecord> read_images_tsv(const std::string& cache_dir);

// Read-only view of a finished cache, used by `verify run`.
// local.f32 can be several GB (25k distractors), so keypoints are read on demand, not loaded.
class Cache {
public:
    // Loads images.tsv and checks it against the size of local.f32
    explicit Cache(const std::string& dir);

    const std::string& dir() const { return dir_; }
    const std::vector<ImageRecord>& images() const { return images_; }
    // Row of an image in images.tsv (= row in bovw.f32 / dino.f32); throws for an unknown id
    size_t index(const std::string& id) const;
    // Full path of the image file
    std::string path(const std::string& id) const;

    // Keypoints of one image (RootSIFT descriptors, original-image coordinates)
    std::vector<Keypoint> keypoints(const std::string& id) const;

    // Loads bovw.f32 (cols = V) or dino.f32 (cols = 384); rows must equal the number of images
    Matrix global(const std::string& name, size_t cols) const;

private:
    std::string dir_;
    std::vector<ImageRecord> images_;
    std::unordered_map<std::string, size_t> index_;
    mutable std::ifstream local_;
};
