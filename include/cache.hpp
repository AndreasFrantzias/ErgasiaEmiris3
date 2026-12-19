#pragma once
#include <string>
#include <vector>
#include <unordered_map>

// Directory where the vocabulary and the image vectors are cached between runs.
// They depend only on -vocab, -S and -seed, so every search method can reuse them.
#define CACHE_DIR "cache"

// An ordered id -> vector store, kept in a binary file.
// An empty vector is a valid value (used to remember images without SIFT descriptors).
class VectorCache {
public:
    // Loads the file if it exists, otherwise starts empty
    explicit VectorCache(const std::string& path);

    // Returns nullptr if the id is not cached
    const std::vector<float>* find(const std::string& id) const;
    void insert(const std::string& id, const std::vector<float>& vec);
    size_t size() const { return ids_.size(); }
    const std::vector<float>& at(size_t i) const { return vecs_[i]; }

    // Writes the file (only if something was inserted since it was loaded)
    void save();

private:
    std::string path_;
    std::vector<std::string> ids_;
    std::vector<std::vector<float>> vecs_;
    std::unordered_map<std::string, size_t> index_;
    bool dirty_ = false;
};

// Name of a cache file for the given vocabulary parameters, e.g. cache/hpatches_K200_S500_seed1.bin
std::string cache_path(const std::string& name, int vocab, int S, int seed);
