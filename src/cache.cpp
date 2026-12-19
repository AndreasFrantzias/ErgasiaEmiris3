#include "cache.hpp"
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <cstdint>

using namespace std;

// File format: for every entry, [id length][id chars][vector size][floats]

VectorCache::VectorCache(const string& path) : path_(path) {
    ifstream in(path_, ios::binary);
    if (!in) return;

    uint32_t id_len, vec_len;
    while (in.read(reinterpret_cast<char*>(&id_len), sizeof(id_len))) {
        string id(id_len, '\0');
        in.read(&id[0], id_len);
        in.read(reinterpret_cast<char*>(&vec_len), sizeof(vec_len));
        vector<float> vec(vec_len);
        in.read(reinterpret_cast<char*>(vec.data()), vec_len * sizeof(float));
        if (!in) throw runtime_error("corrupted cache file " + path_ + " (delete it and rerun)");

        index_[id] = ids_.size();
        ids_.push_back(id);
        vecs_.push_back(vec);
    }
}

const vector<float>* VectorCache::find(const string& id) const {
    auto it = index_.find(id);
    return it == index_.end() ? nullptr : &vecs_[it->second];
}

void VectorCache::insert(const string& id, const vector<float>& vec) {
    auto it = index_.find(id);
    if (it != index_.end()) {
        vecs_[it->second] = vec;
    } else {
        index_[id] = ids_.size();
        ids_.push_back(id);
        vecs_.push_back(vec);
    }
    dirty_ = true;
}

void VectorCache::save() {
    if (!dirty_) return;
    filesystem::create_directories(filesystem::path(path_).parent_path());

    //write to a temporary file and rename it, so an interrupted run never leaves a broken cache
    string tmp = path_ + ".tmp";
    {
        ofstream out(tmp, ios::binary);
        for (size_t i = 0; i < ids_.size(); ++i) {
            uint32_t id_len = ids_[i].size(), vec_len = vecs_[i].size();
            out.write(reinterpret_cast<const char*>(&id_len), sizeof(id_len));
            out.write(ids_[i].data(), id_len);
            out.write(reinterpret_cast<const char*>(&vec_len), sizeof(vec_len));
            out.write(reinterpret_cast<const char*>(vecs_[i].data()), vec_len * sizeof(float));
        }
        if (!out) throw runtime_error("could not write cache file " + tmp);
    }
    filesystem::rename(tmp, path_);
    dirty_ = false;
}

string cache_path(const string& name, int vocab, int S, int seed) {
    return string(CACHE_DIR) + "/" + name + "_K" + to_string(vocab) + "_S" + to_string(S) + "_seed" + to_string(seed) + ".bin";
}
