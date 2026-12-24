// Reads the prepare-stage cache(images.tsv (one row per image) + .f32)
#include "cache.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

using namespace std;
namespace fs = filesystem;

// the .f32 blobs are written/read as raw bytes
static void require_little_endian() {
    uint16_t x = 1;
    if (*reinterpret_cast<uint8_t*>(&x) != 1)
        throw runtime_error(".f32 files are little-endian; big-endian hosts are not supported");
}

// write to a .tmp then rename
static void atomic_write(const string& path, const string& bytes) {
    if (fs::path(path).has_parent_path()) fs::create_directories(fs::path(path).parent_path());
    string tmp = path + ".tmp";
    {
        ofstream out(tmp, ios::binary);
        out.write(bytes.data(), bytes.size());
        if (!out) throw runtime_error("could not write " + tmp);
    }
    fs::rename(tmp, path);
}

//dump a rows x cols float matrix as raw bytes
void write_f32(const string& path, const float* data, size_t rows, size_t cols) {
    require_little_endian();
    atomic_write(path, string(reinterpret_cast<const char*>(data), rows * cols * sizeof(float)));
}

//load a .f32 blob as a matrix
Matrix read_f32(const string& path, size_t cols) {
    require_little_endian();
    ifstream in(path, ios::binary | ios::ate); // open at the end to read the size
    if (!in) throw runtime_error("missing cache file " + path + " (run `verify prepare` first)");
    size_t bytes = in.tellg();
    if (cols == 0 || bytes % (cols * sizeof(float)) != 0)
        throw runtime_error(path + ": size " + to_string(bytes) + " is not a multiple of " +
                            to_string(cols) + " floats");
    Matrix m;
    m.cols = cols;
    m.rows = bytes / (cols * sizeof(float));
    m.data.resize(m.rows * cols);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(m.data.data()), bytes);
    if (!in) throw runtime_error("could not read " + path);
    return m;
}

// (start = first keypoint row of this image in local.f32, m = number of its keypoints)
void write_images_tsv(const string& cache_dir, const vector<ImageRecord>& images) {
    ostringstream s;
    for (const auto& r : images)
        s << r.id << '\t' << r.path << '\t' << r.W << '\t' << r.H << '\t' << r.start << '\t' << r.m << '\n';
    atomic_write(cache_dir + "/images.tsv", s.str());
}

// parse images.tsv back into records (same column order as write_images_tsv)
vector<ImageRecord> read_images_tsv(const string& cache_dir) {
    string path = cache_dir + "/images.tsv";
    ifstream in(path);
    if (!in) throw runtime_error("missing " + path + " (run `verify prepare` first)");
    vector<ImageRecord> images;
    string line;
    while (getline(in, line)) {
        if (line.empty()) continue;
        istringstream f(line);
        ImageRecord r;
        string W, H, start, m;
        if (!getline(f, r.id, '\t') || !getline(f, r.path, '\t') || !getline(f, W, '\t') ||
            !getline(f, H, '\t') || !getline(f, start, '\t') || !getline(f, m))
            throw runtime_error(path + ": bad line: " + line);
        r.W = stoi(W); r.H = stoi(H); r.start = stoull(start); r.m = stoul(m);
        images.push_back(move(r));
    }
    return images;
}

// open the cache and validate its invariants up front
Cache::Cache(const string& dir) : dir_(dir), images_(read_images_tsv(dir)) {
    require_little_endian();
    string local = dir + "/local.f32";
    local_.open(local, ios::binary);
    if (!local_) throw runtime_error("missing cache file " + local + " (run `verify prepare` first)");
    uint64_t bytes = fs::file_size(local), row_bytes = LOCAL_COLS * sizeof(float);
    if (bytes % row_bytes != 0) throw runtime_error(local + " is not a whole number of keypoint rows");
    uint64_t expected = 0; // where the next image's rows must start if ranges are back-to-back
    for (size_t i = 0; i < images_.size(); ++i) {
        const auto& r = images_[i];
        if (!index_.emplace(r.id, i).second) throw runtime_error("duplicate image id " + r.id);
        if (r.start != expected) throw runtime_error("images.tsv: " + r.id + " does not start where the previous image ends");
        expected += r.m;
    }
    if (expected != bytes / row_bytes)
        throw runtime_error("images.tsv lists " + to_string(expected) + " keypoints but local.f32 has " +
                            to_string(bytes / row_bytes) + " rows");
}

//row of an image in images_ / local.f32, by id
size_t Cache::index(const string& id) const {
    auto it = index_.find(id);
    if (it == index_.end()) throw runtime_error("unknown image id " + id);
    return it->second;
}

//absolute path to the image file
string Cache::path(const string& id) const {
    fs::path p = images_[index(id)].path;
    return (p.is_absolute() ? p : fs::path(dir_) / p).string();
}

//read one image's keypoints straight from local.f32 
vector<Keypoint> Cache::keypoints(const string& id) const {
    const auto& r = images_[index(id)];
    vector<float> buf((size_t)r.m * LOCAL_COLS);
    local_.clear(); // drop any eof/fail flag left by a previous read
    local_.seekg(r.start * LOCAL_COLS * sizeof(float));
    local_.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(float));
    if (!local_) throw runtime_error("could not read the keypoints of " + id + " from local.f32");
    vector<Keypoint> kps(r.m);
    // each row is [x, y, size, angle, 128 RootSIFT]; we keep x/y and the descriptor, skip size/angle
    for (uint32_t k = 0; k < r.m; ++k) {
        const float* row = buf.data() + (size_t)k * LOCAL_COLS;
        kps[k].x = row[0];
        kps[k].y = row[1];
        kps[k].descriptor.assign(row + 4, row + LOCAL_COLS);
    }
    return kps;
}

// ]load a per-image global matrix (bovw or dino) and check it has one row per image
Matrix Cache::global(const string& name, size_t cols) const {
    Matrix m = read_f32(dir_ + "/" + name + ".f32", cols);
    if (m.rows != images_.size())
        throw runtime_error(name + ".f32 has " + to_string(m.rows) + " rows but images.tsv has " +
                            to_string(images_.size()) + " images");
    return m;
}
