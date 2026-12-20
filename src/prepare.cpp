// verify prepare: SIFT -> RootSIFT for every image, BoVW vocabulary (training split only),
// BoVW histograms, then DINO vectors through neural.py. Writes the files listed in cache.hpp.
#include "verify.hpp"
#include "dataset_loader.hpp"
#include "image_search/index.hpp"
#include "image_search/split.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
using namespace std;
namespace fs = filesystem;

using Clock = chrono::steady_clock;
// seconds elapsed since the given time point
static double secs(Clock::time_point a) { return chrono::duration<double>(Clock::now() - a).count(); }

// MIRFlickr images im<N>.jpg in ascending N, so "the first D distractors" is the same list for every system
static vector<Image> list_mirflickr(const string& dir) {
    if (!fs::is_directory(dir)) throw runtime_error("MIRFlickr directory not found: " + dir);
    regex pattern(R"(im(\d+)\.jpg)");
    vector<pair<long, Image>> files;
    for (const auto& e : fs::recursive_directory_iterator(dir)) {
        smatch m;
        string name = e.path().filename().string();
        if (e.is_regular_file() && regex_match(name, m, pattern)) files.push_back({stol(m[1]), {name, e.path().string()}});
    }
    sort(files.begin(), files.end(), [](auto& a, auto& b) { return a.first < b.first; });
    vector<Image> out;
    for (auto& f : files) out.push_back(f.second);
    return out;
}

// all 6 images of each requested HPatches sequence, in order; errors if a sequence is not complete
static vector<Image> hpatches_images(const string& hp, const vector<string>& seqs) {
    vector<Image> out;
    for (const auto& seq : seqs) {
        vector<Image> imgs = load_dataset(hp, seq);
        if (imgs.size() != 6) throw runtime_error("HPatches sequence " + seq + " does not have 6 images");
        out.insert(out.end(), imgs.begin(), imgs.end());
    }
    return out;
}

// full prepare pipeline: train BoVW vocabulary on the training RootSIFT, extract and stream local
// features + BoVW histograms for every image, then run DINO; writes all cache files (see cache.hpp)
void run_prepare(const Args& args) {
    auto t_all = Clock::now();
    fs::create_directories(args.cache);
    Split split = load_split(args.split);

    vector<Image> train = hpatches_images(args.hp, split.train);
    vector<Image> images = train;
    for (auto* seqs : {&split.validation, &split.test}) {
        vector<Image> v = hpatches_images(args.hp, *seqs);
        images.insert(images.end(), v.begin(), v.end());
    }
    size_t n_hp = images.size();
    vector<Image> mir = list_mirflickr(args.mir);
    images.insert(images.end(), mir.begin(), mir.end());
    cout << "Images: " << train.size() << " train, " << n_hp - train.size() << " validation+test, "
         << mir.size() << " MIRFlickr candidates" << endl;

    // 1. vocabulary from the training RootSIFT only
    auto t = Clock::now();
    vector<ImageFeatures> train_feats(train.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < train.size(); ++i) train_feats[i] = extract_rootsift(train[i].path, args.S);
    vector<vector<float>> train_desc;
    for (const auto& f : train_feats)
        for (size_t r = 0; r < f.m(); ++r)
            train_desc.emplace_back(f.rows.begin() + r * LOCAL_COLS + 4, f.rows.begin() + (r + 1) * LOCAL_COLS);
    cout << "Training vocabulary: " << train_desc.size() << " RootSIFT -> " << args.vocab << " words" << endl;
    vector<vector<float>> words = kmeans(train_desc, args.vocab, 100, args.seed);
    if ((int)words.size() != args.vocab) throw runtime_error("not enough training descriptors for -vocab");
    Matrix vocab;
    vocab.rows = words.size();
    vocab.cols = 128;
    for (const auto& w : words) vocab.data.insert(vocab.data.end(), w.begin(), w.end());
    write_f32(args.cache + "/vocab.f32", vocab.data.data(), vocab.rows, vocab.cols);
    cout << "Vocabulary done in " << secs(t) << " s" << endl;

    // 2. every image: keypoints -> local.f32 (streamed, it can be several GB), histogram -> bovw.f32
    t = Clock::now();
    string local_tmp = args.cache + "/local.f32.tmp";
    ofstream local(local_tmp, ios::binary);
    vector<ImageRecord> records;
    vector<float> bovw;
    uint64_t start = 0;
    size_t skipped = 0;
    const size_t CHUNK = 512;
    for (size_t c0 = 0; c0 < images.size(); c0 += CHUNK) {
        size_t c1 = min(images.size(), c0 + CHUNK);
        vector<ImageFeatures> feats(c1 - c0);
        vector<vector<float>> hists(c1 - c0);
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = c0; i < c1; ++i) {
            feats[i - c0] = i < train.size() ? move(train_feats[i]) : extract_rootsift(images[i].path, args.S);
            hists[i - c0] = bovw_histogram(feats[i - c0].rows, vocab);
        }
        for (size_t i = c0; i < c1; ++i) {
            const ImageFeatures& f = feats[i - c0];
            if (f.m() == 0) {
                if (i >= n_hp) { skipped++; continue; } // distractor without SIFT points: excluded
                cerr << "Warning: " << images[i].id << " has no SIFT points" << endl;
            }
            local.write(reinterpret_cast<const char*>(f.rows.data()), f.rows.size() * sizeof(float));
            records.push_back({images[i].id, fs::absolute(images[i].path).string(), f.W, f.H, start, (uint32_t)f.m()});
            start += f.m();
            bovw.insert(bovw.end(), hists[i - c0].begin(), hists[i - c0].end());
        }
        cout << "\rFeatures: " << c1 << "/" << images.size() << flush;
    }
    local.close();
    if (!local) throw runtime_error("could not write " + local_tmp);
    fs::rename(local_tmp, args.cache + "/local.f32");
    write_f32(args.cache + "/bovw.f32", bovw.data(), records.size(), vocab.rows);
    write_images_tsv(args.cache, records);
    cout << "\nLocal features + BoVW done in " << secs(t) << " s; " << records.size() - n_hp
         << " usable distractors (" << skipped << " without SIFT points excluded)" << endl;

    // 3. DINO CLS vectors (Python); prepare is complete once dino.f32 has a row per image
    t = Clock::now();
    run_neural("dino --cache " + shell_quote(args.cache) + " --device " + args.device +
               " --batch-size " + to_string(args.batch_size));
    Cache(args.cache).global("dino", DINO_DIM); // throws if dino.f32 is missing or has the wrong size
    cout << "DINO done in " << secs(t) << " s" << endl;
    cout << "prepare finished in " << secs(t_all) << " s" << endl;
}
