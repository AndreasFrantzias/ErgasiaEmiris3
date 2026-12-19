#include "include/pipeline.hpp"
#include "include/image_search/index.hpp"
#include "include/image_search/split.hpp"
#include <random>
using namespace std;

vector<vector<float>> build_vocabulary(const vector<Image>& train_images, int k_vocab, int max_sift_features, int seed) {
    vector<vector<float>> all_descriptors;
    cout << "Extracting SIFT descriptors for vocabulary training..." << endl;

    // different seed per image so random subsets are independent but reproducible
    for (size_t i = 0; i < train_images.size(); ++i) {
        vector<vector<float>> descriptors = extract_sift_descriptors(train_images[i].path, max_sift_features, seed + i);
        all_descriptors.insert(all_descriptors.end(), descriptors.begin(), descriptors.end());
    }

    cout << "Running K-Means to cluster " << all_descriptors.size() << " descriptors into " << k_vocab << " visual words." << endl;
    return kmeans(all_descriptors, k_vocab, 100, seed);
}

vector<vector<float>> load_vocabulary(const vector<Image>& train_images, const Args& args) {
    // The centroids are stored in the cache with ids "0" .. "K-1"
    VectorCache cache(cache_path("vocab", args.vocab, args.S, args.seed));
    vector<vector<float>> vocab;
    if (cache.size() == static_cast<size_t>(args.vocab)) {
        cout << "Loaded vocabulary from the cache." << endl;
        for (size_t i = 0; i < cache.size(); ++i) vocab.push_back(cache.at(i));
        return vocab;
    }

    vocab = build_vocabulary(train_images, args.vocab, args.S, args.seed);
    for (size_t i = 0; i < vocab.size(); ++i) cache.insert(to_string(i), vocab[i]);
    cache.save();
    return vocab;
}

vector<vector<float>> compute_dataset_bovw(const vector<Image>& images, const vector<vector<float>>& vocabulary, VectorCache& cache) {
    vector<vector<float>> bovw_dataset;
    for (const auto& image : images) {
        if (const vector<float>* cached = cache.find(image.id)) {
            bovw_dataset.push_back(*cached);
            continue;
        }
        vector<vector<float>> descriptors = extract_sift_descriptors(image.path, 0);
        vector<float> histogram = compute_bovw_histogram(descriptors, vocabulary);
        cache.insert(image.id, histogram);
        bovw_dataset.push_back(histogram);
    }
    cache.save();
    return bovw_dataset;
}

int load_distractors(const string& mir_directory, int D, const vector<vector<float>>& vocabulary,
                     VectorCache& cache, vector<string>& ids, vector<vector<float>>& bovw,
                     unordered_map<string, string>& paths) {
    // sort im<number>.jpg by number and keep the first D images with valid SIFT descriptors
    if (D <= 0 || !filesystem::exists(mir_directory)) return 0;

    regex name_pattern(R"(im(\d+)\.jpg)");
    vector<pair<int, filesystem::path>> files;
    for (const auto& entry : filesystem::directory_iterator(mir_directory)) {
        smatch match;
        string name = entry.path().filename().string();
        if (entry.is_regular_file() && regex_match(name, match, name_pattern)) {
            files.push_back({stoi(match[1]), entry.path()});
        }
    }
    sort(files.begin(), files.end());

    int added = 0, skipped = 0;
    for (const auto& [number, path] : files) {
        if (added == D) break;
        string id = path.filename().string();
        const vector<float>* cached = cache.find(id);
        vector<float> histogram;
        if (cached) {
            histogram = *cached;
        } else {
            vector<vector<float>> descriptors = extract_sift_descriptors(path.string(), 0);
            if (!descriptors.empty()) histogram = compute_bovw_histogram(descriptors, vocabulary);
            cache.insert(id, histogram);
        }
        if (histogram.empty()) {
            skipped++;
            continue;
        }
        ids.push_back(id);
        bovw.push_back(histogram);
        paths[id] = path.string();
        added++;
    }
    cache.save();
    cout << "Loaded " << added << " distractors (skipped " << skipped << " images without SIFT descriptors)." << endl;
    if (added < D) {
        cerr << "Warning: only " << added << " of the requested " << D << " MIRFlickr images are usable." << endl;
    }
    return added;
}

Data prepare_data(const Args& args) {
    Data d;
    Split split = load_split(args.split);

    vector<Image> train_images;
    for (const auto& seq : split.train) {
        vector<Image> seq_images = load_dataset(args.hp, seq);
        train_images.insert(train_images.end(), seq_images.begin(), seq_images.end());
    }

    //for every sequence of the evaluation set: image 1 is the query, images 2..6 are database images and its ground truth
    vector<Image> database_images;
    const vector<string>& eval_set = (args.set == "test") ? split.test : split.validation;
    for (const auto& seq : eval_set) {
        vector<Image> seq_images = load_dataset(args.hp, seq);
        if (seq_images.empty()) continue;
        d.queries.push_back(seq_images[0]);
        vector<string> gt_ids;
        for (size_t i = 1; i < seq_images.size(); ++i) {
            database_images.push_back(seq_images[i]);
            d.db_ids.push_back(seq_images[i].id);
            gt_ids.push_back(seq_images[i].id);
        }
        d.ground_truth.push_back(gt_ids);
        for (const auto& img : seq_images) d.paths[img.id] = img.path;
    }

    cout << "Loaded " << train_images.size() << " train images, "
         << database_images.size() << " HPatches database images and "
         << d.queries.size() << " queries." << endl;

    vector<vector<float>> vocab = load_vocabulary(train_images, args);

    //compute BoVW (all SIFT descriptors of each image), reusing the cached vectors
    VectorCache hp_cache(cache_path("hpatches", args.vocab, args.S, args.seed));
    VectorCache mir_cache(cache_path("mirflickr", args.vocab, args.S, args.seed));
    cout << "Computing BoVW for Database..." << endl;
    d.db_bovw = compute_dataset_bovw(database_images, vocab, hp_cache);
    cout << "Computing BoVW for Distractors..." << endl;
    load_distractors(args.mir, args.D, vocab, mir_cache, d.db_ids, d.db_bovw, d.paths);
    cout << "Computing BoVW for Queries..." << endl;
    d.query_bovw = compute_dataset_bovw(d.queries, vocab, hp_cache);

    //shuffle the database (same permutation for vectors and ids), otherwise the HPatches images
    //are always first and methods that stop after M candidates (Hypercube) would favor them
    vector<size_t> order(d.db_bovw.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    mt19937 rng(args.seed);
    shuffle(order.begin(), order.end(), rng);
    vector<vector<float>> shuffled_bovw;
    vector<string> shuffled_ids;
    for (size_t i : order) {
        shuffled_bovw.push_back(d.db_bovw[i]);
        shuffled_ids.push_back(d.db_ids[i]);
    }
    d.db_bovw = std::move(shuffled_bovw);
    d.db_ids = std::move(shuffled_ids);
    return d;
}

SearchMethod* initialize_search_method(const Args& args) {
    if (args.method == Method::LSH) {
        return new LSHSearch(args.L, args.k, args.w, args.seed);
    } else if (args.method == Method::Hypercube) {
        return new HypercubeSearch(args.kproj, args.probes, args.M, args.w, args.seed);
    } else if (args.method == Method::IVFFlat) {
        return new IVFFlatSearch(args.kclusters, args.nprobe, args.seed);
    } else if (args.method == Method::IVFPQ) {
        return new IVFPQSearch(args.kclusters, args.nprobe, args.M, args.nbits, args.seed);
    } else {
        return new ExactSearch();
    }
}

void evaluate_queries(SearchMethod* searcher, const string& method, const vector<Image>& query_images, const vector<vector<float>>& query_bovw, const vector<vector<string>>& ground_truth, const string& output_file) {
    double total_recall_5 = 0.0;
    double total_recall_10 = 0.0;
    double total_ap_10 = 0.0;
    double total_time_ms = 0.0;
    int short_queries = 0; // queries with fewer than 10 results
    int num_queries = query_images.size();

    ofstream out(output_file);
    if (!out.is_open()) {
        throw runtime_error("could not open output file " + output_file);
    }
    out << method << "\n";

    // For each query: search, time only the search call, compute the metrics
    // and write its block (Query, Rank-1..Rank-10, Recall@5, Recall@10, AP@10).
    for (int i = 0; i < num_queries; ++i) {
        auto start_time = chrono::high_resolution_clock::now();
        vector<SearchResult> results = searcher->search(query_bovw[i], 10);
        auto end_time = chrono::high_resolution_clock::now();

        chrono::duration<double, milli> duration = end_time - start_time;
        total_time_ms += duration.count();

        // Missing positions count as non relevant, which the metric functions already do.
        if (results.size() < 10) short_queries++;

        double recall_5 = calculate_recall(results, ground_truth[i], 5);
        double recall_10 = calculate_recall(results, ground_truth[i], 10);
        double ap_10 = calculate_ap(results, ground_truth[i], 10);
        total_recall_5 += recall_5;
        total_recall_10 += recall_10;
        total_ap_10 += ap_10;

        // The query id is "<sequence>/1", the sequence_id is the part before '/'.
        const string& query_id = query_images[i].id;
        out << "Query: " << query_id.substr(0, query_id.find('/')) << "\n";
        for (size_t r = 0; r < results.size(); ++r) {
            out << "Rank-" << r + 1 << ": " << results[r].image_id << "\n";
        }
        out << "Recall@5: " << recall_5 << "\n";
        out << "Recall@10: " << recall_10 << "\n";
        out << "AP@10: " << ap_10 << "\n\n";
    }

    if (num_queries == 0) {
        cout << "No queries to evaluate." << endl;
        return;
    }

    double mean_recall_5 = total_recall_5 / num_queries;
    double mean_recall_10 = total_recall_10 / num_queries;
    double map_10 = total_ap_10 / num_queries;
    double avg_time_ms = total_time_ms / num_queries;

    out << "Mean Recall@5: " << mean_recall_5 << "\n";
    out << "Mean Recall@10: " << mean_recall_10 << "\n";
    out << "mAP@10: " << map_10 << "\n";
    out << "Average query time: " << avg_time_ms << "\n";

    cout << method << " results over " << num_queries << " queries:" << endl;
    cout << "Mean Recall@5: " << mean_recall_5 << endl;
    cout << "Mean Recall@10: " << mean_recall_10 << endl;
    cout << "mAP@10: " << map_10 << endl;
    cout << "Average query time (ms): " << avg_time_ms << endl;
    cout << "Queries with fewer than 10 results: " << short_queries << endl;
    cout << "Results saved to " << output_file << endl;
}
