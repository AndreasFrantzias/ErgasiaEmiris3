// verify run: retrieval (index -> C candidates -> both matchers -> RANSAC -> re-rank)
// or fixed (the 115 known (I1, Ij) pairs -> both matchers -> RANSAC -> compare with H_GT).
#include "verify.hpp"
#include "image_search/search.hpp"
#include "image_search/split.hpp"
#include "matches.hpp"
#include "ransac.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
using namespace std;
namespace fs = filesystem;

using Clock = chrono::steady_clock;
static double ms_since(Clock::time_point a) { return chrono::duration<double, milli>(Clock::now() - a).count(); }

struct Pair { string q, t; int rank; }; // a query/target pair and the target's rank in the candidate list
struct PairMatches { double ms = 0; vector<Match> matches; }; // matcher result for one pair (+ its time)
using MatchTable = map<pair<string, string>, PairMatches>; // matches keyed by (query, target)

static const char* MATCHERS[2] = {"classic", "lightglue"};

// format v for a TSV cell, or "NA" when the value is undefined for this row
static string na(double v, bool defined) {
    if (!defined) return "NA";
    ostringstream s;
    s << setprecision(6) << v;
    return s.str();
}

//matching
// one row of classic.tsv / lg.tsv: query  target  K  ms  then K pairs of (query_idx  target_idx)
static void write_matches(ofstream& out, const Pair& p, const PairMatches& pm) {
    out << p.q << '\t' << p.t << '\t' << pm.matches.size() << '\t' << fixed << setprecision(3) << pm.ms;
    out.unsetf(ios::floatfield);
    for (const Match& m : pm.matches) out << '\t' << m.q << '\t' << m.p;
    out << '\n';
}

// Classic matcher (ratio test) for every pair; also writes classic.tsv
static MatchTable classic_matches(const Cache& cache, const vector<Pair>& pairs, double rho, const string& path) {
    ofstream out(path);
    MatchTable table;
    string cur_q;
    vector<Keypoint> qk;
    for (const Pair& p : pairs) {
        if (p.q != cur_q) { qk = cache.keypoints(p.q); cur_q = p.q; }
        vector<Keypoint> tk = cache.keypoints(p.t);
        auto t0 = Clock::now();
        PairMatches pm;
        pm.matches = lowe_matches(qk, tk, rho);
        pm.ms = ms_since(t0);
        write_matches(out, p, pm);
        table[{p.q, p.t}] = move(pm);
    }
    if (!out) throw runtime_error("could not write " + path);
    return table;
}

//reads classic.tsv / lg.tsv: exactly one record per requested pair, indices within each image's points
static MatchTable read_matches(const Cache& cache, const vector<Pair>& pairs, const string& path) {
    set<pair<string, string>> requested;
    for (const Pair& p : pairs) requested.insert({p.q, p.t});
    ifstream in(path);
    if (!in) throw runtime_error("missing matcher output " + path);
    MatchTable table;
    string line;
    while (getline(in, line)) {
        if (line.empty()) continue;
        vector<string> f;
        stringstream ss(line);
        for (string x; getline(ss, x, '\t');) f.push_back(x);
        if (f.size() < 4) throw runtime_error(path + ": short line: " + line.substr(0, 80));
        auto key = make_pair(f[0], f[1]);
        if (!requested.count(key)) throw runtime_error(path + ": pair not requested: " + f[0] + " " + f[1]);
        if (table.count(key)) throw runtime_error(path + ": duplicate pair: " + f[0] + " " + f[1]);
        size_t K = stoul(f[2]);
        if (f.size() != 4 + 2 * K) throw runtime_error(path + ": expected " + to_string(2 * K) + " indices for " + f[0] + " " + f[1]);
        uint32_t mq = cache.images()[cache.index(f[0])].m, mt = cache.images()[cache.index(f[1])].m;
        PairMatches pm;
        pm.ms = stod(f[3]);
        for (size_t k = 0; k < K; ++k) {
            long i = stol(f[4 + 2 * k]), j = stol(f[5 + 2 * k]);
            if (i < 0 || j < 0 || (uint32_t)i >= mq || (uint32_t)j >= mt)
                throw runtime_error(path + ": point index out of range for " + f[0] + " " + f[1]);
            pm.matches.push_back({(int)i, (int)j});
        }
        table[key] = move(pm);
    }
    if (table.size() != requested.size())
        throw runtime_error(path + ": " + to_string(requested.size() - table.size()) + " requested pairs are missing");
    return table;
}

// pairs.tsv (input to the LightGlue step): query  target  rank, one line per pair
static void write_pairs(const vector<Pair>& pairs, const string& path) {
    ofstream out(path);
    for (const Pair& p : pairs) out << p.q << '\t' << p.t << '\t' << p.rank << '\n';
    if (!out) throw runtime_error("could not write " + path);
}

// classic.tsv in C++, lg.tsv through neural.py; returns {classic, lightglue}
static array<MatchTable, 2> match_all(const Cache& cache, const vector<Pair>& pairs, const Args& a) {
    write_pairs(pairs, a.out + "/pairs.tsv");
    cout << "Classic matcher on " << pairs.size() << " pairs..." << endl;
    classic_matches(cache, pairs, a.rho, a.out + "/classic.tsv");
    run_neural("lightglue --cache " + shell_quote(a.cache) + " --device " + a.device + " --seed " + to_string(a.seed) +
               " --pairs " + shell_quote(a.out + "/pairs.tsv") + " --out " + shell_quote(a.out + "/lg.tsv"));
    return {read_matches(cache, pairs, a.out + "/classic.tsv"), read_matches(cache, pairs, a.out + "/lg.tsv")};
}

//geometry
static Homography load_gt_homography(const string& target_path) {
    // HPatches: <seq>/j.ppm -> <seq>/H_1_j
    fs::path p(target_path);
    fs::path h = p.parent_path() / ("H_1_" + p.stem().string());
    ifstream in(h);
    Homography H;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            if (!(in >> H(r, c))) throw runtime_error("could not read ground-truth homography " + h.string());
    return H;
}

// Mean distance between the 4 corners of I1 projected by the two homographies (target pixels); inf if undefined
static double corner_error(const Homography& A, const Homography& B, int W, int H) {
    const double corners[4][2] = {{0, 0}, {(double)W, 0}, {(double)W, (double)H}, {0, (double)H}};
    double sum = 0;
    for (const auto& c : corners) {
        Eigen::Vector3d x(c[0], c[1], 1.0), a = A * x, b = B * x;
        if (abs(a.z()) < 1e-12 || abs(b.z()) < 1e-12) return numeric_limits<double>::infinity();
        sum += hypot(a.x() / a.z() - b.x() / b.z(), a.y() / a.z() - b.y() / b.z());
    }
    return isfinite(sum) ? sum / 4 : numeric_limits<double>::infinity();
}

static GeometricResult verify_pair(const vector<Match>& m, const vector<Keypoint>& qk, const vector<Keypoint>& tk,
                                   const Args& a) {
    GeometricResult g = ransac_homography(m, qk, tk, a.tau, a.T, a.p, a.adaptive != 0, a.seed);
    if (!g.success) { g.inlier_count = 0; g.median_error = 0; }
    return g;
}

//fixed mode
static void run_fixed(const Cache& cache, const vector<string>& seqs, const Args& a) {
    vector<Pair> pairs;
    for (const auto& seq : seqs)
        for (int j = 2; j <= 6; ++j) pairs.push_back({seq + "/1", seq + "/" + to_string(j), j - 1});
    auto tables = match_all(cache, pairs, a);

    // summary-fixed.tsv: set  matcher  mean(gt_frac)  mean(est_frac)  mean(corner_err)  success_rate
    ofstream summary(a.out + "/summary-fixed.tsv");
    for (int mi = 0; mi < 2; ++mi) {
        // results-<matcher>.tsv, one row per pair: query target M gt_matches gt_frac inliers est_frac
        //   ransac_success corner_err corner_ok(<5px) matcher_ms ransac_ms
        ofstream out(a.out + "/results-" + (mi == 0 ? string("classic") : string("lg")) + ".tsv");
        double sum_gt = 0, sum_est = 0, sum_corner = 0;
        int n_gt = 0, n_est = 0, n_corner = 0, successes = 0;
        for (const Pair& p : pairs) {
            const PairMatches& pm = tables[mi].at({p.q, p.t});
            vector<Keypoint> qk = cache.keypoints(p.q), tk = cache.keypoints(p.t);
            const ImageRecord& qr = cache.images()[cache.index(p.q)];
            Homography Hgt = load_gt_homography(cache.path(p.t));

            auto t0 = Clock::now();
            GeometricResult g = verify_pair(pm.matches, qk, tk, a);
            double ransac_ms = ms_since(t0);

            size_t M = pm.matches.size();
            int gt_matches = 0;
            for (const Match& m : pm.matches)
                if (reprojection_error({qk[m.q].x, qk[m.q].y}, {tk[m.p].x, tk[m.p].y}, Hgt) < a.tau) gt_matches++;
            double corner = g.success ? corner_error(g.homography, Hgt, qr.W, qr.H) : numeric_limits<double>::infinity();
            bool corner_ok = isfinite(corner);
            bool success = corner_ok && corner < 5.0;

            double gt_frac = M ? (double)gt_matches / M : 0, est_frac = M ? (double)g.inlier_count / M : 0;
            if (M) { sum_gt += gt_frac; n_gt++; }
            if (M && g.success) { sum_est += est_frac; n_est++; }
            if (corner_ok) { sum_corner += corner; n_corner++; }
            successes += success;

            out << p.q << '\t' << p.t << '\t' << M << '\t' << gt_matches << '\t' << na(gt_frac, M > 0) << '\t'
                << g.inlier_count << '\t' << na(est_frac, M > 0 && g.success) << '\t' << g.success << '\t'
                << na(corner, corner_ok) << '\t' << success << '\t' << na(pm.ms, true) << '\t' << na(ransac_ms, true) << '\n';
        }
        summary << a.set << '\t' << MATCHERS[mi] << '\t' << na(sum_gt / max(n_gt, 1), n_gt > 0) << '\t'
                << na(sum_est / max(n_est, 1), n_est > 0) << '\t' << na(sum_corner / max(n_corner, 1), n_corner > 0)
                << '\t' << na((double)successes / pairs.size(), true) << '\n';
        cout << MATCHERS[mi] << ": success rate " << successes << "/" << pairs.size() << endl;
    }
}

//retrieval mode 
static unique_ptr<SearchMethod> make_index(const Args& a) {
    switch (a.method) {
        case Method::LSH: return make_unique<LSHSearch>(a.L, a.k, (float)a.w, a.seed);
        case Method::Hypercube: return make_unique<HypercubeSearch>(a.k, a.probes, a.M, (float)a.w, a.seed);
        case Method::IVFFlat: return make_unique<IVFFlatSearch>(a.kclusters, a.nprobe, a.seed);
        case Method::IVFPQ: return make_unique<IVFPQSearch>(a.kclusters, a.nprobe, a.m, a.nbits, a.seed);
        default: return make_unique<ExactSearch>();
    }
}

struct Candidate {
    string id;
    int rank_before; // 1-based
    int matches = 0;
    GeometricResult g;
};

struct Totals {
    double r5b = 0, r10b = 0, apb = 0, r5a = 0, r10a = 0, apa = 0, recall_c = 0, overlap = 0;
    double search_ms = 0, match_ms = 0, verify_ms = 0;
    int short_queries = 0;
};

static void run_retrieval(const Cache& cache, const Split& split, const vector<string>& seqs, const Args& a) {
    bool dino = a.repr == "dino";
    size_t dim = dino ? DINO_DIM : read_f32(a.cache + "/vocab.f32", 128).rows;
    Matrix G = cache.global(dino ? "dino" : "bovw", dim);
    if (a.method == Method::IVFPQ && dim % a.m != 0)
        throw runtime_error("-m " + to_string(a.m) + " must divide the vector dimension " + to_string(dim));
    auto vec = [&](const string& id) { const float* r = G.row(cache.index(id)); return vector<float>(r, r + dim); };

    // database: the 5 relevant shots of every evaluation sequence + the first D usable distractors
    vector<string> queries, db_ids;
    map<string, vector<string>> relevant;
    for (const auto& seq : seqs) {
        queries.push_back(seq + "/1");
        for (int j = 2; j <= 6; ++j) { db_ids.push_back(seq + "/" + to_string(j)); relevant[seq + "/1"].push_back(db_ids.back()); }
    }
    int actual_D = 0;
    for (const auto& r : cache.images()) {
        if (actual_D == a.D) break;
        if (r.id.find('/') == string::npos) { db_ids.push_back(r.id); actual_D++; } // MIRFlickr ids have no '/'
    }
    if (actual_D < a.D) cerr << "Warning: only " << actual_D << " of the requested " << a.D << " distractors are available" << endl;
    vector<vector<float>> db;
    for (const auto& id : db_ids) db.push_back(vec(id));

    vector<vector<float>> training;
    for (const auto& seq : split.train)
        for (int j = 1; j <= 6; ++j) training.push_back(vec(seq + "/" + to_string(j)));

    auto index = make_index(a);
    index->set_training(training);
    auto t0 = Clock::now();
    index->build_index(db, db_ids);
    double build_ms = ms_since(t0);
    ExactSearch exact; // reference list for ann_overlap_C (not timed)
    exact.build_index(db, db_ids);
    cout << "Index " << method_name(a.method) << " on " << db.size() << " vectors (D=" << actual_D << ") built in "
         << build_ms << " ms" << endl;

    // 1. candidates
    vector<Pair> pairs;
    map<string, double> search_ms, overlap;
    map<string, vector<string>> cand_ids;
    for (const auto& q : queries) {
        vector<float> qv = vec(q);
        auto t = Clock::now();
        vector<SearchResult> res = index->search(qv, a.C);
        search_ms[q] = ms_since(t);
        set<string> seen;
        for (const auto& r : res)
            if ((int)cand_ids[q].size() < a.C && seen.insert(r.image_id).second) cand_ids[q].push_back(r.image_id);
        vector<SearchResult> ex = exact.search(qv, a.C);
        int common = 0;
        for (const auto& r : ex) common += seen.count(r.image_id);
        overlap[q] = ex.empty() ? 1.0 : (double)common / ex.size();
        for (size_t i = 0; i < cand_ids[q].size(); ++i) pairs.push_back({q, cand_ids[q][i], (int)i + 1});
    }

    // 2. both matchers on the same list
    auto tables = match_all(cache, pairs, a);

    // 3. RANSAC + re-ranking per matcher
    // queries.tsv, one row per (query, matcher): query matcher n_cands recall_C overlap
    //   R5/R10/mAP before re-ranking, R5/R10/mAP after, then search/match/verify/total ms
    ofstream qout(a.out + "/queries.tsv");
    ofstream summary(a.out + "/summary-retrieval.tsv");
    for (int mi = 0; mi < 2; ++mi) {
        // results-<matcher>.tsv, one row per candidate: query cand rank_before rank_after matches
        //   ransac_success inliers median_error
        ofstream out(a.out + "/results-" + (mi == 0 ? string("classic") : string("lg")) + ".tsv");
        Totals tot;
        for (const auto& q : queries) {
            const vector<string>& gt = relevant[q];
            const vector<string>& ids = cand_ids[q];
            vector<Keypoint> qk = cache.keypoints(q);
            vector<vector<Keypoint>> tks;
            for (const auto& id : ids) tks.push_back(cache.keypoints(id));

            vector<Candidate> cands;
            double match_ms = 0;
            auto t = Clock::now();
            for (size_t i = 0; i < ids.size(); ++i) {
                const PairMatches& pm = tables[mi].at({q, ids[i]});
                match_ms += pm.ms;
                cands.push_back({ids[i], (int)i + 1, (int)pm.matches.size(), verify_pair(pm.matches, qk, tks[i], a)});
            }
            // valid first (more inliers, then smaller median, then better initial rank), the rest in initial order
            stable_sort(cands.begin(), cands.end(), [](const Candidate& x, const Candidate& y) {
                if (x.g.success != y.g.success) return x.g.success;
                if (!x.g.success) return x.rank_before < y.rank_before;
                if (x.g.inlier_count != y.g.inlier_count) return x.g.inlier_count > y.g.inlier_count;
                if (x.g.median_error != y.g.median_error) return x.g.median_error < y.g.median_error;
                return x.rank_before < y.rank_before;
            });
            double verify_ms = ms_since(t); // RANSAC of all candidates + final sort

            vector<SearchResult> before, after;
            for (const auto& id : ids) before.push_back({id, 0});
            for (size_t r = 0; r < cands.size(); ++r) {
                const Candidate& c = cands[r];
                after.push_back({c.id, 0});
                out << q << '\t' << c.id << '\t' << c.rank_before << '\t' << r + 1 << '\t' << c.matches << '\t'
                    << c.g.success << '\t' << c.g.inlier_count << '\t' << na(c.g.median_error, c.g.success) << '\n';
            }
            double recall_c = calculate_recall(before, gt, (int)before.size());
            double r5b = calculate_recall(before, gt, 5), r10b = calculate_recall(before, gt, 10), apb = calculate_ap(before, gt, 10);
            double r5a = calculate_recall(after, gt, 5), r10a = calculate_recall(after, gt, 10), apa = calculate_ap(after, gt, 10);
            double total = search_ms[q] + match_ms + verify_ms;
            qout << q << '\t' << MATCHERS[mi] << '\t' << ids.size() << '\t' << na(recall_c, true) << '\t' << na(overlap[q], true)
                 << '\t' << na(r5b, true) << '\t' << na(r10b, true) << '\t' << na(apb, true) << '\t' << na(r5a, true) << '\t'
                 << na(r10a, true) << '\t' << na(apa, true) << '\t' << na(search_ms[q], true) << '\t' << na(match_ms, true)
                 << '\t' << na(verify_ms, true) << '\t' << na(total, true) << '\n';
            tot.r5b += r5b; tot.r10b += r10b; tot.apb += apb; tot.r5a += r5a; tot.r10a += r10a; tot.apa += apa;
            tot.recall_c += recall_c; tot.overlap += overlap[q];
            tot.search_ms += search_ms[q]; tot.match_ms += match_ms; tot.verify_ms += verify_ms;
            tot.short_queries += (int)ids.size() < a.C;
        }
        double n = max<size_t>(queries.size(), 1);
        // set D_requested D_actual index repr matcher | means: R5/R10/mAP before, after, recall_C, overlap |
        // queries with < C candidates | mean ms: search match verify total | index build ms
        summary << a.set << '\t' << a.D << '\t' << actual_D << '\t' << method_name(a.method) << '\t' << a.repr << '\t'
                << MATCHERS[mi];
        for (double v : {tot.r5b, tot.r10b, tot.apb, tot.r5a, tot.r10a, tot.apa, tot.recall_c, tot.overlap}) summary << '\t' << na(v / n, true);
        summary << '\t' << tot.short_queries;
        for (double v : {tot.search_ms, tot.match_ms, tot.verify_ms, tot.search_ms + tot.match_ms + tot.verify_ms})
            summary << '\t' << na(v / n, true);
        summary << '\t' << na(build_ms, true) << '\n';
        cout << MATCHERS[mi] << ": mAP@10 " << tot.apb / n << " -> " << tot.apa / n << ", mean total "
             << (tot.search_ms + tot.match_ms + tot.verify_ms) / n << " ms/query" << endl;
    }
}

void run_verify(const Args& a) {
    fs::create_directories(a.out);
    Cache cache(a.cache);
    Split split = load_split(a.split);
    const vector<string>& seqs = a.set == "test" ? split.test : split.validation;
    if (a.mode == "fixed") run_fixed(cache, seqs, a);
    else run_retrieval(cache, split, seqs, a);
    cout << "Results in " << a.out << endl;
}
