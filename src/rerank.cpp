#include "rerank.hpp"
#include <chrono>
#include <fstream>
#include <algorithm>
#include <filesystem>
#include <limits>
#include <opencv2/imgcodecs.hpp>

using namespace std;

Homography load_gt_homography(const string& image_path) {
    // database image "<seq>/j.ppm" -> "<seq>/H_1_j"
    filesystem::path p(image_path);
    filesystem::path h_path = p.parent_path() / ("H_1_" + p.stem().string());
    ifstream in(h_path);
    if (!in.is_open()) throw runtime_error("could not open ground-truth homography " + h_path.string());
    Homography H;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            if (!(in >> H(r, c))) throw runtime_error("malformed ground-truth homography " + h_path.string());
    return H;
}

double corner_error(const Homography& H_est, const Homography& H_gt, int width, int height) {
    const double corners[4][2] = {{0, 0}, {(double)width, 0}, {(double)width, (double)height}, {0, (double)height}};
    double sum = 0.0;
    for (const auto& c : corners) {
        Eigen::Vector3d x(c[0], c[1], 1.0);
        Eigen::Vector3d a = H_est * x, b = H_gt * x;
        if (abs(a.z()) < 1e-12 || abs(b.z()) < 1e-12) return numeric_limits<double>::infinity();
        sum += hypot(a.x() / a.z() - b.x() / b.z(), a.y() / a.z() - b.y() / b.z());
    }
    return sum / 4.0;
}

vector<VerifiedCandidate> verify_candidates(const vector<Keypoint>& query_kps,
                                            const vector<SearchResult>& candidates,
                                            const vector<vector<Keypoint>>& candidate_kps,
                                            const Args& args) {
    vector<VerifiedCandidate> verified(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        VerifiedCandidate& v = verified[i];
        v.id = candidates[i].image_id;
        v.orig_rank = (int)i;
        vector<Match> matches = lowe_matches(query_kps, candidate_kps[i], args.r);
        v.matches = (int)matches.size();
        v.geo = ransac_homography(matches, query_kps, candidate_kps[i],
                                  args.tau, args.T_Ransac, args.p_ran, args.adaptive != 0, args.seed);
        if (!v.geo.success) v.geo.inlier_count = 0;
    }

    stable_sort(verified.begin(), verified.end(), [](const VerifiedCandidate& a, const VerifiedCandidate& b) {
        if (a.geo.inlier_count != b.geo.inlier_count) return a.geo.inlier_count > b.geo.inlier_count;
        if (a.geo.success && b.geo.success && a.geo.median_error != b.geo.median_error)
            return a.geo.median_error < b.geo.median_error;
        return a.orig_rank < b.orig_rank;
    });
    return verified;
}

// Sums of every metric over a group of queries (all of them, or only i_* / v_* sequences)
struct Stats {
    int queries = 0;
    double before_r5 = 0, before_r10 = 0, before_ap = 0;    // initial BoVW ranking
    double matches_r5 = 0, matches_r10 = 0, matches_ap = 0; // baseline: re-ranked by Lowe matches
    double after_r5 = 0, after_r10 = 0, after_ap = 0;       // re-ranked by RANSAC inliers
    double candidate_ms = 0, verification_ms = 0;
    // homography quality over all relevant (query, ground-truth image) pairs;
    // pairs that are not in the Top-C (or have no valid H) count as failures
    int relevant_pairs = 0, valid_pairs = 0, accurate_pairs = 0, finite_error_pairs = 0;
    double corner_error = 0;
};

// Writes the mean lines of a group, every key prefixed with `prefix`
static void write_means(ostream& out, const Stats& s, const string& prefix) {
    double n = s.queries;
    out << prefix << "MeanBeforeRecall@5: " << s.before_r5 / n << "\n";
    out << prefix << "MeanBeforeRecall@10: " << s.before_r10 / n << "\n";
    out << prefix << "MeanBeforeMAP@10: " << s.before_ap / n << "\n";
    out << prefix << "MeanAfterRecall@5: " << s.after_r5 / n << "\n";
    out << prefix << "MeanAfterRecall@10: " << s.after_r10 / n << "\n";
    out << prefix << "MeanAfterMAP@10: " << s.after_ap / n << "\n";
    out << prefix << "AverageCandidateTimeMs: " << s.candidate_ms / n << "\n";
    out << prefix << "AverageVerificationTimeMs: " << s.verification_ms / n << "\n";
    out << prefix << "AverageTotalTimeMs: " << (s.candidate_ms + s.verification_ms) / n << "\n";
    out << prefix << "ValidHomographyRate: " << (s.relevant_pairs ? (double)s.valid_pairs / s.relevant_pairs : 0.0) << "\n";
    out << prefix << "AccurateHomographyRate5px: " << (s.relevant_pairs ? (double)s.accurate_pairs / s.relevant_pairs : 0.0) << "\n";
    out << prefix << "MeanCornerErrorPx: ";
    if (s.finite_error_pairs) out << s.corner_error / s.finite_error_pairs; else out << "NA";
    out << "\n";
}

static void write_matches_means(ostream& out, const Stats& s, const string& prefix) {
    double n = s.queries;
    out << prefix << "MeanMatchesRecall@5: " << s.matches_r5 / n << "\n";
    out << prefix << "MeanMatchesRecall@10: " << s.matches_r10 / n << "\n";
    out << prefix << "MeanMatchesMAP@10: " << s.matches_ap / n << "\n";
}

void evaluate_verification(SearchMethod* searcher, const Data& data, const Args& args) {
    ofstream out(args.output);
    if (!out.is_open()) throw runtime_error("could not open output file " + args.output);
    out << method_name(args.method) << "\n";

    int num_queries = data.queries.size();
    Stats all, illum, view; // all queries, i_* sequences, v_* sequences
    int short_queries = 0;  // queries with fewer than C candidates

    for (int qi = 0; qi < num_queries; ++qi) {
        const Image& query = data.queries[qi];
        const vector<string>& gt = data.ground_truth[qi];
        // The query id is "<sequence>/1", the sequence_id is the part before '/'.
        string seq = query.id.substr(0, query.id.find('/'));

        // stage 1: candidate retrieval (timed)
        auto t0 = chrono::high_resolution_clock::now();
        vector<SearchResult> candidates = searcher->search(data.query_bovw[qi], args.C);
        auto t1 = chrono::high_resolution_clock::now();
        if ((int)candidates.size() < args.C) short_queries++;

        // keypoints come from the stored data (SIFT extraction is not timed)
        vector<Keypoint> query_kps = load_keypoints(query.id, data.paths.at(query.id), args.kp);
        vector<vector<Keypoint>> candidate_kps;
        for (const auto& c : candidates) {
            candidate_kps.push_back(load_keypoints(c.image_id, data.paths.at(c.image_id), args.kp));
        }

        // stage 2: SIFT matching + RANSAC + re-ranking (timed)
        auto t2 = chrono::high_resolution_clock::now();
        vector<VerifiedCandidate> verified = verify_candidates(query_kps, candidates, candidate_kps, args);
        auto t3 = chrono::high_resolution_clock::now();

        Stats q; // this query alone, added to the groups at the end
        q.queries = 1;
        q.candidate_ms = chrono::duration<double, milli>(t1 - t0).count();
        q.verification_ms = chrono::duration<double, milli>(t3 - t2).count();

        // corner error of the relevant candidates (not timed)
        q.relevant_pairs = gt.size();
        cv::Mat query_img = cv::imread(data.paths.at(query.id), cv::IMREAD_UNCHANGED);
        if (query_img.empty()) throw runtime_error("could not read query image " + data.paths.at(query.id));
        for (const auto& v : verified) {
            if (!v.geo.success || find(gt.begin(), gt.end(), v.id) == gt.end()) continue;
            q.valid_pairs++;
            double err = corner_error(v.geo.homography, load_gt_homography(data.paths.at(v.id)),
                                      query_img.cols, query_img.rows);
            if (err <= 5.0) q.accurate_pairs++;
            if (isfinite(err)) { q.corner_error += err; q.finite_error_pairs++; }
        }

        vector<SearchResult> after;
        for (const auto& v : verified) after.push_back({v.id, (float)v.geo.inlier_count});

        // baseline ranking: number of Lowe matches (desc), ties by initial rank (asc)
        vector<VerifiedCandidate> by_matches = verified;
        stable_sort(by_matches.begin(), by_matches.end(), [](const VerifiedCandidate& a, const VerifiedCandidate& b) {
            if (a.matches != b.matches) return a.matches > b.matches;
            return a.orig_rank < b.orig_rank;
        });
        vector<SearchResult> matches_ranking;
        for (const auto& v : by_matches) matches_ranking.push_back({v.id, (float)v.matches});

        q.before_r5 = calculate_recall(candidates, gt, 5);
        q.before_r10 = calculate_recall(candidates, gt, 10);
        q.before_ap = calculate_ap(candidates, gt, 10);
        q.matches_r5 = calculate_recall(matches_ranking, gt, 5);
        q.matches_r10 = calculate_recall(matches_ranking, gt, 10);
        q.matches_ap = calculate_ap(matches_ranking, gt, 10);
        q.after_r5 = calculate_recall(after, gt, 5);
        q.after_r10 = calculate_recall(after, gt, 10);
        q.after_ap = calculate_ap(after, gt, 10);

        for (Stats* g : {&all, seq.rfind("i_", 0) == 0 ? &illum : &view}) {
            g->queries += q.queries;
            g->before_r5 += q.before_r5;   g->before_r10 += q.before_r10;   g->before_ap += q.before_ap;
            g->matches_r5 += q.matches_r5; g->matches_r10 += q.matches_r10; g->matches_ap += q.matches_ap;
            g->after_r5 += q.after_r5;     g->after_r10 += q.after_r10;     g->after_ap += q.after_ap;
            g->candidate_ms += q.candidate_ms; g->verification_ms += q.verification_ms;
            g->relevant_pairs += q.relevant_pairs; g->valid_pairs += q.valid_pairs;
            g->accurate_pairs += q.accurate_pairs; g->finite_error_pairs += q.finite_error_pairs;
            g->corner_error += q.corner_error;
        }

        out << "Query: " << seq << "\n";
        out << "Candidates: " << candidates.size() << "\n";
        size_t top = min<size_t>(10, candidates.size());
        for (size_t r = 0; r < top; ++r) {
            out << "Before-Rank-" << r + 1 << ": " << candidates[r].image_id << "\n";
        }
        for (size_t r = 0; r < top; ++r) {
            const VerifiedCandidate& v = verified[r];
            out << "After-Rank-" << r + 1 << ": " << v.id << "\n";
            out << "After-Inliers-" << r + 1 << ": " << v.geo.inlier_count << "\n";
            out << "After-MedianError-" << r + 1 << ": ";
            if (v.geo.success) out << v.geo.median_error; else out << "NA";
            out << "\n";
        }
        out << "Before-Recall@5: " << q.before_r5 << "\n";
        out << "Before-Recall@10: " << q.before_r10 << "\n";
        out << "Before-AP@10: " << q.before_ap << "\n";
        out << "After-Recall@5: " << q.after_r5 << "\n";
        out << "After-Recall@10: " << q.after_r10 << "\n";
        out << "After-AP@10: " << q.after_ap << "\n\n";

        cout << "Query " << qi + 1 << "/" << num_queries << " (" << query.id << "): AP@10 "
             << q.before_ap << " -> " << q.after_ap << endl;
    }

    if (num_queries == 0) {
        cout << "No queries to evaluate." << endl;
        return;
    }

    // required lines
    write_means(out, all, "");
    // extra lines (not part of the required format): matches baseline, then everything per family
    write_matches_means(out, all, "");
    for (auto [s, prefix] : {pair<const Stats*, string>{&illum, "i_"}, {&view, "v_"}}) {
        if (s->queries == 0) continue;
        out << prefix << "Queries: " << s->queries << "\n";
        write_means(out, *s, prefix);
        write_matches_means(out, *s, prefix);
    }

    double n = all.queries;
    cout << "Relevant pairs: " << all.relevant_pairs << ", valid H: " << all.valid_pairs
         << ", accurate (<=5px): " << all.accurate_pairs << endl;
    cout << "mAP@10    BoVW: " << all.before_ap / n << "  matches: " << all.matches_ap / n
         << "  inliers: " << all.after_ap / n << endl;
    cout << "Recall@10 BoVW: " << all.before_r10 / n << "  matches: " << all.matches_r10 / n
         << "  inliers: " << all.after_r10 / n << endl;
    cout << "Average time (ms): candidates " << all.candidate_ms / n << ", verification " << all.verification_ms / n << endl;
    cout << "Queries with fewer than C=" << args.C << " candidates: " << short_queries << endl;
    cout << "Results saved to " << args.output << endl;
}
