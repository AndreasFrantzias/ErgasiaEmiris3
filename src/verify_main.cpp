#include "include/parse_args.hpp"
#include "include/pipeline.hpp"
#include "include/rerank.hpp"

using namespace std;

// Assignment 2: retrieval of Top-C candidates + geometric verification (SIFT/Lowe + RANSAC) and re-ranking (./verify)
int main(int argc, char* argv[]) {
    try {
        Args args = parse_args(argc, argv);

        cout << "--- Geometric Verification ---" << endl;
        cout << "Method: " << method_name(args.method) << ", D=" << args.D << ", C=" << args.C
             << ", rho=" << args.r << ", tau=" << args.tau << ", T=" << args.T_Ransac
             << ", p=" << args.p_ran << ", adaptive=" << args.adaptive << ", kp=" << args.kp << endl;
        cout << "------------------------------" << endl;

        Data d = prepare_data(args);

        SearchMethod* searcher = initialize_search_method(args);
        cout << "Building Index..." << endl;
        searcher->build_index(d.db_bovw, d.db_ids);

        cout << "Verifying Queries..." << endl;
        evaluate_verification(searcher, d, args);

        delete searcher;
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
    return 0;
}
