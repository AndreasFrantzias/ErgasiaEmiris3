#include "include/parse_args.hpp"
#include "include/pipeline.hpp"

using namespace std;

// Assignment 1: retrieval only (./search)
int main(int argc, char* argv[]) {
    try {
        Args args = parse_args(argc, argv);

        cout << "--- Image Search Initialized ---" << endl;
        cout << "Dataset: " << args.hp << endl;
        cout << "Distractors: " << args.mir << " (Size: " << args.D << ")" << endl;
        cout << "Vocabulary Size: " << args.vocab << endl;
        cout << "Search Method: " << method_name(args.method) << endl;
        cout << "--------------------------------" << endl;

        Data d = prepare_data(args);

        SearchMethod* searcher = initialize_search_method(args);
        cout << "Building Index..." << endl;
        searcher->build_index(d.db_bovw, d.db_ids);

        cout << "Evaluating Queries..." << endl;
        evaluate_queries(searcher, method_name(args.method), d.queries, d.query_bovw, d.ground_truth, args.output);

        delete searcher;
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
    return 0;
}
