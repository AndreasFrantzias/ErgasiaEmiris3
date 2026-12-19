#include "verify.hpp"
#include <iostream>
using namespace std;

// ./verify prepare -hp ... -mir ... -split ... -cache ...   (once)
// ./verify run -cache ... -split ... -set validation|test -out ... [-mode retrieval|fixed] ...
int main(int argc, char* argv[]) {
    try {
        Args args = parse_args(argc, argv);
        if (args.command == "prepare") run_prepare(args);
        else run_verify(args);
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
    return 0;
}
