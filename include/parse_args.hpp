#pragma once
#include <string>

enum class Method { None, Exact, LSH, Hypercube, IVFFlat, IVFPQ };

struct Args {
    std::string command; // "prepare" or "run"

    // verify prepare
    std::string hp, mir;
    int S = 500;
    int vocab = 256;
    int batch_size = 32;

    // shared
    std::string split, cache;
    int seed = 1;
    std::string device = "auto"; // auto | cpu | cuda

    // verify run
    std::string set, out;
    std::string mode = "retrieval"; // retrieval | fixed
    double rho = 0.8, tau = 3.0, p = 0.99;
    int T = 2000, adaptive = 1;

    // -mode retrieval
    std::string repr; // bovw | dino
    int D = -1, C = 50;
    Method method = Method::None;
    int k = 0, L = 0;        // LSH (-k -L -w), Hypercube (-k bits)
    double w = 0;            // LSH / Hypercube bucket width
    int probes = 0, M = 0;   // Hypercube
    int kclusters = 0, nprobe = 0, m = 0, nbits = 0; // IVFFlat / IVFPQ
};

const char* method_name(Method m);

// ./verify prepare ... | ./verify run ...  (throws std::runtime_error on bad input)
Args parse_args(int argc, char** argv);
