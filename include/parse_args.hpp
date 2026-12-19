#pragma once 
#include <string>
#include <map>
#include <iostream>
#include <stdexcept>
#include <cmath>
enum class Method{
    Exact,
    LSH,
    Hypercube,
    IVFFlat,
    IVFPQ
};

struct Args{
    //-hp,-mir,-split,-set,-output
    std::string hp,mir,split,set,output;

    //default values
    int vocab = 0;
    int S = 500;
    int D = 0;
    int seed = 1;
    Method method = Method::Exact;

    //LSH parameters
    int L = 5, k = 4;
    double w = 0.05;

    //Hypercube parameters
    int probes = 10,kproj = 10;

    //IVFFlat and IVFPQ parameters
    int nprobe = 5;
    int nbits = 8;
    int M = 0; //0 = not set(default depends on method)
    int kclusters = 0;
    // for project 2
    int C = 50; // num for solutions , min=10 
    double r = 0.8; // for lowe 0<r<1
    double tau=3.0; // Ransac threshold
    double p_ran = 0.99; // Ransac probability
    int T_Ransac = 2000; // Ransac max iterations  (int not double)
    int adaptive = 1; // adaptive Ransac flag
    int kp = 2000; // max SIFT keypoints per image for matching (strongest), 0 = all
};

//converts Method enum to string (used as <METHOD NAME> in the output file)
const char* method_name(Method m);

//parses arguments from command line
Args parse_args(int argc, char** argv);
