// Command-line parsing for `verify prepare ...` and `verify run ...`. Validates which flags are
// allowed for the command/mode/method, converts and range-checks every value, and fills an Args.
#include "parse_args.hpp"
#include <cctype>
#include <iostream>
#include <map>
#include <set>
#include <vector>
#include <stdexcept>
using namespace std;

// -flag [value] pairs; a value is anything not starting with '-', or a negative number (e.g. -5, -.5)
static map<string, string> tokenize(int argc, char** argv, int first) {
    map<string, string> tokens;
    for (int i = first; i < argc; i++) {
        string flag = argv[i];
        if (flag.size() < 2 || flag[0] != '-') throw runtime_error("unexpected argument: " + flag);
        string value;
        if (i + 1 < argc && (argv[i + 1][0] != '-' || isdigit((unsigned char)argv[i + 1][1]) || argv[i + 1][1] == '.'))
            value = argv[++i];
        if (!tokens.emplace(flag, value).second) throw runtime_error("duplicate flag: " + flag);
    }
    return tokens;
}

// flag spelling of a search method, e.g. Method::LSH -> "lsh"
const char* method_name(Method m) {
    switch (m) {
        case Method::Exact: return "exact";
        case Method::LSH: return "lsh";
        case Method::Hypercube: return "hypercube";
        case Method::IVFFlat: return "ivfflat";
        case Method::IVFPQ: return "ivfpq";
        default: return "none";
    }
}

// parse s as an int, requiring the whole string to be consumed (rejects "3x", "", etc.)
static int to_int(const string& flag, const string& s) {
    size_t pos = 0; int v = 0;
    try { v = stoi(s, &pos); } catch (const exception&) { pos = 0; }
    if (pos == 0 || pos != s.size()) throw runtime_error("invalid value for " + flag + ": '" + s + "'");
    return v;
}

// parse s as a double, requiring the whole string to be consumed
static double to_double(const string& flag, const string& s) {
    size_t pos = 0; double v = 0;
    try { v = stod(s, &pos); } catch (const exception&) { pos = 0; }
    if (pos == 0 || pos != s.size()) throw runtime_error("invalid value for " + flag + ": '" + s + "'");
    return v;
}

// throw unless every flag in `flags` is present (what names the context for the error message)
static void require(const map<string, string>& t, const vector<const char*>& flags, const string& what) {
    for (const char* f : flags)
        if (!t.count(f)) throw runtime_error(string("missing required option ") + f + " for " + what);
}

// throw msg unless ok (used for the value range checks below)
static void check(bool ok, const string& msg) { if (!ok) throw runtime_error(msg); }

Args parse_args(int argc, char** argv) {
    if (argc < 2) throw runtime_error("usage: verify prepare ... | verify run ...");
    Args a;
    a.command = argv[1];
    map<string, string> t = tokenize(argc, argv, 2);

    // flags that take no value
    static const set<string> switches = {"-exact", "-lsh", "-hypercube", "-ivfflat", "-ivfpq"};
    for (auto& [f, v] : t) {
        if (switches.count(f) && !v.empty()) throw runtime_error(f + " takes no value");
        if (!switches.count(f) && v.empty()) throw runtime_error("missing value for " + f);
    }

    // the set of flags valid for this command (extended below for run/retrieval and per method)
    set<string> allowed;
    if (a.command == "prepare") {
        allowed = {"-hp", "-mir", "-split", "-cache", "-S", "-vocab", "-seed", "-device", "-batch-size"};
        require(t, {"-hp", "-mir", "-split", "-cache"}, "prepare");
    } else if (a.command == "run") {
        allowed = {"-cache", "-split", "-set", "-out", "-mode", "-rho", "-tau", "-T", "-p", "-adaptive", "-seed", "-device"};
        require(t, {"-cache", "-split", "-set", "-out"}, "run");
    } else {
        throw runtime_error("unknown command '" + a.command + "' (expected prepare or run)");
    }
    if (t.count("-mode")) a.mode = t["-mode"];
    check(a.command == "prepare" || a.mode == "retrieval" || a.mode == "fixed",
          "-mode must be retrieval or fixed, got '" + a.mode + "'");

    // retrieval mode needs a representation and exactly one search method, each with its own params
    if (a.command == "run" && a.mode == "retrieval") {
        require(t, {"-repr", "-D"}, "-mode retrieval");
        allowed.insert({"-repr", "-D", "-C"});
        int chosen = 0;
        for (auto [flag, m] : {pair<const char*, Method>{"-exact", Method::Exact}, {"-lsh", Method::LSH},
                              {"-hypercube", Method::Hypercube}, {"-ivfflat", Method::IVFFlat}, {"-ivfpq", Method::IVFPQ}})
            if (t.count(flag)) { a.method = m; chosen++; }
        check(chosen == 1, "give exactly one of -exact, -lsh, -hypercube, -ivfflat, -ivfpq");
        allowed.insert(string("-") + method_name(a.method));
        vector<const char*> params;
        switch (a.method) {
            case Method::LSH: params = {"-k", "-L", "-w"}; break;
            case Method::Hypercube: params = {"-k", "-w", "-probes", "-M"}; break;
            case Method::IVFFlat: params = {"-kclusters", "-nprobe"}; break;
            case Method::IVFPQ: params = {"-kclusters", "-nprobe", "-m", "-nbits"}; break;
            default: break;
        }
        require(t, params, method_name(a.method));
        allowed.insert(params.begin(), params.end());
    }
    for (auto& [f, v] : t)
        if (!allowed.count(f)) throw runtime_error("option " + f + " is not valid here");

    // store each flag's value into the matching Args field
    for (auto& [f, v] : t) {
        if (f == "-hp") a.hp = v;
        else if (f == "-mir") a.mir = v;
        else if (f == "-split") a.split = v;
        else if (f == "-cache") a.cache = v;
        else if (f == "-S") a.S = to_int(f, v);
        else if (f == "-vocab") a.vocab = to_int(f, v);
        else if (f == "-seed") a.seed = to_int(f, v);
        else if (f == "-device") a.device = v;
        else if (f == "-batch-size") a.batch_size = to_int(f, v);
        else if (f == "-set") a.set = v;
        else if (f == "-out") a.out = v;
        else if (f == "-rho") a.rho = to_double(f, v);
        else if (f == "-tau") a.tau = to_double(f, v);
        else if (f == "-T") a.T = to_int(f, v);
        else if (f == "-p") a.p = to_double(f, v);
        else if (f == "-adaptive") a.adaptive = to_int(f, v);
        else if (f == "-repr") a.repr = v;
        else if (f == "-D") a.D = to_int(f, v);
        else if (f == "-C") a.C = to_int(f, v);
        else if (f == "-k") a.k = to_int(f, v);
        else if (f == "-L") a.L = to_int(f, v);
        else if (f == "-w") a.w = to_double(f, v);
        else if (f == "-probes") a.probes = to_int(f, v);
        else if (f == "-M") a.M = to_int(f, v);
        else if (f == "-kclusters") a.kclusters = to_int(f, v);
        else if (f == "-nprobe") a.nprobe = to_int(f, v);
        else if (f == "-m") a.m = to_int(f, v);
        else if (f == "-nbits") a.nbits = to_int(f, v);
    }

    // range / consistency checks on the collected values (specific to command, mode and method)
    check(a.device == "auto" || a.device == "cpu" || a.device == "cuda", "-device must be auto, cpu or cuda");
    if (a.command == "prepare") {
        check(a.S > 0, "-S must be > 0");
        check(a.vocab > 0, "-vocab must be > 0");
        check(a.batch_size > 0, "-batch-size must be > 0");
        return a;
    }

    check(a.set == "validation" || a.set == "test", "-set must be validation or test, got '" + a.set + "'");
    check(a.rho > 0 && a.rho < 1, "-rho must be in (0, 1)");
    check(a.tau > 0, "-tau must be > 0");
    check(a.T > 0, "-T must be > 0");
    check(a.p > 0 && a.p < 1, "-p must be in (0, 1)");
    check(a.adaptive == 0 || a.adaptive == 1, "-adaptive must be 0 or 1");
    if (a.mode == "fixed") return a;

    check(a.repr == "bovw" || a.repr == "dino", "-repr must be bovw or dino");
    check(a.D >= 0, "-D must be >= 0");
    check(a.C >= 10, "-C must be >= 10");
    switch (a.method) {
        case Method::LSH: check(a.k > 0 && a.L > 0 && a.w > 0, "-k, -L and -w must be > 0"); break;
        case Method::Hypercube:
            check(a.k > 0 && a.k <= 62 && a.w > 0 && a.probes > 0 && a.M > 0,
                  "-k must be in [1, 62] and -w, -probes, -M must be > 0");
            break;
        case Method::IVFPQ: check(a.m > 0 && a.nbits > 0 && a.nbits <= 16, "-m must be > 0 and -nbits in [1, 16]"); [[fallthrough]];
        case Method::IVFFlat:
            check(a.kclusters > 0 && a.nprobe >= 1 && a.nprobe <= a.kclusters, "need 1 <= nprobe <= kclusters");
            break;
        default: break;
    }
    return a;
}
