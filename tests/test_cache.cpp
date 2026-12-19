// Round-trip check for the cache format: g++ -std=c++17 -Iinclude tests/test_cache.cpp src/cache.cpp
#include "cache.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>
using namespace std;

int main() {
    string dir = filesystem::temp_directory_path() / "cache_test";
    filesystem::remove_all(dir);
    vector<float> local(3 * LOCAL_COLS);
    for (size_t i = 0; i < local.size(); ++i) local[i] = i;
    write_f32(dir + "/local.f32", local.data(), 3, LOCAL_COLS);
    write_images_tsv(dir, {{"v_bird/1", "/x/1.ppm", 640, 480, 0, 2}, {"im7.jpg", "rel/im7.jpg", 500, 333, 2, 1}});
    vector<float> dino(2 * DINO_DIM, 0.5f);
    write_f32(dir + "/dino.f32", dino.data(), 2, DINO_DIM);

    Cache c(dir);
    assert(c.images().size() == 2 && c.index("im7.jpg") == 1);
    auto kps = c.keypoints("im7.jpg");
    assert(kps.size() == 1 && kps[0].x == 2 * LOCAL_COLS && kps[0].descriptor.size() == 128);
    assert(kps[0].descriptor[0] == 2 * LOCAL_COLS + 4);
    assert(c.path("im7.jpg") == dir + "/rel/im7.jpg" && c.path("v_bird/1") == "/x/1.ppm");
    assert(c.global("dino", DINO_DIM).rows == 2);

    bool threw = false;
    try { c.global("dino", 100); } catch (const exception&) { threw = true; }
    assert(threw);
    write_images_tsv(dir, {{"a", "p", 1, 1, 0, 5}});  // 5 keypoints listed, 3 stored
    threw = false;
    try { Cache bad(dir); } catch (const exception&) { threw = true; }
    assert(threw);
    cout << "cache ok" << endl;
}
