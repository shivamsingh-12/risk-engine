// Experiment 36: the scenario kernel compiled natively (-O3), on the same cases as the browser engine.
//   g++ -O3 -march=native -ffp-contract=off -std=c++20 -I../../../cpp/include bench_native.cpp -o bench_native
//   ./bench_native cases.bin > native.json
// cases.bin: for each case, int32 T, N, horizon, reps; float64 confidence; T*N float64 returns; N float64 weights
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include "qre/kernel/scenario.hpp"

int main(int argc, char** argv){
    if(argc < 2) return 2;
    FILE* f = std::fopen(argv[1], "rb");
    if(!f) return 2;
    std::printf("[");
    bool first = true;
    int head[4];
    while(std::fread(head, sizeof(int), 4, f) == 4){
        const int T = head[0], N = head[1], h = head[2], reps = head[3];
        double c = 0;
        if(std::fread(&c, sizeof(double), 1, f) != 1) return 3;
        std::vector<double> R(static_cast<std::size_t>(T) * N), w(static_cast<std::size_t>(N));
        if(std::fread(R.data(), sizeof(double), R.size(), f) != R.size() || std::fread(w.data(), sizeof(double), w.size(), f) != w.size()) return 3;
        std::vector<double> losses(static_cast<std::size_t>(T)), scratch(static_cast<std::size_t>(T)), contrib(static_cast<std::size_t>(N));
        qre::kernel::ScenarioRisk out{};
        std::vector<double> times;
        for(int k = 0; k < reps; ++k){
            const auto t0 = std::chrono::steady_clock::now();
            qre::kernel::scenario_risk(R.data(), T, N, w.data(), c, h, losses.data(), scratch.data(), contrib.data(), &out);
            times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(times.begin(), times.end());
        std::printf("%s{\"var\":%.17g,\"es\":%.17g,\"vol\":%.17g,\"worst\":%.17g,\"tail_days\":%d,\"contrib\":[",
                    first ? "" : ",", out.var, out.es, out.vol_annual, out.worst, out.tail_days);
        for(int i = 0; i < N; ++i) std::printf("%s%.17g", i ? "," : "", contrib[static_cast<std::size_t>(i)]);
        std::printf("],\"us\":%.4f}", times[times.size() / 2]);
        first = false;
    }
    std::printf("]\n");
    return 0;
}
