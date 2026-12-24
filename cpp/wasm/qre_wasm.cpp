//Phase 31: the scenario kernel (qre/kernel/scenario.hpp) as a WebAssembly module for the browser.
//No standard library and no allocator: the page writes inputs into one static arena and reads results back.
//  build: cpp/wasm/build.sh  ->  python_reference/qre/web/static/engine/qre.wasm
//Memory layout (doubles, from qre_arena()): R (T*N) | w (N) | losses (T) | scratch (T) | contrib (N) | out (8)
#include "qre/kernel/scenario.hpp"

namespace {
    constexpr int kMaxDoubles = 1 << 20;                  //8 MB: 15 years x 25 holdings is about 95,000 values
    alignas(16) double arena[kMaxDoubles];
}

extern "C" {
    __attribute__((export_name("qre_arena"))) double* qre_arena(){ return arena; }
    __attribute__((export_name("qre_capacity"))) int qre_capacity(){ return kMaxDoubles; }

    //out: var, es, vol_annual, worst, worst_day, tail_days. Returns a qre::kernel::Status (0 = ok, 5 = too large).
    __attribute__((export_name("qre_scenario")))
    int qre_scenario(int T, int N, double confidence, int horizon_days){
        if(T < 0 || N < 1 || static_cast<long>(T) * N + 2L * T + 2L * N + 8 > kMaxDoubles) return 5;
        double* R = arena;
        double* w = R + static_cast<long>(T) * N;
        double* losses = w + N;
        double* scratch = losses + T;
        double* contrib = scratch + T;
        double* out = contrib + N;
        qre::kernel::ScenarioRisk r{};
        const int st = qre::kernel::scenario_risk(R, T, N, w, confidence, horizon_days, losses, scratch, contrib, &r);
        out[0] = r.var; out[1] = r.es; out[2] = r.vol_annual; out[3] = r.worst;
        out[4] = r.worst_day; out[5] = r.tail_days;
        return st;
    }

    //buy-and-hold loss over rows [start, end], written to the first double after w (the losses slot)
    __attribute__((export_name("qre_window_loss")))
    int qre_window_loss(int T, int N, int start, int end){
        if(T < 1 || N < 1 || static_cast<long>(T) * N + N + 1 > kMaxDoubles) return 5;
        double* R = arena;
        double* w = R + static_cast<long>(T) * N;
        return qre::kernel::window_loss(R, T, N, w, start, end, w + N);
    }
}
