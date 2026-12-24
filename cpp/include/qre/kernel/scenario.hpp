#pragma once
//Phase 31: the scenario kernel. Historical-simulation risk of a portfolio from a T x N matrix of daily asset returns:
//VaR and ES (same interpolated quantile as risk/var_es.hpp), each holding's share of the ES (Euler, exact: the mean
//of -w_i r_t,i over the tail days, as risk/component.hpp), volatility, the worst day, and the buy-and-hold loss over a
//window of days.
//
//It is freestanding on purpose: no standard library, no Eigen, no exceptions, no allocation. The same header is
//compiled three ways -- into the native engine's tests (checked against risk/var_es.hpp and risk/component.hpp),
//into WebAssembly for the browser (cpp/wasm/qre_wasm.cpp, ~3 KB), and nowhere else -- so the number a visitor sees
//when they drag a slider comes from the same lines of C++ as the server's. Inputs are checked by the caller; a bad
//input gives a NaN-free, defined result (status code), never undefined behaviour.
//Python reference: python_reference/qre/risk/scenario.py
namespace qre::kernel{
    enum Status : int {Ok = 0, TooFewDays = 1, BadConfidence = 2, BadHorizon = 3, BadWindow = 4};

    struct ScenarioRisk{
        double var;            //positive loss, fraction of value, at the horizon
        double es;
        double vol_annual;     //sample standard deviation of daily returns x sqrt(252)
        double worst;          //largest one-day loss
        int worst_day;         //its row
        int tail_days;         //days with loss >= 1-day VaR
    };

    namespace detail{
        inline double sqrt(double x){ return __builtin_sqrt(x); }   //one instruction in WebAssembly (f64.sqrt)
        inline void swap(double& a, double& b){ const double t = a; a = b; b = t; }
        //k-th smallest of a[0..n) (0-based), rearranging a: Hoare partition with median-of-three, O(n) expected
        inline double select(double* a, int n, int k){
            int lo = 0, hi = n - 1;
            while(lo < hi){
                const int mid = lo + (hi - lo) / 2;
                if(a[mid] < a[lo]) swap(a[mid], a[lo]);
                if(a[hi] < a[lo]) swap(a[hi], a[lo]);
                if(a[hi] < a[mid]) swap(a[hi], a[mid]);
                const double pivot = a[mid];
                int i = lo, j = hi;
                while(i <= j){
                    while(a[i] < pivot) ++i;
                    while(pivot < a[j]) --j;
                    if(i <= j){ swap(a[i], a[j]); ++i; --j; }
                }
                if(k <= j) hi = j;
                else if(k >= i) lo = i;
                else return a[k];
            }
            return a[k];
        }
    }

    //losses[t] = -(sum_i w_i R[t, i]), R row-major
    inline void portfolio_losses(const double* R, int T, int N, const double* w, double* losses){
        for(int t = 0; t < T; ++t){
            const double* row = R + static_cast<long>(t) * N;
            double s = 0.0;
            for(int i = 0; i < N; ++i) s += -(row[i] * w[i]);
            losses[t] = s;
        }
    }

    //Empirical VaR (linear interpolation between order statistics, numpy's default) and ES (mean of losses >= VaR).
    //scratch: T doubles. ES is summed in the original order of the losses, as the native engine does.
    inline int var_es(const double* losses, int T, double confidence, double* scratch, double* var, double* es){
        if(T < 2) return TooFewDays;
        if(!(confidence > 0.0 && confidence < 1.0)) return BadConfidence;
        for(int t = 0; t < T; ++t) scratch[t] = losses[t];
        const double h = static_cast<double>(T - 1) * confidence;
        const int lo = static_cast<int>(h);                 //h >= 0, so truncation is the floor
        const double a = detail::select(scratch, T, lo);
        double b = a;
        if(lo + 1 < T){                                     //the next order statistic: the smallest above position lo
            b = scratch[lo + 1];
            for(int t = lo + 2; t < T; ++t) if(scratch[t] < b) b = scratch[t];
        }
        const double v = a + (h - static_cast<double>(lo)) * (b - a);
        double sum = 0.0;
        int count = 0;
        for(int t = 0; t < T; ++t) if(losses[t] >= v){ sum += losses[t]; ++count; }
        *var = v;
        *es = sum / static_cast<double>(count);
        return Ok;
    }

    //Everything a slider needs in one pass. contrib (N doubles): each holding's share of the ES, summing to the ES.
    //losses and scratch: T doubles each.
    inline int scenario_risk(const double* R, int T, int N, const double* w, double confidence, int horizon_days,
                             double* losses, double* scratch, double* contrib, ScenarioRisk* out){
        if(horizon_days < 1) return BadHorizon;
        portfolio_losses(R, T, N, w, losses);
        double v = 0.0, e = 0.0;
        const int st = var_es(losses, T, confidence, scratch, &v, &e);
        if(st != Ok) return st;
        for(int i = 0; i < N; ++i) contrib[i] = 0.0;
        int tail = 0;
        double mean = 0.0, worst = losses[0];
        int worst_day = 0;
        for(int t = 0; t < T; ++t){
            mean += losses[t];
            if(losses[t] > worst){ worst = losses[t]; worst_day = t; }
            if(losses[t] >= v){
                const double* row = R + static_cast<long>(t) * N;
                for(int i = 0; i < N; ++i) contrib[i] += -(row[i] * w[i]);
                ++tail;
            }
        }
        mean /= static_cast<double>(T);
        double ss = 0.0;
        for(int t = 0; t < T; ++t){ const double d = losses[t] - mean; ss += d * d; }
        const double scale = detail::sqrt(static_cast<double>(horizon_days));
        for(int i = 0; i < N; ++i) contrib[i] = contrib[i] / static_cast<double>(tail) * scale;
        out->var = v * scale;
        out->es = e * scale;
        out->vol_annual = detail::sqrt(ss / static_cast<double>(T - 1) * 252.0);
        out->worst = worst;
        out->worst_day = worst_day;
        out->tail_days = tail;
        return Ok;
    }

    //Loss of a buy-and-hold portfolio over rows [start, end] inclusive: -(sum_i w_i (prod_t (1 + R[t, i]) - 1))
    inline int window_loss(const double* R, int T, int N, const double* w, int start, int end, double* loss){
        if(start < 0 || end >= T || start > end) return BadWindow;
        double s = 0.0;
        for(int i = 0; i < N; ++i){
            double g = 1.0;
            for(int t = start; t <= end; ++t) g *= 1.0 + R[static_cast<long>(t) * N + i];
            s += w[i] * (g - 1.0);
        }
        *loss = -s;
        return Ok;
    }
}
