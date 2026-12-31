#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include "lcbinint/single.hpp"

namespace singopt {
constexpr double max_espl_rho = 100.0;

inline double espl_radius_from_log(double log_rho) {
    return log_rho == std::log(max_espl_rho) ? max_espl_rho : std::exp(log_rho);
}

class Magnification {
    bool finite_;
    double a_;
public:
    Magnification(bool finite, const std::string& table, double tol, double reltol, double a=0)
        : finite_(finite), a_(a) {
        if (!(a >= 0 && a <= 1) || (!finite && a != 0))
            throw std::invalid_argument("linear_limb_darkening requires a finite source and 0 <= a <= 1");
        if (finite && (!table.empty() || tol != 1e-4 || reltol != 1e-4))
            throw std::invalid_argument("SingOpt uses fixed precision. Remove custom ESPL tables and magnification tolerances.");
    }

    template<bool derivatives, bool coefficient>
    void batch(const double* input, size_t n, double rho, double* value,
               double* du=nullptr, double* dr=nullptr, double* da=nullptr) const {
        if (finite_ && !(rho > 0 && rho <= max_espl_rho))
            throw std::invalid_argument("ESPL requires 0 < rho <= 100");
        constexpr size_t block = 64;
        constexpr size_t stride = derivatives ? (coefficient ? 5 : 4) : 1;
        double xyrc[4*block], out[stride*block];
        for (size_t i=0; i<n; i+=block) {
            const size_t count=std::min(block,n-i);
            for (size_t j=0; j<count; ++j) {
                double u=std::abs(input[i+j]);
                if (!std::isfinite(u)) throw std::invalid_argument("u must contain only finite values.");
                xyrc[4*j]=u;
                xyrc[4*j+1]=0;
                xyrc[4*j+2]=finite_ ? rho : 0.;
                xyrc[4*j+3]=a_;
            }
            lcbinint::single::batch(xyrc,count,0,derivatives,out,coefficient);
            for (size_t j=0; j<count; ++j) {
                const auto row=out+stride*j;
                if (!(row[0]>0 && std::isfinite(row[0])))
                    throw std::runtime_error("invalid single-lens magnification");
                value[i+j]=row[0];
                if constexpr (derivatives) {du[i+j]=row[1]; dr[i+j]=row[3];}
                if constexpr (coefficient) da[i+j]=row[4];
            }
        }
    }

    double operator()(double u,double rho) const {
        double value;
        batch<false,false>(&u,1,rho,&value);
        return value;
    }
};
}
