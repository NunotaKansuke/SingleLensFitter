#pragma once
#include <array>

namespace lcbinint::single::detail {
// Harmonics of the unnormalized image moments have radial parts
// u^p P(q) / [u sqrt(u^2+4) (1-q)^m], q = u^2/(u^2+4).
// For harmonic j, u^2 Laplacian = (u d/du)^2 - j^2.
// Build disk-average coefficients at compile time; no external lookup tables.
constexpr int terms = 11;
struct Poly {
    double c[2*terms+5]{};
    constexpr Poly euler(int p, int m, int k) const {
        Poly b;
        for (int i=0; i<=2*k+3; ++i) {
            b.c[i] += (p-1-2*k+2*i)*c[i];
            b.c[i+1] += (2*m-1-2*i)*c[i];
        }
        return b;
    }
    constexpr Poly next(int p,int m,int j,int k) const {
        auto b=euler(p,m,k).euler(p,m,k);
        for(int i=0;i<=2*k+4;++i)
            b.c[i]=(b.c[i]-j*j*c[i])/(4.*(k+1)*(k+2));
        return b;
    }
    constexpr Poly divided(int n) const {
        auto b=*this;
        for(int i=1;i<=n;++i) b.c[i]+=b.c[i-1];
        return b;
    }
};
struct Coefficients {
    Poly flux, shift, xx, yy;
    double mu_factor;
};
constexpr auto make_series() {
    std::array<Coefficients,terms+1> result{};
    Poly a{{2,2}}, b{{3,1}}, t{{2,12,2}}, d=t;
    double mu=1;
    for(int k=1;k<=terms;++k) {
        a=a.next(0,1,0,k-1);  // magnification
        b=b.next(1,1,1,k-1);  // radial first moment
        t=t.next(0,2,0,k-1);  // trace
        d=d.next(0,2,2,k-1);  // difference of principal moments
        // Uniform and mu-weighted source moments differ only in radial weights.
        mu *= (k+1)/(k+1.5);
        auto& s=result[k];
        s.mu_factor=mu;
        s.flux=a.divided(2*k);
        for(int i=0;i<=2*k+2;++i) {
            s.shift.c[i]=b.c[i]-a.c[i];
            s.xx.c[i]=(t.c[i]+d.c[i])/2 + (i?4*(a.c[i-1]-2*b.c[i-1]):0);
            s.yy.c[i]=(t.c[i]-d.c[i])/2;
        }
        s.shift=s.shift.divided(2*k);
        // k=1 retains the unlensed source size and has a separate rational term.
        if(k>1) {
            s.xx=s.xx.divided(2*k+1).divided(2*k);
            s.yy=s.yy.divided(2*k+1).divided(2*k);
        }
    }
    return result;
}
inline constexpr auto series=make_series();
} // namespace lcbinint::single::detail
