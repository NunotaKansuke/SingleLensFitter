// Chord quadrature adapted from SingOpt (MIT, see python/lcbinint/SingOpt-LICENSE.txt).
#include "lcbinint/single.hpp"
#include "single_series.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lcbinint::single {
namespace {
using namespace detail;
constexpr double pi=3.14159265358979323846;

// Value and derivatives with respect to u, rho and the linear limb coefficient.
struct Jet {
    double v,u,r,c;
    constexpr Jet(double v=0,double u=0,double r=0,double c=0):v(v),u(u),r(r),c(c){}
};
inline Jet operator+(Jet a, Jet b) {return {a.v+b.v,a.u+b.u,a.r+b.r,a.c+b.c};}
inline Jet operator-(Jet a, Jet b) {return {a.v-b.v,a.u-b.u,a.r-b.r,a.c-b.c};}
inline Jet operator*(Jet a, Jet b) {
    return {a.v*b.v,a.u*b.v+a.v*b.u,a.r*b.v+a.v*b.r,a.c*b.v+a.v*b.c};
}
inline Jet operator/(Jet a, Jet b) {
    double t=1/b.v, v=a.v*t;
    return {v,(a.u-v*b.u)*t,(a.r-v*b.r)*t,(a.c-v*b.c)*t};
}
struct Radial { Jet flux, center, parallel, perpendicular; };

inline Jet polynomial(const Poly& p, int n, Jet q) {
    double a=p.c[n], d=0;
    while(n>0) {d=d*q.v+a; a=a*q.v+p.c[--n];}
    return {a,d*q.u};
}

// The first two disk corrections dominate photometric time series.
// Specialize this common path so no astrometry packet is materialized.
template<bool G>
inline void far_flux(double x,double y,double u2,double rho,double c,double* out,bool dc_requested) {
    const double u=std::sqrt(u2),h=std::sqrt(u2+4),inv=1/(u*h);
    double a=u2+2, du=-8*inv*inv/h, dr=0, dc=0;
    if (rho>0) {
        const double t=1/(u2+4),w=rho*rho/u2,ic=1/(3-c);
        const Jet q(u2*t,8*u*t*t);
        const Jet b=polynomial(series[1].flux,2,q), d=polynomial(series[2].flux,4,q);
        const double b1=series[1].mu_factor-1,b2=series[2].mu_factor-1;
        const double g=2*c*ic, f=w*(1+b1*g), l=w*w*(1+b2*g);
        const double v=f*b.v+l*d.v;
        a+=v;
        if constexpr(G) {
            const double power=2*(f*b.v+2*l*d.v);
            du+=inv*(f*b.u+l*d.u-(power+v)/u-v*u*t);
            dr=inv*power/rho;
            dc=inv*6*ic*ic*w*(b1*b.v+w*b2*d.v);
        }
    }
    out[0]=a*inv;
    if constexpr(G) {
        out[1]=x*(du/u);
        out[2]=y*(du/u);
        out[3]=dr;
        if (dc_requested) out[4]=dc;
    }
}

// Average in the source frame before subtracting the centroid. This avoids
// subtracting O(u^2) numbers to recover an O(1/u^2) variance in the wings.
template<int W>
Radial exterior(double u,double rho,Jet gamma) {
    const Jet x(u,1), r(rho,0,1);
    const double h=std::sqrt(u*u+4);
    const Jet q(u*u/(u*u+4),8*u/((u*u+4)*(u*u+4)));
    const Jet ratio=r/x, w=ratio*ratio;
    Jet correction=0, b=1, xx=2, yy=0;
    if (rho>0) {
        // The first neglected term in the farthest branch is O((rho/u)^6).
        int n=w.v<1.e-5 ? 2 : w.v<.0004 ? 3 : w.v<.004 ? 5 : w.v<.02 ? 7 : terms;
        Jet power=1;
        auto term=[&](int k) {
            const auto& s=series[k];
            power=power*w;
            const Jet f=power*(1+gamma*(s.mu_factor-1));
            correction=correction+f*polynomial(s.flux,2*k,q);
            if constexpr(W>=3) b=b+f*polynomial(s.shift,2*k,q);
            if constexpr(W==6) {
                if(k==1) {
                    const Jet scale=(x*x+4)*.25;
                    xx=xx+f*scale*scale*polynomial(s.xx,4,q);
                    yy=yy+f*scale*scale*polynomial(s.yy,4,q);
                } else {
                    xx=xx+f*polynomial(s.xx,2*k,q);
                    yy=yy+f*polynomial(s.yy,2*k,q);
                }
            }
        };
        term(1);
        term(2);
        for (int k=3;k<=n;++k) term(k);
    }
    Radial m;
    const Jet a=x*x+2+correction;
    const double inv=1/(u*h);
    m.flux={a.v*inv, -8*inv*inv/h+inv*(correction.u-correction.v*(1/u+u/(h*h))),
            correction.r*inv,correction.c*inv};
    if constexpr(W>=3) {
        const Jet shift=x*b/a;
        m.center=x+shift;
        if constexpr(W==6) {
            m.parallel=xx/a-shift*shift;
            m.perpendicular=yy/a;
        }
    }
    return m;
}

// Unit interval Gauss-Legendre nodes shared by all epochs.
struct Node { double x,w,s,c,om,dw,angle_cos,angle_sin; };
template<int N> const auto& rule() {
    static const auto nodes=[] {
        std::array<Node,N> a;
        for (int i=0;i<N;++i) {
            double z=std::cos(pi*(i+.75)/(N+.5)),d=0;
            for (int iter=0;iter<16;++iter) {
                double p=1,b=0;
                for(int j=1;j<=N;++j) {
                    double old=p;
                    p=((2*j-1)*z*p-(j-1)*b)/j;
                    b=old;
                }
                d=N*(b-z*p)/(1-z*z);
                double dz=p/d;
                z-=dz;
                if(std::abs(dz)<2e-16) break;
            }
            double x=(1+z)/2;
            double w=1/((1-z*z)*d*d), s=std::sin(pi*x), c=std::cos(pi*x);
            double b=std::sin(.5*pi*x*x*x*x), angle=pi*(1-c)*.25;
            a[i]={x,w,s,c,2*b*b,4*x*x*x*w,std::cos(angle),std::sin(angle)};
        }
        return a;
    }();
    return nodes;
}

// For a uniform disk, integrate each radial image moment analytically and
// apply the divergence theorem to the boundary. With r the lens distance,
// h=sqrt(r^2+4), primitives of r times the unsigned image moment densities
// are rh/2, r^2(h+1/(h+2))/3 and rh(r^2+2)/4. Shape derivatives use only
// the boundary values of the same fields.
template<int W,bool G,int N>
Radial disk(double u,double rho) {
    const double delta=(u-rho)/rho, z=u/rho;
    Radial m;
    // For extremely close approaches integrate in asinh(theta/|delta|)
    // to resolve the logarithmic contribution to the shape derivative.
    const double span=delta!=0 && std::abs(delta)<1.e-5 ?
                      std::asinh(pi/std::abs(delta)) : 0;
    for(const auto& node:rule<N>()) {
        // theta=pi*t^4 clusters nodes at the point closest to the lens.
        double om=node.om, w=node.dw;
        if (span>0) {
            double theta=std::abs(delta)*std::sinh(span*node.x);
            double sine=std::sin(.5*theta);
            om=2*sine*sine;
            w=span*std::sqrt(delta*delta+theta*theta)*node.w/pi;
        }
        double s=delta*delta+2*z*om;
        double r2=rho*rho*s, h=std::sqrt(4+r2), inv=1/std::sqrt(s);
        double nd=om-delta*(1-om);
        double v=w*nd*h*inv/rho;
        m.flux.v+=v;
        double cosx=(delta+om)*inv;
        double sin2=om*(2-om)*inv*inv;
        if constexpr(W>=3) m.center.v+=w*nd*(2./3)*(h+1/(h+2))*cosx;
        if constexpr(W==6) {
            double second=.5*v*(r2+2);
            m.parallel.v+=second*cosx*cosx;
            m.perpendicular.v+=second*sin2;
        }
        if constexpr(G) {
            const double pref=2*w/(rho*h);
            auto add=[&](Jet& a,double value) {
                a.u+=(om-1)*value;
                a.r+=value;
            };
            add(m.flux,pref*(r2+2)*inv/rho);
            if constexpr(W>=3) add(m.center,pref*(r2+3)*cosx);
            if constexpr(W==6) {
                double second=pref*(r2*(r2+4)+2)*inv/rho;
                add(m.parallel,second*cosx*cosx);
                add(m.perpendicular,second*sin2);
            }
        }
    }
    if constexpr(G) {
        for (auto* a:{&m.flux,&m.center,&m.parallel,&m.perpendicular})
            a->r-=2*a->v/rho;
    }
    return m;
}

// Unit-flux sqrt(1-r_source^2) brightness basis. Ray integration in
// lens-centered coordinates cancels the point caustic; r=center+half*cos(psi)
// cancels the derivative singularity of the brightness at the source limb.
// See SingOpt (932a6e6), cpp/mu_quadrature.hpp for the chord substitution.
template<int W,bool G,int N,int M>
Radial mu_disk(double u,double rho) {
    const double z=u/rho, gap=(rho-u)/rho*(1+z);
    Radial out;
    for(int side=0;side<(u<rho?2:1);++side) {
        for (const auto& a:rule<N>()) {
            double cosine=side ? -a.angle_sin : a.angle_cos, half,center,span;
            double scale=.75*pi*a.w*a.s/rho;
            if(u<rho) {
                center=z*cosine;
                half=std::sqrt(gap+center*center);
                span=std::atan2(std::sqrt(gap),-center);
            } else {
                half=cosine;
                center=std::sqrt(half*half-gap);
                cosine=center/z;
                span=pi;
                scale*=half/center;
            }
            Radial chord;
            for(const auto& p:rule<M>()) {
                const double r=center+half*(u<rho?std::cos(span*p.x):p.c);
                const double mu=half*(u<rho?std::sin(span*p.x):p.s);
                const double r2=r*r*rho*rho;
                const double w=p.w/std::sqrt(r2+4);
                auto add=[&](Jet& v,double f) {
                    v.v+=f*mu*mu;
                    if constexpr(G) {
                        v.u+=f*(r*cosine-z)/rho;
                        v.r+=f*(1-3*mu*mu)/rho;
                    }
                };
                add(chord.flux,w*(r2+2));
                if constexpr(W>=3) add(chord.center,w*r*rho*(r2+3));
                if constexpr(W==6) add(chord.parallel,w*(r2*(r2+4)+2));
            }
            const double weight=span*scale;
            out.flux=out.flux+chord.flux*weight;
            if constexpr(W>=3) out.center=out.center+chord.center*(weight*cosine);
            if constexpr(W==6) {
                out.parallel=out.parallel+chord.parallel*(weight*cosine*cosine);
                out.perpendicular=out.perpendicular+chord.parallel*(weight*(1-cosine*cosine));
            }
        }
    }
    return out;
}

// For the mu basis, integrate *signed* rays. Antipodal rays together
// span a complete chord, including when the lens lies inside the source.
// Area cancels the absolute radial denominator. Only the first moment
// is odd in the signed radius. After r = center + half*cos(psi), all
// chord integrands are smooth even periodic functions of psi.
template<int M>
const auto& chord_nodes() {
    static const auto nodes=[] {
        std::array<double,M> t{};
        for (int k=0;k<M;++k) t[k]=std::cos(pi*(k+.5)/M);
        return t;
    }();
    return nodes;
}

template<int W,bool G,int N,int M>
Radial full_chord(double u,double rho) {
    const double z=u/rho, gap=(rho-u)/rho*(1+z);
    Radial out;
    for (int k=0;k<N;++k) {
        double cosine, half, center, weight;
        if (u<rho) {
            // Symmetric full chords give a periodic integrand in 2*theta.
            cosine=chord_nodes<2*N>()[k];
            center=z*cosine;
            half=std::sqrt(gap+center*center);
            weight=1.5*pi/(N*M*rho);
        } else {
            const auto& a=rule<N>()[k];
            half=a.angle_cos;
            center=std::sqrt(half*half-gap);
            cosine=center/z;
            weight=.75*pi*pi*a.w*a.s*half/(M*rho*center);
        }
        Radial chord;
        for (double t:chord_nodes<M>()) {
            const double r=center+half*t;
            const double mu2=half*half*(1-t*t);
            const double r2=r*r*rho*rho;
            const double w=1/std::sqrt(r2+4);
            auto add=[&](Jet& v,double f) {
                v.v+=f*mu2;
                if constexpr(G) {
                    v.u+=f*(r*cosine-z)/rho;
                    v.r+=f*(1-3*mu2)/rho;
                }
            };
            add(chord.flux,w*(r2+2));
            if constexpr(W>=3) add(chord.center,w*r*rho*(r2+3));
            if constexpr(W==6) add(chord.parallel,w*(r2*(r2+4)+2));
        }
        out.flux=out.flux+chord.flux*weight;
        if constexpr(W>=3) out.center=out.center+chord.center*(weight*cosine);
        if constexpr(W==6) {
            out.parallel=out.parallel+chord.parallel*(weight*cosine*cosine);
            out.perpendicular=out.perpendicular+chord.parallel*(weight*(1-cosine*cosine));
        }
    }
    return out;
}

#include "single_photometry.inc"

// I_m(z) = mean |z + s|^m on the unit source with weight (1-s^2)^a,
// z=u/rho. Integration by parts against (1-s^2)^(a+1) gives I_m and
// I_m' from I_(m-2) and I_(m-2)'. Their radial derivatives also supply
// the first angular harmonic and the transverse second moment.
template<int W,int N>
Radial small_basis(double z,double rho,double a,double i,double di) {
    Radial b;
    double power=1, h=1, prev=0, prev2=0;
    for (int k=0;k<N;++k) {
        // h = coefficient of t^k in 1/sqrt(1+t/4), t=r^2.
        const double f=power*(h+.5*prev)/rho;
        b.flux.v+=f*i;
        b.flux.u+=f*di/rho;
        b.flux.r+=f*((2*k-1)*i-z*di)/rho;
        const double m=2*k+1;
        const double dj=m*((1-z*z)*di+2*z*(m+a)*i)/(m+2*a+2);
        const double j=(m*(1-z*z)*i+2*(m+a+1)*z*dj/m)/(m+2*a+2);
        if constexpr(W>=3) {
            const double ddj=m*m*i-dj/z; // radial Laplacian
            const double g=power*(1.5*h+.5*prev)/m;
            b.center.v+=g*dj;
            b.center.u+=g*ddj/rho;
            b.center.r+=g*(2*k*dj-z*ddj)/rho;
            if constexpr(W==6) {
                const double t=power*(h+2*prev+.5*prev2)/rho;
                const double yy=(dj/(m*z)-i)/(m-2);
                const double dy=((ddj-dj/z)/(m*z)-di)/(m-2);
                b.perpendicular.v+=t*yy;
                b.perpendicular.u+=t*dy/rho;
                b.perpendicular.r+=t*((m-2)*yy-z*dy)/rho;
                b.parallel.v+=t*(i-yy);
                b.parallel.u+=t*(di-dy)/rho;
                b.parallel.r+=t*((m-2)*(i-yy)-z*(di-dy))/rho;
            }
        }
        i=j; di=dj;
        prev2=prev; prev=h;
        h*=-.25*(2*k+1)/(2*k+2);
        power*=rho*rho;
    }
    return b;
}

template<int W,int N>
Radial small_mu(double z,double rho) {
    const bool inside=z<1;
    const double phi=inside?pi/2:std::asin(1/z);
    const double d=inside?0:std::sqrt((z-1)*(z+1));
    return small_basis<W,N>(z,rho,.5,.75*((2-z*z)*phi+d),1.5*(d/z-z*phi));
}

template<int W,int N>
Radial small(double z,double rho,Jet gamma) {
    const bool inside=z<1;
    const double k=inside?z:1/z;
    double a=1,b=std::sqrt((1-k)*(1+k)),sum=.5*k*k;
    // Arithmetic-geometric mean for K and E, scaled by 4/pi.
    for (double weight=1;a-b>2e-16 && weight<65536;weight*=2) {
        double d=.5*(a-b), next=.5*(a+b);
        sum+=weight*d*d;
        b=std::sqrt(a*b);
        a=next;
    }
    const double K=2/a;
    auto m=small_basis<W,N>(z,rho,0,inside?K*(1-sum):K*z*(k*k-sum),
                            -K*sum*(inside?1/z:1));
    auto ld=small_mu<W,N>(z,rho);
    m.flux=m.flux+gamma*(ld.flux-m.flux);
    if constexpr(W>=3) m.center=m.center+gamma*(ld.center-m.center);
    if constexpr(W==6) {
        m.parallel=m.parallel+gamma*(ld.parallel-m.parallel);
        m.perpendicular=m.perpendicular+gamma*(ld.perpendicular-m.perpendicular);
    }
    return m;
}

template<int W,bool G>
Radial near(double u,double rho,Jet gamma,bool dc_requested) {
    const double gap=std::abs(u-rho)/rho;
    const double z=u/rho;
    Radial m;
    if (rho<=.04 && z>=.001 && gap>1e-8) {
        m=rho<=.005 ? small<W,4>(z,rho,gamma) : small<W,7>(z,rho,gamma);
    } else {
        const bool tabulate=W==1 && rho>.04 && rho<=5 && z>.02 && gap>.0001;
        if (tabulate)
            m.flux=rho<=2 ? photometry::uniform_flux<false>((u-rho)/rho,rho)
                          : photometry::uniform_flux<true>((u-rho)/rho,rho);
        else m=gap<.002 ? disk<W,G,144>(u,rho) :
                 gap<.12 ? disk<W,G,64>(u,rho) :
                 rho<=5 ? disk<W,G,48>(u,rho) : disk<W,G,32>(u,rho);
        if constexpr(G) {
            if(u==rho) {
                constexpr double eps=1.e-6;
                auto hi=disk<W,false,144>(rho*(1+eps),rho);
                auto lo=disk<W,false,144>(rho*(1-eps),rho);
                for (auto field:{&Radial::flux,&Radial::center,&Radial::parallel,&Radial::perpendicular}) {
                    Jet& a=m.*field;
                    double slope=((hi.*field).v-(lo.*field).v)/(2*eps*rho);
                    a.r+=a.u-slope;
                    a.u=slope;
                }
            }
        }
        if (gamma.v!=0 || dc_requested) {
            Radial ld;
            if (tabulate) {
                ld.flux=rho<=2 ? photometry::mu_flux<false>(z,rho)
                               : photometry::mu_flux<true>(z,rho);
            } else if (u+rho<=.4 && z>=.001 && gap>1.e-8) {
                // (r^2/4)^10 <= .04^10 for every point on the disk.
                ld=small_mu<W,10>(z,rho);
            } else if (rho>5) {
                ld=mu_disk<W,G,72,80>(u,rho);
            } else if (rho>2) {
                ld=full_chord<W,G,48,44>(u,rho);
            } else if (u<rho) {
                ld=full_chord<W,G,16,24>(u,rho);
            } else if (gap<=.04) {
                ld=full_chord<W,G,48,24>(u,rho);
            } else {
                ld=rho<=1 ? full_chord<W,G,32,14>(u,rho) : full_chord<W,G,32,22>(u,rho);
            }
            for(auto f:{&Radial::flux,&Radial::center,&Radial::parallel,&Radial::perpendicular})
                m.*f=m.*f+gamma*(ld.*f-m.*f);
        }
    }
    if constexpr(W>=3) {
        m.center=m.center/m.flux;
        if constexpr(W==6) {
            m.parallel=m.parallel/m.flux-m.center*m.center;
            m.perpendicular=m.perpendicular/m.flux;
        }
    }
    return m;
}

template<int W,bool G>
inline void epoch(double x,double y,double rho,double c,double* out,bool dc_requested) {
    const double u2=x*x+y*y;
    if constexpr(W==1) {
        if (rho>=0 && rho<=100 && c>=0 && c<=1 && std::isfinite(u2) && rho*rho<1.e-5*u2)
            return far_flux<G>(x,y,u2,rho,c,out,dc_requested);
    }
    const double u=std::sqrt(u2);
    if (!(rho>=0 && rho<=100 && c>=0 && c<=1 && std::isfinite(u)
        && (u>0 || rho>0))) {
        std::fill_n(out,G?(dc_requested?5:4)*W:W,std::numeric_limits<double>::quiet_NaN());
        return;
    }
    const Jet gamma(2*c/(3-c),0,0,6/((3-c)*(3-c)));
    auto m=u>=4*rho ? exterior<W>(u,rho,gamma) : (G || u>=1.e-5*rho ? near<W,G>(u,rho,gamma,dc_requested)
                                                   : near<W,true>(u,rho,gamma,dc_requested));
    const double nx=u?x/u:1,ny=u?y/u:0;
    auto store=[&](int i,Jet a,double angular=0.) {
        out[i]=a.v;
        if constexpr(G) {
            out[W+i]=nx*a.u-ny*angular;
            out[2*W+i]=ny*a.u+nx*angular;
            out[3*W+i]=a.r;
            if (dc_requested) out[4*W+i]=a.c;
        }
    };
    // At the origin the centroid is odd and the anisotropy is quadratic.
    // Their derivatives avoid dividing roundoff-sized differences by u.
    const bool central=rho>0 && u<1.e-5*rho;
    if (central) {
        m.center.v=u*m.center.u;
        const double mean=.5*(m.parallel.v+m.perpendicular.v);
        const double quarter=.25*u*(m.parallel.u-m.perpendicular.u);
        m.parallel.v=mean+quarter;
        m.perpendicular.v=mean-quarter;
    }
    if (u==0) {
        m.flux.u=0;
        m.center={0,m.center.u};
        m.parallel=m.perpendicular=(m.parallel+m.perpendicular)*.5;
        m.parallel.u=m.perpendicular.u=0;
    }
    store(0,m.flux);
    if constexpr(W>=3) {
        double slope=u?m.center.v/u:m.center.u;
        store(1,m.center*nx,-ny*slope);
        store(2,m.center*ny, nx*slope);
    }
    if constexpr(W==6) {
        const Jet delta=m.parallel-m.perpendicular;
        const double slope=central?.5*delta.u:delta.v/u;
        store(3,m.perpendicular+delta*(nx*nx),-2*nx*ny*slope);
        store(4,delta*(nx*ny),(nx*nx-ny*ny)*slope);
        store(5,m.perpendicular+delta*(ny*ny),2*nx*ny*slope);
    }
}
template<int W,bool G>
void run(const double* x,std::size_t n,double* out,bool dc_requested) {
    for(std::size_t i=0;i<n;++i,x+=4,out+=G?(dc_requested?5:4)*W:W)
        epoch<W,G>(x[0],x[1],x[2],x[3],out,dc_requested);
}
} // namespace

void batch(const double* x,std::size_t n,int order,bool grad,double* out,bool dc_requested) {
    dc_requested = grad && dc_requested;
    switch(order) {
    case 0:return (grad?run<1,true>:run<1,false>)(x,n,out,dc_requested);
    case 1:return (grad?run<3,true>:run<3,false>)(x,n,out,dc_requested);
    case 2:return (grad?run<6,true>:run<6,false>)(x,n,out,dc_requested);
    default:throw std::invalid_argument("moment order must be 0, 1 or 2");
    }
}
Result evaluate(double x,double y,double rho,double c) {
    Result out;
    double values[30];
    epoch<6,true>(x,y,rho,c,values,true);
    for (int row=0;row<5;++row) std::copy_n(values+6*row,6,out.data[row]);
    return out;
}
} // namespace lcbinint::single
