// Tabulate only the smooth part of rho*A_mu. Subtracting the 1/r kernel
// removes the dominant contact cusp before any interpolation.
// Generated once per process, entirely from the signed-chord integral.
// With b=r^2, (b+2)/sqrt(4+b)-1 = b*(b+3)/(sqrt(4+b)*(b+2+sqrt(4+b))).
// This form avoids cancellation at the lens.
namespace photometry {
constexpr int N=30;
using Line=std::array<double,N>;
using Matrix=std::array<Line,N>;
template<int M>
double residual(double z2,double rho) {
    long double total=0;
    for(int k=0;k<64;++k) {
        const auto& a=rule<64>()[k];
        const bool in=z2<=1;
        const double half=in ? std::sqrt(1-z2*a.angle_sin*a.angle_sin) : a.angle_cos;
        const double center=in ? std::sqrt(z2)*a.angle_cos : std::sqrt(z2-1+half*half);
        double sum=0;
        for(double t:chord_nodes<M>()) {
            const double r=rho*(center+half*t), b=r*r, h=std::sqrt(4+b);
            sum+=(1-t*t)*b*(b+3)/(h*(b+2+h));
        }
        total+=a.w*a.s*half*half*(in?1:half/center)*sum;
    }
    return double(total*(.75*pi*pi/M));
}
// At z=1 the circular boundary integral has a closed form. Approximate
// H = (rho*A - contact)/delta, delta=z-1, after removing 2/pi log|delta|.
// The divided difference is evaluated inside the integral to avoid cancellation.
double uniform_remainder(double delta,double rho) {
    long double sum=0;
    for (const auto& a:rule<200>()) {
        const double s0=2*a.om, s=delta*delta+(1+delta)*s0;
        const double q=std::sqrt(rho*rho+4/s), q0=std::sqrt(rho*rho+4/s0);
        sum+=a.dw*((a.om-1)*q-2*(s0+delta)/(s*(q+q0)));
    }
    return double(sum)-(2/pi)*std::log(std::abs(delta));
}
// Convert the spatial axis once when constructing a patch. Power coefficients of the smooth
// residual decay rapidly on each interval.
inline Line powers(const Line& c) {
    Line a{},b{};
    for(int k=N-1;k>0;--k) {
        for(int j=N-k;j>0;--j) {
            double v=2*a[j-1]-b[j];
            b[j]=a[j]; a[j]=v;
        }
        double v=c[k]-b[0]; b[0]=a[0];a[0]=v;
    }
    for(int j=N-1;j>0;--j) a[j]=a[j-1]-b[j];
    a[0]=c[0]-b[0];
    return a;
}
// Tensor Chebyshev expansion on [-1,1]^2. Radius coordinate
// y=3*rho/(1+rho)-1 spans rho in [0,2]. Interior coordinate z^2
// respects symmetry. Outside, split sqrt(z^2-1) at 1 and 2.
// For a uniform disk use log|z-1| on either side of contact.
constexpr std::array<double,4> inner={-10,-3,-1,0}, outer={-10,-3,-1,1.1};
// Larger disks use a separate radial interval and a finer chord rule.
// Construct it lazily so ordinary stellar events pay no setup cost for it.
template<bool Large>
struct Patch {
    Matrix coeff{};
    explicit Patch(int p,bool uniform=false) {
        std::array<std::array<long double,N>,N> basis{},temp{};
        Matrix values{};
        Line x{};
        for(int j=0;j<N;++j) {
            long double theta=3.14159265358979323846L*(j+.5L)/N;
            x[j]=std::cos(theta);
            for(int k=0;k<N;++k)
                basis[k][j]=std::cos(k*theta)*(k?2.:1.)/N;
        }
        for(int i=0;i<N;++i) {
            double a=(1+x[i])*.5;
            double d=p==1 ? a : p==2 ? 1+a : 2+2*a;
            const auto& cuts=p<3 ? inner : outer;
            double log_gap=cuts[p%3]*(1-a)+cuts[p%3+1]*a;
            double delta=(p<3?-1:1)*std::exp(log_gap);
            for(int j=0;j<N;++j) {
                double r=Large?3.5+1.5*x[j]:(1+x[j])/(2-x[j]);
                values[i][j]=uniform?uniform_remainder(delta,r):residual<Large?56:32>(p==0?a:1+d*d,r);
            }
        }
        for(int i=0;i<N;++i) for(int j=0;j<N;++j) for(int k=0;k<N;++k)
            temp[i][j]+=basis[i][k]*values[k][j];
        for(int j=0;j<N;++j) {
            Line column{};
            for(int i=0;i<N;++i) {
                long double sum=0;
                for(int k=0;k<N;++k) sum+=temp[i][k]*basis[j][k];
                column[i]=double(sum);
            }
            coeff[j]=powers(column);
        }
    }
};
struct Pair { double value,derivative; };
static_assert(N%2==0);
inline Pair evaluate(const Line& c,double x) {
    double a=c[N-1],b=c[N-2],da=0,db=0;
    double t=x*x;
    for(int i=N-3;i>=1;i-=2) {
        da=da*t+a;db=db*t+b;
        a=a*t+c[i];b=b*t+c[i-1];
    }
    return {x*a+b,a+2*x*(da*x+db)};
}
struct Slice { double radius=-1;Line value,dr; };
template<bool Large>
inline const Slice& project(Slice& s,const Patch<Large>& patch,double rho) {
    if(s.radius!=rho) {
        // All epochs of a light curve use the same source radius.
        const double y=Large?(rho-3.5)/1.5:3*rho/(1+rho)-1;
        const double dy=Large?1./1.5:3/((1+rho)*(1+rho));
        double v=1,b=0,d=0,e=0;
        s.value=patch.coeff[0];
        s.dr.fill(0);
        for(int j=1;j<N;++j) {
            const double next=j==1?y:2*y*v-b, dn=j==1?dy:2*(dy*v+y*d)-e;
            b=v; v=next; e=d; d=dn;
            for(int i=0;i<N;++i) {
                s.value[i]+=v*patch.coeff[j][i];
                s.dr[i]+=d*patch.coeff[j][i];
            }
        }
        s.radius=rho;
    }
    return s;
}
template<bool Large>
inline Jet uniform_flux(double delta,double rho) {
    using Table=Patch<Large>;
    static const Table patches[]={Table(0,true),Table(1,true),Table(2,true),
                                  Table(3,true),Table(4,true),Table(5,true)};
    static thread_local Slice cache[6];
    // rho*A at contact is 2*(1+(rho+1/rho)*atan(rho))/pi.
    struct Contact {double rho=-1, value, dr;};
    static thread_local Contact edge;
    if(edge.rho!=rho) {
        const double t=std::atan(rho);
        edge={rho,2/pi*(1+(rho+1/rho)*t),2/pi*((1-1/(rho*rho))*t+1/rho)};
    }
    // Restore the analytic contact term and the removed logarithm.
    // delta*d(log|delta|)/d(delta)=1 on both sides of the limb.
    double l=std::log(std::abs(delta));
    const auto& cuts=delta<0?inner:outer;
    const int k=l<cuts[1]?0:l<cuts[2]?1:2;
    int p=k+(delta<0?0:3);
    const auto& s=project(cache[p],patches[p],rho);
    double scale=2/(cuts[k+1]-cuts[k]);
    double x=(l-cuts[k])*scale-1;
    auto v=evaluate(s.value,x);
    double h=v.value+2/pi*l;
    double a=(edge.value+delta*h)/rho;
    double du=(h+2/pi+scale*v.derivative)/(rho*rho);
    double dr=(edge.dr+delta*evaluate(s.dr,x).value-a)/rho-(1+delta)*du;
    return {a,du,dr};
}
template<bool Large>
Jet mu_flux(double z,double rho) {
    using Table=Patch<Large>;
    static const Table patches[]={Table(0),Table(1),Table(2),Table(3)};
    static thread_local Slice cache[4];
    const bool in=z<1;
    const double d=in?0:std::sqrt((z-1)*(z+1));
    const int p=in?0:d<1?1:d<2?2:3;
    const auto& s=project(cache[p],patches[p],rho);
    double x=in?2*z*z-1:p==1?2*d-1:p==2?2*d-3:d-3;
    auto v=evaluate(s.value,x);
    // Restore the analytic mean of 1/r and differentiate at fixed u.
    const double phi=in?pi/2:std::atan2(1.,d);
    double a=(v.value+.75*((2-z*z)*phi+d))/rho;
    double dz=v.derivative*(in?4*z:(p==3?1:2)*z/d)+1.5*(d/z-z*phi);
    double du=dz/(rho*rho);
    return {a,du,(evaluate(s.dr,x).value-a)/rho-z*du};
}
}
