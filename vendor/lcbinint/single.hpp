#pragma once
#include <array>
#include <cstddef>

namespace lcbinint::single {
// Coordinates relative to the dark lens, in Einstein radii. Columns:
// A, centroid x,y, central moments xx,xy,yy. Rows: value, dx,dy,drho,dc.
// c is the linear intensity coefficient, I(mu) proportional to 1-c+c*mu.
// Invalid inputs produce NaNs locally. At exact disk contact the uniform
// normal derivative is a symmetric regularization, not a finite physical slope.
struct Result {
    double data[5][6];
};
Result evaluate(double x, double y, double rho=0, double c=0);

// Contiguous row-major geometry [x,y,rho,c]. For order 0 only A is
// returned, for 1 also the centroid, for 2 also the central moments.
// Output shape [n, gradient ? 5 : 1, width], width = 1,3,6 respectively.
// With gradient=true and dc_requested=false, omit the last row (shape [n,4,width]).
// A fixed uniform disk then needs no limb-darkened quadrature.
void batch(const double* input, std::size_t n, int order, bool gradient, double* output,
           bool dc_requested=true);
}
