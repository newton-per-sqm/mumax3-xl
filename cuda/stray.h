#pragma once

// Corner contribution to the third derivative uuv. On an extension of
// an edge the two w endpoints have the same sign. Cancel the common
// -u*sign(w)/(u*u+v*v) analytically before summing the corners.
__device__ inline double strayMixed(double u, double v, double w, double r,
                                    bool outsideW) {
    if (outsideW) return (w > 0 ? u : -u)/(r*(r+fabs(w)));
    return -u*w/(r*(u*u+v*v));
}

// Derivatives of the potential of one uniformly magnetized rectangular cell.
// i,j select field and source. k = -1 gives B, otherwise differentiate at
// the observation point along axis k. The prefactor includes mu0/(4*pi).
__device__ inline double strayCorner(const double *p, const bool *outside, double r,
                                     int i, int j, int k) {
    double a = p[i];
    if (k < 0) {
        if (i == j) {
            if (a == 0) return 0;
            return -atan(p[(i+1)%3] * p[(i+2)%3] / (a*r));
        }
        double b = p[j], c = p[3-i-j];
        double rho = sqrt(a*a + b*b);
        // Extension of an edge. The omitted log(rho) cancels between ends.
        return rho == 0 ? (c > 0 ? 1 : -1)*log(fabs(c)) : asinh(c/rho);
    }

    // The third derivative is fully symmetric. For iij differentiate
    // asinh(c/sqrt(a^2+b^2)) in the repeated direction i.
    if (i != j && i != k && j != k) return 1/r;
    if (i == j && i == k) {
        // Laplace equation outside the magnet: iii = -ijj - ikk.
        int j1 = (i+1)%3, j2 = (i+2)%3;
        return -strayMixed(p[j1], a, p[j2], r, outside[j2])
               -strayMixed(p[j2], a, p[j1], r, outside[j1]);
    }
    int repeated = i == j || i == k ? i : j;
    int single = i == j ? k : (i == k ? j : i);
    int other = 3-repeated-single;
    return strayMixed(p[repeated], p[single], p[other], r, outside[other]);
}

__device__ inline double strayCell(double x, double y, double z,
                                   double dx, double dy, double dz,
                                   int i, int j, int k) {
    // Match the CPU kernel's far-field Gauss rule to avoid cancellation.
    bool far = fmax(fabs(x), fmax(fabs(y), fabs(z))) > 256*fmax(dx, fmax(dy, dz));
    double half = far ? 0.5/sqrt(3.0) : 0.5;
    bool outside[3] = {fabs(x) > dx/2, fabs(y) > dy/2, fabs(z) > dz/2};
    double sum = 0;
    for (int sx = -1; sx <= 1; sx += 2)
    for (int sy = -1; sy <= 1; sy += 2)
    for (int sz = -1; sz <= 1; sz += 2) {
        double p[3] = {x + sx*half*dx, y + sy*half*dy, z + sz*half*dz};
        double r2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
        double r = sqrt(r2);
        if (!far) {
            sum += sx*sy*sz * strayCorner(p, outside, r, i, j, k);
        } else {
            double w = dx*dy*dz/(8*r2*r2*r);
            if (k < 0) {
                sum += w*(3*p[i]*p[j] - (i == j)*r2);
            } else {
                sum += 3*w*((i == j)*p[k] + (i == k)*p[j] + (j == k)*p[i]
                            - 5*p[i]*p[j]*p[k]/r2);
            }
        }
    }
    return 1e-7*sum;
}
