#include "core.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <vector>

namespace {
using std::size_t;
using Vec = std::array<double,3>;
struct Site { Vec p; uint32_t id; };
using Sites = std::vector<Site>;

bool valid(int nx,int ny,int nz,double dx,double dy,double dz) {
    return nx>0 && ny>0 && nz>0 && double(nx)*ny*nz <= 2147483647 &&
           dx>0 && dy>0 && dz>0 && std::isfinite(dx+dy+dz);
}

// Implicit balanced kd tree. Equal-distance ties go to the smaller ID.
void build(Sites &s, int lo, int hi, int axis, int dim) {
    if (hi-lo<2) return;
    int m=lo+(hi-lo)/2;
    std::nth_element(s.begin()+lo,s.begin()+m,s.begin()+hi,
        [axis](const Site &a,const Site &b) {
            if (a.p[axis]==b.p[axis]) return a.id<b.id;
            return a.p[axis]<b.p[axis];
        });
    build(s,lo,m,(axis+1)%dim,dim);
    build(s,m+1,hi,(axis+1)%dim,dim);
}
void nearest(const Sites &s,int lo,int hi,int axis,int dim,const Vec &q,
             double &best,uint32_t &id) {
    if (lo>=hi) return;
    int m=lo+(hi-lo)/2;
    const auto &c=s[m];
    double r2=0;
    for (int j=0;j<dim;j++) {
        double d=q[j]-c.p[j];
        r2+=d*d;
    }
    if (r2<best || (r2==best && id>c.id)) {best=r2; id=c.id;}
    double diff=q[axis]-c.p[axis];
    int next=(axis+1)%dim;
    bool left=diff<0;
    nearest(s,left?lo:m+1,left?m:hi,next,dim,q,best,id);
    if (diff*diff<=best*(1+1e-14))
        nearest(s,left?m+1:lo,left?hi:m,next,dim,q,best,id);
}

// Hessian of integral 1/r dV for a uniformly magnetized rectangular cell.
// Order xx yy zz xy xz yz. Principal atan and asinh avoid branch errors
// and cancellation in log(r+u) near an axis. Observation points are external.
using Tensor = std::array<double,6>;
Tensor kernel(double x,double y,double z,double dx,double dy,double dz) {
    Tensor t{};
    // Avoid subtracting nearly identical corner terms in the far field.
    // Tensor-product two-point Gauss rule, relative truncation O((d/r)^4).
    if (std::max({std::abs(x),std::abs(y),std::abs(z)})>256*std::max({dx,dy,dz})) {
        double g=0.5/std::sqrt(3.);
        for (int i: {-1,1}) for (int j: {-1,1}) for (int k: {-1,1}) {
            double a=x+i*g*dx,b=y+j*g*dy,c=z+k*g*dz;
            double r2=a*a+b*b+c*c;
            double w=1e-7*dx*dy*dz/(8*r2*r2*std::sqrt(r2));
            t[0]+=w*(3*a*a-r2); t[1]+=w*(3*b*b-r2); t[2]+=w*(3*c*c-r2);
            t[3]+=3*w*a*b; t[4]+=3*w*a*c; t[5]+=3*w*b*c;
        }
        return t;
    }
    for (int i: {-1,1}) for (int j: {-1,1}) for (int k: {-1,1}) {
        double a=x+i*dx*.5,b=y+j*dy*.5,c=z+k*dz*.5;
        double r=std::sqrt(a*a+b*b+c*c), w=i*j*k;
        if (a!=0) t[0]-=w*std::atan((b*c)/(a*r));
        if (b!=0) t[1]-=w*std::atan((a*c)/(b*r));
        if (c!=0) t[2]-=w*std::atan((a*b)/(c*r));
        // At an edge extension the indefinite integral has a log
        // singularity. Terms at both ends have equal sign and cancel
        // the divergent constant; keep the signed log of the distance.
        auto primitive=[](double u,double v,double h) {
            double rho=std::sqrt(v*v+h*h);
            if (rho==0) return (u>0?1.:-1.)*std::log(std::abs(u));
            return std::asinh(u/rho);
        };
        t[3]+=w*primitive(c,a,b);
        t[4]+=w*primitive(b,a,c);
        t[5]+=w*primitive(a,b,c);
    }
    for (auto &v:t) v*=1e-7; // mu0 / (4 pi)
    return t;
}
constexpr int component[3][3]={{0,3,4},{3,1,5},{4,5,2}};
using C=std::complex<double>;
using Grid=std::vector<C>;
size_t padded(size_t n) {
    size_t p=1;
    while (p<2*n-1) p*=2;
    return p;
}
void fft(C *a,size_t n,bool inv) {
    for (size_t i=1,j=0;i<n;i++) {
        size_t b=n>>1;
        while (j&b) {j^=b; b>>=1;}
        j^=b;
        if (i<j) std::swap(a[i],a[j]);
    }
    for (size_t len=2;len<=n;len*=2) {
        C step=std::polar(1.,(inv?2.:-2.)*std::acos(-1.)/len);
        for (size_t i=0;i<n;i+=len) {
            C w=1;
            for (size_t j=0;j<len/2;j++) {
                C u=a[i+j],v=w*a[i+j+len/2];
                a[i+j]=u+v;
                a[i+j+len/2]=u-v;
                w*=step;
            }
        }
    }
    if (inv) for (size_t i=0;i<n;i++) a[i]/=double(n);
}
void fft2(Grid &a,size_t w,size_t h,bool inv=false) {
    Grid col(h);
    for (size_t y=0;y<h;y++) fft(&a[y*w],w,inv);
    for (size_t x=0;x<w;x++) {
        for (size_t y=0;y<h;y++) col[y]=a[y*w+x];
        fft(col.data(),h,inv);
        for (size_t y=0;y<h;y++) a[y*w+x]=col[y];
    }
}
} // namespace

extern "C" int gx_grains(int nx,int ny,int nz,double dx,double dy,double dz,
         const float *fill,int dim,int count,uint64_t seed,uint32_t *ids) try {
    if (!valid(nx,ny,nz,dx,dy,dz) || !fill || !ids || (dim!=2 && dim!=3)
        || count<1 || count>16777216) return 1;
    int area=nx*ny, n=area*nz, length=dim==2?area:n;
    std::vector<unsigned char> used(length);
    for (int i=0;i<n;i++) {
        if (!(fill[i]>=0 && fill[i]<=1)) return 1;
        if (fill[i]>0) used[i%length]=1;
    }
    std::vector<int> active;
    for (int i=0;i<length;i++) if (used[i]) active.push_back(i);
    if (active.size()<size_t(count)) return 2;
    // Partial Fisher-Yates with rejection sampling, independent of stdlib shuffle.
    std::mt19937_64 rng(seed);
    auto pos=[=](int p)->Vec{return {double(p%nx),double(p/nx%ny),double(p/area)};};
    Sites sites(count);
    for (int i=0;i<count;i++) {
        uint64_t span=active.size()-i, u;
        do {u=rng();} while(u<(-span)%span);
        std::swap(active[i],active[i+u%span]);
        sites[i]={pos(active[i]),uint32_t(i+1)};
    }
    // Scale positions to physical distances.
    auto physical=[=](Vec v)->Vec{return {v[0]*dx,v[1]*dy,v[2]*dz};};
    for (auto &s:sites) s.p=physical(s.p);
    build(sites,0,count,0,dim);
    std::vector<uint32_t> result(length);
    for (int i:active) {
        double best=std::numeric_limits<double>::infinity();
        nearest(sites,0,count,0,dim,physical(pos(i)),best,result[i]);
    }
    for (int i=0;i<n;i++) ids[i]=fill[i]>0?result[i%length]:0;
    return 0;
} catch (...) {return 3;}

extern "C" int gx_plane(int nx,int ny,int nz,double dx,double dy,double dz,
            const float *mx,const float *my,const float *mz,double gap,
            float *bx,float *by,float *bz) try {
    if (!valid(nx,ny,nz,dx,dy,dz) || !std::isfinite(gap) || gap==0 ||
        !mx || !my || !mz || !bx || !by || !bz) return 1;
    const float *src[]={mx,my,mz};
    float *out[]={bx,by,bz};
    const size_t w=padded(nx),h=padded(ny),n=w*h;
    Grid sum[3]={Grid(n),Grid(n),Grid(n)};
    Grid mag[3]={Grid(n),Grid(n),Grid(n)};
    Grid k(n);
    std::vector<Tensor> quadrant(nx*ny);
    for (int layer=0;layer<nz;layer++) {
        double z=gap+(gap>0?nz-layer-.5:-layer-.5)*dz;
        for (int c=0;c<3;c++) {
            std::fill(mag[c].begin(),mag[c].end(),C{});
            for (int y=0;y<ny;y++) for (int x=0;x<nx;x++) {
                float m=src[c][(layer*ny+y)*nx+x];
                if (!std::isfinite(m)) return 1;
                mag[c][y*w+x]=m;
            }
            fft2(mag[c],w,h);
        }
        for (int y=0;y<ny;y++) for (int x=0;x<nx;x++)
            quadrant[y*nx+x]=kernel(x*dx,y*dy,z,dx,dy,dz);
        for (int i=0;i<3;i++) for (int j=i;j<3;j++) {
            std::fill(k.begin(),k.end(),C{});
            int t=component[i][j];
            for (int y=1-ny;y<ny;y++) for (int x=1-nx;x<nx;x++) {
                double v=quadrant[std::abs(y)*nx+std::abs(x)][t];
                if ((t==3 || t==4) && x<0) v=-v;
                if ((t==3 || t==5) && y<0) v=-v;
                k[(y<0?h+y:size_t(y))*w+(x<0?w+x:size_t(x))]=v;
            }
            fft2(k,w,h);
            for (size_t p=0;p<n;p++) {
                sum[i][p]+=k[p]*mag[j][p];
                if (i!=j) sum[j][p]+=k[p]*mag[i][p];
            }
        }
    }
    for (int c=0;c<3;c++) {
        fft2(sum[c],w,h,true);
        for (int y=0;y<ny;y++) for (int x=0;x<nx;x++)
            out[c][y*nx+x]=float(sum[c][y*w+x].real());
    }
    return 0;
} catch (...) {return 3;}

extern "C" int gx_point(int nx,int ny,int nz,double dx,double dy,double dz,
            const float *mx,const float *my,const float *mz,
            double x,double y,double z,double *b) {
    if (!valid(nx,ny,nz,dx,dy,dz) || !mx || !my || !mz || !b ||
        !std::isfinite(x+y+z) || (std::abs(x)<=nx*dx*.5 &&
        std::abs(y)<=ny*dy*.5 && std::abs(z)<=nz*dz*.5)) return 1;
    b[0]=b[1]=b[2]=0;
    for (int l=0;l<nz;l++) for (int j=0;j<ny;j++) for (int i=0;i<nx;i++) {
        int p=(l*ny+j)*nx+i;
        Vec m={mx[p],my[p],mz[p]};
        if (!std::isfinite(m[0]+m[1]+m[2])) return 1;
        if (m==Vec{}) continue;
        auto t=kernel(x-(i-(nx-1)*.5)*dx,y-(j-(ny-1)*.5)*dy,
                      z-(l-(nz-1)*.5)*dz,dx,dy,dz);
        for (int a=0;a<3;a++) for (int c=0;c<3;c++)
            b[a]+=t[component[a][c]]*m[c];
    }
    return 0;
}
