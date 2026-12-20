#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Arrays are x-fastest, followed by y and z. SI throughout.
   Status: 0 success, 1 invalid argument, 2 too few sites, 3 allocation error. */
int gx_grains(int nx,int ny,int nz,double dx,double dy,double dz,
              const float *fill,int dim,int count,uint64_t seed,uint32_t *ids);
int gx_plane(int nx,int ny,int nz,double dx,double dy,double dz,
             const float *mx,const float *my,const float *mz,double gap,
             float *bx,float *by,float *bz);
int gx_point(int nx,int ny,int nz,double dx,double dy,double dz,
             const float *mx,const float *my,const float *mz,
             double x,double y,double z,double *b);
#ifdef __cplusplus
}
#endif
