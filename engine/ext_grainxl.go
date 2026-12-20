// GrainXL for MuMax3. Static Voronoi labels independent of the region byte.
package engine

import (
    "math"

    "github.com/mumax/3/cuda"
    "github.com/mumax/3/data"
    "github.com/mumax/3/internal/grainxl"
)

func init() {
    DeclFunc("ext_MakeGrainsXL", func(n, seed int) { gxMake(n, seed, 2) }, "Columnar Voronoi grains (count, seed)")
    DeclFunc("ext_Make3DGrainsXL", func(n, seed int) { gxMake(n, seed, 3) }, "3D Voronoi grains (count, seed)")
    DeclFunc("ext_GrainID", func() Quantity { return gxMap(0) }, "IDs, 1..N, vacuum 0")
    DeclFunc("ext_GrainKu", func() Quantity { return gxMap(1) }, "Grain Ku1 in J/m3")
    DeclFunc("ext_GrainAxis", func() Quantity { return gxMap(2) }, "First grain axis")
    DeclFunc("ext_GrainKc", func() Quantity { return gxMap(3) }, "Grain Kc1 in J/m3")
    DeclFunc("ext_GrainAxis2", func() Quantity { return gxMap(4) }, "Second cubic grain axis")
    DeclFunc("ext_SetGrainU", gxU, "Uniaxial grain (ID, Ku1, axis)")
    DeclFunc("ext_SetGrainC", gxC, "Cubic grain (ID, Kc1, axis1, axis2)")
    DeclFunc("ext_GrainExchange", gxExchange, "Scale exchange across grain boundaries, once after setting material parameters")
    DeclFunc("ext_StrayPoint", gxPoint, "External B in T at (x,y,z) in m from mesh center")
    DeclFunc("ext_StrayPlane", gxPlane, "External B in T, signed distance from upper (+) or lower (-) mesh face in m")
}

func gxGrid() grainxl.Grid {
    arg("GrainXL requires open boundaries", Mesh().PBC() == [3]int{})
    return grainxl.Grid{N:Mesh().Size(), D:Mesh().CellSize()}
}

func gxHost(q Quantity) *data.Slice {
    buf := ValueOf(q)
    defer cuda.Recycle(buf)
    return buf.HostCopy()
}

type gxMaterial struct {
    ku, kc float32
    u, v [3]float32
}

type gxState struct {
    grid grainxl.Grid
    shiftX, shiftY float64
    id []uint32
    params []gxMaterial
    cache [5]*data.Slice
    dirty, hasU, hasC, scaled, partial bool
    links []gxLink
}

var gx *gxState

func gxMake(n, seed, dim int) {
    arg("GrainXL: define grains only once per simulation", gx == nil)
    g := gxGrid()
    fill := gxHost(&geometry)
    defer fill.Free()
    f := fill.Host()[0]
    ids := g.Grains(f, dim, n, seed)
    gx = &gxState{grid:g, shiftX:TotalShift, shiftY:TotalYShift, id:ids,
        params:make([]gxMaterial, n+1), dirty:true}
    for _, v := range f {
        if v != 0 && v != 1 { gx.partial = true; break }
    }
    // Fields have degrees 1, 3, 1 in m. Register the corresponding energies.
    for i, factor := range []float64{-0.5,-0.25,-0.5} {
        AddFieldTerm(gxField(i))
        AddEdensTerm(gxEnergy{i, factor})
    }
}

func gxCheck() {
    arg("GrainXL: call ext_MakeGrainsXL or ext_Make3DGrainsXL first", gx != nil)
    arg("GrainXL: static mesh required", gxGrid() == gx.grid &&
        TotalShift == gx.shiftX && TotalYShift == gx.shiftY)
}

func gxUnit(v data.Vector) data.Vector {
    n := v.Len()
    arg("GrainXL: axis must be finite and nonzero", n>0 && !math.IsInf(n,0))
    return v.Div(n)
}

func gxVec(v data.Vector) [3]float32 {
    return [3]float32{float32(v[0]),float32(v[1]),float32(v[2])}
}

func gxParam(id int, k float64) *gxMaterial {
    gxCheck()
    arg("GrainXL: invalid ID or anisotropy", id>0 && id<len(gx.params) && math.Abs(k)<=math.MaxFloat32)
    gx.dirty = true
    return &gx.params[id]
}

// One anisotropy type per grain. A setter replaces the previous definition.
func gxU(id int, k float64, axis data.Vector) {
    p := gxParam(id,k)
    *p = gxMaterial{ku:float32(k),u:gxVec(gxUnit(axis))}
}

func gxC(id int, k float64, axis1, axis2 data.Vector) {
    p := gxParam(id,k)
    u := gxUnit(axis1)
    v := gxUnit(axis2)
    v = v.Sub(u.Mul(u.Dot(v)))
    arg("GrainXL: cubic axes must be independent", v.Len()>1e-10)
    *p = gxMaterial{kc:float32(k),u:gxVec(u),v:gxVec(gxUnit(v))}
}

type gxMap int
func (q gxMap) Name() string { return [...]string{"grainID","grainKu","grainAxis","grainKc","grainAxis2"}[q] }
func (q gxMap) NComp() int { if q==2 || q==4 { return 3 }; return 1 }
func (q gxMap) Unit() string { if q==1 || q==3 { return "J/m3" }; return "1" }

func (q gxMap) host() *data.Slice {
    h := data.NewSlice(q.NComp(), gx.grid.N)
    a := h.Host()
    for i, id := range gx.id {
        p := &gx.params[id]
        switch q {
        case 0: a[0][i] = float32(id)
        case 1: a[0][i] = p.ku
        case 3: a[0][i] = p.kc
        case 2,4:
            v := p.u
            if q==4 { v=p.v }
            // Avoid zero axes in mixed/vacuum cells even for K=0.
            if (v == [3]float32{}) && id != 0 {
                if q==2 { v[0]=1 } else { v[1]=1 }
            }
            for c := range v { a[c][i]=v[c] }
        }
    }
    return h
}

func (q gxMap) EvalTo(dst *data.Slice) {
    gxCheck()
    h := q.host()
    defer h.Free()
    data.Copy(dst,h)
}

func gxSync() {
    gxCheck()
    if !gx.dirty { return }
    gx.hasU,gx.hasC=false,false
    for _, p := range gx.params {
        gx.hasU = gx.hasU || p.ku!=0
        gx.hasC = gx.hasC || p.kc!=0
    }
    for i, needed := range []bool{false,gx.hasU,gx.hasU || gx.hasC,gx.hasC,gx.hasC} {
        if !needed { continue }
        q := gxMap(i)
        if gx.cache[i]==nil { gx.cache[i]=cuda.NewSlice(q.NComp(),gx.grid.N) }
        q.EvalTo(gx.cache[i])
    }
    gx.dirty=false
}

type gxField int
func (q gxField) NComp() int { return 3 }
func (q gxField) active() bool {
    gxSync()
    return [...]bool{gx.hasU,gx.hasC,len(gx.links)>0}[q]
}
func (q gxField) EvalTo(dst *data.Slice) {
    cuda.Zero(dst)
    if !q.active() { return }
    if q==2 { gxAddLinks(dst); return }
    ms := Msat.MSlice()
    defer ms.Recycle()
    zero := cuda.MakeMSlice(data.NilSlice(1,gx.grid.N),[]float64{0})
    axis := cuda.ToMSlice(gx.cache[2])
    if q==0 {
        cuda.AddUniaxialAnisotropy2(dst,M.Buffer(),ms,cuda.ToMSlice(gx.cache[1]),zero,axis)
    } else {
        cuda.AddCubicAnisotropy2(dst,M.Buffer(),ms,cuda.ToMSlice(gx.cache[3]),zero,zero,axis,cuda.ToMSlice(gx.cache[4]))
    }
}

type gxEnergy struct { index int; factor float64 }
func (q gxEnergy) NComp() int { return 1 }
func (q gxEnergy) EvalTo(dst *data.Slice) {
    cuda.Zero(dst)
    field := gxField(q.index)
    if field.active() { makeEdensAdder(field,q.factor)(dst) }
}

type gxLink struct {
    axis, step int
    weight *data.Slice
}

// Freeze existing bond constants at setup. Ignore vacuum and sample edges.
// Each directed bond contributes 2*(s-1)*Aij/(Ms_i*h^2) * (m_j-m_i).
func gxExchange(scale float64) {
    gxCheck()
    arg("GrainXL: exchange requires binary geometry, no DMI, nonnegative scale and one call",
        !gx.scaled && !gx.partial && Dind.isZero() && Dbulk.isZero() &&
        scale>=0 && !math.IsInf(scale,0))
    gx.scaled=true
    if scale==1 { return }
    ms := Msat.cpuLUT()[0]
    lex2.update()
    reg := regions.HostList()
    n := gx.grid.N
    for axis,stride := range []int{1,n[0],n[0]*n[1]} {
        if n[axis]==1 { continue }
        h := gx.grid.D[axis]
        for _, step := range []int{-1,1} {
            buf := data.NewSlice(1,n)
            w := buf.Host()[0]
            anyLink := false
            for i,id := range gx.id {
                if id==0 { continue }
                k := (i/stride)%n[axis]+step
                if k<0 || k>=n[axis] { continue }
                j := i+stride*step
                if gx.id[j]==0 || id==gx.id[j] { continue }
                ri,rj := int(reg[i]),int(reg[j])
                arg("GrainXL: exchange requires positive Msat", ms[ri]>0 && ms[rj]>0)
                a := lex2.lut[symmidx(ri,rj)]
                w[i] = float32(2*(scale-1)*float64(a)/(float64(ms[ri])*h*h))
                anyLink = anyLink || w[i]!=0
            }
            if anyLink {
                weight := cuda.NewSlice(1,n)
                data.Copy(weight,buf)
                gx.links=append(gx.links,gxLink{axis,step,weight})
            }
            buf.Free()
        }
    }
}

func gxAddLinks(dst *data.Slice) {
    tmp := cuda.Buffer(1,gx.grid.N)
    defer cuda.Recycle(tmp)
    for _, link := range gx.links {
        for c:=0; c<3; c++ {
            m,b := M.Buffer().Comp(c),dst.Comp(c)
            switch link.axis {
            case 0: cuda.ShiftX(tmp,m,-link.step,0,0)
            case 1: cuda.ShiftY(tmp,m,-link.step,0,0)
            case 2: cuda.ShiftZ(tmp,m,-link.step,0,0)
            }
            cuda.Madd2(tmp,tmp,m,1,-1)
            cuda.Mul(tmp,tmp,link.weight)
            cuda.Add(b,b,tmp)
        }
    }
}

// Read-only external field. No term is added to B_eff.
func gxPoint(x,y,z float64) data.Vector {
    g := gxGrid()
    m := gxHost(M_full)
    defer m.Free()
    return data.Vector(g.Point(m.Host(),x,y,z))
}

type gxObserver struct { gap float64 }
func gxPlane(gap float64) Quantity {
    arg("GrainXL: gap must be finite and nonzero", gap!=0 && !math.IsInf(gap,0) && !math.IsNaN(gap))
    return gxObserver{gap}
}
func (q gxObserver) NComp() int { return 3 }
func (q gxObserver) Name() string { return "B_stray" }
func (q gxObserver) Unit() string { return "T" }
func (q gxObserver) Mesh() *data.Mesh {
    g := gxGrid()
    return data.NewMesh(g.N[0],g.N[1],1,g.D[0],g.D[1],g.D[2])
}
func (q gxObserver) EvalTo(dst *data.Slice) {
    m := gxHost(M_full)
    defer m.Free()
    b := data.NewSlice(3,q.Mesh().Size())
    defer b.Free()
    gxGrid().Plane(m.Host(),q.gap,b.Host())
    data.Copy(dst,b)
}
