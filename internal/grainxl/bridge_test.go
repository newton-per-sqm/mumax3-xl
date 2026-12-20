package grainxl

import (
    "math"
    "testing"
)

func TestGrid(t *testing.T) {
    g := Grid{N:[3]int{32,16,1},D:[3]float64{2e-9,2e-9,2e-9}}
    array := func() []float32 { return make([]float32,512) }
    fill := array()
    m := [][]float32{array(),array(),array()}
    b := [][]float32{array(),array(),array()}
    for i := range fill {
        fill[i]=1
        m[2][i]=8e5
    }
    ids := g.Grains(fill,2,512,71)
    seen := map[uint32]bool{}
    for _,id := range ids {
        if id==0 || id>512 || seen[id] { t.Fatalf("bad ID %d",id) }
        seen[id]=true
    }
    p := g.Point(m,0,0,11e-9)
    if !(math.Abs(p[2]-0.03087300922666)<1e-10) { t.Fatal(p) }
    g.Plane(m,10e-9,b)
    p = g.Point(m,-31e-9,-15e-9,11e-9)
    for i := range b {
        if !(math.Abs(float64(b[i][0])-p[i])<1e-8) { t.Fatal(b[i][0],p[i]) }
    }
}
