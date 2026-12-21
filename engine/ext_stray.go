package engine

import (
	"math"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
)

func init() {
	DeclFunc("ext_StrayPoint", func(x, y, z float64) data.Vector {
		return gxPoint(x, y, z, -1)
	}, "External B in T at (x,y,z) in m from mesh center")
	DeclFunc("ext_StrayGradPoint", func(x, y, z float64, axis int) data.Vector {
		gxAxis(axis)
		return gxPoint(x, y, z, axis)
	}, "External dB/daxis in T/m at (x,y,z) in m from mesh center, axis 0,1,2")
	DeclFunc("ext_StrayPlane", func(gap float64) Quantity {
		return gxPlane(gap, -1)
	}, "External B in T, signed distance from upper (+) or lower (-) mesh face in m")
	DeclFunc("ext_StrayGradPlane", func(gap float64, axis int) Quantity {
		gxAxis(axis)
		return gxPlane(gap, axis)
	}, "External dB/daxis in T/m, signed gap in m, axis 0,1,2 for x,y,z")
	DeclFunc("ext_SaveStrayPlaneWithGrad", gxSaveStray, "Save B and all three derivatives at signed gap in m with a common filename prefix")
}

func gxAxis(axis int) {
	arg("GrainXL: derivative axis must be 0, 1 or 2", axis >= 0 && axis < 3)
}

func gxPoint(x, y, z float64, axis int) data.Vector {
	g := gxGrid()
	p := data.Vector{x, y, z}
	outside := false
	for i, v := range p {
		arg("GrainXL: expected finite point coordinates", !math.IsInf(v, 0) && !math.IsNaN(v))
		outside = outside || math.Abs(v) > float64(g.N[i])*g.D[i]/2
	}
	arg("GrainXL: point must be outside the mesh", outside)
	m := ValueOf(M_full)
	defer cuda.Recycle(m)
	return cuda.StrayPoint(m, g.D, p, axis)
}

type gxObserver struct {
	gap  float64
	axis int // -1 for B
}

func gxPlane(gap float64, axis int) gxObserver {
	arg("GrainXL: gap must be finite and nonzero", gap != 0 && !math.IsInf(gap, 0) && !math.IsNaN(gap))
	return gxObserver{gap, axis}
}

func (q gxObserver) NComp() int         { return 3 }
func (q gxObserver) average() []float64 { return qAverageUniverse(q) }
func (q gxObserver) Name() string {
	return [...]string{"B_stray", "dBdx", "dBdy", "dBdz"}[q.axis+1]
}
func (q gxObserver) Unit() string {
	if q.axis < 0 {
		return "T"
	}
	return "T/m"
}
func (q gxObserver) Mesh() *data.Mesh {
	g := gxGrid()
	return data.NewMesh(g.N[0], g.N[1], 1, g.D[0], g.D[1], g.D[2])
}
func (q gxObserver) EvalTo(dst *data.Slice) {
	var planes [4]*data.Slice
	planes[q.axis+1] = dst
	gxStray(q.gap, planes)
}

var strayConv *cuda.StrayConvolution

func gxStray(gap float64, planes [4]*data.Slice) {
	gxGrid()
	if strayConv == nil {
		strayConv = cuda.NewStrayConvolution(Mesh())
	}
	m := ValueOf(M_full)
	defer cuda.Recycle(m)
	strayConv.Exec(m, gap, planes)
}

func gxSaveStray(gap float64, prefix string) {
	q := gxPlane(gap, -1)
	size := q.Mesh().Size()
	var planes [4]*data.Slice
	for i := range planes {
		planes[i] = cuda.Buffer(3, size)
		defer cuda.Recycle(planes[i])
	}
	gxStray(gap, planes)
	for i, suffix := range []string{"_B", "_dBdx", "_dBdy", "_dBdz"} {
		q.axis = i - 1
		saveBuffer(q, prefix+suffix+"."+StringFromOutputFormat[outputFormat], planes[i])
	}
}
