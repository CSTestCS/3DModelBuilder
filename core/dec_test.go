package core

import "testing"

func TestDecimateReachesTarget(t *testing.T) {
	m := MarchingTets(testField(160))
	Smooth(m, 1)
	src := len(m.Tris)
	DecStats = [3]int{}
	Decimate(m, 300, 0)
	t.Logf("source %d -> %d  rejects shared/link/flip = %v", src, len(m.Tris), DecStats)
	if len(m.Tris) > 300 {
		t.Fatalf("stalled at %d", len(m.Tris))
	}
}

// a box with a deep rectangular recess and thin slats: hard for decimation
func testField(N int) *Grid {
	h := 1.0 / float64(N)
	n := N + 6
	g := &Grid{NX: n, NY: n, NZ: n, Origin: Vec3{-float64(n-1) * h / 2, -float64(n-1) * h / 2, -float64(n-1) * h / 2}, H: h, F: make([]float32, n*n*n)}
	box := func(p, c, r Vec3) float64 {
		d := -1e9
		for k := 0; k < 3; k++ {
			d = maxf(d, abs64(p[k]-c[k])-r[k])
		}
		return d
	}
	for k := 0; k < n; k++ {
		for j := 0; j < n; j++ {
			for i := 0; i < n; i++ {
				p := Vec3{g.Origin[0] + float64(i)*h, g.Origin[1] + float64(j)*h, g.Origin[2] + float64(k)*h}
				f := box(p, Vec3{}, Vec3{0.45, 0.35, 0.25})
				f = maxf(f, -box(p, Vec3{-0.1, 0, 0.25}, Vec3{0.25, 0.25, 0.12}))
				for s := 0; s < 5; s++ {
					f = maxf(f, -box(p, Vec3{0.3, -0.2 + float64(s)*0.09, 0.25}, Vec3{0.1, 0.015, 0.06}))
				}
				g.F[(k*n+j)*n+i] = float32(f)
			}
		}
	}
	return g
}

func abs64(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
func maxf(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}
