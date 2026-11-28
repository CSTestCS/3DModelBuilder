package main

import (
	"bufio"
	"math"
	"math/rand"
	"os"
	"strconv"
	"strings"

	"github.com/cstestcs/3dmodelbuilder/core"
)

// loadOBJ reads vertices and (triangulated) faces.
func loadOBJ(path string) (*core.Mesh, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m := &core.Mesh{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		fs := strings.Fields(sc.Text())
		if len(fs) == 0 {
			continue
		}
		switch fs[0] {
		case "v":
			x, _ := strconv.ParseFloat(fs[1], 64)
			y, _ := strconv.ParseFloat(fs[2], 64)
			z, _ := strconv.ParseFloat(fs[3], 64)
			m.Pos = append(m.Pos, core.Vec3{x, y, z})
		case "f":
			var idx []int32
			for _, t := range fs[1:] {
				n, _ := strconv.Atoi(strings.Split(t, "/")[0])
				idx = append(idx, int32(n-1))
			}
			for i := 1; i+1 < len(idx); i++ {
				m.Tris = append(m.Tris, [3]int32{idx[0], idx[i], idx[i+1]})
			}
		}
	}
	return m, sc.Err()
}

// normalise centres on the bbox centre and scales the longest side to 1.
func normalise(m *core.Mesh) []core.Vec3 {
	lo, hi := m.Bounds()
	c := lo.Add(hi).Scale(0.5)
	ext := math.Max(hi[0]-lo[0], math.Max(hi[1]-lo[1], hi[2]-lo[2]))
	out := make([]core.Vec3, len(m.Pos))
	for i, p := range m.Pos {
		out[i] = p.Sub(c).Scale(1 / ext)
	}
	return out
}

type triGrid struct {
	pos   []core.Vec3
	tris  [][3]int32
	cells map[[3]int][]int32
	cs    float64
}

func newTriGrid(pos []core.Vec3, tris [][3]int32, cs float64) *triGrid {
	g := &triGrid{pos: pos, tris: tris, cells: map[[3]int][]int32{}, cs: cs}
	for ti, t := range tris {
		lo := core.Vec3{1e9, 1e9, 1e9}
		hi := core.Vec3{-1e9, -1e9, -1e9}
		for c := 0; c < 3; c++ {
			for k := 0; k < 3; k++ {
				lo[k] = math.Min(lo[k], pos[t[c]][k])
				hi[k] = math.Max(hi[k], pos[t[c]][k])
			}
		}
		for x := int(math.Floor(lo[0] / cs)); x <= int(math.Floor(hi[0]/cs)); x++ {
			for y := int(math.Floor(lo[1] / cs)); y <= int(math.Floor(hi[1]/cs)); y++ {
				for z := int(math.Floor(lo[2] / cs)); z <= int(math.Floor(hi[2]/cs)); z++ {
					k := [3]int{x, y, z}
					g.cells[k] = append(g.cells[k], int32(ti))
				}
			}
		}
	}
	return g
}

func (g *triGrid) dist(p core.Vec3) float64 {
	cx, cy, cz := int(math.Floor(p[0]/g.cs)), int(math.Floor(p[1]/g.cs)), int(math.Floor(p[2]/g.cs))
	best := math.Inf(1)
	for r := 0; r < 40; r++ {
		for x := cx - r; x <= cx+r; x++ {
			for y := cy - r; y <= cy+r; y++ {
				for z := cz - r; z <= cz+r; z++ {
					if maxAbs(x-cx, y-cy, z-cz) != r {
						continue
					}
					for _, ti := range g.cells[[3]int{x, y, z}] {
						t := g.tris[ti]
						d := pointTri(p, g.pos[t[0]], g.pos[t[1]], g.pos[t[2]])
						if d < best {
							best = d
						}
					}
				}
			}
		}
		if best <= float64(r)*g.cs {
			break
		}
	}
	return best
}

func maxAbs(a, b, c int) int {
	m := 0
	for _, v := range []int{a, b, c} {
		if v < 0 {
			v = -v
		}
		if v > m {
			m = v
		}
	}
	return m
}

// pointTri returns the distance from p to triangle abc (Ericson).
func pointTri(p, a, b, c core.Vec3) float64 {
	ab, ac, ap := b.Sub(a), c.Sub(a), p.Sub(a)
	d1, d2 := ab.Dot(ap), ac.Dot(ap)
	if d1 <= 0 && d2 <= 0 {
		return ap.Len()
	}
	bp := p.Sub(b)
	d3, d4 := ab.Dot(bp), ac.Dot(bp)
	if d3 >= 0 && d4 <= d3 {
		return bp.Len()
	}
	vc := d1*d4 - d3*d2
	if vc <= 0 && d1 >= 0 && d3 <= 0 {
		v := d1 / (d1 - d3)
		return p.Sub(a.Add(ab.Scale(v))).Len()
	}
	cp := p.Sub(c)
	d5, d6 := ab.Dot(cp), ac.Dot(cp)
	if d6 >= 0 && d5 <= d6 {
		return cp.Len()
	}
	vb := d5*d2 - d1*d6
	if vb <= 0 && d2 >= 0 && d6 <= 0 {
		w := d2 / (d2 - d6)
		return p.Sub(a.Add(ac.Scale(w))).Len()
	}
	va := d3*d6 - d5*d4
	if va <= 0 && (d4-d3) >= 0 && (d5-d6) >= 0 {
		w := (d4 - d3) / ((d4 - d3) + (d5 - d6))
		return p.Sub(b.Add(c.Sub(b).Scale(w))).Len()
	}
	denom := 1 / (va + vb + vc)
	v := vb * denom
	w := vc * denom
	return p.Sub(a.Add(ab.Scale(v)).Add(ac.Scale(w))).Len()
}

func samplePoints(pos []core.Vec3, tris [][3]int32, n int, rng *rand.Rand) []core.Vec3 {
	cum := make([]float64, len(tris))
	total := 0.0
	for i, t := range tris {
		total += pos[t[1]].Sub(pos[t[0]]).Cross(pos[t[2]].Sub(pos[t[0]])).Len()
		cum[i] = total
	}
	out := make([]core.Vec3, n)
	for i := range out {
		x := rng.Float64() * total
		lo, hi := 0, len(cum)-1
		for lo < hi {
			mid := (lo + hi) / 2
			if cum[mid] < x {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
		t := tris[lo]
		u, v := rng.Float64(), rng.Float64()
		if u+v > 1 {
			u, v = 1-u, 1-v
		}
		a := pos[t[0]]
		out[i] = a.Add(pos[t[1]].Sub(a).Scale(u)).Add(pos[t[2]].Sub(a).Scale(v))
	}
	return out
}

// surfaceError returns mean and max symmetric distance (in % of the longest side).
func surfaceError(m, truth *core.Mesh) (float64, float64) {
	pm := normalise(m)
	pt := normalise(truth)
	gm := newTriGrid(pm, m.Tris, 0.02)
	gt := newTriGrid(pt, truth.Tris, 0.02)
	rng := rand.New(rand.NewSource(1))
	var sum, mx float64
	n := 0
	for _, p := range samplePoints(pm, m.Tris, 15000, rng) {
		d := gt.dist(p)
		sum += d
		mx = math.Max(mx, d)
		n++
	}
	for _, p := range samplePoints(pt, truth.Tris, 15000, rng) {
		d := gm.dist(p)
		sum += d
		mx = math.Max(mx, d)
		n++
	}
	return 100 * sum / float64(n), 100 * mx
}
