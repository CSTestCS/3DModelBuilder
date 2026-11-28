package core

import "math"

// FlipFlatEdges improves triangle shapes on (near-)planar regions with
// Delaunay-style edge flips, replacing sliver fans by regular triangles.
func FlipFlatEdges(m *Mesh, maxDeg float64, passes int) int {
	cosMax := math.Cos(maxDeg * math.Pi / 180)
	flips := 0
	minAngle := func(a, b, c Vec3) float64 {
		ang := func(p, q, r Vec3) float64 {
			u, w := q.Sub(p).Norm(), r.Sub(p).Norm()
			return math.Acos(math.Max(-1, math.Min(1, u.Dot(w))))
		}
		return math.Min(ang(a, b, c), math.Min(ang(b, c, a), ang(c, a, b)))
	}
	for pass := 0; pass < passes; pass++ {
		type ref struct{ t, k int32 }
		edges := map[[2]int32][]ref{}
		for i, t := range m.Tris {
			for k := 0; k < 3; k++ {
				a, b := t[k], t[(k+1)%3]
				key := [2]int32{mini32(a, b), maxi32(a, b)}
				edges[key] = append(edges[key], ref{int32(i), int32(k)})
			}
		}
		touched := make([]bool, len(m.Tris))
		changed := 0
		for key, rs := range edges {
			if len(rs) != 2 {
				continue
			}
			t1, t2 := rs[0].t, rs[1].t
			if touched[t1] || touched[t2] {
				continue
			}
			T1, T2 := m.Tris[t1], m.Tris[t2]
			a, b := T1[rs[0].k], T1[(rs[0].k+1)%3]
			c := T1[(rs[0].k+2)%3]
			// T2 must contain b->a
			k2 := rs[1].k
			if T2[k2] != b || T2[(k2+1)%3] != a {
				continue
			}
			d := T2[(k2+2)%3]
			if c == d {
				continue
			}
			if _, exists := edges[[2]int32{mini32(c, d), maxi32(c, d)}]; exists {
				continue
			}
			pa, pb, pc, pd := m.Pos[a], m.Pos[b], m.Pos[c], m.Pos[d]
			n1 := pb.Sub(pa).Cross(pc.Sub(pa)).Norm()
			n2 := pa.Sub(pb).Cross(pd.Sub(pb)).Norm()
			if n1.Dot(n2) < cosMax {
				continue // a real crease: keep it
			}
			// new triangles (c,a,d) and (d,b,c)
			m1 := pa.Sub(pc).Cross(pd.Sub(pc))
			m2 := pb.Sub(pd).Cross(pc.Sub(pd))
			if m1.Dot(n1) <= 0 || m2.Dot(n1) <= 0 { // non-convex quad
				continue
			}
			before := math.Min(minAngle(pa, pb, pc), minAngle(pb, pa, pd))
			after := math.Min(minAngle(pc, pa, pd), minAngle(pd, pb, pc))
			if after <= before*1.05 {
				continue
			}
			m.Tris[t1] = [3]int32{c, a, d}
			m.Tris[t2] = [3]int32{d, b, c}
			touched[t1], touched[t2] = true, true
			_ = key
			changed++
		}
		flips += changed
		if changed == 0 {
			break
		}
	}
	return flips
}
