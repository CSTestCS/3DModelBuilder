package core

// MarchingTets extracts the zero level set with marching tetrahedra on the
// Freudenthal (6-tetrahedra) decomposition of each cell. Because the
// decomposition is identical in every cell, the output is a closed,
// 2-manifold, consistently oriented triangle mesh with no ambiguous cases.
func MarchingTets(g *Grid) *Mesh {
	nx, ny, nz := g.NX, g.NY, g.NZ
	m := &Mesh{}
	vid := map[uint64]int32{}
	gidx := func(i, j, k int) int { return (k*ny+j)*nx + i }
	pos := func(i, j, k int) Vec3 {
		return Vec3{g.Origin[0] + float64(i)*g.H, g.Origin[1] + float64(j)*g.H, g.Origin[2] + float64(k)*g.H}
	}
	// corner offsets by bit index (bit0 = x, bit1 = y, bit2 = z)
	off := [8][3]int{}
	for c := 0; c < 8; c++ {
		off[c] = [3]int{c & 1, (c >> 1) & 1, (c >> 2) & 1}
	}
	// the 6 tetrahedra: 0 -> a -> a|b -> 7 for each axis order
	var tets [6][4]int
	perm := [6][3]int{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}
	for t, p := range perm {
		a := 1 << p[0]
		b := a | 1<<p[1]
		tets[t] = [4]int{0, a, b, 7}
	}
	var val [8]float32
	var cpos [8][3]int
	edgeVert := func(ca, cb int) int32 {
		a, b := cpos[ca], cpos[cb]
		// lower endpoint + direction bits (all tet edges are 0/1 steps)
		lo, hi := a, b
		if a[0] > b[0] || a[1] > b[1] || a[2] > b[2] {
			lo, hi = b, a
		}
		dir := (hi[0] - lo[0]) | (hi[1]-lo[1])<<1 | (hi[2]-lo[2])<<2
		key := uint64(gidx(lo[0], lo[1], lo[2]))<<3 | uint64(dir)
		if id, ok := vid[key]; ok {
			return id
		}
		fa, fb := val[ca], val[cb]
		t := float64(fa / (fa - fb))
		pa, pb := pos(a[0], a[1], a[2]), pos(b[0], b[1], b[2])
		id := int32(len(m.Pos))
		m.Pos = append(m.Pos, pa.Add(pb.Sub(pa).Scale(t)))
		vid[key] = id
		return id
	}
	emit := func(a, b, c int32, inside, outside Vec3) {
		n := m.Pos[b].Sub(m.Pos[a]).Cross(m.Pos[c].Sub(m.Pos[a]))
		if n.Dot(outside.Sub(inside)) < 0 {
			b, c = c, b
		}
		if a != b && b != c && a != c {
			m.Tris = append(m.Tris, [3]int32{a, b, c})
		}
	}
	for k := 0; k < nz-1; k++ {
		for j := 0; j < ny-1; j++ {
			for i := 0; i < nx-1; i++ {
				any, all := false, true
				for c := 0; c < 8; c++ {
					cpos[c] = [3]int{i + off[c][0], j + off[c][1], k + off[c][2]}
					val[c] = g.F[gidx(cpos[c][0], cpos[c][1], cpos[c][2])]
					if val[c] < 0 {
						any = true
					} else {
						all = false
					}
				}
				if !any || all {
					continue
				}
				for _, tt := range tets {
					var in, out []int
					for _, c := range tt {
						if val[c] < 0 {
							in = append(in, c)
						} else {
							out = append(out, c)
						}
					}
					if len(in) == 0 || len(in) == 4 {
						continue
					}
					var ci, co Vec3
					for _, c := range in {
						ci = ci.Add(pos(cpos[c][0], cpos[c][1], cpos[c][2]))
					}
					for _, c := range out {
						co = co.Add(pos(cpos[c][0], cpos[c][1], cpos[c][2]))
					}
					ci = ci.Scale(1 / float64(len(in)))
					co = co.Scale(1 / float64(len(out)))
					switch len(in) {
					case 1:
						emit(edgeVert(in[0], out[0]), edgeVert(in[0], out[1]), edgeVert(in[0], out[2]), ci, co)
					case 3:
						emit(edgeVert(out[0], in[0]), edgeVert(out[0], in[1]), edgeVert(out[0], in[2]), ci, co)
					case 2:
						a := edgeVert(in[0], out[0])
						b := edgeVert(in[0], out[1])
						c := edgeVert(in[1], out[1])
						d := edgeVert(in[1], out[0])
						emit(a, b, c, ci, co)
						emit(a, c, d, ci, co)
					}
				}
			}
		}
	}
	return m
}
