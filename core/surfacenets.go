package core

// Grid is a scalar field sampled on a regular lattice (negative = inside).
type Grid struct {
	NX, NY, NZ int
	Origin     Vec3
	H          float64
	F          []float32
}

func (g *Grid) idx(i, j, k int) int { return (k*g.NY+j)*g.NX + i }

// SurfaceNets extracts a closed, outward-oriented triangle mesh of the zero
// level set (naive surface nets: one vertex per surface cell).
func SurfaceNets(g *Grid) *Mesh {
	nx, ny, nz := g.NX, g.NY, g.NZ
	cx, cy, cz := nx-1, ny-1, nz-1
	cellVert := make([]int32, cx*cy*cz)
	for i := range cellVert {
		cellVert[i] = -1
	}
	m := &Mesh{}
	// corner offsets
	var off [8][3]int
	for c := 0; c < 8; c++ {
		off[c] = [3]int{c & 1, (c >> 1) & 1, (c >> 2) & 1}
	}
	edges := [12][2]int{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}}
	var v [8]float32
	for k := 0; k < cz; k++ {
		for j := 0; j < cy; j++ {
			for i := 0; i < cx; i++ {
				mask := 0
				for c := 0; c < 8; c++ {
					v[c] = g.F[g.idx(i+off[c][0], j+off[c][1], k+off[c][2])]
					if v[c] < 0 {
						mask |= 1 << c
					}
				}
				if mask == 0 || mask == 255 {
					continue
				}
				var sum Vec3
				n := 0
				for _, e := range edges {
					a, b := e[0], e[1]
					if (v[a] < 0) == (v[b] < 0) {
						continue
					}
					t := float64(v[a] / (v[a] - v[b]))
					for d := 0; d < 3; d++ {
						sum[d] += float64(off[a][d]) + t*float64(off[b][d]-off[a][d])
					}
					n++
				}
				p := sum.Scale(1 / float64(n))
				pos := Vec3{
					g.Origin[0] + (float64(i)+p[0])*g.H,
					g.Origin[1] + (float64(j)+p[1])*g.H,
					g.Origin[2] + (float64(k)+p[2])*g.H,
				}
				cellVert[(k*cy+j)*cx+i] = int32(len(m.Pos))
				m.Pos = append(m.Pos, pos)
			}
		}
	}
	cell := func(i, j, k int) int32 {
		if i < 0 || j < 0 || k < 0 || i >= cx || j >= cy || k >= cz {
			return -1
		}
		return cellVert[(k*cy+j)*cx+i]
	}
	addQuad := func(a, b, c, d int32, flip bool) {
		if a < 0 || b < 0 || c < 0 || d < 0 {
			return
		}
		if flip {
			a, b, c, d = d, c, b, a
		}
		// split along the shorter diagonal
		if m.Pos[a].Sub(m.Pos[c]).Len() <= m.Pos[b].Sub(m.Pos[d]).Len() {
			m.Tris = append(m.Tris, [3]int32{a, b, c}, [3]int32{a, c, d})
		} else {
			m.Tris = append(m.Tris, [3]int32{a, b, d}, [3]int32{b, c, d})
		}
	}
	for k := 0; k < nz; k++ {
		for j := 0; j < ny; j++ {
			for i := 0; i < nx; i++ {
				f0 := g.F[g.idx(i, j, k)]
				in0 := f0 < 0
				// edge along x: cells share (j-1..j, k-1..k); plane (y,z)
				if i+1 < nx && in0 != (g.F[g.idx(i+1, j, k)] < 0) {
					addQuad(cell(i, j-1, k-1), cell(i, j, k-1), cell(i, j, k), cell(i, j-1, k), !in0)
				}
				// edge along y: plane (z,x)
				if j+1 < ny && in0 != (g.F[g.idx(i, j+1, k)] < 0) {
					addQuad(cell(i-1, j, k-1), cell(i-1, j, k), cell(i, j, k), cell(i, j, k-1), !in0)
				}
				// edge along z: plane (x,y)
				if k+1 < nz && in0 != (g.F[g.idx(i, j, k+1)] < 0) {
					addQuad(cell(i-1, j-1, k), cell(i, j-1, k), cell(i, j, k), cell(i-1, j, k), !in0)
				}
			}
		}
	}
	if m.SignedVolume() < 0 {
		for t := range m.Tris {
			m.Tris[t][1], m.Tris[t][2] = m.Tris[t][2], m.Tris[t][1]
		}
	}
	return m
}

// Blur applies a separable [1 4 6 4 1]/16 filter (sigma ~1 voxel) along
// each axis, removing slice-to-slice terracing from the field.
func (g *Grid) Blur(passes int) {
	n := [3]int{g.NX, g.NY, g.NZ}
	stride := [3]int{1, g.NX, g.NX * g.NY}
	tmp := make([]float32, len(g.F))
	for p := 0; p < passes; p++ {
		for a := 0; a < 3; a++ {
			s := stride[a]
			na := n[a]
			for i := range g.F {
				// coordinate along axis a
				ca := (i / s) % na
				acc := 6 * g.F[i]
				w := float32(6)
				for _, o := range [2]int{1, 2} {
					k := float32(4)
					if o == 2 {
						k = 1
					}
					if ca-o >= 0 {
						acc += k * g.F[i-o*s]
						w += k
					}
					if ca+o < na {
						acc += k * g.F[i+o*s]
						w += k
					}
				}
				tmp[i] = acc / w
			}
			copy(g.F, tmp)
		}
	}
}
