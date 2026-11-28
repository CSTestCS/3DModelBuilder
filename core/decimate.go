package core

import (
	"math"
)

// quadric is a symmetric 4x4 error quadric stored as 10 coefficients.
type quadric [10]float64

func planeQuadric(n Vec3, d, w float64) quadric {
	a, b, c := n[0], n[1], n[2]
	return quadric{
		w * a * a, w * a * b, w * a * c, w * a * d,
		w * b * b, w * b * c, w * b * d,
		w * c * c, w * c * d,
		w * d * d,
	}
}

func (q *quadric) add(o quadric) {
	for i := range q {
		q[i] += o[i]
	}
}

func (q *quadric) eval(p Vec3) float64 {
	x, y, z := p[0], p[1], p[2]
	return q[0]*x*x + 2*q[1]*x*y + 2*q[2]*x*z + 2*q[3]*x +
		q[4]*y*y + 2*q[5]*y*z + 2*q[6]*y +
		q[7]*z*z + 2*q[8]*z + q[9]
}

// optimal solves for the minimiser; ok=false if ill-conditioned.
func (q *quadric) optimal() (Vec3, bool) {
	a11, a12, a13 := q[0], q[1], q[2]
	a22, a23 := q[4], q[5]
	a33 := q[7]
	b1, b2, b3 := -q[3], -q[6], -q[8]
	det := a11*(a22*a33-a23*a23) - a12*(a12*a33-a23*a13) + a13*(a12*a23-a22*a13)
	scale := math.Abs(a11) + math.Abs(a22) + math.Abs(a33)
	if scale == 0 || math.Abs(det) < 1e-10*scale*scale*scale {
		return Vec3{}, false
	}
	x := (b1*(a22*a33-a23*a23) - a12*(b2*a33-a23*b3) + a13*(b2*a23-a22*b3)) / det
	y := (a11*(b2*a33-a23*b3) - b1*(a12*a33-a23*a13) + a13*(a12*b3-b2*a13)) / det
	z := (a11*(a22*b3-b2*a23) - a12*(a12*b3-b2*a13) + b1*(a12*a23-a22*a13)) / det
	return Vec3{x, y, z}, true
}

// DecStats counts rejected collapses (shared, link, flip) for diagnostics.
var DecStats [3]int

type collapse struct {
	u, v   int32
	vu, vv uint32  // vertex versions when computed
	err    float64 // priority (noise-floor adjusted)
	raw    float64 // true quadric error
	pos    Vec3
}

type cheap []collapse

func (h *cheap) push(c collapse) {
	*h = append(*h, c)
	a := *h
	i := len(a) - 1
	for i > 0 {
		p := (i - 1) / 2
		if a[p].err <= a[i].err {
			break
		}
		a[p], a[i] = a[i], a[p]
		i = p
	}
}

func (h *cheap) pop() collapse {
	a := *h
	top := a[0]
	n := len(a) - 1
	a[0] = a[n]
	a = a[:n]
	i := 0
	for {
		l := 2*i + 1
		if l >= n {
			break
		}
		m := l
		if r := l + 1; r < n && a[r].err < a[l].err {
			m = r
		}
		if a[i].err <= a[m].err {
			break
		}
		a[i], a[m] = a[m], a[i]
		i = m
	}
	*h = a
	return top
}

func (h *cheap) init() {
	a := *h
	for i := len(a)/2 - 1; i >= 0; i-- {
		j := i
		for {
			l := 2*j + 1
			if l >= len(a) {
				break
			}
			m := l
			if r := l + 1; r < len(a) && a[r].err < a[l].err {
				m = r
			}
			if a[j].err <= a[m].err {
				break
			}
			a[j], a[m] = a[m], a[j]
			j = m
		}
	}
}

// Decimate reduces the mesh with quadric edge collapses until the triangle
// count is <= target AND/OR the next collapse would exceed maxErr (an absolute
// distance). Pass maxErr <= 0 to ignore it, target <= 0 to only use maxErr.
// It preserves manifoldness and rejects collapses that flip faces.
func Decimate(m *Mesh, target int, maxErr float64) { DecimateFloor(m, target, maxErr, 0) }

// DecimateFloor is Decimate with a noise floor: geometric deviations below
// noiseFloor (an absolute distance, e.g. the source's own noise level) cost
// nothing, so noisy-but-flat regions are simplified first and the budget
// goes to real detail.
func DecimateFloor(m *Mesh, target int, maxErr, noiseFloor float64) {
	nv := len(m.Pos)
	pos := append([]Vec3(nil), m.Pos...)
	tris := append([][3]int32(nil), m.Tris...)
	deleted := make([]bool, len(tris))
	vtris := make([][]int32, nv)
	for i, t := range tris {
		for c := 0; c < 3; c++ {
			vtris[t[c]] = append(vtris[t[c]], int32(i))
		}
	}
	Q := make([]quadric, nv)
	for _, t := range tris {
		a, b, c := pos[t[0]], pos[t[1]], pos[t[2]]
		n := b.Sub(a).Cross(c.Sub(a))
		area := n.Len()
		if area < 1e-30 {
			continue
		}
		n = n.Scale(1 / area)
		q := planeQuadric(n, -n.Dot(a), area)
		for k := 0; k < 3; k++ {
			Q[t[k]].add(q)
		}
	}
	// boundary edges: add perpendicular constraint planes
	edgeCount := map[[2]int32]int{}
	for _, t := range tris {
		for k := 0; k < 3; k++ {
			a, b := t[k], t[(k+1)%3]
			if a > b {
				a, b = b, a
			}
			edgeCount[[2]int32{a, b}]++
		}
	}
	for _, t := range tris {
		n := m.faceN(pos, t)
		for k := 0; k < 3; k++ {
			a, b := t[k], t[(k+1)%3]
			key := [2]int32{mini32(a, b), maxi32(a, b)}
			if edgeCount[key] != 1 {
				continue
			}
			e := pos[b].Sub(pos[a])
			pn := e.Cross(n).Norm()
			q := planeQuadric(pn, -pn.Dot(pos[a]), e.Dot(e)*10)
			Q[a].add(q)
			Q[b].add(q)
		}
	}
	ver := make([]uint32, nv)
	removedV := make([]bool, nv)

	compute := func(u, v int32) collapse {
		q := Q[u]
		q.add(Q[v])
		p, ok := q.optimal()
		best := collapse{u: u, v: v, vu: ver[u], vv: ver[v]}
		if ok {
			// keep the optimum near the edge to avoid spikes
			mid := pos[u].Add(pos[v]).Scale(0.5)
			el := pos[u].Sub(pos[v]).Len()
			if p.Sub(mid).Len() > 2*el+1e-12 {
				ok = false
			}
		}
		if ok {
			best.pos = p
			best.err = q.eval(p)
		} else {
			best.err = math.Inf(1)
			for _, c := range []Vec3{pos[u], pos[v], pos[u].Add(pos[v]).Scale(0.5)} {
				if e := q.eval(c); e < best.err {
					best.err = e
					best.pos = c
				}
			}
		}
		if best.err < 0 {
			best.err = 0
		}
		best.raw = best.err
		if noiseFloor > 0 {
			wsum := q[0] + q[4] + q[7]
			best.err = math.Max(0, best.raw-noiseFloor*noiseFloor*wsum) + 1e-4*best.raw
		}
		return best
	}

	h := &cheap{}
	for key := range edgeCount {
		*h = append(*h, compute(key[0], key[1]))
	}
	h.init()

	alive := 0
	for _, d := range deleted {
		if !d {
			alive++
		}
	}
	// area used to convert maxErr (distance) into quadric error units: the
	// quadric error is area-weighted squared distance; normalise per vertex area.
	stamp := make([]uint32, nv)
	var curStamp uint32
	neighbors := func(v int32, buf []int32) []int32 {
		buf = buf[:0]
		curStamp++
		for _, t := range vtris[v] {
			if deleted[t] {
				continue
			}
			for c := 0; c < 3; c++ {
				w := tris[t][c]
				if w == v || stamp[w] == curStamp {
					continue
				}
				stamp[w] = curStamp
				buf = append(buf, w)
			}
		}
		return buf
	}
	var nbU, nbV, nb []int32
	flipCos, sliverMin := 0.2, 0.02
	for pass := 0; ; pass++ {
		for len(*h) > 0 {
			if target > 0 && alive <= target && maxErr <= 0 {
				break
			}
			if target > 0 && alive <= target && maxErr > 0 {
				// both criteria: stop when target reached
				break
			}
			c := h.pop()
			u, v := c.u, c.v
			if removedV[u] || removedV[v] || c.vu != ver[u] || c.vv != ver[v] {
				continue
			}
			if maxErr > 0 && target <= 0 {
				// normalised error check
				q := Q[u]
				q.add(Q[v])
				wsum := q[0] + q[4] + q[7] // total plane weight
				if wsum > 0 && c.raw/wsum > maxErr*maxErr {
					// smallest remaining error already above tolerance
					break
				}
			}
			if alive <= 4 {
				break
			}
			// shared triangles & link condition
			nbU = neighbors(u, nbU)
			nbV = neighbors(v, nbV)
			shared := 0
			var opp [4]int32
			nOpp := 0
			for _, t := range vtris[u] {
				if deleted[t] {
					continue
				}
				tt := tris[t]
				if tt[0] == v || tt[1] == v || tt[2] == v {
					shared++
					for k := 0; k < 3; k++ {
						if tt[k] != u && tt[k] != v && nOpp < 4 {
							opp[nOpp] = tt[k]
							nOpp++
						}
					}
				}
			}
			if shared == 0 || shared > 2 {
				DecStats[0]++
				continue
			}
			common := 0
			curStamp++
			for _, a := range nbU {
				stamp[a] = curStamp
			}
			for _, b := range nbV {
				if stamp[b] == curStamp {
					common++
				}
			}
			if common != nOpp {
				DecStats[1]++
				continue
			}
			// flip / degeneracy check
			bad := false
			var localN Vec3
			check := func(x, y int32) {
				localN = Vec3{}
				for _, t := range vtris[x] {
					if !deleted[t] {
						localN = localN.Add(m.faceN(pos, tris[t]))
					}
				}
				for _, t := range vtris[x] {
					if deleted[t] || bad {
						continue
					}
					tt := tris[t]
					if tt[0] == y || tt[1] == y || tt[2] == y {
						continue
					}
					before := m.faceN(pos, tt)
					var after [3]Vec3
					for k := 0; k < 3; k++ {
						if tt[k] == x {
							after[k] = c.pos
						} else {
							after[k] = pos[tt[k]]
						}
					}
					an := after[1].Sub(after[0]).Cross(after[2].Sub(after[0]))
					bl, al := before.Len(), an.Len()
					if al < 1e-14 {
						bad = true
						return
					}
					// compare with the old face if it is well shaped, otherwise
					// with the local surface normal (degenerate faces have
					// meaningless normals)
					be0 := pos[tt[1]].Sub(pos[tt[0]]).Len()
					be1 := pos[tt[2]].Sub(pos[tt[1]]).Len()
					be2 := pos[tt[0]].Sub(pos[tt[2]]).Len()
					bmx := math.Max(be0, math.Max(be1, be2))
					if bl > 0.05*bmx*bmx {
						if before.Dot(an)/(bl*al) < flipCos {
							bad = true
							return
						}
					} else if ln := localN.Len(); ln > 0 && localN.Dot(an)/(ln*al) < flipCos {
						bad = true
						return
					}
					// reject slivers
					e0 := after[1].Sub(after[0]).Len()
					e1 := after[2].Sub(after[1]).Len()
					e2 := after[0].Sub(after[2]).Len()
					mx := math.Max(e0, math.Max(e1, e2))
					if al/(mx*mx) < sliverMin {
						bad = true
						return
					}
				}
			}
			check(u, v)
			check(v, u)
			if bad {
				DecStats[2]++
				continue
			}
			// perform collapse u -> v
			pos[v] = c.pos
			Q[v].add(Q[u])
			removedV[u] = true
			for _, t := range vtris[u] {
				if deleted[t] {
					continue
				}
				tt := &tris[t]
				if tt[0] == v || tt[1] == v || tt[2] == v {
					deleted[t] = true
					alive--
					continue
				}
				for k := 0; k < 3; k++ {
					if tt[k] == u {
						tt[k] = v
					}
				}
				vtris[v] = append(vtris[v], t)
			}
			vtris[u] = nil
			// compact v's list
			lst := vtris[v][:0]
			for _, t := range vtris[v] {
				if !deleted[t] {
					lst = append(lst, t)
				}
			}
			vtris[v] = lst
			// only edges incident to v changed cost (v moved, its quadric grew)
			ver[v]++
			nb = neighbors(v, nb)
			for _, w := range nb {
				h.push(compute(v, w))
			}
		}
		if target <= 0 || alive <= target || pass >= 3 {
			break
		}
		// stuck above budget: relax the quality thresholds and retry
		flipCos, sliverMin = []float64{0.0, 0.0, 0.0}[pass], []float64{0.005, 0.001, 0}[pass]
		*h = (*h)[:0]
		seen := map[[2]int32]bool{}
		for i, t := range tris {
			if deleted[i] {
				continue
			}
			for k := 0; k < 3; k++ {
				a, b := mini32(t[k], t[(k+1)%3]), maxi32(t[k], t[(k+1)%3])
				if !seen[[2]int32{a, b}] {
					seen[[2]int32{a, b}] = true
					*h = append(*h, compute(a, b))
				}
			}
		}
		h.init()
	}
	var out [][3]int32
	for i, t := range tris {
		if !deleted[i] {
			out = append(out, t)
		}
	}
	m.Pos = pos
	m.Tris = out
	m.Compact()
}

func (m *Mesh) faceN(pos []Vec3, t [3]int32) Vec3 {
	a, b, c := pos[t[0]], pos[t[1]], pos[t[2]]
	return b.Sub(a).Cross(c.Sub(a))
}

func mini32(a, b int32) int32 {
	if a < b {
		return a
	}
	return b
}
func maxi32(a, b int32) int32 {
	if a > b {
		return a
	}
	return b
}
