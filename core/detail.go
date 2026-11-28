package core

import (
	"math"
	"sort"
)

// gaussBlur blurs a float image with an approximate Gaussian (3 box passes).
func gaussBlur(src []float64, w, h int, sigma float64) []float64 {
	if sigma < 0.3 {
		return append([]float64(nil), src...)
	}
	r := int(math.Round(math.Sqrt(12*sigma*sigma/3+1)-1) / 2)
	if r < 1 {
		r = 1
	}
	a := append([]float64(nil), src...)
	b := make([]float64, len(src))
	for pass := 0; pass < 3; pass++ {
		boxH(a, b, w, h, r)
		boxV(b, a, w, h, r)
	}
	return a
}

func boxH(src, dst []float64, w, h, r int) {
	for y := 0; y < h; y++ {
		row := src[y*w : (y+1)*w]
		var sum float64
		cnt := 0
		for x := 0; x <= r && x < w; x++ {
			sum += row[x]
			cnt++
		}
		for x := 0; x < w; x++ {
			dst[y*w+x] = sum / float64(cnt)
			if x+r+1 < w {
				sum += row[x+r+1]
				cnt++
			}
			if x-r >= 0 {
				sum -= row[x-r]
				cnt--
			}
		}
	}
}

func boxV(src, dst []float64, w, h, r int) {
	for x := 0; x < w; x++ {
		var sum float64
		cnt := 0
		for y := 0; y <= r && y < h; y++ {
			sum += src[y*w+x]
			cnt++
		}
		for y := 0; y < h; y++ {
			dst[y*w+x] = sum / float64(cnt)
			if y+r+1 < h {
				sum += src[(y+r+1)*w+x]
				cnt++
			}
			if y-r >= 0 {
				sum -= src[(y-r)*w+x]
				cnt--
			}
		}
	}
}

// detailMap estimates, per crop pixel, how deeply the surface is recessed
// (0..~1.5) from local shading: crevices, seams, sockets and recesses render
// darker than their surroundings ("dark is deep"). Large flat colour areas
// only affect their borders, keeping albedo changes from carving whole regions.
func (v *preparedView) detailMap() []float64 {
	if v.detail != nil {
		return v.detail
	}
	s := v.sil
	w, h := s.W, s.H
	L := make([]float64, w*h)
	for i := 0; i < w*h; i++ {
		r, g, b := float64(s.Crop.Pix[i*3]), float64(s.Crop.Pix[i*3+1]), float64(s.Crop.Pix[i*3+2])
		L[i] = (0.2126*r + 0.7152*g + 0.0722*b) / 255
	}
	size := float64(maxi(s.BX1-s.BX0, s.BY1-s.BY0))
	fine := gaussBlur(L, w, h, math.Max(1.2, size*0.008))
	coarse := gaussBlur(L, w, h, math.Max(3, size*0.03))
	D := make([]float64, w*h)
	for i := range D {
		if !s.Mask[i] {
			continue
		}
		// fine seams/creases + broader recesses (relative darkness)
		d1 := math.Max(0, fine[i]-L[i]) / math.Max(fine[i], 0.08)
		d2 := math.Max(0, coarse[i]-L[i]) / math.Max(coarse[i], 0.08)
		// fade out near the silhouette edge (the hull owns the outline)
		edge := clampf((-v.sdf[i]-1.5)/(size*0.02+1), 0, 1)
		D[i] = (0.65*d1 + 0.35*d2) * edge
	}
	D = gaussBlur(D, w, h, 0.8)
	var vals []float64
	for i, m := range s.Mask {
		if m && D[i] > 0 {
			vals = append(vals, D[i])
		}
	}
	if len(vals) > 0 {
		sort.Float64s(vals)
		p := vals[len(vals)*97/100]
		if p > 1e-6 {
			for i := range D {
				D[i] = math.Min(1.5, D[i]/p)
			}
		}
	}
	v.detail = D
	return D
}

// carveDetail carves the detail map of one view into the surface facing it.
func (fb *fieldBuilder) carveDetail(g *Grid, v *preparedView, n [3]int, coord func(int, int) float64, idx func(i, j, k int) int) {
	D := v.detailMap()
	ax := v.ax
	d := ax.dAxis
	sd := ax.dir[d] // +1: camera on the + side
	amp := fb.opt.Detail * 0.03
	nu, nv := n[ax.uAxis], n[ax.vAxis]
	h := g.H
	guard := newRayGuard(g, fb.groups, d)
	tsurf := make([]float64, nu*nv)
	for i := range tsurf {
		tsurf[i] = math.NaN()
	}
	at := func(ku, kv, kd int) int {
		var ijk [3]int
		ijk[ax.uAxis], ijk[ax.vAxis], ijk[d] = ku, kv, kd
		return idx(ijk[0], ijk[1], ijk[2])
	}
	// first surface crossing seen from the camera
	for ku := 0; ku < nu; ku++ {
		for kv := 0; kv < nv; kv++ {
			prev := float32(1)
			for step := 0; step < n[d]; step++ {
				kd := step
				if sd > 0 {
					kd = n[d] - 1 - step
				}
				f := g.F[at(ku, kv, kd)]
				if f < 0 && step > 0 {
					t := float64(prev / (prev - f))
					// position along +camera direction
					kprev := kd + 1
					if sd < 0 {
						kprev = kd - 1
					}
					c := coord(d, kprev) + t*(coord(d, kd)-coord(d, kprev))
					tsurf[ku*nv+kv] = sd * c
					break
				}
				prev = f
			}
		}
	}
	for ku := 1; ku < nu-1; ku++ {
		for kv := 1; kv < nv-1; kv++ {
			t := tsurf[ku*nv+kv]
			if math.IsNaN(t) {
				continue
			}
			tl, tr := tsurf[(ku-1)*nv+kv], tsurf[(ku+1)*nv+kv]
			tu, tdn := tsurf[ku*nv+kv-1], tsurf[ku*nv+kv+1]
			if math.IsNaN(tl) || math.IsNaN(tr) || math.IsNaN(tu) || math.IsNaN(tdn) {
				continue
			}
			gx := (tr - tl) / (2 * h)
			gy := (tdn - tu) / (2 * h)
			facing := 1 / (1 + gx*gx + gy*gy) // cos^2 of the angle to the view
			if facing < 0.25 {
				continue
			}
			px, py := v.toPixel(coord(ax.uAxis, ku), coord(ax.vAxis, kv), fb.E)
			ix, iy := int(px), int(py)
			if ix < 0 || iy < 0 || ix >= v.sil.W || iy >= v.sil.H {
				continue
			}
			dv := sampleField(D, v.sil.W, v.sil.H, px, py)
			c := amp * dv * (facing - 0.25) / 0.75
			if c <= h*0.05 {
				continue
			}
			// carve: remove material within depth c below the visible surface
			for kd := 0; kd < n[d]; kd++ {
				tt := sd * coord(d, kd)
				if tt < t-c-2*h || tt > t+2*h {
					continue
				}
				val := float32(tt - t + c)
				p := &g.F[at(ku, kv, kd)]
				if val > *p {
					if *p < 0 && val >= 0 {
						var ijk [3]int
						ijk[ax.uAxis], ijk[ax.vAxis], ijk[d] = ku, kv, kd
						if !guard.remove(ijk) {
							continue
						}
					}
					*p = val
				}
			}
		}
	}
}

// Smooth applies Taubin (non-shrinking) smoothing to remove voxel aliasing.
func Smooth(m *Mesh, iters int) {
	nb := make([][]int32, len(m.Pos))
	add := func(a, b int32) {
		for _, x := range nb[a] {
			if x == b {
				return
			}
		}
		nb[a] = append(nb[a], b)
	}
	for _, t := range m.Tris {
		for c := 0; c < 3; c++ {
			a, b := t[c], t[(c+1)%3]
			add(a, b)
			add(b, a)
		}
	}
	tmp := make([]Vec3, len(m.Pos))
	step := func(f float64) {
		for i, p := range m.Pos {
			if len(nb[i]) == 0 {
				tmp[i] = p
				continue
			}
			var c Vec3
			for _, j := range nb[i] {
				c = c.Add(m.Pos[j])
			}
			c = c.Scale(1 / float64(len(nb[i])))
			tmp[i] = p.Add(c.Sub(p).Scale(f))
		}
		copy(m.Pos, tmp)
	}
	for it := 0; it < iters; it++ {
		step(0.5)
		step(-0.53)
	}
}
