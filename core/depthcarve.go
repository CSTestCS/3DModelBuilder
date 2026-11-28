package core

import (
	"math"
	"sort"
)

// prepareDepth converts a view's raw network output (crop space) into a
// smoothed float map.
func (v *preparedView) prepareDepth(raw []float32) {
	if raw == nil || len(raw) != v.sil.W*v.sil.H {
		return
	}
	d := make([]float64, len(raw))
	for i, x := range raw {
		d[i] = float64(x)
	}
	v.depth = gaussBlur(d, v.sil.W, v.sil.H, 0.8)
}

// resolveHoles reopens filled holes whose depth matches the background seen
// around the object (real openings) rather than the object itself.
func (v *preparedView) resolveHoles(raw []float32) {
	s := v.sil
	if raw == nil || s.Holes == nil {
		return
	}
	median := func(sel func(i int) bool) float64 {
		var vals []float64
		for i := range raw {
			if sel(i) {
				vals = append(vals, float64(raw[i]))
			}
		}
		if len(vals) == 0 {
			return math.NaN()
		}
		sort.Float64s(vals)
		return vals[len(vals)/2]
	}
	obj := median(func(i int) bool { return s.Mask[i] && !s.Holes[i] })
	out := median(func(i int) bool { return !s.Mask[i] })
	if math.IsNaN(obj) || math.IsNaN(out) || obj-out < 1e-6 {
		return
	}
	labels, comps := Components(s.Holes, s.W, s.H)
	reopen := make([]bool, len(comps))
	any := false
	for ci, c := range comps {
		if c.Area < 12 {
			continue
		}
		md := median(func(i int) bool { return labels[i] == int32(ci+1) })
		// closer to the background level than to the object level
		if md-out < 0.4*(obj-out) {
			reopen[ci] = true
			any = true
		}
	}
	if !any {
		return
	}
	mask := append([]bool(nil), s.Mask...)
	for i, l := range labels {
		if l > 0 && reopen[l-1] {
			mask[i] = false
		}
	}
	ns := *s
	ns.Mask = mask
	v.sil = &ns
}

type surfaceMaps struct {
	front, back []float64 // along +camera direction; NaN where no surface
	nu, nv      int
}

// visibleSurface finds, for each column of the view's plane, the first
// surface crossing seen from the camera and from the opposite side.
func visibleSurface(g *Grid, ax viewAxes, n [3]int, coord func(int, int) float64, idx func(i, j, k int) int) surfaceMaps {
	d := ax.dAxis
	sd := ax.dir[d]
	nu, nv := n[ax.uAxis], n[ax.vAxis]
	sm := surfaceMaps{front: make([]float64, nu*nv), back: make([]float64, nu*nv), nu: nu, nv: nv}
	at := func(ku, kv, kd int) int {
		var ijk [3]int
		ijk[ax.uAxis], ijk[ax.vAxis], ijk[d] = ku, kv, kd
		return idx(ijk[0], ijk[1], ijk[2])
	}
	cross := func(ku, kv int, fromPlus bool) float64 {
		prev := float32(1)
		for step := 0; step < n[d]; step++ {
			kd := step
			if fromPlus {
				kd = n[d] - 1 - step
			}
			f := g.F[at(ku, kv, kd)]
			if f < 0 && step > 0 {
				kp := kd - 1
				if fromPlus {
					kp = kd + 1
				}
				t := float64(prev / (prev - f))
				return coord(d, kp) + t*(coord(d, kd)-coord(d, kp))
			}
			prev = f
		}
		return math.NaN()
	}
	for ku := 0; ku < nu; ku++ {
		for kv := 0; kv < nv; kv++ {
			i := ku*nv + kv
			a := cross(ku, kv, sd > 0)
			b := cross(ku, kv, sd < 0)
			sm.front[i] = sd * a
			sm.back[i] = sd * b
		}
	}
	return sm
}

// robustLine fits y = a*x + b with iterative outlier trimming.
func robustLine(xs, ys []float64) (a, b float64, ok bool) {
	use := make([]bool, len(xs))
	for i := range use {
		use[i] = true
	}
	for it := 0; it < 4; it++ {
		var sx, sy, sxx, sxy, n float64
		for i := range xs {
			if use[i] {
				sx += xs[i]
				sy += ys[i]
				sxx += xs[i] * xs[i]
				sxy += xs[i] * ys[i]
				n++
			}
		}
		if n < 6 {
			return 0, 0, false
		}
		den := n*sxx - sx*sx
		if math.Abs(den) < 1e-12 {
			return 0, 0, false
		}
		a = (n*sxy - sx*sy) / den
		b = (sy - a*sx) / n
		res := make([]float64, 0, len(xs))
		for i := range xs {
			if use[i] {
				res = append(res, math.Abs(ys[i]-(a*xs[i]+b)))
			}
		}
		sort.Float64s(res)
		thr := math.Max(res[len(res)/2]*2.5, 1e-4)
		for i := range xs {
			use[i] = math.Abs(ys[i]-(a*xs[i]+b)) <= thr
		}
	}
	return a, b, true
}

// carveDepth calibrates the view's relative depth map against the other
// views' silhouettes and carves the hull down to the calibrated surface.
// Returns false if the depth map could not be calibrated.
func (fb *fieldBuilder) carveDepth(g *Grid, v *preparedView, n [3]int, coord func(int, int) float64, idx func(i, j, k int) int) bool {
	ax := v.ax
	d := ax.dAxis
	sd := ax.dir[d]
	sm := visibleSurface(g, ax, n, coord, idx)
	nu, nv := sm.nu, sm.nv
	h := g.H
	// sample the depth map on the grid plane (eroded silhouette only)
	D := make([]float64, nu*nv)
	edgePx := math.Max(2, 0.01*float64(maxi(v.sil.BX1-v.sil.BX0, v.sil.BY1-v.sil.BY0)))
	for ku := 0; ku < nu; ku++ {
		for kv := 0; kv < nv; kv++ {
			i := ku*nv + kv
			D[i] = math.NaN()
			if math.IsNaN(sm.front[i]) {
				continue
			}
			px, py := v.toPixel(coord(ax.uAxis, ku), coord(ax.vAxis, kv), fb.E)
			if sampleField(v.sdf, v.sil.W, v.sil.H, px, py) > -edgePx {
				continue
			}
			D[i] = sampleField(v.depth, v.sil.W, v.sil.H, px, py)
		}
	}
	// calibration: per slice, the closest visible point lies on the other
	// views' silhouette, i.e. max(front surface) of the hull.
	var xs, ys []float64
	for pass := 0; pass < 2; pass++ {
		outer, inner := nu, nv
		if pass == 1 {
			outer, inner = nv, nu
		}
		for o := 0; o < outer; o++ {
			bestD, bestT := math.Inf(-1), math.Inf(-1)
			cnt := 0
			for q := 0; q < inner; q++ {
				i := o*nv + q
				if pass == 1 {
					i = q*nv + o
				}
				if math.IsNaN(D[i]) {
					continue
				}
				cnt++
				bestD = math.Max(bestD, D[i])
				bestT = math.Max(bestT, sm.front[i])
			}
			if cnt >= 3 {
				xs = append(xs, bestD)
				ys = append(ys, bestT)
			}
		}
	}
	a, b, ok := robustLine(xs, ys)
	fitRMS := 0.0
	if ok {
		var res []float64
		for k := range xs {
			res = append(res, math.Abs(ys[k]-(a*xs[k]+b)))
		}
		sort.Float64s(res)
		// robust sigma from the median absolute residual
		fitRMS = 1.4826 * res[len(res)/2]
	}
	// confidence: how much of the silhouette-profile variation the depth
	// map explains (R^2 over all calibration samples)
	conf := 0.0
	if ok && len(ys) > 2 {
		var my float64
		for _, y := range ys {
			my += y
		}
		my /= float64(len(ys))
		var sst, sse float64
		for k := range ys {
			sst += (ys[k] - my) * (ys[k] - my)
			r := ys[k] - (a*xs[k] + b)
			sse += r * r
		}
		if sst > 0 {
			conf = clampf((1-sse/sst-0.2)/0.5, 0, 1)
		}
	}
	if DebugLog != nil {
		DebugLog("depth fit %s: a=%.4f b=%.4f samples=%d confidence=%.2f", v.label, a, b, len(xs), conf)
	}
	if !ok || a <= 0 || conf <= 0 {
		return false
	}
	// the depth map must span a plausible range
	var lo, hi = math.Inf(1), math.Inf(-1)
	for _, x := range D {
		if !math.IsNaN(x) {
			lo, hi = math.Min(lo, x), math.Max(hi, x)
		}
	}
	if a*(hi-lo) > 2.5*fb.E[d] {
		a = 2.5 * fb.E[d] / (hi - lo) // guard against a runaway scale
	}
	// dead zone: relief smaller than the depth map's own noise (from the
	// calibration residuals) is not trusted, so flat faces stay flat
	deadZone := math.Max(0.01, 2.5*fitRMS)
	wall := float32(2.5 * h)
	C := make([]float64, nu*nv) // carve depth per column
	guard := newRayGuard(g, fb.groups, -1)
	strength := fb.opt.Detail * conf
	at := func(ku, kv, kd int) int {
		var ijk [3]int
		ijk[ax.uAxis], ijk[ax.vAxis], ijk[d] = ku, kv, kd
		return idx(ijk[0], ijk[1], ijk[2])
	}
	// calibrated target surface on the grid plane
	T := make([]float64, nu*nv)
	for ku := 0; ku < nu; ku++ {
		for kv := 0; kv < nv; kv++ {
			i := ku*nv + kv
			T[i] = math.NaN()
			if math.IsNaN(sm.front[i]) {
				continue
			}
			px, py := v.toPixel(coord(ax.uAxis, ku), coord(ax.vAxis, kv), fb.E)
			if sampleField(v.sdf, v.sil.W, v.sil.H, px, py) > 0 {
				continue
			}
			T[i] = a*sampleField(v.depth, v.sil.W, v.sil.H, px, py) + b
		}
	}
	for ku := 0; ku < nu; ku++ {
		for kv := 0; kv < nv; kv++ {
			i := ku*nv + kv
			t := sm.front[i]
			if math.IsNaN(t) {
				continue
			}
			px, py := v.toPixel(coord(ax.uAxis, ku), coord(ax.vAxis, kv), fb.E)
			sdPix := sampleField(v.sdf, v.sil.W, v.sil.H, px, py)
			if sdPix > 0 {
				continue
			}
			target := T[i]
			if math.IsNaN(target) {
				continue
			}
			// only carve where the depth-implied surface faces this camera;
			// steeper parts are left to the view that sees them face-on
			facing := 1.0
			if ku > 0 && kv > 0 && ku < nu-1 && kv < nv-1 {
				tl, tr, tu, tdn := T[i-nv], T[i+nv], T[i-1], T[i+1]
				if !math.IsNaN(tl) && !math.IsNaN(tr) && !math.IsNaN(tu) && !math.IsNaN(tdn) {
					gx, gy := (tr-tl)/(2*h), (tdn-tu)/(2*h)
					cosT := 1 / math.Sqrt(1+gx*gx+gy*gy)
					facing = clampf((cosT-0.5)/0.21, 0, 1)
				}
			}
			// ignore relief within the depth map's noise level so flat faces stay flat
			c := (t - target - deadZone) * strength
			if c <= 0 {
				continue
			}
			// never cut deep into the solid
			if thick := t - sm.back[i]; !math.IsNaN(thick) {
				c = math.Min(c, 0.35*thick)
			}
			// fade in from the silhouette edge, where depth is least reliable
			// keep a minimum wall next to the silhouette edge (the object's
			// side faces) and fade in smoothly beyond it, so recesses never
			// break through and no ridge forms where carving starts
			lateral := -sdPix * v.scale // model units inside the outline
			C[i] = c * clampf((lateral-float64(wall))/(1.5*float64(wall)), 0, 1) * facing
		}
	}
	// smooth the carve map so neighbouring columns agree (no stair steps)
	C = gaussBlur(C, nv, nu, 1.6)
	// drop small isolated carve islands: genuine recesses are coherent regions
	removeCarveSpecks(C, nu, nv, h, 30)
	for ku := 0; ku < nu; ku++ {
		for kv := 0; kv < nv; kv++ {
			i := ku*nv + kv
			t, c := sm.front[i], C[i]
			if math.IsNaN(t) || c <= h*0.1 {
				continue
			}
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
	return true
}

// rayGuard keeps every silhouette intact while carving: it counts solid
// voxels along each ray of the viewed axes and refuses to empty a ray.
type rayGuard struct {
	n      [3]int
	counts [3][]int32 // counts[a][ray index over the two other axes]
	active [3]bool
}

func newRayGuard(g *Grid, groups []*group, skipAxis int) *rayGuard {
	rg := &rayGuard{n: [3]int{g.NX, g.NY, g.NZ}}
	for _, gr := range groups {
		if gr.depth != skipAxis {
			rg.active[gr.depth] = true
		}
	}
	for a := 0; a < 3; a++ {
		if !rg.active[a] {
			continue
		}
		b, c := otherAxes(a)
		rg.counts[a] = make([]int32, rg.n[b]*rg.n[c])
	}
	for k := 0; k < g.NZ; k++ {
		for j := 0; j < g.NY; j++ {
			for i := 0; i < g.NX; i++ {
				if g.F[(k*g.NY+j)*g.NX+i] < 0 {
					rg.each([3]int{i, j, k}, func(arr []int32, r int) { arr[r]++ })
				}
			}
		}
	}
	return rg
}

func (rg *rayGuard) each(ijk [3]int, f func(arr []int32, r int)) {
	for a := 0; a < 3; a++ {
		if !rg.active[a] {
			continue
		}
		b, c := otherAxes(a)
		f(rg.counts[a], ijk[b]*rg.n[c]+ijk[c])
	}
}

// remove reports whether a solid voxel may be emptied, updating counts.
func (rg *rayGuard) remove(ijk [3]int) bool {
	ok := true
	rg.each(ijk, func(arr []int32, r int) {
		if arr[r] <= 1 {
			ok = false
		}
	})
	if ok {
		rg.each(ijk, func(arr []int32, r int) { arr[r]-- })
	}
	return ok
}

// removeCarveSpecks zeroes connected regions of meaningful carving smaller
// than minCells grid columns (speckle from depth-map noise).
func removeCarveSpecks(C []float64, nu, nv int, h float64, minCells int) {
	mask := make([]bool, len(C))
	for i, c := range C {
		mask[i] = c > 0.5*h
	}
	labels, comps := Components(mask, nv, nu)
	for i, l := range labels {
		if l > 0 && comps[l-1].Area < minCells {
			C[i] = 0
		}
	}
}

// nearSilhouette reports whether a voxel lies within wall (laterally, i.e.
// across the carving direction d) of the carving view's silhouette edge,
// where the side walls of the object are.
func (fb *fieldBuilder) nearSilhouette(ijk [3]int, n [3]int, wall float32, d int) bool {
	for _, gr := range fb.groups {
		if gr.depth == d && gr.sdf[ijk[gr.a]*n[gr.b]+ijk[gr.b]] > -wall {
			return true
		}
	}
	return false
}
