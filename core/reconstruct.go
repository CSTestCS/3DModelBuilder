package core

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
)

// View labels.
const (
	LabelIgnore = "ignore"
	LabelFront  = "front"
	LabelBack   = "back"
	LabelLeft   = "left"
	LabelRight  = "right"
	LabelTop    = "top"
	LabelBottom = "bottom"
)

// viewAxes describes how a labelled orthographic view maps to model space.
// Model space: +Y up, +Z = the direction the object faces (towards the
// front-view camera), +X = the object's LEFT side (= image right in the
// front view).
type viewAxes struct {
	uAxis, vAxis int     // model axis increasing along image x / image y (down)
	uSign, vSign float64 // direction
	dAxis        int     // depth axis (camera axis)
	dir          Vec3    // unit vector from object towards the camera
}

var axesByLabel = map[string]viewAxes{
	LabelFront: {0, 1, +1, -1, 2, Vec3{0, 0, 1}},
	LabelBack:  {0, 1, -1, -1, 2, Vec3{0, 0, -1}},
	// Right = the object's own right side: the object faces image-right.
	LabelRight: {2, 1, +1, -1, 0, Vec3{-1, 0, 0}},
	// Left = the object's own left side: the object faces image-left.
	LabelLeft:   {2, 1, -1, -1, 0, Vec3{1, 0, 0}},
	LabelTop:    {0, 2, +1, +1, 1, Vec3{0, 1, 0}},  // object's front at the bottom of the image
	LabelBottom: {0, 2, +1, -1, 1, Vec3{0, -1, 0}}, // object's front at the top of the image
}

var labelPriority = []string{LabelFront, LabelBack, LabelRight, LabelLeft, LabelTop, LabelBottom}

// ViewInput is one labelled silhouette (already rotated/flipped by the user).
type ViewInput struct {
	Label string
	Sil   *Silhouette
	// Depth is the optional relative depth (disparity) map for the view's
	// transformed crop (Sil.W x Sil.H), from the depth network.
	Depth []float32
}

// BuildOptions control reconstruction.
type BuildOptions struct {
	// MaxTriangles is the polygon (triangle) budget. <= 0 means "blockout":
	// as few polygons as possible while keeping the overall form.
	MaxTriangles int
	// Style picks Roundness/Organic: "hard", "rounded", "organic", "auto"
	// (chosen from the silhouettes) or "" / "custom" to use the fields below.
	Style string
	// Roundness of cross-sections between views: 0 = pure silhouette
	// intersection (boxy), 1 = fully rounded (elliptical) sections.
	Roundness float64
	// Organic additionally limits thickness to the local width of the
	// primary view, giving round limbs (characters, creatures).
	Organic bool
	// Detail (0..1) scales how strongly surface detail is carved: from the
	// calibrated depth maps when available, otherwise from shading.
	Detail float64
	// ShadingDetail enables the (noisier) shading-based relief for views
	// that have no depth map.
	ShadingDetail bool
	// DepthScale scales thickness when an axis is not seen by any view.
	DepthScale float64
	// BlockoutTolerance (fraction of model size) for blockout mode.
	BlockoutTolerance float64
	// SourceResolution overrides the voxel resolution of the detailed source surface.
	SourceResolution int
	// NoSimplify returns the detailed source surface (diagnostics).
	NoSimplify bool
	Progress   func(stage string, frac float64)
}

type preparedView struct {
	label string
	ax    viewAxes
	sil   *Silhouette
	sdf   []float64 // signed distance in pixels over the crop
	infl  []float64 // inflation half-thickness in pixels (negative outside)
	// silhouette bbox in crop pixels (continuous)
	x0, y0, x1, y1 float64
	scale          float64 // model units per pixel
	inflNeg        []float64
	detail         []float64
	depth          []float64
}

func (p *preparedView) pixW() float64 { return p.x1 - p.x0 }
func (p *preparedView) pixH() float64 { return p.y1 - p.y0 }

// toPixel maps model coordinates on the view's (u,v) axes into crop pixel coordinates.
func (p *preparedView) toPixel(a, b float64, E Vec3) (float64, float64) {
	eu, ev := E[p.ax.uAxis], E[p.ax.vAxis]
	px := p.x0 + (p.ax.uSign*a+eu/2)/eu*p.pixW()
	py := p.y0 + (p.ax.vSign*b+ev/2)/ev*p.pixH()
	return px, py
}

func sampleField(f []float64, w, h int, x, y float64) float64 {
	// pixel centres at i+0.5; outside: clamp and add the excess distance
	x -= 0.5
	y -= 0.5
	extra := 0.0
	if x < 0 {
		extra += -x
		x = 0
	}
	if y < 0 {
		extra += -y
		y = 0
	}
	if x > float64(w-1) {
		extra += x - float64(w-1)
		x = float64(w - 1)
	}
	if y > float64(h-1) {
		extra += y - float64(h-1)
		y = float64(h - 1)
	}
	x0, y0 := int(x), int(y)
	x1, y1 := mini(x0+1, w-1), mini(y0+1, h-1)
	fx, fy := x-float64(x0), y-float64(y0)
	a := f[y0*w+x0]*(1-fx) + f[y0*w+x1]*fx
	b := f[y1*w+x0]*(1-fx) + f[y1*w+x1]*fx
	return a*(1-fy) + b*fy + extra
}

// inflationHeight computes, for each pixel of the mask, the half-thickness of
// a union-of-spheres inflation (spheres centred on interior pixels with radius
// = distance to the boundary). Outside pixels get -distance (continuous).
func inflationHeight(mask []bool, w, h int) []float64 {
	inv := make([]bool, len(mask))
	for i, m := range mask {
		inv[i] = !m
	}
	dIn := DistanceToSet(inv, w, h)
	dOut := DistanceToSet(mask, w, h)
	f := make([]float64, w*h)
	for i := range f {
		if mask[i] {
			r := dIn[i] - 0.5
			f[i] = -r * r
		} else {
			f[i] = math.Inf(1)
		}
	}
	g := SqDistTransform2D(f, w, h)
	out := make([]float64, w*h)
	for i := range out {
		if mask[i] {
			out[i] = math.Sqrt(math.Max(0, -g[i]))
		} else {
			out[i] = -(dOut[i] - 0.5)
		}
	}
	return out
}

// Reconstruction holds the result.
type Reconstruction struct {
	Mesh       *Mesh
	Style      string
	Extents    Vec3
	Resolution int
	SourceTris int
}

// group combines all views that look along the same model axis
// (front+back, left+right, top+bottom) into one consensus field.
type group struct {
	depth  int
	a, b   int // the two in-plane axes (a < b)
	views  []*preparedView
	sdf    []float32 // [ka*n[b]+kb] model units, <0 inside
	infl   []float32 // inflation half-thickness, model units
	area   float64
	sample func(a, b float64) (float64, float64)
}

// fieldBuilder holds everything needed to evaluate the volume at a resolution.
type fieldBuilder struct {
	views    []*preparedView
	groups   []*group
	E        Vec3
	missing  int
	opt      BuildOptions
	primary  *group
	detailed bool
}

// Build reconstructs a mesh from labelled views.
func Build(inputs []ViewInput, opt BuildOptions) (*Reconstruction, error) {
	prog := opt.Progress
	if prog == nil {
		prog = func(string, float64) {}
	}
	if opt.DepthScale <= 0 {
		opt.DepthScale = 1
	}
	if opt.BlockoutTolerance <= 0 {
		opt.BlockoutTolerance = 0.005
	}
	opt.Roundness = clampf(opt.Roundness, 0, 1)
	opt.Detail = clampf(opt.Detail, 0, 1)
	var views []*preparedView
	for _, in := range inputs {
		lbl := strings.ToLower(in.Label)
		ax, ok := axesByLabel[lbl]
		if !ok || in.Sil == nil {
			continue
		}
		s := in.Sil
		cnt := 0
		for _, m := range s.Mask {
			if m {
				cnt++
			}
		}
		if cnt < 16 {
			return nil, fmt.Errorf("the %s view has an empty silhouette; adjust its region or mask sensitivity", lbl)
		}
		pv := &preparedView{label: lbl, ax: ax, sil: s,
			x0: float64(s.BX0), y0: float64(s.BY0), x1: float64(s.BX1), y1: float64(s.BY1)}
		pv.resolveHoles(in.Depth)
		pv.prepareDepth(in.Depth)
		views = append(views, pv)
	}
	if len(views) == 0 {
		return nil, errors.New("no labelled views: mark at least one view as Front/Back/Left/Right/Top/Bottom")
	}
	sort.SliceStable(views, func(i, j int) bool { return labelRank(views[i].label) < labelRank(views[j].label) })
	opt.applyStyle(views)
	prog("Analysing views", 0.05)

	// --- extent propagation through shared axes ---
	var E Vec3
	known := [3]bool{}
	ref := views[0]
	ref.scale = 1 / math.Max(ref.pixW(), ref.pixH())
	E[ref.ax.uAxis] = ref.pixW() * ref.scale
	E[ref.ax.vAxis] = ref.pixH() * ref.scale
	known[ref.ax.uAxis], known[ref.ax.vAxis] = true, true
	for changed := true; changed; {
		changed = false
		for _, v := range views {
			if v.scale > 0 {
				continue
			}
			ku, kv := known[v.ax.uAxis], known[v.ax.vAxis]
			switch {
			case ku && kv:
				v.scale = (E[v.ax.uAxis]/v.pixW() + E[v.ax.vAxis]/v.pixH()) / 2
			case ku:
				v.scale = E[v.ax.uAxis] / v.pixW()
				E[v.ax.vAxis] = v.pixH() * v.scale
				known[v.ax.vAxis] = true
			case kv:
				v.scale = E[v.ax.vAxis] / v.pixH()
				E[v.ax.uAxis] = v.pixW() * v.scale
				known[v.ax.uAxis] = true
			default:
				continue
			}
			changed = true
		}
	}
	for _, v := range views {
		if v.scale == 0 {
			v.scale = ref.scale
		}
		// sub-pixel smoothing removes pixel stair-steps along the outline
		v.sdf = gaussBlur(SignedDistance(v.sil.Mask, v.sil.W, v.sil.H), v.sil.W, v.sil.H, 0.9)
		v.infl = inflationHeight(v.sil.Mask, v.sil.W, v.sil.H)
	}
	missing := -1
	for a := 0; a < 3; a++ {
		if !known[a] {
			missing = a
		}
	}
	if missing >= 0 {
		// thickness from inflating the views that look along the missing axis
		mx := 0.0
		for _, v := range views {
			if v.ax.dAxis == missing {
				for _, z := range v.infl {
					mx = math.Max(mx, z*v.scale)
				}
			}
		}
		E[missing] = math.Max(2*mx*opt.DepthScale, 0.02)
	}
	maxE := math.Max(E[0], math.Max(E[1], E[2]))
	for a := 0; a < 3; a++ {
		E[a] /= maxE
	}
	for _, v := range views {
		v.scale /= maxE
	}

	// --- consensus groups ---
	var groups []*group
	for d := 0; d < 3; d++ {
		g := &group{depth: d}
		for _, v := range views {
			if v.ax.dAxis == d {
				g.views = append(g.views, v)
			}
		}
		if len(g.views) == 0 {
			continue
		}
		g.a, g.b = otherAxes(d)
		for _, v := range g.views {
			cnt := 0
			for _, m := range v.sil.Mask {
				if m {
					cnt++
				}
			}
			g.area += float64(cnt) * v.scale * v.scale
		}
		g.area /= float64(len(g.views))
		gg := g
		gg.sample = func(pa, pb float64) (float64, float64) {
			var sd, inf float64
			for _, v := range gg.views {
				var pu, pv float64
				if v.ax.uAxis == gg.a {
					pu, pv = pa, pb
				} else {
					pu, pv = pb, pa
				}
				px, py := v.toPixel(pu, pv, E)
				sd += sampleField(v.sdf, v.sil.W, v.sil.H, px, py) * v.scale
				inf += -sampleField(negInfl(v), v.sil.W, v.sil.H, px, py) * v.scale
			}
			n := float64(len(gg.views))
			return sd / n, inf / n
		}
		groups = append(groups, g)
	}
	fb := &fieldBuilder{views: views, groups: groups, E: E, missing: missing, opt: opt}
	for _, g := range groups {
		if fb.primary == nil || g.area > fb.primary.area {
			fb.primary = g
		}
	}

	var mesh *Mesh
	var N int
	if opt.MaxTriangles <= 0 {
		// blockout: medium resolution, no fine detail, simplify by tolerance
		N = 112
		prog("Building volume", 0.2)
		// primary forms only: silhouettes + cross-section shaping, no carved detail
		mesh = MarchingTets(fb.field(N, false))
		mesh.RemoveSmallComponents(0.002)
		if len(mesh.Tris) == 0 {
			return nil, errEmpty
		}
		src := len(mesh.Tris)
		cleanSource(mesh)
		prog("Simplifying", 0.5)
		DecimateFloor(mesh, 0, opt.BlockoutTolerance, 0)
		FlipFlatEdges(mesh, 4, 10)
		mesh.ComputeNormals(30)
		prog("Done", 1)
		return &Reconstruction{Mesh: mesh, Style: opt.Style, Extents: E, Resolution: N, SourceTris: src}, nil
	}
	// detailed: always build the richest source surface, then spend the
	// polygon budget where it matters most (quadric error simplification).
	N = opt.SourceResolution
	if N <= 0 {
		// source detail grows with the budget; the budget is then spent
		// adaptively by the simplifier
		switch {
		case opt.MaxTriangles <= 3000:
			N = 160
		case opt.MaxTriangles <= 20000:
			N = 200
		case opt.MaxTriangles <= 80000:
			N = 256
		default:
			N = 320
		}
	}
	// keep the grid within memory/time limits
	for N > 64 && gridCells(E, N) > 45_000_000 {
		N = N * 9 / 10
	}
	prog("Building volume", 0.15)
	mesh = MarchingTets(fb.field(N, opt.Detail > 0))
	if len(mesh.Tris) == 0 {
		return nil, errEmpty
	}
	nComp := len(func() []float64 { _, a := mesh.componentsByArea(); return a }())
	removed := mesh.RemoveSmallComponents(0.002)
	if DebugLog != nil {
		DebugLog("source components %d, removed %d specks", nComp, removed)
	}
	src := len(mesh.Tris)
	cleanSource(mesh)
	prog("Spending polygon budget", 0.45)
	if len(mesh.Tris) > opt.MaxTriangles && !opt.NoSimplify {
		DecStats = [3]int{}
		DecimateFloor(mesh, opt.MaxTriangles, 0, noiseFloor(N))
		if DebugLog != nil {
			_, a := mesh.componentsByArea()
			DebugLog("decimated %d -> %d (components %d), rejects shared/link/flip %v", src, len(mesh.Tris), len(a), DecStats)
		}
		// Small tunnels/handles each need a minimum number of triangles. If the
		// budget cannot hold them, retry from coarser sources (which close the
		// smallest ones) so the limit is always honoured.
		ladder := []struct {
			n      int
			detail bool
		}{{N * 2 / 3, opt.Detail > 0}, {N / 2, opt.Detail > 0}, {N / 3, opt.Detail > 0}, {48, false}, {32, false}, {20, false}}
		for _, step := range ladder {
			if len(mesh.Tris) <= opt.MaxTriangles {
				break
			}
			N = step.n
			cand := MarchingTets(fb.field(N, step.detail))
			cand.RemoveSmallComponents(0.002)
			cleanSource(cand)
			DecimateFloor(cand, opt.MaxTriangles, 0, noiseFloor(N))
			if len(cand.Tris) < len(mesh.Tris) {
				mesh = cand
			}
		}
		if len(mesh.Tris) > opt.MaxTriangles {
			return nil, fmt.Errorf("this shape needs at least %d triangles; raise the polygon limit", len(mesh.Tris))
		}
	}
	FlipFlatEdges(mesh, 4, 10)
	mesh.ComputeNormals(normalAngle(len(mesh.Tris)))
	prog("Done", 1)
	return &Reconstruction{Mesh: mesh, Style: opt.Style, Extents: E, Resolution: N, SourceTris: src}, nil
}

// DebugLog, when set, receives diagnostic messages.
var DebugLog func(format string, args ...interface{})

var errEmpty = errors.New("the views do not overlap into a solid: check view labels, rotation and mirroring")

// ResolvedStyle is the style actually used (after "auto").
func (o *BuildOptions) applyStyle(views []*preparedView) {
	style := strings.ToLower(o.Style)
	if style == "auto" {
		style = autoStyle(views)
		if DebugLog != nil {
			DebugLog("auto style -> %s", style)
		}
	}
	switch style {
	case "hard":
		o.Roundness, o.Organic = 0, false
	case "rounded":
		o.Roundness, o.Organic = 0.75, false
	case "organic":
		o.Roundness, o.Organic = 1, true
	}
	if style != "" && style != "custom" {
		o.Style = style
	}
}

// autoStyle: silhouettes that fill little of their bounding box (limbs,
// T-poses, creatures) are organic; compact blocky ones are hard-surface.
func autoStyle(views []*preparedView) string {
	minFill, sum := 1.0, 0.0
	for _, v := range views {
		cnt := 0
		for _, m := range v.sil.Mask {
			if m {
				cnt++
			}
		}
		f := float64(cnt) / math.Max(1, v.pixW()*v.pixH())
		minFill = math.Min(minFill, f)
		sum += f
	}
	avg := sum / float64(len(views))
	switch {
	case minFill < 0.45:
		return "organic"
	case avg > 0.72:
		return "hard"
	}
	return "rounded"
}

// cleanSource removes residual voxel-scale noise from the source surface.
func cleanSource(m *Mesh) {
	Smooth(m, 1)
}

// noiseFloor is the deviation below which the source carries no real
// information (sub-voxel residue), used by the simplifier.
func noiseFloor(N int) float64 { return 0.5 / float64(N) }

func labelRank(l string) int {
	for i, x := range labelPriority {
		if x == l {
			return i
		}
	}
	return 99
}

func otherAxes(d int) (int, int) {
	switch d {
	case 0:
		return 1, 2
	case 1:
		return 0, 2
	}
	return 0, 1
}

func gridCells(E Vec3, N int) int {
	c := 1
	for a := 0; a < 3; a++ {
		c *= int(math.Ceil(E[a]*float64(N))) + 5
	}
	return c
}

func normalAngle(tris int) float64 {
	if tris < 3000 {
		return 35
	}
	return 50
}

func negInfl(v *preparedView) []float64 {
	// sampleField adds positive distance outside the crop; inflation must
	// decrease there, so we sample the negated map and negate back.
	if v.inflNeg == nil {
		v.inflNeg = make([]float64, len(v.infl))
		for i, x := range v.infl {
			v.inflNeg[i] = -x
		}
	}
	return v.inflNeg
}

// field evaluates the signed volume on a grid with longest side N cells.
func (fb *fieldBuilder) field(N int, detail bool) *Grid {
	E := fb.E
	opt := fb.opt
	h := 1.0 / float64(N)
	var n [3]int
	var o Vec3
	for a := 0; a < 3; a++ {
		n[a] = int(math.Ceil(E[a]/h)) + 5
		// offset by a non-round fraction of a voxel so flat faces of the
		// model (often exactly at +-E/2) never coincide with lattice planes,
		// which would make the mesher zig-zag and dimple them
		o[a] = -float64(n[a]-1)*h/2 + []float64{0.2913, 0.3719, 0.4271}[a]*h
	}
	g := &Grid{NX: n[0], NY: n[1], NZ: n[2], Origin: o, H: h, F: make([]float32, n[0]*n[1]*n[2])}
	for i := range g.F {
		g.F[i] = -1e9
	}
	coord := func(a, k int) float64 { return o[a] + float64(k)*h }
	idx := func(i, j, k int) int { return (k*n[1]+j)*n[0] + i }

	// 1) sample each group's consensus fields on the grid plane
	for _, gr := range fb.groups {
		gr.sdf = make([]float32, n[gr.a]*n[gr.b])
		gr.infl = make([]float32, n[gr.a]*n[gr.b])
		for ka := 0; ka < n[gr.a]; ka++ {
			for kb := 0; kb < n[gr.b]; kb++ {
				sd, inf := gr.sample(coord(gr.a, ka), coord(gr.b, kb))
				gr.sdf[ka*n[gr.b]+kb] = float32(sd)
				gr.infl[ka*n[gr.b]+kb] = float32(inf)
			}
		}
	}
	plane := func(gr *group, arr []float32, ijk [3]int) float32 {
		return arr[ijk[gr.a]*n[gr.b]+ijk[gr.b]]
	}

	// 2) silhouette hull (consensus per axis)
	for _, gr := range fb.groups {
		for k := 0; k < n[2]; k++ {
			for j := 0; j < n[1]; j++ {
				for i := 0; i < n[0]; i++ {
					v := plane(gr, gr.sdf, [3]int{i, j, k})
					p := &g.F[idx(i, j, k)]
					if v > *p {
						*p = v
					}
				}
			}
		}
	}

	// 3) single-direction input: inflate along the unseen axis
	if fb.missing >= 0 {
		for _, gr := range fb.groups {
			if gr.depth != fb.missing {
				continue
			}
			d := gr.depth
			for k := 0; k < n[2]; k++ {
				for j := 0; j < n[1]; j++ {
					for i := 0; i < n[0]; i++ {
						ijk := [3]int{i, j, k}
						v := float32(math.Abs(coord(d, ijk[d]))) - plane(gr, gr.infl, ijk)*float32(opt.DepthScale)
						p := &g.F[idx(i, j, k)]
						if v > *p {
							*p = v
						}
					}
				}
			}
		}
	}

	// 4) rounded cross-sections from every pair of view directions
	gamma := float32(opt.Roundness)
	if gamma > 0 || opt.Organic {
		for x := 0; x < len(fb.groups); x++ {
			for y := x + 1; y < len(fb.groups); y++ {
				fb.applyPair(g, fb.groups[x], fb.groups[y], n, coord, gamma)
			}
		}
		// organic with a single pair-less primary (e.g. front + top only) is
		// covered by applyPair; nothing else to do
	}

	// 5) carve detail: calibrated depth maps where available, otherwise
	// (fine detail only) concavities inferred from shading
	if detail {
		for _, v := range fb.views {
			if opt.Detail <= 0 {
				break
			}
			if v.depth != nil {
				// low-confidence depth simply contributes nothing
				fb.carveDepth(g, v, n, coord, idx)
			} else if opt.ShadingDetail && N >= 128 {
				fb.carveDetail(g, v, n, coord, idx)
			}
		}
	}

	// remove voxel terracing (slice-wise section terms, column-wise carving)
	if fb.opt.Roundness > 0 || fb.opt.Organic || fb.missing >= 0 || (detail && opt.Detail > 0) {
		g.Blur(1)
	}
	// closed boundary
	for k := 0; k < n[2]; k++ {
		for j := 0; j < n[1]; j++ {
			for i := 0; i < n[0]; i++ {
				if i == 0 || j == 0 || k == 0 || i == n[0]-1 || j == n[1]-1 || k == n[2]-1 {
					p := &g.F[idx(i, j, k)]
					if *p < float32(h) {
						*p = float32(h)
					}
				}
			}
		}
	}
	return g
}

// runInfo describes, for every (slice, position) of a group's plane, the
// contiguous inside-run along runAxis that contains the position.
type runInfo struct {
	c, r, prof, abs []float32
	ok              []bool
}

func (fb *fieldBuilder) runs(gr *group, sliceAxis, runAxis int, n [3]int, coord func(int, int) float64) runInfo {
	ns, nr := n[sliceAxis], n[runAxis]
	ri := runInfo{c: make([]float32, ns*nr), r: make([]float32, ns*nr), prof: make([]float32, ns*nr), abs: make([]float32, ns*nr), ok: make([]bool, ns*nr)}
	at := func(arr []float32, s, r int) float32 {
		var ijk [3]int
		ijk[sliceAxis], ijk[runAxis] = s, r
		return arr[ijk[gr.a]*n[gr.b]+ijk[gr.b]]
	}
	h := coord(runAxis, 1) - coord(runAxis, 0)
	for s := 0; s < ns; s++ {
		k := 0
		for k < nr {
			if at(gr.sdf, s, k) >= 0 {
				k++
				continue
			}
			k0 := k
			for k < nr && at(gr.sdf, s, k) < 0 {
				k++
			}
			k1 := k - 1
			// sub-voxel run ends
			lo := coord(runAxis, k0)
			if k0 > 0 {
				f0, f1 := float64(at(gr.sdf, s, k0-1)), float64(at(gr.sdf, s, k0))
				lo = coord(runAxis, k0-1) + h*f0/(f0-f1)
			}
			hi := coord(runAxis, k1)
			if k1 < nr-1 {
				f0, f1 := float64(at(gr.sdf, s, k1)), float64(at(gr.sdf, s, k1+1))
				hi = coord(runAxis, k1) + h*f0/(f0-f1)
			}
			var mx float32
			for q := k0; q <= k1; q++ {
				if v := at(gr.infl, s, q); v > mx {
					mx = v
				}
			}
			for q := k0; q <= k1; q++ {
				i := s*nr + q
				ri.c[i] = float32((lo + hi) / 2)
				ri.r[i] = float32((hi - lo) / 2)
				iv := at(gr.infl, s, q)
				if mx > 0 {
					ri.prof[i] = clamp32(iv/mx, 0, 1)
				}
				ri.abs[i] = iv
				ri.ok[i] = true
			}
		}
	}
	return ri
}

func clamp32(v, lo, hi float32) float32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func pow32(x, g float32) float32 {
	if g == 1 {
		return x
	}
	if x <= 0 {
		if g == 0 {
			return 1
		}
		return 0
	}
	return float32(math.Pow(float64(x), float64(g)))
}

// applyPair rounds the cross-sections in the planes shared by two view
// directions. A (depth dA) sees axes {s, dB}; B (depth dB) sees {s, dA}.
func (fb *fieldBuilder) applyPair(g *Grid, A, B *group, n [3]int, coord func(int, int) float64, gamma float32) {
	s := 3 - A.depth - B.depth
	riA := fb.runs(A, s, B.depth, n, coord) // runs of A along dB
	riB := fb.runs(B, s, A.depth, n, coord) // runs of B along dA
	nA, nB := n[B.depth], n[A.depth]
	organicA := fb.opt.Organic && A == fb.primary
	organicB := fb.opt.Organic && B == fb.primary
	for k := 0; k < n[2]; k++ {
		for j := 0; j < n[1]; j++ {
			for i := 0; i < n[0]; i++ {
				ijk := [3]int{i, j, k}
				si := ijk[s]
				ia := si*nA + ijk[B.depth]
				ib := si*nB + ijk[A.depth]
				if !riA.ok[ia] || !riB.ok[ib] {
					continue
				}
				pa := float32(coord(B.depth, ijk[B.depth])) // position along A's run axis
				pb := float32(coord(A.depth, ijk[A.depth])) // position along B's run axis
				// allowed deviation along dA (B's run axis) shrinks where A is thin
				hb := riB.r[ib] * pow32(riA.prof[ia], gamma)
				if organicA && riA.abs[ia] < hb {
					hb = riA.abs[ia]
				}
				ha := riA.r[ia] * pow32(riB.prof[ib], gamma)
				if organicB && riB.abs[ib] < ha {
					ha = riB.abs[ib]
				}
				v := abs32(pb-riB.c[ib]) - hb
				if w := abs32(pa-riA.c[ia]) - ha; w > v {
					v = w
				}
				p := &g.F[(k*n[1]+j)*n[0]+i]
				if v > *p {
					*p = v
				}
			}
		}
	}
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}
