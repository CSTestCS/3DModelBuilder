package core

import (
	"errors"
	"fmt"
	"math"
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
// Model space: +X = right (as seen in the front view), +Y = up, +Z = towards
// the front-view camera.
type viewAxes struct {
	uAxis, vAxis int     // model axis increasing along image x / image y (down)
	uSign, vSign float64 // direction
	dAxis        int     // depth axis (camera axis)
	dir          Vec3    // unit vector from object towards the camera
}

var axesByLabel = map[string]viewAxes{
	LabelFront:  {0, 1, +1, -1, 2, Vec3{0, 0, 1}},
	LabelBack:   {0, 1, -1, -1, 2, Vec3{0, 0, -1}},
	LabelRight:  {2, 1, -1, -1, 0, Vec3{1, 0, 0}},  // camera on +X: object front faces image-left
	LabelLeft:   {2, 1, +1, -1, 0, Vec3{-1, 0, 0}}, // camera on -X: object front faces image-right
	LabelTop:    {0, 2, +1, +1, 1, Vec3{0, 1, 0}},  // front of object at the bottom of the image
	LabelBottom: {0, 2, +1, -1, 1, Vec3{0, -1, 0}}, // front of object at the top of the image
}

var labelPriority = []string{LabelFront, LabelBack, LabelRight, LabelLeft, LabelTop, LabelBottom}

// ViewInput is one labelled silhouette (already rotated/flipped by the user).
type ViewInput struct {
	Label string
	Sil   *Silhouette
}

// BuildOptions control reconstruction.
type BuildOptions struct {
	// MaxTriangles: hard upper bound on triangles. <= 0 means "blockout"
	// (as few polygons as possible while keeping the overall shape).
	MaxTriangles int
	// Organic intersects the hull with an inflated (rounded) version of the
	// primary view: good for characters/creatures, worse for hard-surface.
	Organic bool
	// DepthScale scales inflated depth when an axis is not seen by any view.
	DepthScale float64
	// BlockoutTolerance (fraction of the model size) for blockout mode.
	BlockoutTolerance float64
	// Texture enables projecting the view images into a texture atlas.
	Texture     bool
	TextureTile int
	Progress    func(stage string, frac float64)
}

type preparedView struct {
	label string
	ax    viewAxes
	sil   *Silhouette
	sdf   []float64 // signed distance in pixels over the crop
	// silhouette bbox in crop pixels (continuous)
	x0, y0, x1, y1 float64
	scale          float64 // model units per pixel (set during extent propagation)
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
	Extents    Vec3
	Resolution int
	FineTris   int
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
		opt.BlockoutTolerance = 0.012
	}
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
			return nil, fmt.Errorf("the %s view has an empty silhouette; adjust its region or sensitivity", lbl)
		}
		views = append(views, &preparedView{label: lbl, ax: ax, sil: s,
			x0: float64(s.BX0), y0: float64(s.BY0), x1: float64(s.BX1), y1: float64(s.BY1)})
	}
	if len(views) == 0 {
		return nil, errors.New("no labelled views: mark at least one view as Front/Back/Left/Right/Top/Bottom")
	}
	// order by priority so the reference view is the most informative one
	ordered := make([]*preparedView, 0, len(views))
	for _, l := range labelPriority {
		for _, v := range views {
			if v.label == l {
				ordered = append(ordered, v)
			}
		}
	}
	views = ordered
	prog("Analysing views", 0.05)

	// --- extent propagation ---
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
	// views that could not be related (e.g. only front + top of a different part) – fall back to ref scale
	for _, v := range views {
		if v.scale == 0 {
			v.scale = ref.scale
		}
	}

	for _, v := range views {
		v.sdf = SignedDistance(v.sil.Mask, v.sil.W, v.sil.H)
	}

	// --- inflation for an unobserved axis (single-direction input) ---
	missing := -1
	for a := 0; a < 3; a++ {
		if !known[a] {
			missing = a
		}
	}
	var inflView *preparedView
	var inflH []float64
	if missing >= 0 || opt.Organic {
		for _, v := range views {
			if missing < 0 || v.ax.dAxis == missing {
				inflView = v
				break
			}
		}
		if inflView != nil {
			inflH = negate(inflationHeight(inflView.sil.Mask, inflView.sil.W, inflView.sil.H))
			if missing >= 0 {
				mx := 0.0
				for _, z := range inflH {
					mx = math.Max(mx, -z)
				}
				E[missing] = 2 * mx * inflView.scale * opt.DepthScale
				if E[missing] <= 0 {
					E[missing] = 0.1
				}
			}
		}
	}
	// normalise so the longest side is 1
	maxE := math.Max(E[0], math.Max(E[1], E[2]))
	for a := 0; a < 3; a++ {
		E[a] /= maxE
	}
	for _, v := range views {
		v.scale /= maxE
	}

	// --- choose resolution ---
	fieldAt := func(N int) *Grid {
		return buildField(views, inflView, inflH, missing, opt, E, N)
	}
	var mesh *Mesh
	var N int
	if opt.MaxTriangles <= 0 {
		N = 72
		prog("Carving volume", 0.2)
		mesh = SurfaceNets(fieldAt(N))
	} else {
		// probe at a low resolution to estimate triangle density
		probe := SurfaceNets(fieldAt(48))
		t0 := float64(len(probe.Tris))
		want := math.Max(float64(opt.MaxTriangles)*3, 8000)
		N = int(48 * math.Sqrt(want/math.Max(t0, 1)))
		if N < 48 {
			N = 48
		}
		if N > 256 {
			N = 256
		}
		prog("Carving volume", 0.2)
		mesh = SurfaceNets(fieldAt(N))
	}
	fine := len(mesh.Tris)
	if fine == 0 {
		return nil, errors.New("the views do not overlap into a solid: check view labels, rotation and mirroring")
	}
	prog("Simplifying mesh", 0.5)
	if opt.MaxTriangles <= 0 {
		Decimate(mesh, 0, opt.BlockoutTolerance)
	} else if len(mesh.Tris) > opt.MaxTriangles {
		Decimate(mesh, opt.MaxTriangles, 0)
		// decimation can stall on awkward topology; fall back to coarser grids
		for len(mesh.Tris) > opt.MaxTriangles && N > 16 {
			N = N * 2 / 3
			mesh = SurfaceNets(fieldAt(N))
			Decimate(mesh, opt.MaxTriangles, 0)
		}
	}
	mesh.ComputeNormals(opt.normalAngle())
	if opt.Texture {
		prog("Projecting texture", 0.85)
		buildTexture(mesh, views, E, opt.TextureTile)
	}
	prog("Done", 1)
	return &Reconstruction{Mesh: mesh, Extents: E, Resolution: N, FineTris: fine}, nil
}

func (o BuildOptions) normalAngle() float64 {
	if o.MaxTriangles <= 0 || o.MaxTriangles < 3000 {
		return 35
	}
	return 60
}

func buildField(views []*preparedView, inflView *preparedView, inflH []float64 /* negated heights */, missing int, opt BuildOptions, E Vec3, N int) *Grid {
	h := 1.0 / float64(N)
	var n [3]int
	var o Vec3
	for a := 0; a < 3; a++ {
		n[a] = int(math.Ceil(E[a]/h)) + 5
		o[a] = -float64(n[a]-1) * h / 2
	}
	g := &Grid{NX: n[0], NY: n[1], NZ: n[2], Origin: o, H: h, F: make([]float32, n[0]*n[1]*n[2])}
	for i := range g.F {
		g.F[i] = -1e9
	}
	coord := func(a, k int) float64 { return o[a] + float64(k)*h }
	// apply a 2D field defined over axes (ua, va) to the 3D grid via max
	apply := func(ua, va int, f2 []float32, extra func(int, int, int) float32) {
		for k := 0; k < n[2]; k++ {
			for j := 0; j < n[1]; j++ {
				for i := 0; i < n[0]; i++ {
					idx := [3]int{i, j, k}
					var val float32
					if extra != nil {
						val = extra(i, j, k)
					} else {
						val = f2[idx[ua]*n[va]+idx[va]]
					}
					p := &g.F[(k*n[1]+j)*n[0]+i]
					if val > *p {
						*p = val
					}
				}
			}
		}
	}
	for _, v := range views {
		ua, va := v.ax.uAxis, v.ax.vAxis
		f2 := make([]float32, n[ua]*n[va])
		for ku := 0; ku < n[ua]; ku++ {
			for kv := 0; kv < n[va]; kv++ {
				px, py := v.toPixel(coord(ua, ku), coord(va, kv), E)
				f2[ku*n[va]+kv] = float32(sampleField(v.sdf, v.sil.W, v.sil.H, px, py) * v.scale)
			}
		}
		apply(ua, va, f2, nil)
	}
	if inflView != nil && inflH != nil {
		v := inflView
		ua, va, da := v.ax.uAxis, v.ax.vAxis, v.ax.dAxis
		zh := make([]float32, n[ua]*n[va])
		ds := opt.DepthScale
		if missing < 0 {
			ds = 1
		}
		for ku := 0; ku < n[ua]; ku++ {
			for kv := 0; kv < n[va]; kv++ {
				px, py := v.toPixel(coord(ua, ku), coord(va, kv), E)
				zh[ku*n[va]+kv] = float32(-sampleField(inflH, v.sil.W, v.sil.H, px, py) * v.scale * ds)
			}
		}
		apply(ua, va, nil, func(i, j, k int) float32 {
			idx := [3]int{i, j, k}
			return float32(math.Abs(coord(da, idx[da]))) - zh[idx[ua]*n[va]+idx[va]]
		})
	}
	// force the padding shell to be outside so the surface is closed
	for k := 0; k < n[2]; k++ {
		for j := 0; j < n[1]; j++ {
			for i := 0; i < n[0]; i++ {
				if i == 0 || j == 0 || k == 0 || i == n[0]-1 || j == n[1]-1 || k == n[2]-1 {
					p := &g.F[(k*n[1]+j)*n[0]+i]
					if *p < float32(h) {
						*p = float32(h)
					}
				}
			}
		}
	}
	return g
}

func negate(f []float64) []float64 {
	out := make([]float64, len(f))
	for i, v := range f {
		out[i] = -v
	}
	return out
}
