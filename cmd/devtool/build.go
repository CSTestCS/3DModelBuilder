package main

import (
	"encoding/binary"
	"fmt"
	mathpkg "math"

	"github.com/cstestcs/3dmodelbuilder/core/depth"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/cstestcs/3dmodelbuilder/core"
)

// runBuild: views spec "idx:label[:rot[:flip]],..."
func runBuild(img *core.RGB, alpha []uint8, views []core.DetectedView, spec string, opt core.BuildOptions, outPrefix string) *core.Mesh {
	var ins []core.ViewInput
	for _, part := range strings.Split(spec, ",") {
		f := strings.Split(part, ":")
		i, _ := strconv.Atoi(f[0])
		rot := 0
		flip := false
		if len(f) > 2 {
			rot, _ = strconv.Atoi(f[2])
		}
		if len(f) > 3 {
			flip = f[3] == "1"
		}
		s := core.ExtractSilhouette(img, alpha, views[i].Rect, 0.5).Transformed(rot, flip)
		vi := core.ViewInput{Label: f[1], Sil: s}
		if useDepth && (depthOnly == "" || strings.Contains(depthOnly, f[1])) {
			vi.Depth = cachedDepth(s, outPrefix+fmt.Sprintf("_depth_%s_%d", f[1], i))
		}
		ins = append(ins, vi)
	}
	t := time.Now()
	r, err := core.Build(ins, opt)
	if err != nil {
		panic(err)
	}
	fmt.Printf("build max=%d -> tris=%d verts=%d source=%d N=%d ext=%.3v in %v\n", opt.MaxTriangles, len(r.Mesh.Tris), len(r.Mesh.Pos), r.SourceTris, r.Resolution, r.Extents, time.Since(t))
	os.WriteFile(outPrefix+"_render.png", core.EncodePNG(renderViews(r.Mesh)), 0o644)
	return r.Mesh
}

// tiny z-buffer renderer: 4 views (front, right, top, 3/4) side by side
func renderViews(m *core.Mesh) *imageNRGBA {
	S := 360
	if v := os.Getenv("RS"); v != "" {
		S, _ = strconv.Atoi(v)
	}
	out := newNRGBA(S*4, S)
	fS := float64(S)
	lo, hi := m.Bounds()
	c := lo.Add(hi).Scale(0.5)
	ext := math.Max(hi[0]-lo[0], math.Max(hi[1]-lo[1], hi[2]-lo[2]))
	rots := [][2]float64{{0, 0}, {math.Pi / 2, 0}, {0, math.Pi / 2}, {-math.Pi / 5, 0.35}}
	for vi, rt := range rots {
		zb := make([]float64, S*S)
		for i := range zb {
			zb[i] = math.Inf(-1)
		}
		cy, sy := math.Cos(rt[0]), math.Sin(rt[0])
		cx, sx := math.Cos(rt[1]), math.Sin(rt[1])
		tr := func(p core.Vec3) core.Vec3 {
			p = p.Sub(c).Scale(0.9 * fS / ext)
			x := p[0]*cy + p[2]*sy
			z := -p[0]*sy + p[2]*cy
			y := p[1]*cx - z*sx
			z = p[1]*sx + z*cx
			return core.Vec3{x + fS/2, fS/2 - y, z}
		}
		for ti, t := range m.Tris {
			a, b, cc := tr(m.Pos[t[0]]), tr(m.Pos[t[1]]), tr(m.Pos[t[2]])
			n := b.Sub(a).Cross(cc.Sub(a))
			nn := m.FaceNormal(ti).Norm()
			_ = n
			// shade in view space
			vn := tr(m.Pos[t[0]].Add(nn)).Sub(tr(m.Pos[t[0]])).Norm()
			shade := 0.25 + 0.75*math.Max(0, vn.Dot(core.Vec3{-0.3, -0.4, 0.86}.Norm()))
			minx := int(math.Max(0, math.Floor(math.Min(a[0], math.Min(b[0], cc[0])))))
			maxx := int(math.Min(fS-1, math.Ceil(math.Max(a[0], math.Max(b[0], cc[0])))))
			miny := int(math.Max(0, math.Floor(math.Min(a[1], math.Min(b[1], cc[1])))))
			maxy := int(math.Min(fS-1, math.Ceil(math.Max(a[1], math.Max(b[1], cc[1])))))
			area := (b[0]-a[0])*(cc[1]-a[1]) - (b[1]-a[1])*(cc[0]-a[0])
			if math.Abs(area) < 1e-12 {
				continue
			}
			for y := miny; y <= maxy; y++ {
				for x := minx; x <= maxx; x++ {
					px, py := float64(x)+0.5, float64(y)+0.5
					w0 := ((b[0]-px)*(cc[1]-py) - (b[1]-py)*(cc[0]-px)) / area
					w1 := ((cc[0]-px)*(a[1]-py) - (cc[1]-py)*(a[0]-px)) / area
					w2 := 1 - w0 - w1
					if w0 < 0 || w1 < 0 || w2 < 0 {
						continue
					}
					z := w0*a[2] + w1*b[2] + w2*cc[2]
					if z > zb[y*S+x] {
						zb[y*S+x] = z
						col := [3]float64{200, 200, 200}
						i := (y*S*4 + vi*S + x) * 4
						edge := 1.0
						if wire {
							// pixel distance to the nearest triangle edge
							la := cc.Sub(b).Len()
							lb := a.Sub(cc).Len()
							lc := b.Sub(a).Len()
							ar := math.Abs(area)
							dmin := math.Min(w0*ar/math.Max(la, 1e-9), math.Min(w1*ar/math.Max(lb, 1e-9), w2*ar/math.Max(lc, 1e-9)))
							if dmin < 0.6 {
								edge = 0.45
							}
						}
						for k := 0; k < 3; k++ {
							out.Pix[i+k] = uint8(math.Min(255, col[k]*shade*1.2*edge))
						}
						out.Pix[i+3] = 255
					}
				}
			}
		}
	}
	return out
}

var useDepth bool
var wire = os.Getenv("WIRE") != ""
var depthOnly string

// cachedDepth runs the depth network on the silhouette crop (cached on disk).
func cachedDepth(s *core.Silhouette, path string) []float32 {
	if b, err := os.ReadFile(path); err == nil && len(b) == s.W*s.H*4 {
		v := make([]float32, s.W*s.H)
		for i := range v {
			v[i] = mathpkg.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
		return v
	}
	d, err := depth.EstimateRGB(s.Crop.Pix, s.W, s.H, nil)
	if err != nil {
		panic(err)
	}
	b := make([]byte, 0, len(d)*4)
	for _, x := range d {
		b = binary.LittleEndian.AppendUint32(b, mathpkg.Float32bits(x))
	}
	os.WriteFile(path, b, 0o644)
	// visualise
	im := newNRGBA(s.W, s.H)
	lo, hi := float32(1e9), float32(-1e9)
	for i, x := range d {
		if s.Mask[i] {
			lo, hi = min(lo, x), max(hi, x)
		}
	}
	for i, x := range d {
		v := uint8(255 * mathpkg.Max(0, mathpkg.Min(1, float64((x-lo)/(hi-lo+1e-6)))))
		im.Pix[i*4], im.Pix[i*4+1], im.Pix[i*4+2], im.Pix[i*4+3] = v, v, v, 255
	}
	os.WriteFile(path+".png", core.EncodePNG(im), 0o644)
	return d
}
