package main

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/cstestcs/3dmodelbuilder/core"
)

// runBuild: views spec "idx:label[:rot[:flip]],..."
func runBuild(img *core.RGB, alpha []uint8, views []core.DetectedView, spec string, maxTris int, organic bool, outPrefix string) *core.Mesh {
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
		ins = append(ins, core.ViewInput{Label: f[1], Sil: s})
	}
	t := time.Now()
	r, err := core.Build(ins, core.BuildOptions{MaxTriangles: maxTris, Organic: organic, Texture: true})
	if err != nil {
		panic(err)
	}
	fmt.Printf("build max=%d -> tris=%d verts=%d fine=%d N=%d ext=%.3v in %v\n", maxTris, len(r.Mesh.Tris), len(r.Mesh.Pos), r.FineTris, r.Resolution, r.Extents, time.Since(t))
	os.WriteFile(outPrefix+"_render.png", core.EncodePNG(renderViews(r.Mesh)), 0o644)
	return r.Mesh
}

// tiny z-buffer renderer: 4 views (front, right, top, 3/4) side by side
func renderViews(m *core.Mesh) *imageNRGBA {
	const S = 360
	out := newNRGBA(S*4, S)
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
			p = p.Sub(c).Scale(0.9 * S / ext)
			x := p[0]*cy + p[2]*sy
			z := -p[0]*sy + p[2]*cy
			y := p[1]*cx - z*sx
			z = p[1]*sx + z*cx
			return core.Vec3{x + S/2, S/2 - y, z}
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
			maxx := int(math.Min(S-1, math.Ceil(math.Max(a[0], math.Max(b[0], cc[0])))))
			miny := int(math.Max(0, math.Floor(math.Min(a[1], math.Min(b[1], cc[1])))))
			maxy := int(math.Min(S-1, math.Ceil(math.Max(a[1], math.Max(b[1], cc[1])))))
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
						var col [3]float64
						if m.Texture != nil && m.UV != nil {
							u := w0*m.UV[3*ti][0] + w1*m.UV[3*ti+1][0] + w2*m.UV[3*ti+2][0]
							v := w0*m.UV[3*ti][1] + w1*m.UV[3*ti+1][1] + w2*m.UV[3*ti+2][1]
							r, g, bb := m.Texture.Sample(u*float64(m.Texture.W), (1-v)*float64(m.Texture.H))
							col = [3]float64{r, g, bb}
						} else {
							col = [3]float64{200, 200, 200}
						}
						i := (y*S*4 + vi*S + x) * 4
						for k := 0; k < 3; k++ {
							out.Pix[i+k] = uint8(math.Min(255, col[k]*shade*1.2))
						}
						out.Pix[i+3] = 255
					}
				}
			}
		}
	}
	return out
}
