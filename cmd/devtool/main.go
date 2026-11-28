// devtool is a command-line harness used for testing the reconstruction
// pipeline without the GUI.
package main

import (
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math"
	"os"
	"path/filepath"
	"runtime/pprof"

	"github.com/cstestcs/3dmodelbuilder/core"
)

func main() {
	in := flag.String("in", "", "input image")
	out := flag.String("out", "out", "output dir")
	sens := flag.Float64("sens", 0.5, "sensitivity")
	spec := flag.String("views", "", "idx:label[:rot[:flip]],...")
	maxTris := flag.Int("max", 0, "max triangles (0 = blockout)")
	organic := flag.Bool("organic", false, "organic (round limbs)")
	truthPath := flag.String("truth", "", "ground-truth OBJ for error measurement")
	flag.StringVar(&depthOnly, "depthonly", "", "comma list of labels that get depth")
	flag.BoolVar(&useDepth, "depth", false, "use the depth network")
	nosimp := flag.Bool("nosimplify", false, "return the source surface")
	round := flag.Float64("round", 0.7, "roundness 0..1")
	detail := flag.Float64("detail", 0.5, "surface detail 0..1")
	cpuprof := flag.String("cpuprofile", "", "write CPU profile")
	flag.Parse()
	if *cpuprof != "" {
		f, _ := os.Create(*cpuprof)
		pprof.StartCPUProfile(f)
		defer pprof.StopCPUProfile()
	}
	core.DebugLog = func(f string, a ...interface{}) { fmt.Printf("  [debug] "+f+"\n", a...) }
	os.MkdirAll(*out, 0o755)
	img, alpha, err := core.LoadImageFile(*in)
	if err != nil {
		panic(err)
	}
	views := core.DetectViews(img, alpha, *sens)
	ov := img.ToImage()
	for i, v := range views {
		r := v.Rect
		fmt.Printf("%d: %+v score=%.4f\n", i, r, v.Score)
		drawRect(ov, r, color.NRGBA{255, 0, 0, 255})
		s := core.ExtractSilhouette(img, alpha, r, *sens)
		os.WriteFile(filepath.Join(*out, fmt.Sprintf("mask_%02d.png", i)), maskImg(s), 0o644)
	}
	os.WriteFile(filepath.Join(*out, "detect.png"), core.EncodePNG(ov), 0o644)
	if *spec != "" {
		opt := core.BuildOptions{MaxTriangles: *maxTris, Organic: *organic, Roundness: *round, Detail: *detail, NoSimplify: *nosimp}
		m := runBuild(img, alpha, views, *spec, opt, filepath.Join(*out, fmt.Sprintf("model_%d", *maxTris)))
		if *truthPath != "" {
			truth, err := loadOBJ(*truthPath)
			if err != nil {
				panic(err)
			}
			best := [2]float64{1e9, 0}
			var bestTruth *core.Mesh
			for rot := 0; rot < 4; rot++ { // orientation of the OBJ export is not known
				for _, mir := range []float64{1, -1} {
					tm := &core.Mesh{Tris: truth.Tris}
					a := float64(rot) * math.Pi / 2
					for _, q := range truth.Pos {
						tm.Pos = append(tm.Pos, core.Vec3{mir * (q[0]*math.Cos(a) + q[2]*math.Sin(a)), q[1], -q[0]*math.Sin(a) + q[2]*math.Cos(a)})
					}
					if mir < 0 {
						for i := range tm.Tris {
							tm.Tris[i] = [3]int32{truth.Tris[i][0], truth.Tris[i][2], truth.Tris[i][1]}
						}
					}
					mean, mx := surfaceError(m, tm)
					if mean < best[0] {
						best = [2]float64{mean, mx}
						bestTruth = tm
					}
				}
			}
			fmt.Printf("  error vs truth: mean %.2f%%  max %.2f%% (of size)\n", best[0], best[1])
			share, rms, fa := flatStats(m, bestTruth)
			fmt.Printf("  flat surfaces (%.0f%% of true area): %.1f%% of triangles, lumpiness %.1f deg RMS\n", fa, share, rms)
		}
		fbx := core.ExportFBX(m, core.ExportOptions{Name: "Model", SizeMeters: 1.7, CenterOnBase: true})
		os.WriteFile(filepath.Join(*out, fmt.Sprintf("model_%d.fbx", *maxTris)), fbx, 0o644)
	}
}

func maskImg(s *core.Silhouette) []byte {
	im := s.Crop.ToImage()
	for i, m := range s.Mask {
		if !m {
			im.Pix[i*4] /= 4
			im.Pix[i*4+1] /= 4
			im.Pix[i*4+2] = 120
		}
	}
	return core.EncodePNG(im)
}

func drawRect(im draw.Image, r core.Rect, c color.Color) {
	b := im.Bounds()
	for t := 0; t < 3; t++ {
		for x := r.X; x < r.X+r.W; x++ {
			if image.Pt(x, r.Y+t).In(b) {
				im.Set(x, r.Y+t, c)
			}
			if image.Pt(x, r.Y+r.H-1-t).In(b) {
				im.Set(x, r.Y+r.H-1-t, c)
			}
		}
		for y := r.Y; y < r.Y+r.H; y++ {
			if image.Pt(r.X+t, y).In(b) {
				im.Set(r.X+t, y, c)
			}
			if image.Pt(r.X+r.W-1-t, y).In(b) {
				im.Set(r.X+r.W-1-t, y, c)
			}
		}
	}
}
