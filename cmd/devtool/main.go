// devtool is a command-line harness used for testing the reconstruction
// pipeline without the GUI.
package main

import (
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"os"
	"path/filepath"

	"github.com/cstestcs/3dmodelbuilder/core"
)

func main() {
	in := flag.String("in", "", "input image")
	out := flag.String("out", "out", "output dir")
	sens := flag.Float64("sens", 0.5, "sensitivity")
	spec := flag.String("views", "", "idx:label[:rot[:flip]],...")
	maxTris := flag.Int("max", 0, "max triangles (0 = blockout)")
	organic := flag.Bool("organic", false, "organic rounding")
	flag.Parse()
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
		m := runBuild(img, alpha, views, *spec, *maxTris, *organic, filepath.Join(*out, fmt.Sprintf("model_%d", *maxTris)))
		png := core.EncodePNG(m.Texture.ToImage())
		os.WriteFile(filepath.Join(*out, "model_tex.png"), png, 0o644)
		fbx := core.ExportFBX(m, core.ExportOptions{Name: "Model", SizeMeters: 1.7, TextureFile: "model_tex.png", TexturePNG: png, CenterOnBase: true})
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
