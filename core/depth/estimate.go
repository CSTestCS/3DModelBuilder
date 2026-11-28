package depth

import (
	_ "embed"
	"fmt"
	"sync"
)

//go:embed model/da2s_fp16.safetensors
var modelData []byte

var (
	once     sync.Once
	shared   *Model
	loadErr  error
	runMutex sync.Mutex
)

// Shared returns the lazily loaded embedded model.
func Shared() (*Model, error) {
	once.Do(func() {
		w, err := LoadSafetensors(modelData)
		if err != nil {
			loadErr = err
			return
		}
		shared, loadErr = NewModel(w)
	})
	return shared, loadErr
}

// EstimateRGB predicts relative inverse depth (larger = closer) for an RGB
// image (row-major, 3 bytes per pixel). The image is letterboxed into the
// square network input, padded with its border colour, and the result is
// mapped back to w x h.
func EstimateRGB(pix []uint8, w, h int, progress func(float64)) ([]float32, error) {
	m, err := Shared()
	if err != nil {
		return nil, fmt.Errorf("depth model unavailable: %w", err)
	}
	if w < 2 || h < 2 {
		return nil, fmt.Errorf("image too small")
	}
	// border colour
	var br, bg, bb, bn float64
	for x := 0; x < w; x++ {
		for _, y := range []int{0, h - 1} {
			i := (y*w + x) * 3
			br += float64(pix[i])
			bg += float64(pix[i+1])
			bb += float64(pix[i+2])
			bn++
		}
	}
	for y := 0; y < h; y++ {
		for _, x := range []int{0, w - 1} {
			i := (y*w + x) * 3
			br += float64(pix[i])
			bg += float64(pix[i+1])
			bb += float64(pix[i+2])
			bn++
		}
	}
	S := InputSize
	scale := float64(S) / float64(maxInt(w, h)) * 0.94 // small margin around the object
	nw, nh := int(float64(w)*scale+0.5), int(float64(h)*scale+0.5)
	ox, oy := (S-nw)/2, (S-nh)/2
	in := make([]uint8, S*S*3)
	for i := 0; i < S*S; i++ {
		in[i*3], in[i*3+1], in[i*3+2] = uint8(br/bn), uint8(bg/bn), uint8(bb/bn)
	}
	for y := 0; y < nh; y++ {
		sy := (float64(y)+0.5)/scale - 0.5
		for x := 0; x < nw; x++ {
			sx := (float64(x)+0.5)/scale - 0.5
			r, g, b := sampleRGB(pix, w, h, sx, sy, scale)
			j := ((y+oy)*S + x + ox) * 3
			in[j], in[j+1], in[j+2] = r, g, b
		}
	}
	runMutex.Lock() // one inference at a time keeps memory bounded
	out := m.Predict(Normalize(in), progress)
	runMutex.Unlock()
	// map back
	res := make([]float32, w*h)
	for y := 0; y < h; y++ {
		py := (float64(y)+0.5)*scale - 0.5 + float64(oy)
		for x := 0; x < w; x++ {
			px := (float64(x)+0.5)*scale - 0.5 + float64(ox)
			res[y*w+x] = sampleF(out, S, S, px, py)
		}
	}
	return res, nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// sampleRGB samples with a box filter when downscaling (scale < 1).
func sampleRGB(pix []uint8, w, h int, sx, sy, scale float64) (uint8, uint8, uint8) {
	r := 0
	if scale < 1 {
		r = int(0.5/scale + 0.5)
	}
	cx, cy := int(sx+0.5), int(sy+0.5)
	var a [3]float64
	n := 0.0
	for y := cy - r; y <= cy+r; y++ {
		if y < 0 || y >= h {
			continue
		}
		for x := cx - r; x <= cx+r; x++ {
			if x < 0 || x >= w {
				continue
			}
			i := (y*w + x) * 3
			a[0] += float64(pix[i])
			a[1] += float64(pix[i+1])
			a[2] += float64(pix[i+2])
			n++
		}
	}
	if n == 0 {
		return 0, 0, 0
	}
	return uint8(a[0] / n), uint8(a[1] / n), uint8(a[2] / n)
}

func sampleF(f []float32, w, h int, x, y float64) float32 {
	if x < 0 {
		x = 0
	}
	if y < 0 {
		y = 0
	}
	if x > float64(w-1) {
		x = float64(w - 1)
	}
	if y > float64(h-1) {
		y = float64(h - 1)
	}
	x0, y0 := int(x), int(y)
	x1, y1 := x0+1, y0+1
	if x1 >= w {
		x1 = w - 1
	}
	if y1 >= h {
		y1 = h - 1
	}
	fx, fy := float32(x-float64(x0)), float32(y-float64(y0))
	a := f[y0*w+x0]*(1-fx) + f[y0*w+x1]*fx
	b := f[y1*w+x0]*(1-fx) + f[y1*w+x1]*fx
	return a*(1-fy) + b*fy
}
