package core

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	_ "image/jpeg"
	"image/png"
	"io"
	"math"
	"os"
	"sort"

	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"
)

// RGB is a simple 8-bit RGB raster stored row-major.
type RGB struct {
	W, H int
	Pix  []uint8 // len = W*H*3
}

func NewRGB(w, h int) *RGB { return &RGB{W: w, H: h, Pix: make([]uint8, w*h*3)} }

func (m *RGB) At(x, y int) (uint8, uint8, uint8) {
	i := (y*m.W + x) * 3
	return m.Pix[i], m.Pix[i+1], m.Pix[i+2]
}

func (m *RGB) Set(x, y int, r, g, b uint8) {
	i := (y*m.W + x) * 3
	m.Pix[i], m.Pix[i+1], m.Pix[i+2] = r, g, b
}

// DecodeImage decodes PNG/JPEG/GIF/BMP/TIFF/WEBP bytes. Transparent pixels
// are composited over the colour reported in bg (and a flag reports whether
// the image had any transparency, which is a perfect silhouette cue).
func DecodeImage(r io.Reader) (*RGB, []uint8, error) {
	img, _, err := image.Decode(r)
	if err != nil {
		return nil, nil, fmt.Errorf("unsupported or corrupt image: %w", err)
	}
	b := img.Bounds()
	nrgba := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(nrgba, nrgba.Bounds(), img, b.Min, draw.Src)
	w, h := b.Dx(), b.Dy()
	out := NewRGB(w, h)
	var alpha []uint8
	hasAlpha := false
	for i := 0; i < w*h; i++ {
		if nrgba.Pix[i*4+3] < 250 {
			hasAlpha = true
			break
		}
	}
	if hasAlpha {
		alpha = make([]uint8, w*h)
	}
	for i := 0; i < w*h; i++ {
		r, g, bl, a := nrgba.Pix[i*4], nrgba.Pix[i*4+1], nrgba.Pix[i*4+2], nrgba.Pix[i*4+3]
		if hasAlpha {
			alpha[i] = a
			// composite over neutral grey so colour sampling stays sensible
			fa := float64(a) / 255
			r = uint8(float64(r)*fa + 128*(1-fa))
			g = uint8(float64(g)*fa + 128*(1-fa))
			bl = uint8(float64(bl)*fa + 128*(1-fa))
		}
		out.Pix[i*3], out.Pix[i*3+1], out.Pix[i*3+2] = r, g, bl
	}
	return out, alpha, nil
}

func LoadImageFile(path string) (*RGB, []uint8, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	return DecodeImage(bytes.NewReader(data))
}

func (m *RGB) ToImage() *image.NRGBA {
	out := image.NewNRGBA(image.Rect(0, 0, m.W, m.H))
	for i := 0; i < m.W*m.H; i++ {
		out.Pix[i*4] = m.Pix[i*3]
		out.Pix[i*4+1] = m.Pix[i*3+1]
		out.Pix[i*4+2] = m.Pix[i*3+2]
		out.Pix[i*4+3] = 255
	}
	return out
}

func EncodePNG(img image.Image) []byte {
	var buf bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.BestSpeed}
	_ = enc.Encode(&buf, img)
	return buf.Bytes()
}

// MaskPNG renders a mask as a translucent overlay (white inside).
func MaskPNG(mask []bool, w, h int) []byte {
	out := image.NewNRGBA(image.Rect(0, 0, w, h))
	for i, v := range mask {
		if v {
			out.Pix[i*4+0] = 80
			out.Pix[i*4+1] = 220
			out.Pix[i*4+2] = 255
			out.Pix[i*4+3] = 150
		}
	}
	return EncodePNG(out)
}

// Crop returns a copy of the rectangle (clamped to the image).
func (m *RGB) Crop(r Rect) *RGB {
	r = r.Clamp(m.W, m.H)
	out := NewRGB(r.W, r.H)
	for y := 0; y < r.H; y++ {
		copy(out.Pix[y*r.W*3:(y+1)*r.W*3], m.Pix[((r.Y+y)*m.W+r.X)*3:((r.Y+y)*m.W+r.X+r.W)*3])
	}
	return out
}

// Sample bilinearly samples at continuous pixel coordinates (pixel centres at i+0.5).
func (m *RGB) Sample(x, y float64) (float64, float64, float64) {
	x -= 0.5
	y -= 0.5
	if x < 0 {
		x = 0
	}
	if y < 0 {
		y = 0
	}
	if x > float64(m.W-1) {
		x = float64(m.W - 1)
	}
	if y > float64(m.H-1) {
		y = float64(m.H - 1)
	}
	x0, y0 := int(x), int(y)
	x1, y1 := x0+1, y0+1
	if x1 >= m.W {
		x1 = m.W - 1
	}
	if y1 >= m.H {
		y1 = m.H - 1
	}
	fx, fy := x-float64(x0), y-float64(y0)
	var c [3]float64
	for k := 0; k < 3; k++ {
		a := float64(m.Pix[(y0*m.W+x0)*3+k])
		b := float64(m.Pix[(y0*m.W+x1)*3+k])
		cc := float64(m.Pix[(y1*m.W+x0)*3+k])
		d := float64(m.Pix[(y1*m.W+x1)*3+k])
		c[k] = (a*(1-fx)+b*fx)*(1-fy) + (cc*(1-fx)+d*fx)*fy
	}
	return c[0], c[1], c[2]
}

// Resize performs an area-averaging/bilinear resize to (w,h).
func (m *RGB) Resize(w, h int) *RGB {
	out := NewRGB(w, h)
	sx := float64(m.W) / float64(w)
	sy := float64(m.H) / float64(h)
	if sx <= 1 && sy <= 1 {
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				r, g, b := m.Sample((float64(x)+0.5)*sx, (float64(y)+0.5)*sy)
				out.Set(x, y, uint8(r+0.5), uint8(g+0.5), uint8(b+0.5))
			}
		}
		return out
	}
	// box filter for downscale
	for y := 0; y < h; y++ {
		y0 := int(float64(y) * sy)
		y1 := int(math.Ceil(float64(y+1) * sy))
		if y1 > m.H {
			y1 = m.H
		}
		if y1 <= y0 {
			y1 = y0 + 1
		}
		for x := 0; x < w; x++ {
			x0 := int(float64(x) * sx)
			x1 := int(math.Ceil(float64(x+1) * sx))
			if x1 > m.W {
				x1 = m.W
			}
			if x1 <= x0 {
				x1 = x0 + 1
			}
			var r, g, b, n int
			for yy := y0; yy < y1; yy++ {
				for xx := x0; xx < x1; xx++ {
					i := (yy*m.W + xx) * 3
					r += int(m.Pix[i])
					g += int(m.Pix[i+1])
					b += int(m.Pix[i+2])
					n++
				}
			}
			out.Set(x, y, uint8(r/n), uint8(g/n), uint8(b/n))
		}
	}
	return out
}

// Transform rotates (clockwise, degrees multiple of 90) and optionally
// mirrors horizontally (mirroring applied after rotation).
func (m *RGB) Transform(rot int, flip bool) *RGB {
	w, h := m.W, m.H
	nw, nh := w, h
	rot = ((rot % 360) + 360) % 360
	if rot == 90 || rot == 270 {
		nw, nh = h, w
	}
	out := NewRGB(nw, nh)
	for y := 0; y < nh; y++ {
		for x := 0; x < nw; x++ {
			xx := x
			if flip {
				xx = nw - 1 - x
			}
			sx, sy := srcCoord(xx, y, w, h, rot)
			i := (sy*w + sx) * 3
			j := (y*nw + x) * 3
			out.Pix[j], out.Pix[j+1], out.Pix[j+2] = m.Pix[i], m.Pix[i+1], m.Pix[i+2]
		}
	}
	return out
}

func srcCoord(x, y, w, h, rot int) (int, int) {
	switch rot {
	case 90: // dst(x,y) <- src(y, h-1-x)
		return y, h - 1 - x
	case 180:
		return w - 1 - x, h - 1 - y
	case 270:
		return w - 1 - y, x
	}
	return x, y
}

func TransformMask(mask []bool, w, h, rot int, flip bool) ([]bool, int, int) {
	nw, nh := w, h
	rot = ((rot % 360) + 360) % 360
	if rot == 90 || rot == 270 {
		nw, nh = h, w
	}
	out := make([]bool, nw*nh)
	for y := 0; y < nh; y++ {
		for x := 0; x < nw; x++ {
			xx := x
			if flip {
				xx = nw - 1 - x
			}
			sx, sy := srcCoord(xx, y, w, h, rot)
			out[y*nw+x] = mask[sy*w+sx]
		}
	}
	return out, nw, nh
}

func medianColor(cols [][3]uint8) [3]float64 {
	if len(cols) == 0 {
		return [3]float64{}
	}
	var res [3]float64
	tmp := make([]int, len(cols))
	for k := 0; k < 3; k++ {
		for i, c := range cols {
			tmp[i] = int(c[k])
		}
		sort.Ints(tmp)
		res[k] = float64(tmp[len(tmp)/2])
	}
	return res
}

var _ = color.RGBA{}
