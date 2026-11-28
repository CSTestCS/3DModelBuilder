package core

import (
	"math"
	"sort"
)

// DetectedView is a candidate view region found on a reference sheet.
type DetectedView struct {
	Rect  Rect    `json:"rect"`
	Score float64 `json:"score"`
}

// estimateBackground returns the dominant colour of the image (histogram mode).
func estimateBackground(img *RGB) [3]float64 {
	const bins = 16
	hist := make([]int, bins*bins*bins)
	step := 1
	if img.W*img.H > 2_000_000 {
		step = 2
	}
	for y := 0; y < img.H; y += step {
		for x := 0; x < img.W; x += step {
			r, g, b := img.At(x, y)
			hist[(int(r)/16*bins+int(g)/16)*bins+int(b)/16]++
		}
	}
	best := 0
	for i, c := range hist {
		if c > hist[best] {
			best = i
		}
	}
	var sum [3]float64
	n := 0.0
	for y := 0; y < img.H; y += step {
		for x := 0; x < img.W; x += step {
			r, g, b := img.At(x, y)
			if (int(r)/16*bins+int(g)/16)*bins+int(b)/16 == best {
				sum[0] += float64(r)
				sum[1] += float64(g)
				sum[2] += float64(b)
				n++
			}
		}
	}
	return [3]float64{sum[0] / n, sum[1] / n, sum[2] / n}
}

func colorDist(r, g, b uint8, bg [3]float64) float64 {
	dr := float64(r) - bg[0]
	dg := float64(g) - bg[1]
	db := float64(b) - bg[2]
	return math.Sqrt(dr*dr + dg*dg + db*db)
}

// foregroundMask computes a foreground mask relative to a background colour.
// sensitivity in [0,1]; higher picks up fainter objects.
func foregroundMask(img *RGB, bg [3]float64, sensitivity float64, sample []float64) ([]bool, float64) {
	w, h := img.W, img.H
	dist := make([]float64, w*h)
	for i := 0; i < w*h; i++ {
		dist[i] = colorDist(img.Pix[i*3], img.Pix[i*3+1], img.Pix[i*3+2], bg)
	}
	// noise estimate from the pixels closest to the background
	ref := sample
	if ref == nil {
		ref = dist
	}
	sorted := make([]float64, 0, len(ref)/4+1)
	stride := maxi(1, len(ref)/200000)
	for i := 0; i < len(ref); i += stride {
		sorted = append(sorted, ref[i])
	}
	sort.Float64s(sorted)
	noise := sorted[len(sorted)*3/10] // 30th percentile ~ background noise level
	t := otsu(dist, 442)
	tNoise := noise*3 + 12
	thr := math.Min(t, math.Max(tNoise, 14))
	// sensitivity scales the threshold: 0 -> x2.0, 0.5 -> x1, 1 -> x0.4
	scale := 1.0
	if sensitivity < 0.5 {
		scale = 1 + (0.5-sensitivity)*2
	} else {
		scale = 1 - (sensitivity-0.5)*1.2
	}
	thr *= scale
	if thr < 4 {
		thr = 4
	}
	mask := make([]bool, w*h)
	for i := range mask {
		mask[i] = dist[i] > thr
	}
	return mask, thr
}

// DetectViews finds individual drawings/renders on a reference sheet.
func DetectViews(img *RGB, alpha []uint8, sensitivity float64) []DetectedView {
	// work on a downscaled copy for speed
	scale := 1.0
	work := img
	var walpha []uint8
	maxDim := maxi(img.W, img.H)
	if maxDim > 1400 {
		scale = 1400.0 / float64(maxDim)
		work = img.Resize(int(float64(img.W)*scale+0.5), int(float64(img.H)*scale+0.5))
	}
	w, h := work.W, work.H
	var mask []bool
	if alpha != nil {
		walpha = make([]uint8, w*h)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				sx := mini(img.W-1, int(float64(x)/scale))
				sy := mini(img.H-1, int(float64(y)/scale))
				walpha[y*w+x] = alpha[sy*img.W+sx]
			}
		}
		mask = make([]bool, w*h)
		for i := range mask {
			mask[i] = walpha[i] > 128
		}
	} else {
		bg := estimateBackground(work)
		mask, _ = foregroundMask(work, bg, sensitivity, nil)
	}
	minDim := mini(w, h)
	// remove thin lines and text strokes
	ro := maxi(1, int(math.Round(float64(minDim)/380)))
	opened := Open(mask, w, h, ro)
	// drop specks left over from text so they cannot bridge separate views
	opened = RemoveSmall(opened, w, h, int(float64(w*h)*0.00025)+1)
	// merge nearby fragments of the same drawing
	rc := maxi(3, int(math.Round(math.Hypot(float64(w), float64(h))*0.005)))
	closed := Close(opened, w, h, rc)
	labels, comps := Components(closed, w, h)
	// real (opened) area per component
	real := make([]int, len(comps))
	for i, l := range labels {
		if l > 0 && opened[i] {
			real[l-1]++
		}
	}
	total := float64(w * h)
	var out []DetectedView
	for i, c := range comps {
		r := c.Rect()
		area := float64(real[i])
		if area < total*0.0012 {
			continue
		}
		if r.W < 14 || r.H < 14 {
			continue
		}
		fill := area / float64(r.W*r.H)
		if fill < 0.06 {
			continue // frames, sparse text
		}
		if float64(r.W*r.H) > total*0.8 && fill < 0.6 {
			continue // gutters/frames around panels spanning the sheet
		}
		aspect := float64(maxi(r.W, r.H)) / float64(mini(r.W, r.H))
		if aspect > 8 {
			continue // banners, titles, separator lines
		}
		pad := maxi(4, int(float64(maxi(r.W, r.H))*0.03))
		r = Rect{r.X - pad, r.Y - pad, r.W + 2*pad, r.H + 2*pad}.Clamp(w, h)
		// back to original resolution
		r = Rect{int(float64(r.X) / scale), int(float64(r.Y) / scale), int(math.Ceil(float64(r.W) / scale)), int(math.Ceil(float64(r.H) / scale))}.Clamp(img.W, img.H)
		out = append(out, DetectedView{Rect: r, Score: area / total})
	}
	if len(out) == 0 {
		out = append(out, DetectedView{Rect: Rect{0, 0, img.W, img.H}, Score: 1})
	}
	sortReadingOrder(out)
	return out
}

func sortReadingOrder(v []DetectedView) {
	sort.Slice(v, func(i, j int) bool {
		a, b := v[i].Rect, v[j].Rect
		ac := a.Y + a.H/2
		bc := b.Y + b.H/2
		// same row if vertical centres are within half of the smaller height
		tol := mini(a.H, b.H) / 2
		if absi(ac-bc) <= tol {
			return a.X < b.X
		}
		return ac < bc
	})
}

func absi(a int) int {
	if a < 0 {
		return -a
	}
	return a
}

// Silhouette is the extracted mask of one view (in the view's own crop space).
type Silhouette struct {
	W, H int
	Mask []bool
	// tight bounding box of the mask inside the crop
	BX0, BY0, BX1, BY1 int // BX1/BY1 exclusive
	Crop               *RGB
	// Holes marks enclosed background-coloured regions that were filled.
	// They may be dark parts of the object or real openings (a handle,
	// a gap between arm and body); depth decides later.
	Holes []bool
}

// ExtractSilhouette segments the dominant object inside rect.
func ExtractSilhouette(img *RGB, alpha []uint8, rect Rect, sensitivity float64) *Silhouette {
	rect = rect.Clamp(img.W, img.H)
	crop := img.Crop(rect)
	w, h := crop.W, crop.H
	var mask []bool
	if alpha != nil {
		mask = make([]bool, w*h)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				mask[y*w+x] = alpha[(rect.Y+y)*img.W+rect.X+x] > 128
			}
		}
	} else {
		// background = median of the crop border ring
		var ring [][3]uint8
		bw := maxi(1, mini(w, h)/100)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				if x < bw || y < bw || x >= w-bw || y >= h-bw {
					r, g, b := crop.At(x, y)
					ring = append(ring, [3]uint8{r, g, b})
				}
			}
		}
		bg := medianColor(ring)
		ringDist := make([]float64, len(ring))
		for i, c := range ring {
			ringDist[i] = colorDist(c[0], c[1], c[2], bg)
		}
		// use the ring for the noise estimate: scale percentile so the 30th
		// percentile logic maps to the ring's ~90th percentile
		sort.Float64s(ringDist)
		noiseRef := make([]float64, 10)
		for i := range noiseRef {
			noiseRef[i] = ringDist[mini(len(ringDist)-1, len(ringDist)*9/10)]
		}
		mask, _ = foregroundMask(crop, bg, sensitivity, noiseRef)
		mask = Open(mask, w, h, 1)
		mask = Close(mask, w, h, 2)
	}
	// keep the dominant components
	labels, comps := Components(mask, w, h)
	if len(comps) == 0 {
		return &Silhouette{W: w, H: h, Mask: mask, Crop: crop}
	}
	largest := 0
	for i, c := range comps {
		if c.Area > comps[largest].Area {
			largest = i
		}
	}
	keep := make([]bool, len(comps))
	for i, c := range comps {
		if c.Area >= comps[largest].Area/6 {
			keep[i] = true
		}
	}
	for i := range mask {
		mask[i] = labels[i] > 0 && keep[labels[i]-1]
	}
	var holes []bool
	if alpha == nil {
		filled := FillHoles(mask, w, h)
		holes = make([]bool, len(mask))
		for i := range mask {
			holes[i] = filled[i] && !mask[i]
		}
		mask = filled
	}
	s := &Silhouette{W: w, H: h, Mask: mask, Crop: crop, Holes: holes}
	s.computeBBox()
	return s
}

func (s *Silhouette) computeBBox() {
	s.BX0, s.BY0, s.BX1, s.BY1 = s.W, s.H, 0, 0
	for y := 0; y < s.H; y++ {
		for x := 0; x < s.W; x++ {
			if s.Mask[y*s.W+x] {
				if x < s.BX0 {
					s.BX0 = x
				}
				if y < s.BY0 {
					s.BY0 = y
				}
				if x+1 > s.BX1 {
					s.BX1 = x + 1
				}
				if y+1 > s.BY1 {
					s.BY1 = y + 1
				}
			}
		}
	}
	if s.BX1 <= s.BX0 {
		s.BX0, s.BY0, s.BX1, s.BY1 = 0, 0, s.W, s.H
	}
}

// Transformed returns the silhouette rotated/flipped.
func (s *Silhouette) Transformed(rot int, flip bool) *Silhouette {
	m, w, h := TransformMask(s.Mask, s.W, s.H, rot, flip)
	out := &Silhouette{W: w, H: h, Mask: m, Crop: s.Crop.Transform(rot, flip)}
	if s.Holes != nil {
		out.Holes, _, _ = TransformMask(s.Holes, s.W, s.H, rot, flip)
	}
	out.computeBBox()
	return out
}
