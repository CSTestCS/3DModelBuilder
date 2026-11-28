package core

import "math"

// Rect is an integer pixel rectangle.
type Rect struct {
	X, Y, W, H int
}

func (r Rect) Clamp(w, h int) Rect {
	x0, y0 := maxi(r.X, 0), maxi(r.Y, 0)
	x1, y1 := mini(r.X+r.W, w), mini(r.Y+r.H, h)
	if x1 <= x0 {
		x1 = mini(x0+1, w)
		x0 = x1 - 1
	}
	if y1 <= y0 {
		y1 = mini(y0+1, h)
		y0 = y1 - 1
	}
	return Rect{x0, y0, x1 - x0, y1 - y0}
}

func mini(a, b int) int {
	if a < b {
		return a
	}
	return b
}
func maxi(a, b int) int {
	if a > b {
		return a
	}
	return b
}
func clampf(v, lo, hi float64) float64 {
	return math.Max(lo, math.Min(hi, v))
}

// erode / dilate with a square structuring element of radius r (separable).
func morph(mask []bool, w, h, r int, dilate bool) []bool {
	if r <= 0 {
		out := make([]bool, len(mask))
		copy(out, mask)
		return out
	}
	tmp := make([]bool, len(mask))
	out := make([]bool, len(mask))
	// horizontal pass using running counts
	for y := 0; y < h; y++ {
		row := mask[y*w : (y+1)*w]
		cnt := 0
		// window [x-r, x+r]
		for x := 0; x <= r && x < w; x++ {
			if row[x] {
				cnt++
			}
		}
		for x := 0; x < w; x++ {
			lo, hi := x-r, x+r
			span := mini(hi, w-1) - maxi(lo, 0) + 1
			if dilate {
				tmp[y*w+x] = cnt > 0
			} else {
				// pixels outside the image count as background for erosion only
				// when the window leaves the image; treat out-of-image as set so
				// objects touching borders are not eaten.
				tmp[y*w+x] = cnt == span
			}
			if hi+1 < w && row[hi+1] {
				cnt++
			}
			if lo >= 0 && row[lo] {
				cnt--
			}
		}
	}
	for x := 0; x < w; x++ {
		cnt := 0
		for y := 0; y <= r && y < h; y++ {
			if tmp[y*w+x] {
				cnt++
			}
		}
		for y := 0; y < h; y++ {
			lo, hi := y-r, y+r
			span := mini(hi, h-1) - maxi(lo, 0) + 1
			if dilate {
				out[y*w+x] = cnt > 0
			} else {
				out[y*w+x] = cnt == span
			}
			if hi+1 < h && tmp[(hi+1)*w+x] {
				cnt++
			}
			if lo >= 0 && tmp[lo*w+x] {
				cnt--
			}
		}
	}
	return out
}

func Dilate(mask []bool, w, h, r int) []bool { return morph(mask, w, h, r, true) }
func Erode(mask []bool, w, h, r int) []bool  { return morph(mask, w, h, r, false) }
func Open(mask []bool, w, h, r int) []bool   { return Dilate(Erode(mask, w, h, r), w, h, r) }

// Close pads the mask so that closing does not glue shapes to the border.
func Close(mask []bool, w, h, r int) []bool {
	if r <= 0 {
		return append([]bool(nil), mask...)
	}
	pw, ph := w+2*r, h+2*r
	p := make([]bool, pw*ph)
	for y := 0; y < h; y++ {
		copy(p[(y+r)*pw+r:(y+r)*pw+r+w], mask[y*w:(y+1)*w])
	}
	p = Erode(Dilate(p, pw, ph, r), pw, ph, r)
	out := make([]bool, w*h)
	for y := 0; y < h; y++ {
		copy(out[y*w:(y+1)*w], p[(y+r)*pw+r:(y+r)*pw+r+w])
	}
	return out
}

// Component describes a 4-connected component.
type Component struct {
	Label                  int
	Area                   int
	MinX, MinY, MaxX, MaxY int
}

func (c Component) Rect() Rect { return Rect{c.MinX, c.MinY, c.MaxX - c.MinX + 1, c.MaxY - c.MinY + 1} }

// Components labels 8-connected regions; labels[i] = component index+1 or 0.
func Components(mask []bool, w, h int) ([]int32, []Component) {
	labels := make([]int32, w*h)
	var comps []Component
	stack := make([]int, 0, 1024)
	for start := range mask {
		if !mask[start] || labels[start] != 0 {
			continue
		}
		id := int32(len(comps) + 1)
		c := Component{Label: int(id), MinX: w, MinY: h, MaxX: -1, MaxY: -1}
		stack = append(stack[:0], start)
		labels[start] = id
		for len(stack) > 0 {
			p := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			x, y := p%w, p/w
			c.Area++
			if x < c.MinX {
				c.MinX = x
			}
			if x > c.MaxX {
				c.MaxX = x
			}
			if y < c.MinY {
				c.MinY = y
			}
			if y > c.MaxY {
				c.MaxY = y
			}
			for dy := -1; dy <= 1; dy++ {
				yy := y + dy
				if yy < 0 || yy >= h {
					continue
				}
				for dx := -1; dx <= 1; dx++ {
					xx := x + dx
					if xx < 0 || xx >= w || (dx == 0 && dy == 0) {
						continue
					}
					q := yy*w + xx
					if mask[q] && labels[q] == 0 {
						labels[q] = id
						stack = append(stack, q)
					}
				}
			}
		}
		comps = append(comps, c)
	}
	return labels, comps
}

// FillHoles fills background regions not connected to the image border.
func FillHoles(mask []bool, w, h int) []bool {
	reach := make([]bool, w*h)
	stack := []int{}
	push := func(p int) {
		if !mask[p] && !reach[p] {
			reach[p] = true
			stack = append(stack, p)
		}
	}
	for x := 0; x < w; x++ {
		push(x)
		push((h-1)*w + x)
	}
	for y := 0; y < h; y++ {
		push(y * w)
		push(y*w + w - 1)
	}
	for len(stack) > 0 {
		p := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		x, y := p%w, p/w
		if x > 0 {
			push(p - 1)
		}
		if x < w-1 {
			push(p + 1)
		}
		if y > 0 {
			push(p - w)
		}
		if y < h-1 {
			push(p + w)
		}
	}
	out := make([]bool, w*h)
	for i := range out {
		out[i] = mask[i] || !reach[i]
	}
	return out
}

// otsu threshold of values in [0, maxV] using 256 bins.
func otsu(vals []float64, maxV float64) float64 {
	var hist [256]float64
	for _, v := range vals {
		b := int(v / maxV * 255)
		if b < 0 {
			b = 0
		}
		if b > 255 {
			b = 255
		}
		hist[b]++
	}
	total := float64(len(vals))
	var sum float64
	for i := 0; i < 256; i++ {
		sum += float64(i) * hist[i]
	}
	var sumB, wB, best float64
	bestT := 0
	for t := 0; t < 256; t++ {
		wB += hist[t]
		if wB == 0 {
			continue
		}
		wF := total - wB
		if wF == 0 {
			break
		}
		sumB += float64(t) * hist[t]
		mB := sumB / wB
		mF := (sum - sumB) / wF
		between := wB * wF * (mB - mF) * (mB - mF)
		if between > best {
			best = between
			bestT = t
		}
	}
	return (float64(bestT) + 0.5) / 255 * maxV
}

// edt1d computes the 1D squared distance transform of f (Felzenszwalb &
// Huttenlocher). f values may be +Inf.
func edt1d(f []float64, d []float64, v []int, z []float64) {
	n := len(f)
	k := 0
	// find first finite
	first := -1
	for i := 0; i < n; i++ {
		if !math.IsInf(f[i], 1) {
			first = i
			break
		}
	}
	if first < 0 {
		for i := range d {
			d[i] = math.Inf(1)
		}
		return
	}
	v[0] = first
	z[0] = math.Inf(-1)
	z[1] = math.Inf(1)
	for q := first + 1; q < n; q++ {
		if math.IsInf(f[q], 1) {
			continue
		}
		var s float64
		for {
			p := v[k]
			s = ((f[q] + float64(q*q)) - (f[p] + float64(p*p))) / float64(2*q-2*p)
			if s <= z[k] {
				k-- // z[0] is -Inf so this never underflows
				continue
			}
			break
		}
		k++
		v[k] = q
		z[k] = s
		z[k+1] = math.Inf(1)
	}
	k = 0
	for q := 0; q < n; q++ {
		for z[k+1] < float64(q) {
			k++
		}
		p := v[k]
		d[q] = float64((q-p)*(q-p)) + f[p]
	}
}

// SqDistTransform2D computes, for every pixel, min_q |p-q|^2 + f(q).
func SqDistTransform2D(f []float64, w, h int) []float64 {
	n := maxi(w, h)
	tmpF := make([]float64, n)
	tmpD := make([]float64, n)
	v := make([]int, n)
	z := make([]float64, n+1)
	out := make([]float64, w*h)
	copy(out, f)
	for x := 0; x < w; x++ {
		for y := 0; y < h; y++ {
			tmpF[y] = out[y*w+x]
		}
		edt1d(tmpF[:h], tmpD[:h], v, z)
		for y := 0; y < h; y++ {
			out[y*w+x] = tmpD[y]
		}
	}
	for y := 0; y < h; y++ {
		copy(tmpF[:w], out[y*w:(y+1)*w])
		edt1d(tmpF[:w], tmpD[:w], v, z)
		copy(out[y*w:(y+1)*w], tmpD[:w])
	}
	return out
}

// DistanceToSet returns Euclidean distance from every pixel to the nearest pixel where set[i] is true.
func DistanceToSet(set []bool, w, h int) []float64 {
	f := make([]float64, w*h)
	for i, s := range set {
		if s {
			f[i] = 0
		} else {
			f[i] = math.Inf(1)
		}
	}
	d := SqDistTransform2D(f, w, h)
	for i := range d {
		d[i] = math.Sqrt(d[i])
	}
	return d
}

// SignedDistance returns signed distance in pixels: negative inside, positive outside,
// measured to the boundary between pixel centres (±0.5 offset).
func SignedDistance(mask []bool, w, h int) []float64 {
	inv := make([]bool, len(mask))
	for i, m := range mask {
		inv[i] = !m
	}
	dOut := DistanceToSet(mask, w, h) // for outside pixels: distance to nearest inside
	dIn := DistanceToSet(inv, w, h)   // for inside pixels: distance to nearest outside
	sd := make([]float64, w*h)
	for i := range sd {
		if mask[i] {
			sd[i] = -(dIn[i] - 0.5)
		} else {
			sd[i] = dOut[i] - 0.5
		}
	}
	return sd
}

// RemoveSmall clears connected components smaller than minArea pixels.
func RemoveSmall(mask []bool, w, h, minArea int) []bool {
	labels, comps := Components(mask, w, h)
	out := make([]bool, len(mask))
	for i, l := range labels {
		if l > 0 && comps[l-1].Area >= minArea {
			out[i] = true
		}
	}
	return out
}
