// Package depth runs the Depth Anything V2 (Small) monocular depth network
// entirely in Go on the CPU. Weights: Apache-2.0, see MODEL_LICENSE.txt.
package depth

import (
	"math"
	"runtime"
	"sync"
)

// parallel runs f(lo, hi) over [0, n) split across CPU cores.
func parallel(n int, f func(lo, hi int)) {
	workers := runtime.GOMAXPROCS(0)
	if workers > n {
		workers = n
	}
	if workers <= 1 {
		f(0, n)
		return
	}
	chunk := (n + workers*4 - 1) / (workers * 4)
	if chunk < 1 {
		chunk = 1
	}
	var wg sync.WaitGroup
	next := 0
	var mu sync.Mutex
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				lo := next
				next += chunk
				mu.Unlock()
				if lo >= n {
					return
				}
				hi := lo + chunk
				if hi > n {
					hi = n
				}
				f(lo, hi)
			}
		}()
	}
	wg.Wait()
}

func dot(a, b []float32) float32 {
	n := len(a)
	b = b[:n]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < n; i++ {
		s0 += a[i] * b[i]
	}
	return s0 + s1 + s2 + s3
}

// linear computes y[n][out] = x[n][in] · Wᵀ + b, W is [out][in].
func linear(x []float32, n, in int, W, b []float32, out int) []float32 {
	y := make([]float32, n*out)
	const rb = 4
	parallel((n+rb-1)/rb, func(lo, hi int) {
		for blk := lo; blk < hi; blk++ {
			r0 := blk * rb
			r1 := r0 + rb
			if r1 > n {
				r1 = n
			}
			if r1-r0 == rb {
				x0 := x[r0*in : r0*in+in]
				x1 := x[(r0+1)*in : (r0+1)*in+in]
				x2 := x[(r0+2)*in : (r0+2)*in+in]
				x3 := x[(r0+3)*in : (r0+3)*in+in]
				for o := 0; o < out; o++ {
					w := W[o*in : o*in+in]
					var s0, s1, s2, s3 float32
					for i, wv := range w {
						s0 += x0[i] * wv
						s1 += x1[i] * wv
						s2 += x2[i] * wv
						s3 += x3[i] * wv
					}
					bb := float32(0)
					if b != nil {
						bb = b[o]
					}
					y[r0*out+o] = s0 + bb
					y[(r0+1)*out+o] = s1 + bb
					y[(r0+2)*out+o] = s2 + bb
					y[(r0+3)*out+o] = s3 + bb
				}
				continue
			}
			for r := r0; r < r1; r++ {
				xr := x[r*in : r*in+in]
				for o := 0; o < out; o++ {
					s := dot(xr, W[o*in:o*in+in])
					if b != nil {
						s += b[o]
					}
					y[r*out+o] = s
				}
			}
		}
	})
	return y
}

func layerNorm(x []float32, n, c int, g, b []float32, eps float32) []float32 {
	y := make([]float32, len(x))
	parallel(n, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row := x[r*c : r*c+c]
			var mean float64
			for _, v := range row {
				mean += float64(v)
			}
			mean /= float64(c)
			var vr float64
			for _, v := range row {
				d := float64(v) - mean
				vr += d * d
			}
			vr /= float64(c)
			inv := float32(1 / math.Sqrt(vr+float64(eps)))
			m := float32(mean)
			out := y[r*c : r*c+c]
			for i, v := range row {
				out[i] = (v-m)*inv*g[i] + b[i]
			}
		}
	})
	return y
}

func gelu(x []float32) {
	parallel(len(x)/1024+1, func(lo, hi int) {
		for i := lo * 1024; i < hi*1024 && i < len(x); i++ {
			v := float64(x[i])
			x[i] = float32(0.5 * v * (1 + math.Erf(v/math.Sqrt2)))
		}
	})
}

func relu(x []float32) []float32 {
	y := make([]float32, len(x))
	for i, v := range x {
		if v > 0 {
			y[i] = v
		}
	}
	return y
}

// conv2d: input [ci][h][w], weight [co][ci][k][k], output [co][oh][ow].
func conv2d(in []float32, ci, h, w int, W, b []float32, co, k, stride, pad int) ([]float32, int, int) {
	oh := (h+2*pad-k)/stride + 1
	ow := (w+2*pad-k)/stride + 1
	out := make([]float32, co*oh*ow)
	parallel(co, func(lo, hi int) {
		for o := lo; o < hi; o++ {
			dst := out[o*oh*ow : (o+1)*oh*ow]
			if b != nil {
				for i := range dst {
					dst[i] = b[o]
				}
			}
			for c := 0; c < ci; c++ {
				src := in[c*h*w : (c+1)*h*w]
				for ky := 0; ky < k; ky++ {
					for kx := 0; kx < k; kx++ {
						wv := W[((o*ci+c)*k+ky)*k+kx]
						if wv == 0 {
							continue
						}
						for oy := 0; oy < oh; oy++ {
							iy := oy*stride + ky - pad
							if iy < 0 || iy >= h {
								continue
							}
							srow := src[iy*w : iy*w+w]
							drow := dst[oy*ow : oy*ow+ow]
							if stride == 1 {
								// ix = ox + kx - pad
								x0 := pad - kx
								if x0 < 0 {
									x0 = 0
								}
								x1 := w + pad - kx
								if x1 > ow {
									x1 = ow
								}
								off := kx - pad
								s := srow[x0+off : x1+off]
								d := drow[x0:x1]
								for i, v := range s {
									d[i] += wv * v
								}
							} else {
								for ox := 0; ox < ow; ox++ {
									ix := ox*stride + kx - pad
									if ix >= 0 && ix < w {
										drow[ox] += wv * srow[ix]
									}
								}
							}
						}
					}
				}
			}
		}
	})
	return out, oh, ow
}

// convTranspose with kernel == stride (no overlap). W is [ci][co][k][k].
func convTranspose(in []float32, ci, h, w int, W, b []float32, co, k int) ([]float32, int, int) {
	oh, ow := h*k, w*k
	out := make([]float32, co*oh*ow)
	parallel(co, func(lo, hi int) {
		for o := lo; o < hi; o++ {
			dst := out[o*oh*ow : (o+1)*oh*ow]
			for i := range dst {
				dst[i] = b[o]
			}
			for c := 0; c < ci; c++ {
				src := in[c*h*w : (c+1)*h*w]
				for ky := 0; ky < k; ky++ {
					for kx := 0; kx < k; kx++ {
						wv := W[((c*co+o)*k+ky)*k+kx]
						for y := 0; y < h; y++ {
							drow := dst[(y*k+ky)*ow:]
							for x := 0; x < w; x++ {
								drow[x*k+kx] += wv * src[y*w+x]
							}
						}
					}
				}
			}
		}
	})
	return out, oh, ow
}

// bilinear resize of [c][h][w] to [c][oh][ow] (PyTorch semantics).
func bilinear(in []float32, c, h, w, oh, ow int, alignCorners bool) []float32 {
	out := make([]float32, c*oh*ow)
	src := func(o, inSize, outSize int) (int, int, float32) {
		var x float64
		if alignCorners {
			if outSize > 1 {
				x = float64(o) * float64(inSize-1) / float64(outSize-1)
			}
		} else {
			x = (float64(o)+0.5)*float64(inSize)/float64(outSize) - 0.5
			if x < 0 {
				x = 0
			}
		}
		x0 := int(x)
		if x0 > inSize-1 {
			x0 = inSize - 1
		}
		x1 := x0 + 1
		if x1 > inSize-1 {
			x1 = inSize - 1
		}
		return x0, x1, float32(x - float64(x0))
	}
	ys0, ys1, yf := make([]int, oh), make([]int, oh), make([]float32, oh)
	for y := 0; y < oh; y++ {
		ys0[y], ys1[y], yf[y] = src(y, h, oh)
	}
	xs0, xs1, xf := make([]int, ow), make([]int, ow), make([]float32, ow)
	for x := 0; x < ow; x++ {
		xs0[x], xs1[x], xf[x] = src(x, w, ow)
	}
	parallel(c, func(lo, hi int) {
		for ch := lo; ch < hi; ch++ {
			s := in[ch*h*w : (ch+1)*h*w]
			d := out[ch*oh*ow : (ch+1)*oh*ow]
			for y := 0; y < oh; y++ {
				r0 := s[ys0[y]*w : ys0[y]*w+w]
				r1 := s[ys1[y]*w : ys1[y]*w+w]
				fy := yf[y]
				for x := 0; x < ow; x++ {
					a := r0[xs0[x]]*(1-xf[x]) + r0[xs1[x]]*xf[x]
					bb := r1[xs0[x]]*(1-xf[x]) + r1[xs1[x]]*xf[x]
					d[y*ow+x] = a*(1-fy) + bb*fy
				}
			}
		}
	})
	return out
}

func add(a, b []float32) []float32 {
	y := make([]float32, len(a))
	for i := range a {
		y[i] = a[i] + b[i]
	}
	return y
}
