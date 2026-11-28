package depth

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
)

// Weights holds float32 tensors by name.
type Weights map[string][]float32

// LoadSafetensors parses a safetensors blob with F32 or F16 tensors.
func LoadSafetensors(data []byte) (Weights, error) {
	if len(data) < 8 {
		return nil, errors.New("depth model: file too small")
	}
	hl := binary.LittleEndian.Uint64(data)
	if 8+hl > uint64(len(data)) {
		return nil, errors.New("depth model: bad header")
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+hl], &hdr); err != nil {
		return nil, err
	}
	body := data[8+hl:]
	w := Weights{}
	for name, raw := range hdr {
		if name == "__metadata__" {
			continue
		}
		var t struct {
			Dtype   string `json:"dtype"`
			Shape   []int  `json:"shape"`
			Offsets [2]int `json:"data_offsets"`
		}
		if err := json.Unmarshal(raw, &t); err != nil {
			return nil, err
		}
		b := body[t.Offsets[0]:t.Offsets[1]]
		switch t.Dtype {
		case "F32":
			v := make([]float32, len(b)/4)
			for i := range v {
				v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
			}
			w[name] = v
		case "F16":
			v := make([]float32, len(b)/2)
			for i := range v {
				v[i] = f16to32(binary.LittleEndian.Uint16(b[i*2:]))
			}
			w[name] = v
		default:
			return nil, fmt.Errorf("depth model: unsupported dtype %s", t.Dtype)
		}
	}
	return w, nil
}

func f16to32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	switch {
	case exp == 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// subnormal
		for mant&0x400 == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3ff
		return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
	case exp == 31:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

// F32ToF16 converts with round-to-nearest-even (used by the model packer).
func F32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int((b>>23)&0xff) - 127 + 15
	mant := b & 0x7fffff
	if exp >= 31 {
		return sign | 0x7c00
	}
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		half := uint32(1) << (shift - 1)
		r := mant >> shift
		if mant&(half*2-1) > half || (mant&(half*2-1) == half && r&1 == 1) {
			r++
		}
		return sign | uint16(r)
	}
	r := uint16(exp)<<10 | uint16(mant>>13)
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && r&1 == 1) {
		r++
	}
	return sign | r
}

const (
	patch  = 14
	dim    = 384
	heads  = 6
	layers = 12
	mlpDim = 1536
	// InputSize is the square network input (37x37 patches, matching the
	// pretrained position embeddings exactly).
	InputSize = 518
)

// Model is a loaded Depth Anything V2 Small network.
type Model struct {
	w Weights
}

func NewModel(w Weights) (*Model, error) {
	for _, k := range []string{"backbone.embeddings.cls_token", "head.conv3.weight", "neck.convs.3.weight"} {
		if w[k] == nil {
			return nil, fmt.Errorf("depth model: missing tensor %s", k)
		}
	}
	return &Model{w: w}, nil
}

func (m *Model) t(name string) []float32 {
	v := m.w[name]
	if v == nil {
		panic("depth model: missing tensor " + name)
	}
	return v
}

// Predict runs the network on a normalised [3][518][518] input and returns
// relative inverse depth (disparity, larger = closer) at 518x518.
func (m *Model) Predict(pix []float32, progress func(float64)) []float32 {
	if progress == nil {
		progress = func(float64) {}
	}
	const g = InputSize / patch // 37
	N := g*g + 1
	// --- patch embedding (conv 14x14 stride 14) as a linear layer
	pw := m.t("backbone.embeddings.patch_embeddings.projection.weight") // [384][3][14][14]
	pb := m.t("backbone.embeddings.patch_embeddings.projection.bias")
	patches := make([]float32, g*g*3*patch*patch)
	for py := 0; py < g; py++ {
		for px := 0; px < g; px++ {
			dst := patches[(py*g+px)*3*patch*patch:]
			i := 0
			for c := 0; c < 3; c++ {
				for y := 0; y < patch; y++ {
					row := pix[c*InputSize*InputSize+(py*patch+y)*InputSize+px*patch:]
					copy(dst[i:i+patch], row[:patch])
					i += patch
				}
			}
		}
	}
	emb := linear(patches, g*g, 3*patch*patch, pw, pb, dim)
	x := make([]float32, N*dim)
	copy(x[:dim], m.t("backbone.embeddings.cls_token"))
	copy(x[dim:], emb)
	pos := m.t("backbone.embeddings.position_embeddings")
	for i := range x {
		x[i] += pos[i]
	}
	// --- transformer
	var feats [][]float32
	for l := 0; l < layers; l++ {
		p := fmt.Sprintf("backbone.encoder.layer.%d.", l)
		h := layerNorm(x, N, dim, m.t(p+"norm1.weight"), m.t(p+"norm1.bias"), 1e-6)
		a := m.attention(h, N, p)
		ls1 := m.t(p + "layer_scale1.lambda1")
		for i := range x {
			x[i] += a[i] * ls1[i%dim]
		}
		h = layerNorm(x, N, dim, m.t(p+"norm2.weight"), m.t(p+"norm2.bias"), 1e-6)
		h = linear(h, N, dim, m.t(p+"mlp.fc1.weight"), m.t(p+"mlp.fc1.bias"), mlpDim)
		gelu(h)
		h = linear(h, N, mlpDim, m.t(p+"mlp.fc2.weight"), m.t(p+"mlp.fc2.bias"), dim)
		ls2 := m.t(p + "layer_scale2.lambda1")
		for i := range x {
			x[i] += h[i] * ls2[i%dim]
		}
		if l == 2 || l == 5 || l == 8 || l == 11 {
			feats = append(feats, layerNorm(x, N, dim, m.t("backbone.layernorm.weight"), m.t("backbone.layernorm.bias"), 1e-6))
		}
		progress(float64(l+1) / 16)
	}
	// --- neck: reassemble
	type fmap struct {
		d       []float32
		c, h, w int
	}
	neck := []int{48, 96, 192, 384}
	var maps []fmap
	for i, f := range feats {
		// drop CLS, to [384][g][g]
		chw := make([]float32, dim*g*g)
		for t := 0; t < g*g; t++ {
			for c := 0; c < dim; c++ {
				chw[c*g*g+t] = f[(t+1)*dim+c]
			}
		}
		p := fmt.Sprintf("neck.reassemble_stage.layers.%d.", i)
		y, h, w := conv2d(chw, dim, g, g, m.t(p+"projection.weight"), m.t(p+"projection.bias"), neck[i], 1, 1, 0)
		switch i {
		case 0:
			y, h, w = convTranspose(y, neck[i], h, w, m.t(p+"resize.weight"), m.t(p+"resize.bias"), neck[i], 4)
		case 1:
			y, h, w = convTranspose(y, neck[i], h, w, m.t(p+"resize.weight"), m.t(p+"resize.bias"), neck[i], 2)
		case 3:
			y, h, w = conv2d(y, neck[i], h, w, m.t(p+"resize.weight"), m.t(p+"resize.bias"), neck[i], 3, 2, 1)
		}
		y, h, w = conv2d(y, neck[i], h, w, m.t(fmt.Sprintf("neck.convs.%d.weight", i)), nil, 64, 3, 1, 1)
		maps = append(maps, fmap{y, 64, h, w})
	}
	progress(0.8)
	// --- fusion (deepest first)
	rev := []fmap{maps[3], maps[2], maps[1], maps[0]}
	resUnit := func(x []float32, h, w int, p string) []float32 {
		y := relu(x)
		y, _, _ = conv2d(y, 64, h, w, m.t(p+"convolution1.weight"), m.t(p+"convolution1.bias"), 64, 3, 1, 1)
		y = relu(y)
		y, _, _ = conv2d(y, 64, h, w, m.t(p+"convolution2.weight"), m.t(p+"convolution2.bias"), 64, 3, 1, 1)
		return add(y, x)
	}
	var cur fmap
	for i := 0; i < 4; i++ {
		p := fmt.Sprintf("neck.fusion_stage.layers.%d.", i)
		var hs fmap
		if i == 0 {
			hs = rev[0]
		} else {
			res := rev[i]
			hs = cur
			r := res.d
			if res.h != hs.h || res.w != hs.w {
				r = bilinear(r, 64, res.h, res.w, hs.h, hs.w, false)
			}
			hs = fmap{add(hs.d, resUnit(r, hs.h, hs.w, p+"residual_layer1.")), 64, hs.h, hs.w}
		}
		y := resUnit(hs.d, hs.h, hs.w, p+"residual_layer2.")
		var oh, ow int
		if i < 3 {
			oh, ow = rev[i+1].h, rev[i+1].w
		} else {
			oh, ow = hs.h*2, hs.w*2
		}
		y = bilinear(y, 64, hs.h, hs.w, oh, ow, true)
		y, _, _ = conv2d(y, 64, oh, ow, m.t(p+"projection.weight"), m.t(p+"projection.bias"), 64, 1, 1, 0)
		cur = fmap{y, 64, oh, ow}
		progress(0.8 + 0.03*float64(i+1))
	}
	// --- head
	y, h, w := conv2d(cur.d, 64, cur.h, cur.w, m.t("head.conv1.weight"), m.t("head.conv1.bias"), 32, 3, 1, 1)
	y = bilinear(y, 32, h, w, InputSize, InputSize, true)
	y, _, _ = conv2d(y, 32, InputSize, InputSize, m.t("head.conv2.weight"), m.t("head.conv2.bias"), 32, 3, 1, 1)
	y = relu(y)
	y, _, _ = conv2d(y, 32, InputSize, InputSize, m.t("head.conv3.weight"), m.t("head.conv3.bias"), 1, 1, 1, 0)
	progress(1)
	return relu(y)
}

func (m *Model) attention(h []float32, N int, p string) []float32 {
	q := linear(h, N, dim, m.t(p+"attention.attention.query.weight"), m.t(p+"attention.attention.query.bias"), dim)
	k := linear(h, N, dim, m.t(p+"attention.attention.key.weight"), m.t(p+"attention.attention.key.bias"), dim)
	v := linear(h, N, dim, m.t(p+"attention.attention.value.weight"), m.t(p+"attention.attention.value.bias"), dim)
	const hd = dim / heads
	// per-head contiguous copies
	split := func(x []float32) [][]float32 {
		out := make([][]float32, heads)
		for hh := 0; hh < heads; hh++ {
			a := make([]float32, N*hd)
			for t := 0; t < N; t++ {
				copy(a[t*hd:(t+1)*hd], x[t*dim+hh*hd:t*dim+hh*hd+hd])
			}
			out[hh] = a
		}
		return out
	}
	qs, ks, vs := split(q), split(k), split(v)
	ctx := make([]float32, N*dim)
	scale := float32(1 / math.Sqrt(hd))
	parallel(heads*N, func(lo, hi int) {
		scores := make([]float32, N)
		acc := make([]float32, hd)
		for job := lo; job < hi; job++ {
			hh, t := job/N, job%N
			qv := qs[hh][t*hd : t*hd+hd]
			kk := ks[hh]
			mx := float32(math.Inf(-1))
			for j := 0; j < N; j++ {
				s := dot(qv, kk[j*hd:j*hd+hd]) * scale
				scores[j] = s
				if s > mx {
					mx = s
				}
			}
			var sum float32
			for j := range scores {
				e := float32(math.Exp(float64(scores[j] - mx)))
				scores[j] = e
				sum += e
			}
			for i := range acc {
				acc[i] = 0
			}
			vv := vs[hh]
			for j, s := range scores {
				row := vv[j*hd : j*hd+hd]
				for i := range acc {
					acc[i] += s * row[i]
				}
			}
			inv := 1 / sum
			dst := ctx[t*dim+hh*hd : t*dim+hh*hd+hd]
			for i := range acc {
				dst[i] = acc[i] * inv
			}
		}
	})
	return linear(ctx, N, dim, m.t(p+"attention.output.dense.weight"), m.t(p+"attention.output.dense.bias"), dim)
}

// Normalize converts RGB bytes [h][w][3] at 518x518 into the network input.
func Normalize(rgb []uint8) []float32 {
	mean := [3]float32{0.485, 0.456, 0.406}
	std := [3]float32{0.229, 0.224, 0.225}
	n := InputSize * InputSize
	out := make([]float32, 3*n)
	for i := 0; i < n; i++ {
		for c := 0; c < 3; c++ {
			out[c*n+i] = (float32(rgb[i*3+c])/255 - mean[c]) / std[c]
		}
	}
	return out
}
