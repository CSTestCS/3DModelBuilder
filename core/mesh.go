package core

import "math"

type Vec3 [3]float64

func (a Vec3) Add(b Vec3) Vec3      { return Vec3{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func (a Vec3) Sub(b Vec3) Vec3      { return Vec3{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func (a Vec3) Scale(s float64) Vec3 { return Vec3{a[0] * s, a[1] * s, a[2] * s} }
func (a Vec3) Dot(b Vec3) float64   { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func (a Vec3) Cross(b Vec3) Vec3 {
	return Vec3{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}
func (a Vec3) Len() float64 { return math.Sqrt(a.Dot(a)) }
func (a Vec3) Norm() Vec3 {
	l := a.Len()
	if l < 1e-20 {
		return Vec3{}
	}
	return a.Scale(1 / l)
}

// Mesh is an indexed triangle mesh. Per-corner attributes (UV, normals) are
// stored in triangle-corner order: corner c of triangle t is at 3*t+c.
type Mesh struct {
	Pos     []Vec3
	Tris    [][3]int32
	UV      [][2]float64 // per corner
	Normals []Vec3       // per corner
	Texture *RGB
}

func (m *Mesh) FaceNormal(t int) Vec3 {
	a, b, c := m.Pos[m.Tris[t][0]], m.Pos[m.Tris[t][1]], m.Pos[m.Tris[t][2]]
	return b.Sub(a).Cross(c.Sub(a))
}

// SignedVolume of a closed mesh (positive if outward oriented).
func (m *Mesh) SignedVolume() float64 {
	v := 0.0
	for _, t := range m.Tris {
		a, b, c := m.Pos[t[0]], m.Pos[t[1]], m.Pos[t[2]]
		v += a.Dot(b.Cross(c))
	}
	return v / 6
}

// Compact removes unreferenced vertices.
func (m *Mesh) Compact() {
	remap := make([]int32, len(m.Pos))
	for i := range remap {
		remap[i] = -1
	}
	var np []Vec3
	for ti, t := range m.Tris {
		for c := 0; c < 3; c++ {
			if remap[t[c]] < 0 {
				remap[t[c]] = int32(len(np))
				np = append(np, m.Pos[t[c]])
			}
			m.Tris[ti][c] = remap[t[c]]
		}
	}
	m.Pos = np
}

// ComputeNormals computes per-corner normals, averaging faces whose normals
// lie within angleDeg of each other (hard edges beyond).
func (m *Mesh) ComputeNormals(angleDeg float64) {
	cosT := math.Cos(angleDeg * math.Pi / 180)
	fn := make([]Vec3, len(m.Tris))
	fnu := make([]Vec3, len(m.Tris))
	for i := range m.Tris {
		fn[i] = m.FaceNormal(i) // area weighted
		fnu[i] = fn[i].Norm()
	}
	vt := make([][]int32, len(m.Pos))
	for i, t := range m.Tris {
		for c := 0; c < 3; c++ {
			vt[t[c]] = append(vt[t[c]], int32(i))
		}
	}
	m.Normals = make([]Vec3, 3*len(m.Tris))
	for i, t := range m.Tris {
		for c := 0; c < 3; c++ {
			var s Vec3
			for _, o := range vt[t[c]] {
				if fnu[o].Dot(fnu[i]) >= cosT {
					s = s.Add(fn[o])
				}
			}
			n := s.Norm()
			if n == (Vec3{}) {
				n = fnu[i]
			}
			m.Normals[3*i+c] = n
		}
	}
}

func (m *Mesh) Bounds() (Vec3, Vec3) {
	lo := Vec3{math.Inf(1), math.Inf(1), math.Inf(1)}
	hi := Vec3{math.Inf(-1), math.Inf(-1), math.Inf(-1)}
	for _, p := range m.Pos {
		for k := 0; k < 3; k++ {
			lo[k] = math.Min(lo[k], p[k])
			hi[k] = math.Max(hi[k], p[k])
		}
	}
	return lo, hi
}
