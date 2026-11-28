package core

import (
	"bytes"
	"math"
	"testing"
)

// synthetic sheet: a dark background with a filled disc and a filled square
func makeSheet() *RGB {
	img := NewRGB(400, 200)
	for i := range img.Pix {
		img.Pix[i] = 30
	}
	for y := 0; y < 200; y++ {
		for x := 0; x < 400; x++ {
			if math.Hypot(float64(x-100), float64(y-100)) < 60 {
				img.Set(x, y, 200, 120, 80)
			}
			if x >= 250 && x < 350 && y >= 50 && y < 150 {
				img.Set(x, y, 90, 160, 220)
			}
		}
	}
	return img
}

func TestDetectViews(t *testing.T) {
	v := DetectViews(makeSheet(), nil, 0.5)
	if len(v) != 2 {
		t.Fatalf("expected 2 views, got %d: %+v", len(v), v)
	}
	if v[0].Rect.X > 60 || v[1].Rect.X < 230 {
		t.Fatalf("unexpected ordering/rects: %+v", v)
	}
}

func sphereViews(t *testing.T) []ViewInput {
	img := makeSheet()
	views := DetectViews(img, nil, 0.5)
	disc := ExtractSilhouette(img, nil, views[0].Rect, 0.5)
	return []ViewInput{{LabelFront, disc}, {LabelRight, disc}, {LabelTop, disc}}
}

func TestBuildSphereBlockoutAndCap(t *testing.T) {
	r, err := Build(sphereViews(t), BuildOptions{MaxTriangles: 0})
	if err != nil {
		t.Fatal(err)
	}
	if n := len(r.Mesh.Tris); n > 400 || n < 20 {
		t.Fatalf("blockout triangle count %d out of expected range", n)
	}
	for _, cap := range []int{100, 1000, 6000} {
		r, err := Build(sphereViews(t), BuildOptions{MaxTriangles: cap, Texture: true})
		if err != nil {
			t.Fatal(err)
		}
		if len(r.Mesh.Tris) > cap {
			t.Fatalf("cap %d exceeded: %d", cap, len(r.Mesh.Tris))
		}
		// visual hull of three orthogonal discs (Steinmetz solid) has volume
		// 8(2-sqrt2) r^3 for r=0.5: ~0.586; a sphere is 0.524.
		vol := r.Mesh.SignedVolume()
		if cap >= 1000 && (vol < 0.5 || vol > 0.62) {
			t.Fatalf("cap %d: unexpected volume %.3f", cap, vol)
		}
		if len(r.Mesh.UV) != 3*len(r.Mesh.Tris) || r.Mesh.Texture == nil {
			t.Fatal("missing texture/uv")
		}
	}
}

func TestSingleViewInflation(t *testing.T) {
	img := makeSheet()
	views := DetectViews(img, nil, 0.5)
	disc := ExtractSilhouette(img, nil, views[0].Rect, 0.5)
	r, err := Build([]ViewInput{{LabelFront, disc}}, BuildOptions{MaxTriangles: 2000})
	if err != nil {
		t.Fatal(err)
	}
	// inflating a disc gives a sphere
	if math.Abs(r.Extents[2]-1) > 0.08 {
		t.Fatalf("expected depth ~1, got %v", r.Extents)
	}
	if v := r.Mesh.SignedVolume(); math.Abs(v-0.5236) > 0.05 {
		t.Fatalf("expected sphere volume, got %.3f", v)
	}
}

func TestFBXHeader(t *testing.T) {
	r, err := Build(sphereViews(t), BuildOptions{MaxTriangles: 200, Texture: true})
	if err != nil {
		t.Fatal(err)
	}
	data := ExportFBX(r.Mesh, ExportOptions{Name: "Ball", TextureFile: "ball.png", TexturePNG: []byte{1, 2, 3}})
	if !bytes.HasPrefix(data, []byte("Kaydara FBX Binary  \x00\x1a\x00")) {
		t.Fatal("bad header")
	}
	if !bytes.Contains(data, []byte("PolygonVertexIndex")) || !bytes.Contains(data, []byte("LayerElementUV")) {
		t.Fatal("missing geometry nodes")
	}
}
