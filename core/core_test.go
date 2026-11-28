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
	return []ViewInput{{Label: LabelFront, Sil: disc}, {Label: LabelRight, Sil: disc}, {Label: LabelTop, Sil: disc}}
}

func TestBuildSphereBlockoutAndCap(t *testing.T) {
	r, err := Build(sphereViews(t), BuildOptions{MaxTriangles: 0})
	if err != nil {
		t.Fatal(err)
	}
	if n := len(r.Mesh.Tris); n > 1500 || n < 20 {
		t.Fatalf("blockout triangle count %d out of expected range", n)
	}
	for _, cap := range []int{100, 1000, 6000} {
		r, err := Build(sphereViews(t), BuildOptions{MaxTriangles: cap, Roundness: 1})
		if err != nil {
			t.Fatal(err)
		}
		if len(r.Mesh.Tris) > cap {
			t.Fatalf("cap %d exceeded: %d", cap, len(r.Mesh.Tris))
		}
		// three disc silhouettes with round cross-sections: a sphere (0.5236)
		// rather than the boxy visual hull (Steinmetz solid, 0.586)
		vol := r.Mesh.SignedVolume()
		if cap >= 1000 && math.Abs(vol-0.5236) > 0.02 {
			t.Fatalf("cap %d: unexpected volume %.3f", cap, vol)
		}
	}
}

func TestPureHullIsSteinmetz(t *testing.T) {
	r, err := Build(sphereViews(t), BuildOptions{MaxTriangles: 4000, Roundness: 0})
	if err != nil {
		t.Fatal(err)
	}
	if v := r.Mesh.SignedVolume(); math.Abs(v-0.586) > 0.025 {
		t.Fatalf("expected Steinmetz volume ~0.586, got %.3f", v)
	}
}

// Higher budgets must reproduce the shape more precisely.
func TestBudgetImprovesAccuracy(t *testing.T) {
	var prev float64 = 1e9
	for _, cap := range []int{60, 400, 3000} {
		r, err := Build(sphereViews(t), BuildOptions{MaxTriangles: cap, Roundness: 1})
		if err != nil {
			t.Fatal(err)
		}
		maxDev := 0.0
		for _, tr := range r.Mesh.Tris { // deviation of face centres from the sphere
			c := r.Mesh.Pos[tr[0]].Add(r.Mesh.Pos[tr[1]]).Add(r.Mesh.Pos[tr[2]]).Scale(1.0 / 3)
			maxDev = math.Max(maxDev, math.Abs(c.Len()-0.5))
		}
		if maxDev >= prev {
			t.Fatalf("cap %d: deviation %.4f did not improve on %.4f", cap, maxDev, prev)
		}
		prev = maxDev
	}
	if prev > 0.01 {
		t.Fatalf("3000-triangle sphere deviates by %.4f", prev)
	}
}

func TestSingleViewInflation(t *testing.T) {
	img := makeSheet()
	views := DetectViews(img, nil, 0.5)
	disc := ExtractSilhouette(img, nil, views[0].Rect, 0.5)
	r, err := Build([]ViewInput{{Label: LabelFront, Sil: disc}}, BuildOptions{MaxTriangles: 2000})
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
	r, err := Build(sphereViews(t), BuildOptions{MaxTriangles: 200, Roundness: 1})
	if err != nil {
		t.Fatal(err)
	}
	data := ExportFBX(r.Mesh, ExportOptions{Name: "Ball"})
	if !bytes.HasPrefix(data, []byte("Kaydara FBX Binary  \x00\x1a\x00")) {
		t.Fatal("bad header")
	}
	if !bytes.Contains(data, []byte("PolygonVertexIndex")) || !bytes.Contains(data, []byte("LayerElementNormal")) {
		t.Fatal("missing geometry nodes")
	}
}
