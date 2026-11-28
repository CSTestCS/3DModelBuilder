package core

import (
	"testing"
	"time"
)

func TestProfileStages(t *testing.T) {
	if true {
		t.Skip("enable manually")
	}
	if testing.Short() {
		t.Skip()
	}
	vs := sphereViews(t)
	_ = vs
	img, _, err := LoadImageFile("../testdata/character_sheet.png")
	if err != nil {
		t.Skip()
	}
	views := DetectViews(img, nil, 0.5)
	var ins []ViewInput
	for i, l := range []string{"front", "right", "back", "left"} {
		ins = append(ins, ViewInput{Label: l, Sil: ExtractSilhouette(img, nil, views[i].Rect, 0.5)})
	}
	stage := time.Now()
	opt := BuildOptions{MaxTriangles: 8000, Roundness: 1, Organic: true, Detail: 0.5,
		Progress: func(s string, f float64) { t.Logf("%-28s +%v", s, time.Since(stage)); stage = time.Now() }}
	r, err := Build(ins, opt)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("source tris %d -> %d, N=%d", r.SourceTris, len(r.Mesh.Tris), r.Resolution)
}

func TestSyntheticComponents(t *testing.T) {
	if testing.Short() {
		t.Skip()
	}
	m := SurfaceNets(testField(100))
	_, area := m.componentsByArea()
	t.Logf("components %d", len(area))
}
