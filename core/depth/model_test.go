package depth

import (
	"encoding/binary"
	"math"
	"os"
	"testing"
	"time"
)

func readF32(t *testing.T, p string) []float32 {
	b, err := os.ReadFile(p)
	if err != nil {
		t.Skip("reference data not available:", err)
	}
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return v
}

// TestAgainstReference compares with ONNX Runtime output (developer check;
// set DEPTH_REF to a directory holding in.f32, out_ref.f32, model.safetensors).
func TestAgainstReference(t *testing.T) {
	dir := os.Getenv("DEPTH_REF")
	if dir == "" {
		t.Skip("DEPTH_REF not set")
	}
	data, err := os.ReadFile(dir + "/model.safetensors")
	if err != nil {
		t.Skip(err)
	}
	w, err := LoadSafetensors(data)
	if err != nil {
		t.Fatal(err)
	}
	m, err := NewModel(w)
	if err != nil {
		t.Fatal(err)
	}
	in := readF32(t, dir+"/in.f32")
	ref := readF32(t, dir+"/out_ref.f32")
	t0 := time.Now()
	out := m.Predict(in, nil)
	t.Logf("inference %v", time.Since(t0))
	var maxErr, maxRef float64
	for i := range ref {
		maxErr = math.Max(maxErr, math.Abs(float64(out[i]-ref[i])))
		maxRef = math.Max(maxRef, math.Abs(float64(ref[i])))
	}
	t.Logf("max abs err %.5f (ref max %.3f)", maxErr, maxRef)
	if maxErr > 0.01*maxRef {
		t.Fatalf("mismatch: %.5f", maxErr)
	}
}
