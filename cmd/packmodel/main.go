// packmodel converts the Depth Anything V2 Small safetensors (F32, from
// https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf, Apache-2.0)
// into the F16 file embedded in the application.
//
//	go run ./cmd/packmodel -in model.safetensors -out core/depth/model/da2s_fp16.safetensors
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"os"
	"sort"

	"github.com/cstestcs/3dmodelbuilder/core/depth"
)

func main() {
	in := flag.String("in", "model.safetensors", "input F32 safetensors")
	out := flag.String("out", "core/depth/model/da2s_fp16.safetensors", "output F16 safetensors")
	flag.Parse()
	data, err := os.ReadFile(*in)
	if err != nil {
		panic(err)
	}
	hl := binary.LittleEndian.Uint64(data)
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+hl], &hdr); err != nil {
		panic(err)
	}
	w, err := depth.LoadSafetensors(data)
	if err != nil {
		panic(err)
	}
	names := make([]string, 0, len(w))
	for k := range w {
		names = append(names, k)
	}
	sort.Strings(names)
	type entry struct {
		Dtype   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	newHdr := map[string]interface{}{"__metadata__": map[string]string{"source": "depth-anything/Depth-Anything-V2-Small-hf", "license": "apache-2.0"}}
	var body []byte
	for _, n := range names {
		var t struct {
			Shape []int `json:"shape"`
		}
		json.Unmarshal(hdr[n], &t)
		start := len(body)
		for _, v := range w[n] {
			body = binary.LittleEndian.AppendUint16(body, depth.F32ToF16(v))
		}
		newHdr[n] = entry{"F16", t.Shape, [2]int{start, len(body)}}
	}
	hj, _ := json.Marshal(newHdr)
	for len(hj)%8 != 0 {
		hj = append(hj, ' ')
	}
	f, err := os.Create(*out)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	binary.Write(f, binary.LittleEndian, uint64(len(hj)))
	f.Write(hj)
	f.Write(body)
}
