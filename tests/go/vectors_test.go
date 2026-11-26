package sample

// Prints vectors of Pick, TopK and the PCG uniform for tests/test_sampler.py. It is not part of splitmeshai: it is
// laid over its internal/sample with -overlay, so the vectors come from the package itself. tests/gen_vectors.sh runs it.

import (
	"encoding/json"
	"math/rand/v2"
	"os"
	"testing"
)

type pickCase struct {
	IDs    []int32   `json:"ids"`
	Logits []float32 `json:"logits"`
	Temp   float32   `json:"temp"`
	TopP   float32   `json:"top_p"`
	Seed   int64     `json:"seed"`
	Step   int       `json:"step"`
	U      float64   `json:"u"`
	Token  int32     `json:"token"`
}

type topKCase struct {
	Logits []float32 `json:"logits"`
	K      int       `json:"k"`
	IDs    []int32   `json:"ids"`
}

func TestDraftVectors(t *testing.T) {
	out := os.Getenv("DRAFT_VECTORS")
	if out == "" {
		t.Skip("DRAFT_VECTORS not set")
	}
	r := rand.New(rand.NewPCG(1, 2))
	temps := []float32{0, 0.3, 0.7, 1, 1.5}
	tops := []float32{0, 0.5, 0.8, 0.95, 1}
	var picks []pickCase
	for i := 0; i < 4000; i++ {
		n := 1 + r.IntN(40)
		logits := make([]float32, 300)
		for j := range logits {
			logits[j] = float32(r.NormFloat64() * 3)
			if j > 0 && r.IntN(8) == 0 { // ties
				logits[j] = logits[r.IntN(j)]
			}
		}
		cands := TopK(logits, n, 0)
		c := pickCase{Temp: temps[r.IntN(len(temps))], TopP: tops[r.IntN(len(tops))], Seed: r.Int64() - r.Int64(), Step: r.IntN(5000)}
		for _, x := range cands {
			c.IDs, c.Logits = append(c.IDs, x.ID), append(c.Logits, x.Logit)
		}
		c.U = rand.New(rand.NewPCG(uint64(c.Seed), uint64(c.Step))).Float64()
		c.Token = Pick(cands, c.Temp, c.TopP, c.Seed, c.Step)
		picks = append(picks, c)
	}
	var tops2 []topKCase
	for i := 0; i < 500; i++ {
		logits := make([]float32, 50)
		for j := range logits {
			logits[j] = float32(r.IntN(12)) // many ties
		}
		k := r.IntN(60)
		var ids []int32
		for _, x := range TopK(logits, k, 0) {
			ids = append(ids, x.ID)
		}
		tops2 = append(tops2, topKCase{Logits: logits, K: k, IDs: ids})
	}
	b, err := json.Marshal(map[string]any{"pick": picks, "topk": tops2})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(out, b, 0o644); err != nil {
		t.Fatal(err)
	}
}
