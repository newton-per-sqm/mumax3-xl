package engine

import (
	"os"
	"testing"
)

// Use the same compiler as mumax3 -vet without initializing a CUDA device.
// The simulation and its numerical assertions still require a real GPU.
func TestGrainXLScripts(t *testing.T) {
	for _, path := range []string{
		"../grainxl/tests/check_regions.mx3",
		"../grainxl/tests/check_grains.mx3",
		"../grainxl/tests/check_stray.mx3",
		"../grainxl/tests/check_exchange.mx3",
		"../grainxl/examples/micromagnet.mx3",
	} {
		t.Run(path, func(t *testing.T) {
			src, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			World.EnterScope()
			defer World.ExitScope()
			if _, err := World.Compile(string(src)); err != nil {
				t.Fatal(err)
			}
		})
	}
}
