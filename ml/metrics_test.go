package ml

import (
	"math"
	"slices"
	"testing"
)

func TestROCAUCScore(t *testing.T) {
	labels := []float64{0, 0, 1, 1}
	for _, tc := range []struct {
		name   string
		scores []float64
		want   float64
	}{
		{"perfect", []float64{-2, -1, 1, 2}, 1},
		{"reversed", []float64{4, 3, 2, 1}, 0},
		{"mixed", []float64{0.1, 0.4, 0.35, 0.8}, 0.75},
		{"tied", []float64{0.5, 0.5, 0.5, 0.5}, 0.5},
		{"partial tie", []float64{1, 2, 2, 3}, 0.875},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := slices.Clone(tc.scores)
			if got := ROCAUCScore(labels, tc.scores); got != tc.want {
				t.Errorf("got %v, want %v", got, tc.want)
			}
			if !slices.Equal(tc.scores, before) {
				t.Error("scores modified")
			}
		})
	}
	if got := ROCAUCScore([]float64{1, 1}, []float64{1, 2}); got != 0 {
		t.Errorf("single class: got %v, want 0", got)
	}
}

func TestLogLoss(t *testing.T) {
	labels := []float64{0, 1}
	for _, tc := range []struct {
		name string
		prob []float64
		want float64
	}{
		{"mixed", []float64{0.25, 0.5}, -(math.Log(0.75) + math.Log(0.5)) / 2},
		{"uncertain", []float64{0.5, 0.5}, math.Log(2)},
		{"wrong endpoints", []float64{1, 0}, -math.Log(1e-15)},
		{"correct endpoints", []float64{0, 1}, -math.Log(1 - 1e-15)},
	} {
		got := LogLoss(labels, tc.prob)
		if math.IsNaN(got) || math.Abs(got-tc.want) > 1e-14 {
			t.Errorf("%s: got %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestBinaryMetricInputs(t *testing.T) {
	for name, metric := range map[string]func([]float64, []float64) float64{
		"AUC": ROCAUCScore, "loss": LogLoss,
	} {
		if got := metric(nil, nil); got != 0 {
			t.Errorf("%s: got %v for empty input, want 0", name, got)
		}
		for _, invalid := range [][]float64{{1}, {0, 2}} {
			if !math.IsNaN(metric(invalid, []float64{0.2, 0.5})) {
				t.Errorf("%s: expected NaN for labels %v", name, invalid)
			}
		}
		if !math.IsNaN(metric([]float64{1, 0}, []float64{math.NaN(), 1})) {
			t.Errorf("%s: expected NaN for missing score", name)
		}
	}
}
