package ml

import (
	"math"
	"sort"
)

// Accuracy computes the fraction of correct predictions.
func Accuracy(yTrue, yPred []float64) float64 {
	if len(yTrue) == 0 {
		return 0
	}
	correct := 0
	for i := range yTrue {
		if yTrue[i] == yPred[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(yTrue))
}

// Precision computes precision for the given positive class.
// Precision = TP / (TP + FP).
func Precision(yTrue, yPred []float64, positiveClass float64) float64 {
	cm := confusionMatrixValues(yTrue, yPred, positiveClass)
	denom := cm.tp + cm.fp
	if denom == 0 {
		return 0
	}
	return float64(cm.tp) / float64(denom)
}

// Recall computes recall for the given positive class.
// Recall = TP / (TP + FN).
func Recall(yTrue, yPred []float64, positiveClass float64) float64 {
	cm := confusionMatrixValues(yTrue, yPred, positiveClass)
	denom := cm.tp + cm.fn
	if denom == 0 {
		return 0
	}
	return float64(cm.tp) / float64(denom)
}

// F1Score computes the F1 score (harmonic mean of precision and recall)
// for the given positive class.
func F1Score(yTrue, yPred []float64, positiveClass float64) float64 {
	p := Precision(yTrue, yPred, positiveClass)
	r := Recall(yTrue, yPred, positiveClass)
	if p+r == 0 {
		return 0
	}
	return 2 * p * r / (p + r)
}

// ROCAUCScore returns the area under the ROC curve for binary labels (0 or 1).
// Higher scores rank class 1 first. Tied scores share a threshold. The result
// is zero if either class is absent, and NaN for mismatched lengths, invalid
// labels or NaN scores.
func ROCAUCScore(yTrue, yScore []float64) float64 {
	if len(yTrue) != len(yScore) {
		return math.NaN()
	}
	order := make([]int, len(yTrue))
	for i, label := range yTrue {
		if (label != 0 && label != 1) || math.IsNaN(yScore[i]) {
			return math.NaN()
		}
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		return yScore[order[i]] > yScore[order[j]]
	})

	// Integrate in counts, normalizing once both class totals are known.
	var area, tp, fp, prevTP, prevFP float64
	for i, idx := range order {
		if yTrue[idx] == 1 {
			tp++
		} else {
			fp++
		}
		if i+1 == len(order) || yScore[idx] != yScore[order[i+1]] {
			area += (fp - prevFP) * (tp + prevTP) / 2
			prevTP, prevFP = tp, fp
		}
	}
	if tp == 0 || fp == 0 {
		return 0
	}
	return area / (tp * fp)
}

// LogLoss returns mean binary cross-entropy in natural log units. yProb holds
// probabilities for class 1. The probability assigned to the true class is
// clipped to [1e-15, 1-1e-15]. Empty inputs return zero; mismatched lengths,
// labels other than 0 or 1, and NaN probabilities return NaN.
func LogLoss(yTrue, yProb []float64) float64 {
	if len(yTrue) != len(yProb) {
		return math.NaN()
	}
	if len(yTrue) == 0 {
		return 0
	}
	const eps = 1e-15
	var loss float64
	for i, label := range yTrue {
		p := yProb[i]
		if label == 0 {
			p = 1 - p
		} else if label != 1 {
			return math.NaN()
		}
		loss -= math.Log(max(eps, min(1-eps, p)))
	}
	return loss / float64(len(yTrue))
}

// ConfusionMatrix returns a map with keys "tp", "fp", "tn", "fn" for
// binary classification where positive class is 1.0.
func ConfusionMatrix(yTrue, yPred []float64) map[string]int {
	cm := confusionMatrixValues(yTrue, yPred, 1.0)
	return map[string]int{
		"tp": cm.tp,
		"fp": cm.fp,
		"tn": cm.tn,
		"fn": cm.fn,
	}
}

type cmValues struct {
	tp, fp, tn, fn int
}

func confusionMatrixValues(yTrue, yPred []float64, positiveClass float64) cmValues {
	var cm cmValues
	for i := range yTrue {
		actual := yTrue[i] == positiveClass
		predicted := yPred[i] == positiveClass
		switch {
		case actual && predicted:
			cm.tp++
		case !actual && predicted:
			cm.fp++
		case actual && !predicted:
			cm.fn++
		default:
			cm.tn++
		}
	}
	return cm
}

// MSE computes the Mean Squared Error between true and predicted values.
func MSE(yTrue, yPred []float64) float64 {
	if len(yTrue) == 0 {
		return 0
	}
	sum := 0.0
	for i := range yTrue {
		diff := yTrue[i] - yPred[i]
		sum += diff * diff
	}
	return sum / float64(len(yTrue))
}

// RMSE computes the Root Mean Squared Error between true and predicted values.
func RMSE(yTrue, yPred []float64) float64 {
	return math.Sqrt(MSE(yTrue, yPred))
}

// MAE computes the Mean Absolute Error between true and predicted values.
func MAE(yTrue, yPred []float64) float64 {
	if len(yTrue) == 0 {
		return 0
	}
	sum := 0.0
	for i := range yTrue {
		sum += math.Abs(yTrue[i] - yPred[i])
	}
	return sum / float64(len(yTrue))
}

// R2Score computes the R-squared (coefficient of determination) metric.
// R2 = 1 - SS_res / SS_tot.
func R2Score(yTrue, yPred []float64) float64 {
	if len(yTrue) == 0 {
		return 0
	}
	mean := 0.0
	for _, v := range yTrue {
		mean += v
	}
	mean /= float64(len(yTrue))

	ssRes := 0.0
	ssTot := 0.0
	for i := range yTrue {
		ssRes += (yTrue[i] - yPred[i]) * (yTrue[i] - yPred[i])
		ssTot += (yTrue[i] - mean) * (yTrue[i] - mean)
	}
	if ssTot == 0 {
		return 0
	}
	return 1 - ssRes/ssTot
}
