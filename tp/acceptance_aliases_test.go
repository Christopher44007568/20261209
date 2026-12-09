package tp

import "testing"

func TestSplit(t *testing.T) {
	TestDefaultFourWayPartitionCanonical4096(t)
}

func TestForward(t *testing.T) {
	TestForwardBackwardMatchesSingleProcess(t)
}

func TestBackward(t *testing.T) {
	TestForwardBackwardMatchesSingleProcess(t)
}

func TestUneven(t *testing.T) {
	TestDefaultFourWaySizesAllPositiveAndSum(t)
	TestMemoryBudgetAcrossUnevenShapes(t)
}

func TestRejects(t *testing.T) {
	TestNewFourWayPartitionRejectsInvalid(t)
	TestLinearRejectsInvalidShapes(t)
}

func TestCommunication(t *testing.T) {
	TestCommunicationReductionMeetsFiftyPercent(t)
	TestCommunicationProfileIsDeterministic(t)
	TestRingAllReduceUsesFourRanks(t)
}
