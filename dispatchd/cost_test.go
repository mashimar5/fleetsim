package main

import "testing"

// Two idle vehicles, two riders. Rider A (zone 1) is beyond the pickup cap for
// everyone; rider B (zone 2) is 300 s from v0 and 400 s from v1. Solving with A
// at its raw ETA pairs v0 with A (1210 + 400 < 300 + 5000) and the cap then
// drops that pair, leaving B on the worse vehicle. Mirrors the Python test
// test_unreachable_rider_does_not_take_a_vehicle_a_reachable_one_needed.
func twoRiderServer() (*server, *AssignRequest) {
	const z, h = 4, 24
	m := &Matrix{NZones: z, NHours: h, Seconds: make([]float32, z*z*h)}
	set := func(o, d int, s float32) {
		for hr := 0; hr < h; hr++ {
			m.Seconds[(o*z+d)*h+hr] = s
		}
	}
	for o := 0; o < z; o++ {
		for d := 0; d < z; d++ {
			set(o, d, 9999)
		}
	}
	set(0, 1, 1210)
	set(0, 2, 300)
	set(3, 1, 5000)
	set(3, 2, 400)
	req := &AssignRequest{
		Hour:            0,
		MaxPickupETASec: 1200,
		Requests:        []Req{{ID: 0, Origin: 1}, {ID: 1, Origin: 2}},
		Vehicles:        []Veh{{ID: 0, Zone: 0}, {ID: 1, Zone: 3}},
	}
	return &server{m: m}, req
}

func TestUnreachableRiderDoesNotTakeANeededVehicle(t *testing.T) {
	s, req := twoRiderServer()
	cost := s.buildCost(req)
	rowsol := Solve(cost, 2, 2)
	if rowsol[1] != 0 {
		t.Fatalf("reachable rider B got vehicle %d, want 0 (rowsol=%v)", rowsol[1], rowsol)
	}
}

func TestPricedOutPairsKeepLambdaARowConstant(t *testing.T) {
	s, req := twoRiderServer()
	req.Requests[0].ElapsedSec = 60
	a := s.buildCost(req)
	req.Lambda = 2
	b := s.buildCost(req)
	for i, q := range req.Requests {
		for j := range req.Vehicles {
			if d := a[i*2+j] - b[i*2+j]; d != 2*q.ElapsedSec {
				t.Fatalf("cell (%d,%d): lambda shifted it by %v, want %v", i, j, d, 2*q.ElapsedSec)
			}
		}
	}
}
