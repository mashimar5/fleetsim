// Command dispatchd serves batched min-cost dispatch assignments.
//
// This is the online half of the split: Python owns the offline simulator and
// the analysis, Go owns the real-time dispatcher. The same policy exists on
// both sides, which is the point -- a parity harness can then check that the
// production path and the path all the published numbers came from actually
// agree, rather than assuming it.
//
// The wire format is HTTP + JSON. gRPC would be the production choice and would
// cut the marshalling cost visible in the latency numbers, but it needs
// protoc and generated stubs on both sides, which is machinery rather than
// substance for this project. The tradeoff is measured, not hidden: the service
// reports solve time separately from total request time, so the marshalling
// overhead is visible in the parity benchmark.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"time"
)

type Req struct {
	ID         int     `json:"id"`
	Origin     int     `json:"origin"`
	ElapsedSec float64 `json:"elapsed_s"`
}

type Veh struct {
	ID   int `json:"id"`
	Zone int `json:"zone"`
}

type AssignRequest struct {
	Hour            int     `json:"hour"`
	Lambda          float64 `json:"lambda"`
	MaxPickupETASec float64 `json:"max_pickup_eta_s"`
	Requests        []Req   `json:"requests"`
	Vehicles        []Veh   `json:"vehicles"`
}

type Pair struct {
	Vehicle int `json:"vehicle"`
	Request int `json:"request"`
}

type AssignResponse struct {
	Assignments []Pair  `json:"assignments"`
	TotalCost   float64 `json:"total_cost"`
	SolveMicros int64   `json:"solve_us"`
	Rows        int     `json:"rows"`
	Cols        int     `json:"cols"`
}

type server struct{ m *Matrix }

func (s *server) validate(r *AssignRequest) error {
	if r.Hour < 0 || r.Hour >= s.m.NHours {
		return fmt.Errorf("hour %d outside [0,%d)", r.Hour, s.m.NHours)
	}
	for _, q := range r.Requests {
		if !s.m.validZone(q.Origin) {
			return fmt.Errorf("request %d: zone index %d outside [0,%d)",
				q.ID, q.Origin, s.m.NZones)
		}
	}
	for _, v := range r.Vehicles {
		if !s.m.validZone(v.Zone) {
			return fmt.Errorf("vehicle %d: zone index %d outside [0,%d)",
				v.ID, v.Zone, s.m.NZones)
		}
	}
	return nil
}

// buildCost mirrors fleetsim.policy.batched exactly:
//
//	cost[i][j] = eta(vehicle j -> request i) - lambda * elapsed_wait(i)
//
// The lambda term is a priority bonus, not a penalty: in a matching with more
// requests than vehicles the solver chooses *which* riders to serve, and on
// pickup ETA alone it always prefers whoever is closest, so a rider in a
// supply-poor zone is passed over indefinitely. Note it varies only by row, so
// where every request can be matched it cannot change the assignment at all.
//
// Pairs beyond the pickup cap are priced out here, before the solve, at the
// same constant as the Python policy (batched.INFEASIBLE_COST_S). Dropping them
// only after solving is not equivalent: the solver still pairs an unreachable
// rider with some vehicle -- often one a reachable rider needed -- and that
// vehicle then sits idle. The lambda bonus is still subtracted from priced-out
// entries so it stays a pure per-row constant.
const infeasibleCostSec = 1e6

func (s *server) buildCost(r *AssignRequest) []float64 {
	nR, nV := len(r.Requests), len(r.Vehicles)
	cost := make([]float64, nR*nV)
	for i, q := range r.Requests {
		bonus := r.Lambda * q.ElapsedSec
		for j, v := range r.Vehicles {
			eta := s.m.TravelSeconds(v.Zone, q.Origin, r.Hour)
			if r.MaxPickupETASec > 0 && eta > r.MaxPickupETASec {
				eta = infeasibleCostSec
			}
			cost[i*nV+j] = eta - bonus
		}
	}
	return cost
}

func (s *server) assign(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	var in AssignRequest
	if err := json.NewDecoder(req.Body).Decode(&in); err != nil {
		http.Error(w, "bad JSON: "+err.Error(), http.StatusBadRequest)
		return
	}
	if err := s.validate(&in); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	nR, nV := len(in.Requests), len(in.Vehicles)
	out := AssignResponse{Assignments: []Pair{}, Rows: nR, Cols: nV}
	if nR > 0 && nV > 0 {
		cost := s.buildCost(&in)
		t0 := time.Now()
		rowsol := Solve(cost, nR, nV)
		out.SolveMicros = time.Since(t0).Microseconds()
		out.TotalCost = TotalCost(cost, nV, rowsol)

		for i, j := range rowsol {
			if j < 0 {
				continue
			}
			// A long-waiting rider can otherwise pull a vehicle from across the
			// borough, which no operator would dispatch.
			if in.MaxPickupETASec > 0 {
				eta := s.m.TravelSeconds(in.Vehicles[j].Zone, in.Requests[i].Origin, in.Hour)
				if eta > in.MaxPickupETASec {
					continue
				}
			}
			out.Assignments = append(out.Assignments,
				Pair{Vehicle: in.Vehicles[j].ID, Request: in.Requests[i].ID})
		}
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(out)
}

func main() {
	matrixPath := flag.String("matrix", "travel_time.bin", "travel-time matrix")
	addr := flag.String("addr", "127.0.0.1:8081", "listen address")
	flag.Parse()

	m, err := LoadMatrix(*matrixPath)
	if err != nil {
		log.Fatalf("loading matrix: %v", err)
	}
	log.Printf("matrix: %d zones x %d hours", m.NZones, m.NHours)

	s := &server{m: m}
	mux := http.NewServeMux()
	mux.HandleFunc("/assign", s.assign)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprintf(w, "ok %d zones\n", m.NZones)
	})

	log.Printf("dispatchd listening on %s", *addr)
	if err := http.ListenAndServe(*addr, mux); err != nil {
		log.Fatal(err)
	}
}
