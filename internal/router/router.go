// Package router maps classification results to routing actions.
package router

import (
	"fmt"
	"log"
)

type Action string

const (
	ActionForward Action = "forward"
	ActionLog     Action = "log"
	ActionDrop    Action = "drop"
)

type Route struct {
	Class  string
	Action Action
	Target string // destination identifier (queue name, webhook URL, etc.)
}

type Result struct {
	Class      string  `json:"class"`
	Confidence float64 `json:"confidence"`
	Action     Action  `json:"action"`
	Target     string  `json:"target,omitempty"`
	Routed     bool    `json:"routed"`
}

// Router dispatches classification results to configured routes.
type Router struct {
	routes       map[string]Route
	defaultRoute Route
	minConfidence float64
}

type Config struct {
	Routes        []Route
	DefaultAction Action
	DefaultTarget string
	MinConfidence float64
}

func New(cfg Config) (*Router, error) {
	r := &Router{
		routes:        make(map[string]Route, len(cfg.Routes)),
		minConfidence: cfg.MinConfidence,
		defaultRoute: Route{
			Action: cfg.DefaultAction,
			Target: cfg.DefaultTarget,
		},
	}

	if r.defaultRoute.Action == "" {
		r.defaultRoute.Action = ActionLog
	}

	for _, route := range cfg.Routes {
		if route.Class == "" {
			return nil, fmt.Errorf("route missing class")
		}
		if route.Action == "" {
			return nil, fmt.Errorf("route for class %q missing action", route.Class)
		}
		r.routes[route.Class] = route
	}

	return r, nil
}

func (r *Router) Route(class string, confidence float64) Result {
	result := Result{
		Class:      class,
		Confidence: confidence,
	}

	// Below confidence threshold -> default route.
	if confidence < r.minConfidence {
		log.Printf("low confidence %.3f for class %q, using default route", confidence, class)
		result.Action = r.defaultRoute.Action
		result.Target = r.defaultRoute.Target
		result.Routed = false
		return result
	}

	route, ok := r.routes[class]
	if !ok {
		result.Action = r.defaultRoute.Action
		result.Target = r.defaultRoute.Target
		result.Routed = false
		return result
	}

	result.Action = route.Action
	result.Target = route.Target
	result.Routed = true
	return result
}
