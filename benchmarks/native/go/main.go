// Package main is the klauspost/reedsolomon adapter for the grs-codec native
// competitor benchmarks, built with `go build -buildmode=c-archive` and linked
// into the Rust harness.
//
// Shard memory belongs to the caller. Every entry point binds the caller's
// pointer table into a preallocated [][]byte, runs the requested number of
// iterations inside Go so one cgo transition is amortized over the whole
// batch, and clears the binding before returning; Go never keeps a caller
// pointer past the call that supplied it.
package main

/*
#include <stddef.h>
#include <stdint.h>
*/
import "C"

import (
	"runtime/cgo"
	"strings"
	"unsafe"

	"github.com/klauspost/cpuid/v2"
	"github.com/klauspost/reedsolomon"
)

// Status codes shared with the Rust bindings.
const (
	statusOK        = 0
	statusError     = -1
	statusRelocated = -2
)

type codec struct {
	encoder reedsolomon.Encoder
	shards  [][]byte
}

// bind points the preallocated shard table at the caller's buffers and
// returns the caller's pointer table for later identity checks.
func (c *codec) bind(pointers **C.uint8_t, shardLen C.size_t) []*C.uint8_t {
	table := unsafe.Slice(pointers, len(c.shards))
	for i, pointer := range table {
		c.shards[i] = unsafe.Slice((*byte)(unsafe.Pointer(pointer)), int(shardLen))
	}
	return table
}

func (c *codec) unbind() {
	clear(c.shards)
}

func lookup(handle C.uintptr_t) *codec {
	return cgo.Handle(handle).Value().(*codec)
}

// grs_klauspost_new creates a single-goroutine encoder for data+parity
// shards, using Leopard GF(2^16) when leopard16 is nonzero and the library's
// default GF(2^8) matrix codec otherwise. Returns 0 on failure.
//
//export grs_klauspost_new
func grs_klauspost_new(data, parity C.int, leopard16 C.int) C.uintptr_t {
	options := []reedsolomon.Option{reedsolomon.WithMaxGoroutines(1)}
	if leopard16 != 0 {
		options = append(options, reedsolomon.WithLeopardGF16(true))
	}
	encoder, err := reedsolomon.New(int(data), int(parity), options...)
	if err != nil {
		return 0
	}
	return C.uintptr_t(cgo.NewHandle(&codec{
		encoder: encoder,
		shards:  make([][]byte, int(data)+int(parity)),
	}))
}

//export grs_klauspost_free
func grs_klauspost_free(handle C.uintptr_t) {
	cgo.Handle(handle).Delete()
}

// grs_klauspost_encode runs Encode iterations times over the caller's
// data+parity shard table, writing the parity shards in place.
//
//export grs_klauspost_encode
func grs_klauspost_encode(handle C.uintptr_t, pointers **C.uint8_t, shardLen C.size_t, iterations C.uint64_t) C.int {
	c := lookup(handle)
	c.bind(pointers, shardLen)
	defer c.unbind()
	for range uint64(iterations) {
		if err := c.encoder.Encode(c.shards); err != nil {
			return statusError
		}
	}
	return statusOK
}

// grs_klauspost_verify returns 1 when the parity shards match the data
// shards, 0 when they do not, and a negative status on error.
//
//export grs_klauspost_verify
func grs_klauspost_verify(handle C.uintptr_t, pointers **C.uint8_t, shardLen C.size_t) C.int {
	c := lookup(handle)
	c.bind(pointers, shardLen)
	defer c.unbind()
	ok, err := c.encoder.Verify(c.shards)
	switch {
	case err != nil:
		return statusError
	case ok:
		return 1
	default:
		return 0
	}
}

// grs_klauspost_reconstruct_data runs ReconstructData iterations times with
// the first erased shards marked missing. Missing shards are passed with
// length 0 and their full capacity retained, so the library rebuilds them in
// the caller's buffers rather than allocating replacements; a reconstruction
// that relocated a shard reports statusRelocated.
//
//export grs_klauspost_reconstruct_data
func grs_klauspost_reconstruct_data(handle C.uintptr_t, pointers **C.uint8_t, shardLen C.size_t, erased C.int, iterations C.uint64_t) C.int {
	c := lookup(handle)
	table := c.bind(pointers, shardLen)
	defer c.unbind()
	missing := c.shards[:int(erased)]
	for range uint64(iterations) {
		for i := range missing {
			missing[i] = missing[i][:0]
		}
		if err := c.encoder.ReconstructData(c.shards); err != nil {
			return statusError
		}
	}
	for i, shard := range missing {
		if len(shard) != int(shardLen) || unsafe.Pointer(unsafe.SliceData(shard)) != unsafe.Pointer(table[i]) {
			return statusRelocated
		}
	}
	return statusOK
}

// grs_klauspost_cpu_options writes the instruction-set extensions the library
// detected at startup (mirroring its own option report) into buf and returns
// the number of bytes written.
//
//export grs_klauspost_cpu_options
func grs_klauspost_cpu_options(buf *C.uint8_t, capacity C.size_t) C.size_t {
	var detected []string
	for _, feature := range []struct {
		name string
		ids  []cpuid.FeatureID
	}{
		{"SSE2", []cpuid.FeatureID{cpuid.SSE2}},
		{"AVX2", []cpuid.FeatureID{cpuid.AVX2}},
		{"SSSE3", []cpuid.FeatureID{cpuid.SSSE3}},
		{"AVX512", []cpuid.FeatureID{cpuid.AVX512F, cpuid.AVX512BW, cpuid.AVX512VL}},
		{"AVX512+GFNI", []cpuid.FeatureID{cpuid.AVX512F, cpuid.GFNI, cpuid.AVX512DQ}},
		{"AVX+GFNI", []cpuid.FeatureID{cpuid.AVX, cpuid.GFNI}},
	} {
		if cpuid.CPU.Supports(feature.ids...) {
			detected = append(detected, feature.name)
		}
	}
	report := "pure Go"
	if len(detected) > 0 {
		report = strings.Join(detected, ",")
	}
	written := copy(unsafe.Slice((*byte)(unsafe.Pointer(buf)), int(capacity)), report)
	return C.size_t(written)
}

func main() {}
