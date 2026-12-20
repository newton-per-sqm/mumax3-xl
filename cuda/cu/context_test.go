package cu

import (
	"fmt"
	"runtime"
	"testing"
)

func TestContext(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	fmt.Println("CtxCreate")
	ctx := CtxCreate(CTX_SCHED_AUTO, 0)
	defer ctx.Destroy()
	if ctx == 0 || CtxGetCurrent() != ctx || CtxGetDevice() != 0 {
		t.Fatal("new regular context is not current on device 0")
	}
	fmt.Println("CtxSetCurrent")
	CtxSetCurrent(ctx)
	fmt.Println("CtxGetApiVersion:", ctx.ApiVersion())
	fmt.Println("CtxGetDevice:", CtxGetDevice())
}

func BenchmarkGetContext(b *testing.B) {
	b.StopTimer()
	ctx := CtxCreate(CTX_SCHED_AUTO, 0)
	CtxSetCurrent(ctx)
	b.StartTimer()
	for i := 0; i < b.N; i++ {
		CtxGetCurrent()
	}
}

func BenchmarkSetContext(b *testing.B) {
	b.StopTimer()
	ctx := CtxCreate(CTX_SCHED_AUTO, 0)
	b.StartTimer()
	for i := 0; i < b.N; i++ {
		ctx.SetCurrent()
	}
}
