// Let the C++ driver interpret Forge cleanup and catch-all actions. On
// MSVC, Forge's tables name the CRT's own __CxxFrameHandler3.
#if defined(_MSC_VER)
#elif defined(_WIN64) && defined(__x86_64__)
#include <windows.h>
extern "C" EXCEPTION_DISPOSITION __gxx_personality_seh0(EXCEPTION_RECORD *, void *, CONTEXT *, DISPATCHER_CONTEXT *);
extern "C" EXCEPTION_DISPOSITION rust_eh_personality(EXCEPTION_RECORD *r, void *frame, CONTEXT *ctx, DISPATCHER_CONTEXT *dispatch) {
  return __gxx_personality_seh0(r, frame, ctx, dispatch);
}
#else
#include <unwind.h>
extern "C" _Unwind_Reason_Code __gxx_personality_v0(int, _Unwind_Action, uint64_t, _Unwind_Exception *, _Unwind_Context *);
extern "C" _Unwind_Reason_Code rust_eh_personality(int v, _Unwind_Action a, uint64_t c, _Unwind_Exception *e, _Unwind_Context *x) {
  return __gxx_personality_v0(v, a, c, e, x);
}
#endif
