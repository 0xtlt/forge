// The declarations of one symbol under two names, in any scope. The function
// ends the program only when each name says so.
#define ENDS __attribute__((noreturn))
#define AS(name) __asm__(#name)

extern void gone_a(int) AS(returns_a) ENDS;
void a(int n) { extern void returns_a(int); returns_a(n); }

extern void returns_b(int) ENDS;
void b(int n) { extern void maybe_b(int) AS(returns_b); maybe_b(n); }

void c(int n) { extern void gone_c(int) AS(returns_c) ENDS; gone_c(n); }
void d(int n) { extern void returns_c(int); returns_c(n); }

extern void gone_e(int) AS(returns_e) ENDS;
void e(int n) { extern void maybe_e(int) AS(returns_e); maybe_e(n); }

extern void ends_f(int) ENDS;
void f(int n) { extern void gone_f(int) AS(ends_f) ENDS; gone_f(n); }

// Something else has the name of the symbol.
extern void gone_g(int) AS(ends_g) ENDS;
void g(int ends_g) { gone_g(ends_g); }
